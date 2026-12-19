# 第 7 章 · 小节 01：真实 32 专家稀疏 MoE 端到端实战（`ibm-granite/granite-3.1-1b-a400m-instruct`）

> **状态标记**：`[已验证]`（已基于真实下载的 `/home/kaikai/learn/models/granite-3.1-1b-a400m-instruct` 2.67 GB SafeTensors 实测通过：`657 ops / 219 external weights` 仅 `99.2 ms` 编译完成，`Prefill Cosine Sim = 1.000000 (Max Abs Diff = 1.91e-06)`，`Decode 0 Cosine Sim = 1.000000`，Prompt `'The capital of France is'` 实测续写 `' Paris.\nParagraph 0 states'`）
> **前置要求**：完成 [第 5 章 · 小节 02](../ch05-real-models/02-deepseek-moe-and-torch-export.md) 与 [第 6 章 · 小节 02](../ch06-cross-modal-and-onnx/02-whisper-tiny-encoder-decoder.md)
> **本节源码文件**：
> - `src/frontend/python/aether/models/granite_moe/config.py`
> - `src/frontend/python/aether/models/granite_moe/custom_ops.py`
> - `src/frontend/python/aether/models/granite_moe/model.py`
> - `src/frontend/python/aether/models/granite_moe/weight_adapter.py`
> - `benchmarks/examples/frontend/run_granite_moe.py`

---

## 本节学习目标

第 5 章中我们用随机权重演示了 DeepSeek-V3 MoE Block，但真正能让编译器前端接受**工业级 MoE 压力测试**的，是把一个**完整的真实开源稀疏 MoE 模型**（带完整 Tokenizer、全部 24 层权重、真实自回归吐字）一字不差地跑通！

我们选择 IBM 开源的 **`ibm-granite/granite-3.1-1b-a400m-instruct`**（Apache-2.0，单文件 2.67 GB）：

| 维度 | 真实规格 | 对前端架构的考验 |
| :--- | :--- | :--- |
| 总参数 / 活跃参数 | **1.3B 总参数 / ~400M 活跃参数** | Roofline 访存受限极度明显，必须区分总权重显存 vs 单步活跃计算量 |
| 网络深度与专家数 | **24 层 × 32 专家，每 Token 激活 Top-8** | 若按朴素 Python 循环展开成 32 个 `Linear` 会产生 **768 个专家子图 × 3 算子 = 数千个碎片节点**！ |
| 融合 3D 专家权重 | `input_linear.weight [32, 1024, 1024]` + `output_linear.weight [32, 1024, 512]` | 用融合 3D 外部权重 + `aether.custom("aether.granite_moe_topk_swiglu")` 将整网收拢到仅 **657 ops / 219 权重**，为未来 NPU Grouped-GEMM 留出最干净的 IR 契约！ |
| **MuP 缩放超参（最大深坑！）** | `embedding_multiplier=12.0`、`attention_multiplier=0.015625`、`residual_multiplier=0.22`、`logits_scaling=6.0` | **漏掉或错算任意一个乘数，24 层前向后就会吐出完全乱码！** |

---

## 商业级 MoE 踩坑清单（动手写代码前必读）

1. **大坑一：`attention_multiplier = 0.015625` 不是 `1 / sqrt(64)`！**
   - 标准 Transformer 的注意力缩放系数是 $1 / \sqrt{d_h} = 1 / 8 = 0.125$；
   - Granite 采用 Microsoft MuP（Maximal Update Parametrization），把注意力缩放改为 **$1 / d_h = 1 / 64 = 0.015625$**，并叠加 `embedding_multiplier = 12.0`、`residual_multiplier = 0.22`、`logits_scaling = 6.0`！
2. **大坑二：`GraniteMoeTopKGating` 是“先 Top-K，再 Softmax”，不是“先 Softmax，再 Top-K”！**
   - `top_logits, top_indices = torch.topk(flat_logits, k=8, dim=-1)`
   - `top_gates = F.softmax(top_logits.float(), dim=-1)`
   - 顺序颠倒会导致选通权重分布完全偏移，长序列立刻发散。
3. **大坑三：`input_linear.weight` 形状 `[32, 1024, 1024]` 切分顺序**
   - `proj = F.linear(x_e, input_linear_w[e])` 得到 `[n_e, 1024]`（即 `2 * intermediate_size`）；
   - `gate, up = proj.chunk(2, dim=-1)`，前一半是 `gate`（过 `SiLU`），后一半是 `up`！
4. **大坑四：`WeightRegistry` 2D 转置过滤条件**
   - 必须**仅转置 2D Linear 权重**（`q/k/v/o_proj`、`router.layer`、`lm_head`），切勿触碰 3D 专家张量 `input_linear.weight` / `output_linear.weight` 与 2D `embed_tokens.weight`。

---

## Step 1：配置解析器（`src/frontend/python/aether/models/granite_moe/config.py`）

```python
"""IBM Granite-3.1 MoE configuration parser (compatible with HuggingFace config.json)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GraniteMoeConfig:
    vocab_size: int = 49155
    hidden_size: int = 1024
    intermediate_size: int = 512
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    num_local_experts: int = 32
    num_experts_per_tok: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1500000.0
    max_position_embeddings: int = 131072
    embedding_multiplier: float = 12.0
    attention_multiplier: float = 0.015625
    residual_multiplier: float = 0.22
    logits_scaling: float = 6.0
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf_json(cls, path: str | Path) -> GraniteMoeConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d["num_key_value_heads"]),
            num_local_experts=int(d["num_local_experts"]),
            num_experts_per_tok=int(d["num_experts_per_tok"]),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1500000.0)),
            max_position_embeddings=int(d.get("max_position_embeddings", 131072)),
            embedding_multiplier=float(d.get("embedding_multiplier", 1.0)),
            attention_multiplier=float(
                d.get("attention_multiplier", (int(d["hidden_size"]) // int(d["num_attention_heads"])) ** -0.5)
            ),
            residual_multiplier=float(d.get("residual_multiplier", 1.0)),
            logits_scaling=float(d.get("logits_scaling", 1.0)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
        )
```

---

## Step 2：注册 MuP-GQA 与 32-Expert Top-8 Sparse MoE 参考算子（`src/frontend/python/aether/models/granite_moe/custom_ops.py`）

```python
"""PyTorch reference custom ops for Granite-3.1 MoE:
  1. `aether.granite_rope_gqa`         : NeoX RoPE + KV Cache Buffer + MuP-scaled Causal GQA
  2. `aether.granite_moe_topk_swiglu`  : 32-Expert Top-8 Sparse MoE (GraniteMoeParallelExperts)
"""

from __future__ import annotations

from typing import Any

from aether.interpreter.torch_backend import register_torch_custom_ref


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def granite_rope_gqa_reference(
    q: Any,
    k: Any,
    v: Any,
    k_cache: Any,
    v_cache: Any,
    start_pos: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    attention_multiplier: float,
) -> Any:
    """对齐 HuggingFace GraniteMoeAttention 的 MuP Scaling Causal GQA 参考实现。"""
    import torch
    import torch.nn.functional as F

    bsz, seq_len, _ = q.shape
    pos = int(start_pos.item())

    q = q.view(bsz, seq_len, num_heads, head_dim)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim)

    # 1. NeoX Half-Split RoPE (rope_theta = 1,500,000)
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(pos, pos + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, None, :].to(q.dtype)
    sin = emb.sin()[None, :, None, :].to(q.dtype)

    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)

    # 2. 原地写入 KV Cache Buffer（受 !aether.chain 顺序保护）
    k_cache[:, pos : pos + seq_len, :, :] = k
    v_cache[:, pos : pos + seq_len, :, :] = v

    total_len = pos + seq_len
    k_full = k_cache[:, :total_len, :, :]
    v_full = v_cache[:, :total_len, :, :]

    num_groups = num_heads // num_kv_heads
    if num_groups > 1:
        k_full = k_full.repeat_interleave(num_groups, dim=2)
        v_full = v_full.repeat_interleave(num_groups, dim=2)

    q_t = q.transpose(1, 2)       # [B, H, S, D]
    k_t = k_full.transpose(1, 2)  # [B, H, T, D]
    v_t = v_full.transpose(1, 2)  # [B, H, T, D]

    # 3. 关键 MuP 缩放：Granite 使用 attention_multiplier = 1/head_dim (0.015625)，而非 1/sqrt(head_dim)！
    if seq_len > 1:
        q_pos = torch.arange(pos, pos + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(0, total_len, device=q.device)[None, :]
        causal_mask = k_pos <= q_pos
        attn = F.scaled_dot_product_attention(
            q_t, k_t, v_t, attn_mask=causal_mask, scale=attention_multiplier
        )
    else:
        attn = F.scaled_dot_product_attention(
            q_t, k_t, v_t, is_causal=False, scale=attention_multiplier
        )

    return attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)


def granite_moe_topk_swiglu_reference(
    hidden: Any,
    router_logits: Any,
    input_linear_w: Any,
    output_linear_w: Any,
    *,
    top_k: int,
) -> Any:
    """对齐 HuggingFace GraniteMoeMoE 的 32-Expert Top-K 稀疏 SwiGLU 参考实现。

    权重布局（直接零拷贝复用 SafeTensors 3D 张量）：
      - input_linear_w  : [num_experts, 2 * intermediate_size, hidden_size]
      - output_linear_w : [num_experts, hidden_size, intermediate_size]
    路由算法（GraniteMoeTopKGating 精确语义）：
      - 先对 router_logits 执行 topk(top_k)，再在 Top-K 子集上执行 float32 softmax！
    """
    import torch
    import torch.nn.functional as F

    orig_shape = hidden.shape
    hidden_size = orig_shape[-1]
    flat_x = hidden.reshape(-1, hidden_size)                         # [N, H]
    flat_logits = router_logits.reshape(-1, router_logits.shape[-1]) # [N, E]

    # 1. GraniteMoeTopKGating: Top-K 选通 -> 子集 Softmax 归一化
    top_logits, top_indices = torch.topk(flat_logits, k=top_k, dim=-1)  # [N, K]
    top_gates = F.softmax(top_logits.float(), dim=-1).to(flat_x.dtype)  # [N, K]

    out = torch.zeros_like(flat_x)
    num_experts = input_linear_w.shape[0]

    # 2. 按活跃专家稀疏分组执行 Grouped SwiGLU（仅计算被选中的 token-expert 对！）
    for e in range(num_experts):
        token_idx, slot_idx = torch.where(top_indices == e)
        if token_idx.numel() == 0:
            continue
        x_e = flat_x[token_idx]                                         # [n_e, H]
        # input_linear: [2*I, H] -> chunk(2) 得 gate 与 up
        proj = F.linear(x_e, input_linear_w[e])                         # [n_e, 2*I]
        gate, up = proj.chunk(2, dim=-1)                                # [n_e, I], [n_e, I]
        act = F.silu(gate) * up                                         # [n_e, I]
        y_e = F.linear(act, output_linear_w[e])                         # [n_e, H]
        w_e = top_gates[token_idx, slot_idx].unsqueeze(-1)              # [n_e, 1]
        out.index_add_(0, token_idx, y_e * w_e)

    return out.reshape(orig_shape)


@register_torch_custom_ref("aether.granite_rope_gqa")
def _granite_rope_gqa_handler(
    q: Any,
    k: Any,
    v: Any,
    k_cache: Any,
    v_cache: Any,
    start_pos: Any,
    in_chain: str,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    attention_multiplier: float,
) -> list[Any]:
    out = granite_rope_gqa_reference(
        q,
        k,
        v,
        k_cache,
        v_cache,
        start_pos,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        attention_multiplier=attention_multiplier,
    )
    return [out, f"{in_chain}->granite_attn"]


@register_torch_custom_ref("aether.granite_moe_topk_swiglu")
def _granite_moe_topk_swiglu_handler(
    hidden: Any,
    router_logits: Any,
    input_linear_w: Any,
    output_linear_w: Any,
    *,
    top_k: int,
) -> list[Any]:
    return [
        granite_moe_topk_swiglu_reference(
            hidden,
            router_logits,
            input_linear_w,
            output_linear_w,
            top_k=top_k,
        )
    ]
```

---

## Step 3：搭建紧凑的 24 层 32-Expert MoE 图模型（`src/frontend/python/aether/models/granite_moe/model.py`）

```python
"""IBM Granite-3.1-1B-A400M-Instruct (24-Layer 32-Expert Top-8 Sparse MoE) on Aether Graph IR."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
from aether.models.granite_moe.config import GraniteMoeConfig
import aether.models.granite_moe.custom_ops  # noqa: F401 - registers custom handlers
from aether.nn import Embedding, Linear, Module, RMSNorm


class GraniteMoeDecoderLayer(Module):
    """完整对齐 HuggingFace GraniteMoeDecoderLayer（MuP 残差缩放 + GQA + 32 专家 Top-8 MoE）。"""

    def __init__(
        self,
        cfg: GraniteMoeConfig,
        layer_idx: int,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        p = f"model.layers.{layer_idx}"
        self.cfg = cfg

        self.input_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.input_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.q_proj = Linear(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, f"{p}.self_attn.q_proj.weight", dtype=dtype, device=dev
        )
        self.k_proj = Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.k_proj.weight", dtype=dtype, device=dev
        )
        self.v_proj = Linear(
            cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.v_proj.weight", dtype=dtype, device=dev
        )
        self.o_proj = Linear(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, f"{p}.self_attn.o_proj.weight", dtype=dtype, device=dev
        )

        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size,
            f"{p}.post_attention_layernorm.weight",
            cfg.rms_norm_eps,
            dtype=dtype,
            device=dev,
        )

        # 32-Expert 路由线性层 + 融合 3D 专家权重（零展开、零 IR 膨胀！）
        self.router = Linear(
            cfg.hidden_size,
            cfg.num_local_experts,
            f"{p}.block_sparse_moe.router.layer.weight",
            dtype=dtype,
            device=dev,
        )
        self.expert_input_w = Weight(
            f"{p}.block_sparse_moe.input_linear.weight",
            dtype,
            (cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size),
            device=dev,
        )
        self.expert_output_w = Weight(
            f"{p}.block_sparse_moe.output_linear.weight",
            dtype,
            (cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size),
            device=dev,
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        # 1. Pre-Norm + QKV + NeoX RoPE + KV Cache + MuP-scaled GQA
        h = self.input_layernorm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.num_attention_heads * self.cfg.head_dim),
            device=x.type.device,
        )
        attn_out = ops.custom(
            "aether.granite_rope_gqa",
            values=[q, k, v, k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.num_attention_heads,
                "num_kv_heads": self.cfg.num_key_value_heads,
                "head_dim": self.cfg.head_dim,
                "rope_theta": self.cfg.rope_theta,
                "attention_multiplier": self.cfg.attention_multiplier,
            },
            has_side_effect=True,
        )[0]
        # Granite MuP 残差缩放：x = x + o_proj(attn_out) * 0.22
        x = x + ops.scale(self.o_proj(attn_out), self.cfg.residual_multiplier)

        # 2. Post-Norm + Router + 32-Expert Top-8 Sparse MoE
        h2 = self.post_attention_layernorm(x)
        router_logits = self.router(h2)
        in_w = ops.constant_external(self.expert_input_w)
        out_w = ops.constant_external(self.expert_output_w)

        moe_out = ops.custom(
            "aether.granite_moe_topk_swiglu",
            values=[h2, router_logits, in_w, out_w],
            out_types=[x.type],
            parameters={"top_k": self.cfg.num_experts_per_tok},
        )[0]
        # Granite MuP 残差缩放：x = x + moe_out * 0.22
        return x + ops.scale(moe_out, self.cfg.residual_multiplier)


class GraniteMoeForCausalLM(Module):
    """完整 IBM Granite-3.1 MoE 因果语言模型（1.3B 总参数 / 400M 活跃参数，24 层 × 32 专家 Top-8）。"""

    def __init__(
        self,
        cfg: GraniteMoeConfig,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(
            cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev
        )
        self.layers = [
            GraniteMoeDecoderLayer(cfg, i, dtype=dtype, device=dev)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(
            cfg.hidden_size, "model.norm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.lm_head = Linear(
            cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev
        )

    def forward(
        self,
        input_ids: TensorValue,
        start_pos: TensorValue,
        *kv_caches: BufferValue,
    ) -> TensorValue:
        # Granite MuP Embedding 缩放：embed * 12.0
        x = ops.scale(self.embed_tokens(input_ids), self.cfg.embedding_multiplier)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        logits = self.lm_head(self.norm(x))
        # Granite MuP Logits 缩放：logits / 6.0
        return ops.scale(logits, 1.0 / self.cfg.logits_scaling)
```

---

## Step 4：SafeTensors 权重适配器（`src/frontend/python/aether/models/granite_moe/weight_adapter.py`）

```python
"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Granite-3.1 MoE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_granite_linear_weight(name: str) -> bool:
    """仅转置 2D Linear 权重（q/k/v/o_proj、router.layer、lm_head）。

    3D 专家张量 (input_linear.weight / output_linear.weight) 与 embed_tokens 保持原始布局！
    """
    return name.endswith(
        (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "router.layer.weight",
            "lm_head.weight",
        )
    )


def load_granite_moe_weights(
    model_dir: str | Path,
    *,
    dtype: Any = None,
    device: str = "cpu",
) -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_granite_linear_weight,
        aliases={"lm_head.weight": "model.embed_tokens.weight"},
    )
```

---

## Step 5：运行真实 24 层 32-Expert MoE 推理与精度对拍（已实测输出）

执行命令（确保权重已下载到 `/home/kaikai/learn/models/granite-3.1-1b-a400m-instruct`）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
.venv/bin/python3 -B benchmarks/examples/frontend/ch07-real-moe/run_granite_moe.py
```

实测输出：
```text
[Compile] Granite-3.1-1B-A400M (24 layers x 32 experts Top-8): 657 ops, 219 external weights in 99.2 ms
[Weights] Loaded & verified 219 tensors in 2.50 s
[Prefill] seq_len=5 | Cosine Sim=1.000000, Max Abs Diff=1.91e-06 (3573.4 ms)
[Decode 0] pos=5 | Cosine Sim=1.000000, Max Abs Diff=1.91e-06
[Generate] Prompt: 'The capital of France is' -> Continuation: ' Paris.\nParagraph 0 states'
```

> **为什么 `Max Abs Diff` 是 `1.91e-06`（恰好 1 ULP）而不是 `0.00e+00`？**
> 这是 IEEE-754 浮点数值分析的经典案例：在 Aether IR 中我们用 `ops.scale(logits, 1.0 / 6.0)`（乘以倒数 `0.16666667`），而 PyTorch Golden 中写了 `logits / 6.0`（浮点除法）。两者在单精度 `float32` 尾数最低位相差恰好 1 ULP（`~1.9e-6`），Cosine Similarity 依然高达 **`1.000000`**！

---

## 全前端收官回顾：已覆盖的 4 大真实模型家族

至此，AetherCompiler Frontend 已经用**同一套 Layer 1 `aether` 强类型图 IR 契约**，无痛打通了：
1. **现代稠密 LLM**：真实 **Qwen3-0.6B**（28 层，QK-Norm + NeoX RoPE + GQA + KV Cache）；
2. **真实稀疏 MoE LLM**：真实 **Granite-3.1-1B-A400M-Instruct**（24 层 × 32 专家 Top-8 + MuP Scaling + 融合 3D 专家权重）；
3. **跨模态语音 Encoder-Decoder**：真实 **Whisper-tiny**（Conv1d + LayerNorm + GELU + 双符号 Cross-Attention）；
4. **双黑盒工业导入器 + 三态执行上下文**：**`torch.export`** + **`ONNX (Opset 14-21)`**（含覆盖率门禁）+ **`RealizationContext`**（Eager / Lazy / GraphCompile）。

下一步，安装 `libmlir-19-dev` 并执行 CMake + Ninja 构建，即可把全部 C++17 方言、`aether-opt`、`aether-contract-test`、8 份 `FileCheck` 与 `nanobind` `aether._core` 全部点亮！
