# 5.1 节：手把手跑通真实 28 层 Qwen3-0.6B（下载 → SafeTensors → Torch 后端 → Qwen3 架构 → 端到端吐字对拍）

## 1. 这节课做什么

从零到一按 **Step 1 → Step 5** 亲手搭建完整真实大模型前端链路，在不改动任何 Layer 0/1/2 核心方言代码的前提下，让你的 Aether 编译器前端一次性符号编译 **28 层真实 `Qwen3-0.6B`**（`1.50 GB` BF16 SafeTensors），完成 **Prefill + 12 步 Decode 真实吐字**，并与独立 PyTorch Golden 达成 **`Cosine Sim = 1.000000`、`Max Abs Diff = 0.00e+00`** 的位级对齐：

```text
Step 1: 下载模型到 /home/kaikai/learn/models/Qwen3-0.6B 并读懂 config.json 的 3 个陷阱参数
   │
Step 2: 编写 src/frontend/python/aether/weights/safetensors_loader.py  (零拷贝加载 + 转置 + 词表共享 + IR 契约预检)
   │
Step 3: 编写 src/frontend/python/aether/interpreter/torch_backend.py   (PyTorch 强契约后端 + float64 精度对比)
   │
Step 4: 编写 src/frontend/python/aether/models/qwen3/ 全部 4 个文件    (config / custom_ops / model / weight_adapter)
   │
Step 5: 编写并运行 benchmarks/examples/frontend/run_qwen3_0_6b.py (编译 -> Roofline -> 吐字 -> Golden 对拍)
```

---

## Step 1：下载 `Qwen3-0.6B` 到仓库外部目录并读懂 `config.json`

把模型放在 `/home/kaikai/learn/models/Qwen3-0.6B`（不污染 Git 仓库，随时可 `rm -rf /home/kaikai/learn/models` 清理）：

```bash
mkdir -p /home/kaikai/learn/models/Qwen3-0.6B /home/kaikai/learn/models/.pydeps
# 安装轻量 safetensors & tokenizers（约 8 MB，不污染已有环境）
/home/kaikai/work/venv-ta/bin/python3 -m pip install --target /home/kaikai/learn/models/.pydeps safetensors tokenizers

# 下载 4 个核心推理文件（优先 hf-mirror）
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fL -o "/home/kaikai/learn/models/Qwen3-0.6B/$f" \
    "https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/main/$f"
done
```

查看 `config.json`，**务必盯紧下面 3 个决定成败的关键字段**：
- `"hidden_size": 1024`, `"num_attention_heads": 16`, `"head_dim": 128` → **大坑 #1**：`num_heads * head_dim = 2048`，是 `hidden_size (1024)` 的 **2 倍**！绝不能按老 Llama 习惯写 `head_dim = hidden_size // num_heads`！
- `"rope_theta": 1000000` → Qwen3 支持 40K 长上下文，RoPE 基频是 $10^6$ 而非 $10^4$。
- `"tie_word_embeddings": true` → **大坑 #2**：磁盘 `model.safetensors` 里根本没有 `lm_head.weight`，必须与 `model.embed_tokens.weight` 共享并转置！

---

## Step 2：实现零拷贝 SafeTensors 注册表（`src/frontend/python/aether/weights/safetensors_loader.py`）

新建 `src/frontend/python/aether/weights/safetensors_loader.py`，完整写入以下代码：

```python
"""Zero-copy SafeTensors WeightRegistry with IR contract verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from aether.graph.ir import GraphModuleIR


class WeightRegistry:
    """商业级大模型外部权重注册表（与计算图严格解耦，支持单文件与分片 SafeTensors）。"""

    def __init__(self, tensors: dict[str, Any]):
        self._tensors = tensors

    @classmethod
    def from_safetensors_dir(
        cls,
        model_dir: str | Path,
        *,
        dtype: Any = None,
        device: str = "cpu",
        key_transform: Callable[[str], str] | None = None,
        transpose_2d_pred: Callable[[str], bool] | None = None,
        aliases: dict[str, str] | None = None,
    ) -> WeightRegistry:
        from safetensors.torch import load_file

        root = Path(model_dir)
        # 1. 自动识别分片大模型（7B/70B 的 index.json）或单文件小模型（0.6B 的 model.safetensors）
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            paths = [root / s for s in sorted(set(index_data["weight_map"].values()))]
        else:
            single = root / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors found under {root}")
            paths = [single]

        # 2. 逐分片加载，按需转精度与把 HF Linear 权重 [out, in] 转置为 Aether [in, out]
        raw: dict[str, Any] = {}
        for p in paths:
            shard = load_file(str(p), device=device)
            for k, t in shard.items():
                mapped = key_transform(k) if key_transform else k
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype=dtype)
                if transpose_2d_pred and transpose_2d_pred(mapped) and t.ndim == 2:
                    t = t.transpose(0, 1).contiguous()
                raw[mapped] = t

        # 3. 处理共享权重别名（例如 tie_word_embeddings=True 时，lm_head.weight 复用 embed_tokens）
        if aliases:
            for alias_name, target_name in aliases.items():
                if alias_name not in raw and target_name in raw:
                    t = raw[target_name]
                    if transpose_2d_pred and transpose_2d_pred(alias_name) and t.ndim == 2:
                        t = t.transpose(0, 1).contiguous()
                    raw[alias_name] = t

        return cls(raw)

    def verify_against_ir(self, ir: GraphModuleIR) -> None:
        """【商业防呆门禁】执行前毫秒级核对 IR 所需的全部外部权重名与静态形状，拒绝运行时才炸！"""
        missing: list[str] = []
        mismatched: list[str] = []
        for wname, expected_ty in ir.external_weights.items():
            if wname not in self._tensors:
                missing.append(wname)
                continue
            actual = self._tensors[wname]
            expected_shape = tuple(d.evaluate({}) for d in expected_ty.shape)
            if tuple(actual.shape) != expected_shape:
                mismatched.append(f"{wname}: expected {expected_shape}, got {tuple(actual.shape)}")
        if missing:
            raise KeyError(f"Missing {len(missing)} external weights (first 5: {missing[:5]})")
        if mismatched:
            raise ValueError(f"Shape mismatch in {len(mismatched)} weights (first 5: {mismatched[:5]})")

    def keys(self) -> Iterable[str]: return self._tensors.keys()
    def __contains__(self, name: str) -> bool: return name in self._tensors
    def __getitem__(self, name: str) -> Any: return self._tensors[name]
    def __len__(self) -> int: return len(self._tensors)
    def as_dict(self) -> dict[str, Any]: return self._tensors
```

---

## Step 3：实现高性能 PyTorch 解释器后端（`src/frontend/python/aether/interpreter/torch_backend.py`）

新建 `src/frontend/python/aether/interpreter/torch_backend.py`，完整写入以下代码：

```python
from __future__ import annotations

from typing import Any, Callable, Mapping

from aether.graph.dim import StaticDim, SymbolicDim
from aether.graph.ir import GraphModuleIR, OpRecord
from aether.graph.types import BufferType, ChainType, TensorType

_TORCH_CUSTOM_HANDLERS: dict[str, Callable[..., list[Any]]] = {}


def register_torch_custom_ref(symbol: str):
    """注册基于 PyTorch 的 aether.custom 参考内核。"""
    def decorator(fn: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
        _TORCH_CUSTOM_HANDLERS[symbol] = fn
        return fn
    return decorator


def torch_compare(actual: Any, golden: Any) -> tuple[float, float]:
    """【真实踩坑修复】在 float64 精度下计算 Cosine Similarity 与 Max Abs Diff！

    Qwen3-0.6B 词表高达 151,936，5 个 token 的 Logits 向量有 759,680 个元素。
    实测哪怕两个张量逐元素完全位相等 (Max Abs Diff = 0.00e+00)，如果用 float32 算
    F.cosine_similarity，单精度平方和规约舍入会把余弦值拉低到 0.999938！
    升级到 .double() (float64) 即可精确返回 1.000000。
    """
    import torch
    import torch.nn.functional as F

    a = actual.detach().double().reshape(-1)
    g = golden.detach().double().reshape(-1)
    cos = F.cosine_similarity(a, g, dim=0).item()
    diff = (a - g).abs().max().item()
    return float(cos), float(diff)


class AetherTorchInterpreter:
    """直接拓扑解释执行 Layer 1 `aether` IR 的 PyTorch 参考后端。"""

    def __init__(self, graph_ir: GraphModuleIR, weights: Mapping[str, Any],
                 device: str = "cpu", trace_hook: Callable[[OpRecord, Any], None] | None = None):
        if not graph_ir.is_legalized:
            raise ValueError("AetherTorchInterpreter only executes legalized Layer 1 aether IR")
        graph_ir.verify_contract()
        self.graph_ir = graph_ir
        self.weights = weights
        self.device = device
        self.trace_hook = trace_hook

    def _bind_symbols(self, runtime_inputs: tuple[Any, ...]) -> dict[str, int]:
        bindings: dict[str, int] = {}
        non_chain_args = [
            (name, ty) for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types)
            if not isinstance(ty, ChainType)
        ]
        if len(runtime_inputs) != len(non_chain_args):
            raise ValueError(f"Expected {len(non_chain_args)} runtime inputs, got {len(runtime_inputs)}")
        for (_, ty), arr in zip(non_chain_args, runtime_inputs):
            assert isinstance(ty, (TensorType, BufferType))
            if arr.ndim != ty.rank:
                raise ValueError(f"Rank mismatch: expected {ty.rank}, got {arr.ndim}")
            for dim_expr, actual_dim in zip(ty.shape, arr.shape):
                if isinstance(dim_expr, StaticDim):
                    if dim_expr.value != actual_dim:
                        raise ValueError(f"Static dim mismatch: expected {dim_expr.value}, got {actual_dim}")
                elif isinstance(dim_expr, SymbolicDim):
                    if dim_expr.name in bindings and bindings[dim_expr.name] != actual_dim:
                        raise ValueError(f"Conflicting binding for symbol '{dim_expr.name}'")
                    bindings[dim_expr.name] = int(actual_dim)
        return bindings

    def execute(self, *inputs: Any) -> list[Any]:
        import torch

        sym_bindings = self._bind_symbols(inputs)
        env: dict[str, Any] = {}
        in_iter = iter(inputs)
        for name, ty in zip(self.graph_ir.arg_names, self.graph_ir.arg_types):
            env[name] = "<chain_0>" if isinstance(ty, ChainType) else next(in_iter)

        with torch.no_grad():
            for op in self.graph_ir.ops:
                outs = self._dispatch(op, env, sym_bindings)
                for res_name, out_val in zip(op.results, outs):
                    env[res_name] = out_val
                    if self.trace_hook is not None and isinstance(out_val, torch.Tensor):
                        self.trace_hook(op, out_val)

        return [
            env[name] for name, ty in zip(self.graph_ir.output_names, self.graph_ir.output_types)
            if not isinstance(ty, ChainType)
        ]

    def _dispatch(self, op: OpRecord, env: dict[str, Any], sym_bindings: dict[str, int]) -> list[Any]:
        import torch
        import torch.nn.functional as F

        args = [env[a] for a in op.operands]

        if op.name == "aether.constant.external":
            w = self.weights[op.attrs["weight_name"]]
            return [w if str(w.device) == self.device else w.to(self.device)]
        if op.name == "aether.add":
            # 哪怕在 PyTorch 后端也严守 Layer 1 无隐式广播断言！
            assert args[0].shape == args[1].shape, f"Strict aether.add mismatch: {args[0].shape} vs {args[1].shape}"
            return [args[0] + args[1]]
        if op.name == "aether.mul":
            assert args[0].shape == args[1].shape, f"Strict aether.mul mismatch: {args[0].shape} vs {args[1].shape}"
            return [args[0] * args[1]]
        if op.name == "aether.silu":
            return [F.silu(args[0])]
        if op.name == "aether.matmul":
            assert args[0].ndim == args[1].ndim and args[0].shape[:-2] == args[1].shape[:-2]
            return [torch.matmul(args[0], args[1])]
        if op.name == "aether.rms_norm":
            x, w = args[0], args[1]
            xf = x.float()
            out = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(op.attrs["eps"]))).to(x.dtype) * w
            return [out]
        if op.name == "aether.softmax":
            return [F.softmax(args[0].float(), dim=int(op.attrs["axis"])).to(args[0].dtype)]
        if op.name == "aether.embedding":
            return [F.embedding(args[0], args[1])]
        if op.name == "aether.broadcast_to":
            target_shape = tuple(d.evaluate(sym_bindings) for d in op.result_types[0].shape)
            return [args[0].expand(target_shape)]
        if op.name == "aether.reshape":
            target_shape = tuple(d.evaluate(sym_bindings) for d in op.result_types[0].shape)
            return [args[0].reshape(target_shape)]
        if op.name == "aether.transpose":
            return [args[0].permute(*op.attrs["perm"]).contiguous()]
        if op.name == "aether.custom":
            sym = op.attrs["symbol"]
            return _TORCH_CUSTOM_HANDLERS[sym](*args, **op.attrs.get("parameters", {}))
        raise NotImplementedError(f"Unsupported op: {op.name}")
```

---

## Step 4：按 Modular MAX 风格实现 `src/frontend/python/aether/models/qwen3/` 全部 4 个文件

### 4.1 `src/frontend/python/aether/models/qwen3/config.py`

```python
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True

    @classmethod
    def from_hf_json(cls, path: str | Path) -> Qwen3Config:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        hidden_size = int(data["hidden_size"])
        num_heads = int(data["num_attention_heads"])
        # 必须优先读取显式 head_dim (Qwen3-0.6B 为 128，而非 1024 // 16 = 64！)
        head_dim = int(data.get("head_dim", hidden_size // num_heads))
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 40960)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
        )
```

### 4.2 `src/frontend/python/aether/models/qwen3/custom_ops.py`（QK-Norm + NeoX RoPE + KV Cache + GQA）

```python
from __future__ import annotations
from typing import Any
from aether.interpreter.torch_backend import register_torch_custom_ref


def _rms_norm_head(x: Any, weight: Any, eps: float) -> Any:
    import torch
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def _rotate_half(x: Any) -> Any:
    import torch
    # 【必看坑点】HuggingFace Qwen3 使用 NeoX 半劈旋转 (-x[D/2:], x[:D/2])，绝非偶奇交错！
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qwen3_qk_norm_rope_gqa_reference(
    q: Any, k: Any, v: Any, q_norm_w: Any, k_norm_w: Any,
    k_cache: Any, v_cache: Any, start_pos: Any,
    *, num_heads: int, num_kv_heads: int, head_dim: int,
    rms_norm_eps: float, rope_theta: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    bsz, seq_len, _ = q.shape
    pos = int(start_pos.item())

    # 1. 拆分多头 [B, S, H, D]
    q = q.view(bsz, seq_len, num_heads, head_dim)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim)

    # 2. Qwen3 核心升级：RoPE 之前先对每个 Head 独立执行 QK-Norm
    q = _rms_norm_head(q, q_norm_w, rms_norm_eps)
    k = _rms_norm_head(k, k_norm_w, rms_norm_eps)

    # 3. NeoX Half-Split RoPE (theta = 1,000,000)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim))
    positions = torch.arange(pos, pos + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, None, :].to(q.dtype)
    sin = emb.sin()[None, :, None, :].to(q.dtype)
    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)

    # 4. 原地写入 KV Cache Buffer（受 !aether.chain 顺序保护）
    k_cache[:, pos : pos + seq_len, :, :] = k
    v_cache[:, pos : pos + seq_len, :, :] = v

    # 5. 读取 [0 : pos + seq_len] 全量历史 KV 执行 Causal GQA Attention
    total_len = pos + seq_len
    k_full = k_cache[:, :total_len, :, :]
    v_full = v_cache[:, :total_len, :, :]
    num_groups = num_heads // num_kv_heads
    if num_groups > 1:
        k_full = k_full.repeat_interleave(num_groups, dim=2)
        v_full = v_full.repeat_interleave(num_groups, dim=2)

    q_t, k_t, v_t = q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2)
    if seq_len > 1:
        q_pos = torch.arange(pos, pos + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(0, total_len, device=q.device)[None, :]
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=(k_pos <= q_pos))
    else:
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)
    return attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)


@register_torch_custom_ref("aether.qwen3_qk_norm_rope_gqa")
def _aether_qwen3_qk_norm_rope_gqa_handler(
    q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, start_pos, in_chain,
    *, num_heads, num_kv_heads, head_dim, rms_norm_eps, rope_theta,
):
    out = qwen3_qk_norm_rope_gqa_reference(
        q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, start_pos,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        rms_norm_eps=rms_norm_eps, rope_theta=rope_theta,
    )
    return [out, f"{in_chain}->qwen3_attn"]
```

### 4.3 `src/frontend/python/aether/models/qwen3/model.py` 与 `weight_adapter.py`

```python
# src/frontend/python/aether/models/qwen3/model.py
from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, Weight, ops
from aether.models.qwen3.config import Qwen3Config
import aether.models.qwen3.custom_ops  # noqa: F401
from aether.nn import Embedding, Linear, Module, RMSNorm


class Qwen3DecoderLayer(Module):
    def __init__(self, cfg: Qwen3Config, layer_idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"model.layers.{layer_idx}"
        self.cfg = cfg

        self.input_layernorm = RMSNorm(cfg.hidden_size, f"{p}.input_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.q_proj = Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, f"{p}.self_attn.q_proj.weight", dtype=dtype, device=dev)
        self.k_proj = Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.k_proj.weight", dtype=dtype, device=dev)
        self.v_proj = Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, f"{p}.self_attn.v_proj.weight", dtype=dtype, device=dev)
        self.q_norm_w = Weight(f"{p}.self_attn.q_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.k_norm_w = Weight(f"{p}.self_attn.k_norm.weight", dtype, (cfg.head_dim,), device=dev)
        self.o_proj = Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, f"{p}.self_attn.o_proj.weight", dtype=dtype, device=dev)

        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, f"{p}.post_attention_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.gate_proj = Linear(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.gate_proj.weight", dtype=dtype, device=dev)
        self.up_proj = Linear(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.up_proj.weight", dtype=dtype, device=dev)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, f"{p}.mlp.down_proj.weight", dtype=dtype, device=dev)

    def forward(self, x: TensorValue, k_cache: BufferValue, v_cache: BufferValue, start_pos: TensorValue) -> TensorValue:
        h = self.input_layernorm(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        q_nw, k_nw = ops.constant_external(self.q_norm_w), ops.constant_external(self.k_norm_w)

        # 【关键注意】Attention 输出末维是 num_attention_heads * head_dim (=2048)，不是 hidden_size (=1024)！
        attn_out_ty = TensorType(
            x.type.dtype,
            (*x.type.shape[:-1], self.cfg.num_attention_heads * self.cfg.head_dim),
            device=x.type.device,
        )
        attn_out = ops.custom(
            "aether.qwen3_qk_norm_rope_gqa",
            values=[q, k, v, q_nw, k_nw, k_cache, v_cache, start_pos],
            out_types=[attn_out_ty],
            parameters={
                "num_heads": self.cfg.num_attention_heads,
                "num_kv_heads": self.cfg.num_key_value_heads,
                "head_dim": self.cfg.head_dim,
                "rms_norm_eps": self.cfg.rms_norm_eps,
                "rope_theta": self.cfg.rope_theta,
            },
            has_side_effect=True,
        )[0]
        x = x + self.o_proj(attn_out)

        h2 = self.post_attention_layernorm(x)
        ffn = self.down_proj(ops.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class Qwen3ForCausalLM(Module):
    def __init__(self, cfg: Qwen3Config, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev)
        self.layers = [Qwen3DecoderLayer(cfg, i, dtype=dtype, device=dev) for i in range(cfg.num_hidden_layers)]
        self.norm = RMSNorm(cfg.hidden_size, "model.norm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev)

    def forward(self, input_ids: TensorValue, start_pos: TensorValue, *kv_caches: BufferValue) -> TensorValue:
        x = self.embed_tokens(input_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        return self.lm_head(self.norm(x))
```

```python
# src/frontend/python/aether/models/qwen3/weight_adapter.py
from __future__ import annotations
from pathlib import Path
from typing import Any
from aether.models.qwen3.config import Qwen3Config
from aether.weights import WeightRegistry


def _is_linear_weight(name: str) -> bool:
    return name.endswith(".weight") and name != "model.embed_tokens.weight"


def load_qwen3_weights(model_dir: str | Path, cfg: Qwen3Config, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if cfg.tie_word_embeddings else None
    return WeightRegistry.from_safetensors_dir(
        model_dir, dtype=dtype, device=device, transpose_2d_pred=_is_linear_weight, aliases=aliases,
    )
```

---

## Step 5：编写并运行端到端验证脚本（`benchmarks/examples/frontend/run_qwen3_0_6b.py`）

完整脚本已在仓库 `benchmarks/examples/frontend/run_qwen3_0_6b.py` 中就绪，直接运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  .venv/bin/python3 -B benchmarks/examples/frontend/ch05-real-models/run_qwen3_0_6b.py
```

**本机实测输出**：

```text
[Compile] 28-layer Qwen3-0.6B compiled in 104.5 ms | ops=903 | weights=311 | digest=7023f6b971ee2021...
[Roofline] Prefill(S=16): FLOPs=19.07 G, Weights=1.50 GB, AI=12.69
[Roofline] Decode (S=1) : FLOPs=1.19 G, Weights=1.50 GB, AI=0.79
[Weights] Loaded & verified 311 tensors from SafeTensors in 1.45s
[Parity] Prefill(5 toks) in 1.86s | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Parity] Decode step 0 | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Output] Prompt: 'The capital of France is'
[Output] Generated (12 toks): ' Paris. The capital of France is also the capital of the'
```

**结果解读**：
1. 28 层 6 亿参数模型构图 + 前端流水线仅需 **`104.5 ms`**，因为 IR 中没有任何内联权重；
2. Prefill 与 Decode Step 0 均与独立 PyTorch Golden 达成 **`Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`**，且真实吐出流畅英文回答；
3. 从 Roofline 清晰看到 `Prefill(S=16)` 算术强度 `12.69` vs `Decode(S=1)` `0.79`（16 倍差距），直接为未来 NPU 中后端架构决策提供量化依据。
