# 第 6 章 · 小节 02：真实跨模态语音模型 `openai/whisper-tiny`（Encoder + Decoder 双图协同）

> **状态标记**：`[已验证]`（已基于真实下载的 `/home/kaikai/learn/models/whisper-tiny` 151 MB SafeTensors 实测通过：`Encoder Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`，`Decoder Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`）
> **前置要求**：完成 [第 6 章 · 小节 01](./01-realization-context-and-onnx-importer.md)
> **本节源码文件**：
> - `src/frontend/python/aether/models/whisper/config.py`
> - `src/frontend/python/aether/models/whisper/custom_ops.py`
> - `src/frontend/python/aether/models/whisper/model.py`
> - `src/frontend/python/aether/models/whisper/weight_adapter.py`
> - `benchmarks/examples/frontend/run_whisper_tiny.py`

---

## 本节学习目标

为什么一定要用一个**非纯文本 LLM** 的真实语音识别模型来验证编译器前端？

因为仅跑通 Llama/Qwen 很容易让前端陷入“Decoder-only 过拟合”。`openai/whisper-tiny` 一次性考验了前端的 4 项跨模态通用能力：
1. **1D 卷积特征提取（`aether.conv1d`）**：将 `[batch, 80, 3000]` 音频 Mel 频谱经两层 `Conv1d(k=3, s=1)` + `Conv1d(k=3, s=2)` 下采样至 `[batch, 384, 1500]`；
2. **标准 `aether.layer_norm` + `aether.gelu` + 大量 `bias` 隐式广播降阶**：Whisper 同时存在 `bias`（`q_proj / v_proj / out_proj / fc1 / fc2`）与**无 `bias`（`k_proj`）**的真实权重差异，且所有 1D bias 与 2D `embed_positions` 都需要经 `aether_r.add` 自动下沉为 `aether.broadcast_to + aether.add`；
3. **Encoder-Decoder 双图协同与双符号维度 Cross-Attention**：
   - Encoder 输入 `[batch, 80, 3000]` → 输出 `[batch, 1500, 384]`；
   - Decoder 同时携带两个独立符号维 **`dec_len`**（文本 token 长度）与 **`enc_len`**（音频帧长度）：
     - Self-Attention 在 `dec_len × dec_len` 上做因果掩码；
     - Cross-Attention 的 Query 来自 Decoder `[batch, dec_len, 384]`，而 Key/Value 来自 Encoder `[batch, enc_len, 384]`！
4. **权重共享（Weight Tying）**：`proj_out.weight` 物理上复用 `model.decoder.embed_tokens.weight`。

---

## Step 1：编写配置解析器（`src/frontend/python/aether/models/whisper/config.py`）

```python
"""Whisper Encoder-Decoder configuration parser (compatible with HuggingFace config.json)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class WhisperConfig:
    vocab_size: int = 51865
    num_mel_bins: int = 80
    d_model: int = 384
    encoder_layers: int = 4
    encoder_attention_heads: int = 6
    encoder_ffn_dim: int = 1536
    decoder_layers: int = 4
    decoder_attention_heads: int = 6
    decoder_ffn_dim: int = 1536
    max_source_positions: int = 1500
    max_target_positions: int = 448

    @property
    def head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @classmethod
    def from_hf_json(cls, path: str | Path) -> WhisperConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(d["vocab_size"]),
            num_mel_bins=int(d["num_mel_bins"]),
            d_model=int(d["d_model"]),
            encoder_layers=int(d["encoder_layers"]),
            encoder_attention_heads=int(d["encoder_attention_heads"]),
            encoder_ffn_dim=int(d["encoder_ffn_dim"]),
            decoder_layers=int(d["decoder_layers"]),
            decoder_attention_heads=int(d["decoder_attention_heads"]),
            decoder_ffn_dim=int(d["decoder_ffn_dim"]),
            max_source_positions=int(d["max_source_positions"]),
            max_target_positions=int(d["max_target_positions"]),
        )
```

---

## Step 2：注册统一的多头自注意 / 交叉注意算子（`src/frontend/python/aether/models/whisper/custom_ops.py`）

注意 `whisper_mha_reference` 如何仅凭 `q.shape[1]`（`q_len`）和 `k.shape[1]`（`kv_len`）两个独立长度，就同时覆盖了 Encoder 双向自注意、Decoder 因果自注意和 Cross-Attention 三种模式：

```python
"""PyTorch reference custom ops for Whisper Multi-Head Self & Cross Attention."""

from __future__ import annotations

from typing import Any

from aether.interpreter.torch_backend import register_torch_custom_ref


def whisper_mha_reference(
    q: Any, k: Any, v: Any, *, num_heads: int, head_dim: int, is_causal: bool
) -> Any:
    """Whisper 标准多头注意力：支持 Encoder 双向自注意、Decoder 因果自注意及双符号 Cross-Attention。"""
    import torch.nn.functional as F

    bsz, q_len, _ = q.shape
    kv_len = k.shape[1]
    q_t = q.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    k_t = k.view(bsz, kv_len, num_heads, head_dim).transpose(1, 2)
    v_t = v.view(bsz, kv_len, num_heads, head_dim).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=is_causal)
    return attn.transpose(1, 2).contiguous().view(bsz, q_len, num_heads * head_dim)


@register_torch_custom_ref("aether.whisper_mha")
def _whisper_mha_handler(
    q: Any, k: Any, v: Any, *, num_heads: int, head_dim: int, is_causal: bool
) -> list[Any]:
    return [
        whisper_mha_reference(q, k, v, num_heads=num_heads, head_dim=head_dim, is_causal=is_causal)
    ]
```

---

## Step 3：搭建完整 `WhisperEncoder` 与 `WhisperDecoder`（`src/frontend/python/aether/models/whisper/model.py`）

```python
"""Whisper Audio Encoder + Text Decoder (Conv1d + LayerNorm + GELU + Dual-Symbol Cross-Attention)."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.models.whisper.config import WhisperConfig
import aether.models.whisper.custom_ops  # noqa: F401
from aether.nn import Conv1d, Embedding, LayerNorm, Linear, Module


class WhisperEncoderLayer(Module):
    def __init__(self, cfg: WhisperConfig, idx: int, device: DeviceRef):
        p = f"model.encoder.layers.{idx}"
        self.cfg = cfg
        self.self_attn_ln = LayerNorm(
            cfg.d_model, f"{p}.self_attn_layer_norm.weight", f"{p}.self_attn_layer_norm.bias", device=device
        )
        # 踩坑提示：Whisper 官方权重中 k_proj 没有 bias！只有 q_proj / v_proj / out_proj 有 bias
        self.q_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias", device=device)
        self.k_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.k_proj.weight", None, device=device)
        self.v_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias", device=device)
        self.out_proj = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias", device=device)

        self.final_ln = LayerNorm(cfg.d_model, f"{p}.final_layer_norm.weight", f"{p}.final_layer_norm.bias", device=device)
        self.fc1 = Linear(cfg.d_model, cfg.encoder_ffn_dim, f"{p}.fc1.weight", f"{p}.fc1.bias", device=device)
        self.fc2 = Linear(cfg.encoder_ffn_dim, cfg.d_model, f"{p}.fc2.weight", f"{p}.fc2.bias", device=device)

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.self_attn_ln(x)
        attn = ops.custom(
            "aether.whisper_mha",
            values=[self.q_proj(h), self.k_proj(h), self.v_proj(h)],
            out_types=[x.type],
            parameters={
                "num_heads": self.cfg.encoder_attention_heads,
                "head_dim": self.cfg.head_dim,
                "is_causal": False,
            },
        )[0]
        x = x + self.out_proj(attn)
        h2 = self.final_ln(x)
        return x + self.fc2(ops.gelu(self.fc1(h2)))


class WhisperEncoder(Module):
    """音频编码器：Conv1d -> GELU -> Conv1d(stride=2) -> GELU -> Transpose -> + PosEmb -> N 层 Transformer。"""

    def __init__(self, cfg: WhisperConfig, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.conv1 = Conv1d(
            cfg.num_mel_bins, cfg.d_model, 3,
            "model.encoder.conv1.weight", "model.encoder.conv1.bias",
            stride=1, padding=1, device=dev,
        )
        self.conv2 = Conv1d(
            cfg.d_model, cfg.d_model, 3,
            "model.encoder.conv2.weight", "model.encoder.conv2.bias",
            stride=2, padding=1, device=dev,
        )
        self.embed_positions = Weight(
            "model.encoder.embed_positions.weight", DType.f32, (cfg.max_source_positions, cfg.d_model), device=dev
        )
        self.layers = [WhisperEncoderLayer(cfg, i, dev) for i in range(cfg.encoder_layers)]
        self.layer_norm = LayerNorm(
            cfg.d_model, "model.encoder.layer_norm.weight", "model.encoder.layer_norm.bias", device=dev
        )

    def forward(self, mel_features: TensorValue) -> TensorValue:
        # mel_features: [batch, 80, 3000] -> Conv1d+Conv1d(s=2) -> [batch, 384, 1500]
        h = ops.gelu(self.conv1(mel_features))
        h = ops.gelu(self.conv2(h))
        # [batch, 384, 1500] -> [batch, 1500, 384] + [1500, 384]（由 LegalizeRelaxedOps 自动展开为 broadcast_to + add）
        h = ops.transpose(h, [0, 2, 1])
        h = h + ops.constant_external(self.embed_positions)
        for layer in self.layers:
            h = layer(h)
        return self.layer_norm(h)


class WhisperDecoderLayer(Module):
    """同时包含 Causal Self-Attention 与 Cross-Attention（跨符号维度 dec_len vs enc_len）。"""

    def __init__(self, cfg: WhisperConfig, idx: int, device: DeviceRef):
        p = f"model.decoder.layers.{idx}"
        self.cfg = cfg
        self.self_attn_ln = LayerNorm(cfg.d_model, f"{p}.self_attn_layer_norm.weight", f"{p}.self_attn_layer_norm.bias", device=device)
        self.sq = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias", device=device)
        self.sk = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.k_proj.weight", None, device=device)
        self.sv = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias", device=device)
        self.so = Linear(cfg.d_model, cfg.d_model, f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias", device=device)

        self.cross_attn_ln = LayerNorm(cfg.d_model, f"{p}.encoder_attn_layer_norm.weight", f"{p}.encoder_attn_layer_norm.bias", device=device)
        self.cq = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.q_proj.weight", f"{p}.encoder_attn.q_proj.bias", device=device)
        self.ck = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.k_proj.weight", None, device=device)
        self.cv = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.v_proj.weight", f"{p}.encoder_attn.v_proj.bias", device=device)
        self.co = Linear(cfg.d_model, cfg.d_model, f"{p}.encoder_attn.out_proj.weight", f"{p}.encoder_attn.out_proj.bias", device=device)

        self.final_ln = LayerNorm(cfg.d_model, f"{p}.final_layer_norm.weight", f"{p}.final_layer_norm.bias", device=device)
        self.fc1 = Linear(cfg.d_model, cfg.decoder_ffn_dim, f"{p}.fc1.weight", f"{p}.fc1.bias", device=device)
        self.fc2 = Linear(cfg.decoder_ffn_dim, cfg.d_model, f"{p}.fc2.weight", f"{p}.fc2.bias", device=device)

    def forward(self, x: TensorValue, encoder_hidden: TensorValue) -> TensorValue:
        # 1. Causal Self-Attention (dec_len x dec_len)
        h = self.self_attn_ln(x)
        sa = ops.custom(
            "aether.whisper_mha",
            values=[self.sq(h), self.sk(h), self.sv(h)],
            out_types=[x.type],
            parameters={"num_heads": self.cfg.decoder_attention_heads, "head_dim": self.cfg.head_dim, "is_causal": True},
        )[0]
        x = x + self.so(sa)

        # 2. Cross-Attention: Query 来自 Decoder [B, dec_len, D], K/V 来自 Encoder [B, enc_len, D]！
        hc = self.cross_attn_ln(x)
        ca = ops.custom(
            "aether.whisper_mha",
            values=[self.cq(hc), self.ck(encoder_hidden), self.cv(encoder_hidden)],
            out_types=[x.type],
            parameters={"num_heads": self.cfg.decoder_attention_heads, "head_dim": self.cfg.head_dim, "is_causal": False},
        )[0]
        x = x + self.co(ca)

        # 3. GELU FFN
        hf = self.final_ln(x)
        return x + self.fc2(ops.gelu(self.fc1(hf)))


class WhisperDecoder(Module):
    def __init__(self, cfg: WhisperConfig, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.d_model, "model.decoder.embed_tokens.weight", device=dev)
        self.embed_positions = Embedding(cfg.max_target_positions, cfg.d_model, "model.decoder.embed_positions.weight", device=dev)
        self.layers = [WhisperDecoderLayer(cfg, i, dev) for i in range(cfg.decoder_layers)]
        self.layer_norm = LayerNorm(cfg.d_model, "model.decoder.layer_norm.weight", "model.decoder.layer_norm.bias", device=dev)
        self.proj_out = Linear(cfg.d_model, cfg.vocab_size, "proj_out.weight", None, device=dev)

    def forward(self, decoder_input_ids: TensorValue, position_ids: TensorValue, encoder_hidden: TensorValue) -> TensorValue:
        x = self.embed_tokens(decoder_input_ids) + self.embed_positions(position_ids)
        for layer in self.layers:
            x = layer(x, encoder_hidden)
        return self.proj_out(self.layer_norm(x))
```

---

## Step 4：SafeTensors 权重适配器（`src/frontend/python/aether/models/whisper/weight_adapter.py`）

```python
"""HuggingFace SafeTensors -> Aether WeightRegistry adapter for Whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aether.weights import WeightRegistry


def _is_whisper_linear_weight(name: str) -> bool:
    """除 embed_tokens/embed_positions/conv/layer_norm 外，所有 2D proj/fc 权重转置为 [in, out]。"""
    if not name.endswith(".weight"):
        return False
    skip_substrings = ("embed_tokens", "embed_positions", "conv1", "conv2", "layer_norm")
    return not any(s in name for s in skip_substrings)


def load_whisper_weights(model_dir: str | Path, *, dtype: Any = None, device: str = "cpu") -> WeightRegistry:
    return WeightRegistry.from_safetensors_dir(
        model_dir,
        dtype=dtype,
        device=device,
        transpose_2d_pred=_is_whisper_linear_weight,
        aliases={"proj_out.weight": "model.decoder.embed_tokens.weight"},
    )
```

---

## Step 5：端到端实战脚本与实测验证（`benchmarks/examples/frontend/run_whisper_tiny.py`）

执行命令（确保权重已下载到 `/home/kaikai/learn/models/whisper-tiny`）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
.venv/bin/python3 -B benchmarks/examples/frontend/ch06-cross-modal-and-onnx/run_whisper_tiny.py
```

实测输出：
```text
[Compile] Whisper-tiny Encoder(187 ops) + Decoder(287 ops) in 41.0 ms
[Parity] Whisper Encoder: Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Parity] Whisper Decoder: Cosine Sim=1.000000, Max Abs Diff=0.00e+00
```

> **架构里程碑**：仅用 `41.0 ms` 完成 Encoder + Decoder 双图符号编译，且与独立纯 PyTorch Golden 在 30 秒完整 Mel 频谱与 Decoder Logits 上达到**零误差（`0.00e+00`）**对齐！

下一章进入真正的重量级 MoE 挑战：24 层 × 32 专家 Top-8 稀疏路由的 **`ibm-granite/granite-3.1-1b-a400m-instruct`**！→ [第 7 章 · 小节 01：真实 32 专家 MoE 端到端实战](../ch07-real-moe/01-granite-32-expert-moe-end-to-end.md)
