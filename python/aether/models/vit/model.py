"""Vision Transformer (ViTForImageClassification) built concisely on Aether Reusable Blocks."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.models.vit.config import ViTConfig
from aether.nn import BidirectionalMHA, LayerNorm, Linear, Module, PatchEmbedding2d


class ViTLayer(Module):
    def __init__(self, cfg: ViTConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"vit.encoder.layer.{idx}"
        self.ln_before = LayerNorm(
            cfg.hidden_size, f"{p}.layernorm_before.weight", f"{p}.layernorm_before.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.attn = BidirectionalMHA(
            cfg.hidden_size,
            cfg.num_attention_heads,
            q_weight=f"{p}.attention.attention.query.weight",
            k_weight=f"{p}.attention.attention.key.weight",
            v_weight=f"{p}.attention.attention.value.weight",
            o_weight=f"{p}.attention.output.dense.weight",
            q_bias=f"{p}.attention.attention.query.bias",
            k_bias=f"{p}.attention.attention.key.bias",
            v_bias=f"{p}.attention.attention.value.bias",
            o_bias=f"{p}.attention.output.dense.bias",
            is_causal=False,
            dtype=dtype,
            device=dev,
        )
        self.ln_after = LayerNorm(
            cfg.hidden_size, f"{p}.layernorm_after.weight", f"{p}.layernorm_after.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.fc1 = Linear(
            cfg.hidden_size, cfg.intermediate_size,
            f"{p}.intermediate.dense.weight", f"{p}.intermediate.dense.bias",
            dtype=dtype, device=dev,
        )
        self.fc2 = Linear(
            cfg.intermediate_size, cfg.hidden_size,
            f"{p}.output.dense.weight", f"{p}.output.dense.bias",
            dtype=dtype, device=dev,
        )

    def forward(self, x: TensorValue) -> TensorValue:
        x = x + self.attn(self.ln_before(x))
        return x + self.fc2(ops.gelu(self.fc1(self.ln_after(x))))


class ViTForImageClassification(Module):
    """完整对齐 HuggingFace ViTForImageClassification（Patch Conv2d + CLS Concat + 12 层 ViT + Slice）。"""

    def __init__(self, cfg: ViTConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.patch_embed = PatchEmbedding2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            cfg.num_patches,
            "vit.embeddings.patch_embeddings.projection.weight",
            "vit.embeddings.patch_embeddings.projection.bias",
            dtype=dtype,
            device=dev,
        )
        self.cls_token = Weight("vit.embeddings.cls_token", dtype, (1, 1, cfg.hidden_size), device=dev)
        self.pos_embed = Weight(
            "vit.embeddings.position_embeddings", dtype, (1, cfg.num_patches + 1, cfg.hidden_size), device=dev
        )
        self.layers = [ViTLayer(cfg, i, dtype=dtype, device=dev) for i in range(cfg.num_hidden_layers)]
        self.layernorm = LayerNorm(
            cfg.hidden_size, "vit.layernorm.weight", "vit.layernorm.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.classifier = Linear(
            cfg.hidden_size, cfg.num_labels, "classifier.weight", "classifier.bias", dtype=dtype, device=dev
        )

    def forward(self, pixel_values: TensorValue) -> TensorValue:
        # 1. Conv2d Patch Embedding: [batch, 3, 224, 224] -> [batch, 196, 192]
        patches = self.patch_embed(pixel_values)
        batch_dim = patches.type.shape[0]
        # 2. 显式广播 CLS Token [1, 1, D] -> [batch, 1, D] 并拼接 -> [batch, 197, D]
        cls = ops.broadcast_to(ops.constant_external(self.cls_token), [batch_dim, 1, self.cfg.hidden_size])
        x = ops.concat([cls, patches], axis=1)
        x = x + ops.constant_external(self.pos_embed)
        # 3. 12 层 Bidirectional ViT Encoder
        for layer in self.layers:
            x = layer(x)
        x = self.layernorm(x)
        # 4. 提取 CLS Token [batch, 0:1, D] -> [batch, D] -> 1000 类 ImageNet Logits
        cls_out = ops.reshape(ops.slice_axis(x, axis=1, start=0, end=1), [batch_dim, self.cfg.hidden_size])
        return self.classifier(cls_out)
