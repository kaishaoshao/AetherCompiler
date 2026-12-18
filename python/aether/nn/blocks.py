"""P2 Reusable High-Level Building Blocks (drastically lowering the cost of onboarding new models)."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, ops
from aether.nn.module import Conv2d, Linear, Module


class PatchEmbedding2d(Module):
    """通用视觉 Patch Embedding 积木（供 ViT / CLIP / SigLIP / VLM 复用）。

    [B, C, H, W] -> Conv2d(k=P, s=P) -> [B, D, H/P, W/P] -> Reshape [B, D, N] -> Transpose [B, N, D]
    """

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: int,
        num_patches: int,
        weight_name: str,
        bias_name: str | None = None,
        *,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.proj = Conv2d(
            in_channels,
            hidden_size,
            patch_size,
            weight_name,
            bias_name,
            stride=patch_size,
            padding=0,
            dtype=dtype,
            device=device,
        )

    def forward(self, pixel_values: TensorValue) -> TensorValue:
        # pixel_values: [batch, C, H, W]
        h = self.proj(pixel_values)  # [batch, D, H/P, W/P]
        batch_dim = h.type.shape[0]
        h = ops.reshape(h, [batch_dim, self.hidden_size, self.num_patches])
        return ops.transpose(h, [0, 2, 1])  # [batch, num_patches, D]


class BidirectionalMHA(Module):
    """通用双向/因果多头注意力积木（复用 `aether.whisper_mha` 标准 SDPA 契约）。"""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        q_weight: str,
        k_weight: str,
        v_weight: str,
        o_weight: str,
        *,
        q_bias: str | None = None,
        k_bias: str | None = None,
        v_bias: str | None = None,
        o_bias: str | None = None,
        is_causal: bool = False,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        import aether.nn.custom_ops  # noqa: F401 - ensures aether.whisper_mha registered without models cycle

        dev = device or DeviceRef.NPU(0)
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.is_causal = is_causal
        self.q_proj = Linear(hidden_size, hidden_size, q_weight, q_bias, dtype=dtype, device=dev)
        self.k_proj = Linear(hidden_size, hidden_size, k_weight, k_bias, dtype=dtype, device=dev)
        self.v_proj = Linear(hidden_size, hidden_size, v_weight, v_bias, dtype=dtype, device=dev)
        self.o_proj = Linear(hidden_size, hidden_size, o_weight, o_bias, dtype=dtype, device=dev)

    def forward(self, x: TensorValue) -> TensorValue:
        attn = ops.custom(
            "aether.whisper_mha",
            values=[self.q_proj(x), self.k_proj(x), self.v_proj(x)],
            out_types=[x.type],
            parameters={
                "num_heads": self.num_heads,
                "head_dim": self.head_dim,
                "is_causal": self.is_causal,
            },
        )[0]
        return self.o_proj(attn)


class SwiGLUMLP(Module):
    """通用 SwiGLU FFN 积木（支持传入 Linear / FP8BlockLinear / AWQInt4Linear 任意线性层实现！）。"""

    def __init__(self, gate_proj: Module, up_proj: Module, down_proj: Module):
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: TensorValue) -> TensorValue:
        return self.down_proj(ops.silu(self.gate_proj(x)) * self.up_proj(x))
