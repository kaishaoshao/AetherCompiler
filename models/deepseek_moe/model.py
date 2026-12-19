"""DeepSeek-V3 / Qwen3-MoE sparse Mixture-of-Experts architecture on Aether Layer 1 IR.

演示 Aether 如何在不修改任何核心方言代码的前提下，通过 `aether.custom` 原生承载
最新稀疏 MoE（Shared Expert + Top-K Routed SwiGLU Experts）架构。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.interpreter.torch_backend import register_torch_custom_ref
from aether.nn import Linear, Module, RMSNorm


@dataclass(frozen=True)
class DeepSeekMoEConfig:
    hidden_size: int = 64
    moe_intermediate_size: int = 32
    shared_intermediate_size: int = 64
    num_routed_experts: int = 8
    num_experts_per_tok: int = 2
    rms_norm_eps: float = 1e-6


@register_torch_custom_ref("aether.moe_topk_swiglu")
def _moe_topk_swiglu_torch_handler(
    x: Any,
    router_logits: Any,
    gate_weights: Any,
    up_weights: Any,
    down_weights: Any,
    *,
    top_k: int,
) -> list[Any]:
    """PyTorch 参考实现：Top-K Softmax 路由 + 稀疏 SwiGLU 专家加权聚合。"""
    import torch
    import torch.nn.functional as F

    # router_logits: [B, S, E], gate_weights/up_weights: [E, H, I], down_weights: [E, I, H]
    probs = F.softmax(router_logits.float(), dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)  # [B, S, K]
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    bsz, seq_len, hidden = x.shape
    flat_x = x.reshape(-1, hidden)                 # [N, H]
    flat_idx = topk_idx.reshape(-1, top_k)         # [N, K]
    flat_w = topk_w.reshape(-1, top_k)             # [N, K]
    out = torch.zeros_like(flat_x)

    num_experts = gate_weights.shape[0]
    for e in range(num_experts):
        token_mask, k_slot = torch.where(flat_idx == e)
        if token_mask.numel() == 0:
            continue
        xe = flat_x[token_mask]                    # [Ne, H]
        h = F.silu(xe @ gate_weights[e]) * (xe @ up_weights[e])
        ye = h @ down_weights[e]                   # [Ne, H]
        out.index_add_(0, token_mask, ye * flat_w[token_mask, k_slot].unsqueeze(-1))

    return [out.reshape(bsz, seq_len, hidden)]


class DeepSeekMoEBlock(Module):
    """DeepSeek-V3 风格 MoE 层 = Shared Expert (稠密 SwiGLU) + Top-K Routed Experts。"""

    def __init__(self, cfg: DeepSeekMoEConfig, layer_idx: int = 0, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"layers.{layer_idx}"
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, f"{p}.norm.weight", cfg.rms_norm_eps, device=dev)

        # 1. Shared Expert（所有 token 必经的稠密分支，直接走标准 aether 算子）
        self.shared_gate = Linear(cfg.hidden_size, cfg.shared_intermediate_size, f"{p}.shared.gate.weight", device=dev)
        self.shared_up = Linear(cfg.hidden_size, cfg.shared_intermediate_size, f"{p}.shared.up.weight", device=dev)
        self.shared_down = Linear(cfg.shared_intermediate_size, cfg.hidden_size, f"{p}.shared.down.weight", device=dev)

        # 2. Router + Stacked Routed Experts（通过 aether.custom 保留稀疏路由宏观语义）
        self.router = Linear(cfg.hidden_size, cfg.num_routed_experts, f"{p}.moe.router.weight", device=dev)
        self.experts_gate = Weight(
            f"{p}.moe.experts.gate.weight", DType.f32, (cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size), device=dev
        )
        self.experts_up = Weight(
            f"{p}.moe.experts.up.weight", DType.f32, (cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size), device=dev
        )
        self.experts_down = Weight(
            f"{p}.moe.experts.down.weight", DType.f32, (cfg.num_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size), device=dev
        )

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.norm(x)
        shared_out = self.shared_down(ops.silu(self.shared_gate(h)) * self.shared_up(h))

        logits = self.router(h)
        routed_out = ops.custom(
            "aether.moe_topk_swiglu",
            values=[
                h,
                logits,
                ops.constant_external(self.experts_gate),
                ops.constant_external(self.experts_up),
                ops.constant_external(self.experts_down),
            ],
            out_types=[h.type],
            parameters={"top_k": self.cfg.num_experts_per_tok},
            has_side_effect=False,
        )[0]
        return x + shared_out + routed_out
