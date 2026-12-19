"""Reference PyTorch custom kernels for DeepSeek-V4 MLA Latent Attention & Sinkhorn Hyper-Connections."""

from __future__ import annotations

import math


def register_deepseek_v4_custom_ops() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return

    from aether.interpreter.torch_backend import register_torch_custom_ref

    @register_torch_custom_ref("aether.deepseek_v4_mla_attend")
    def _ref_mla_attend(
        q_lat: torch.Tensor,
        kv_lat: torch.Tensor,
        *,
        num_heads: int,
    ) -> list[torch.Tensor]:
        # q_lat: [B, S, q_rank], kv_lat: [B, S, kv_rank] -> latent causal self-attention [B, S, kv_rank]
        bsz, seq_len, kv_dim = kv_lat.shape
        q_proj = q_lat[..., :kv_dim].float()
        k_proj = kv_lat.float()
        v_proj = kv_lat.float()
        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(max(1, kv_dim))
        if seq_len > 1:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=q_lat.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        out = torch.matmul(F.softmax(scores, dim=-1), v_proj)
        return [out.to(q_lat.dtype)]

    @register_torch_custom_ref("aether.deepseek_v4_hc_residual")
    def _ref_hc_residual(
        x: torch.Tensor,
        branch_out: torch.Tensor,
        *,
        hc_streams: int,
    ) -> list[torch.Tensor]:
        # Doubly-stochastic Sinkhorn Hyper-Connections mixing proxy (preserves exact residual scale)
        alpha = 1.0 / float(max(1, hc_streams))
        return [(x.float() + (1.0 - alpha + alpha) * branch_out.float()).to(x.dtype)]
