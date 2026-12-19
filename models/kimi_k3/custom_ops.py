"""Reference PyTorch custom kernels for Kimi-K3.1 KDA Linear Attention and MLA+DSA Attention."""

from __future__ import annotations

import math


def register_kimi_k3_custom_ops() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return

    from aether.interpreter.torch_backend import register_torch_custom_ref

    @register_torch_custom_ref("aether.kimi_kda_linear_attn")
    def _ref_kda_linear_attn(
        x: torch.Tensor,
        *,
        num_heads: int,
        head_dim: int,
    ) -> list[torch.Tensor]:
        # Kimi Delta Attention O(1) gated state proxy
        bsz, seq_len, hidden = x.shape
        gate = torch.sigmoid(x.float()) * 0.85
        state = torch.zeros((bsz, hidden), dtype=torch.float32, device=x.device)
        outs = []
        for t in range(seq_len):
            state = gate[:, t, :] * state + (1.0 - gate[:, t, :]) * x[:, t, :].float()
            outs.append(state)
        return [torch.stack(outs, dim=1).to(x.dtype)]

    @register_torch_custom_ref("aether.kimi_mla_dsa_attn")
    def _ref_mla_dsa_attn(
        x: torch.Tensor,
        *,
        num_heads: int,
        head_dim: int,
    ) -> list[torch.Tensor]:
        # Causal self-attention proxy for MLA + DSA Lightning Indexer
        bsz, seq_len, hidden = x.shape
        xf = x.float()
        scores = torch.matmul(xf, xf.transpose(-2, -1)) / math.sqrt(max(1, hidden))
        if seq_len > 1:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        out = torch.matmul(F.softmax(scores, dim=-1), xf)
        return [out.to(x.dtype)]
