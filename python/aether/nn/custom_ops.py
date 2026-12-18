"""Shared PyTorch reference custom ops for reusable `aether.nn` building blocks."""

from __future__ import annotations

from typing import Any

from aether.interpreter.torch_backend import register_torch_custom_ref


def whisper_mha_reference(
    q: Any, k: Any, v: Any, *, num_heads: int, head_dim: int, is_causal: bool
) -> Any:
    """Standard Multi-Head Attention reference (bidirectional, causal, and cross-attention)."""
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
