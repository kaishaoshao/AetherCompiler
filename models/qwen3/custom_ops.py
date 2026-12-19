"""PyTorch reference custom op for Qwen3: Per-Head QK-Norm + NeoX RoPE + KV Cache + Causal GQA."""

from __future__ import annotations

from typing import Any

from aether.interpreter.torch_backend import register_torch_custom_ref


def _rms_norm_head(x: Any, weight: Any, eps: float) -> Any:
    import torch

    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qwen3_qk_norm_rope_gqa_reference(
    q: Any,
    k: Any,
    v: Any,
    q_norm_w: Any,
    k_norm_w: Any,
    k_cache: Any,
    v_cache: Any,
    start_pos: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float,
    rope_theta: float,
) -> Any:
    """与 HuggingFace Qwen3Attention 数值严格对齐的核心融合算子参考实现。"""
    import torch
    import torch.nn.functional as F

    bsz, seq_len, _ = q.shape
    pos = int(start_pos.item())

    # 1. 拆分多头 [B, S, H, D] / [B, S, H_kv, D]
    q = q.view(bsz, seq_len, num_heads, head_dim)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim)

    # 2. Qwen3 标志性特性：在 RoPE 之前对每个 Head 独立执行 QK-Norm！
    q = _rms_norm_head(q, q_norm_w, rms_norm_eps)
    k = _rms_norm_head(k, k_norm_w, rms_norm_eps)

    # 3. NeoX Half-Split RoPE (rope_theta = 1,000,000)
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(pos, pos + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [S, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)   # [S, D]
    cos = emb.cos()[None, :, None, :].to(q.dtype)
    sin = emb.sin()[None, :, None, :].to(q.dtype)

    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)

    # 4. 原地写入 KV Cache Buffer（受 !aether.chain 顺序保护）
    k_cache[:, pos : pos + seq_len, :, :] = k
    v_cache[:, pos : pos + seq_len, :, :] = v

    # 5. 读取 [0 : pos + seq_len] 全部历史 KV 执行 Causal GQA Attention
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

    if seq_len > 1:
        # Prefill 或 chunked prefill：显式构造严格下三角因果掩码 (支持 pos > 0)
        q_pos = torch.arange(pos, pos + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(0, total_len, device=q.device)[None, :]
        causal_mask = k_pos <= q_pos  # [S, T] bool
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=causal_mask)
    else:
        # Decode (S == 1)：当前新 token 关注全部历史 [0 : pos + 1]
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)

    return attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)


@register_torch_custom_ref("aether.qwen3_qk_norm_rope_gqa")
def _aether_qwen3_qk_norm_rope_gqa_handler(
    q: Any,
    k: Any,
    v: Any,
    q_norm_w: Any,
    k_norm_w: Any,
    k_cache: Any,
    v_cache: Any,
    start_pos: Any,
    in_chain: str,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float,
    rope_theta: float,
) -> list[Any]:
    out = qwen3_qk_norm_rope_gqa_reference(
        q,
        k,
        v,
        q_norm_w,
        k_norm_w,
        k_cache,
        v_cache,
        start_pos,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
    )
    return [out, f"{in_chain}->qwen3_attn"]
