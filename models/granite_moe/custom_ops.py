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
