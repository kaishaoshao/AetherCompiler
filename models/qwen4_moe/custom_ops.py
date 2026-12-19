"""Reference PyTorch custom kernels for Qwen4 Gated DeltaNet, Full GQA, and MoE Route/Combine."""

from __future__ import annotations

import math


def register_qwen4_custom_ops() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return

    from aether.interpreter.torch_backend import register_torch_custom_ref

    @register_torch_custom_ref("aether.qwen4_gated_deltanet")
    def _ref_gated_deltanet(
        qkv: torch.Tensor,
        conv_w: torch.Tensor,
        *,
        out_in_dim: int,
    ) -> list[torch.Tensor]:
        # qkv: [B, S, C_qkv], conv_w: [C_qkv, 1, K]
        bsz, seq_len, c_qkv = qkv.shape
        k_sz = conv_w.shape[-1]
        # Causal depthwise conv1d + gated SiLU projection to [B, S, out_in_dim]
        xt = qkv.transpose(1, 2)  # [B, C, S]
        x_pad = F.pad(xt, (k_sz - 1, 0))
        conv_out = F.conv1d(x_pad, conv_w, groups=c_qkv).transpose(1, 2)
        act = F.silu(conv_out)
        # Split into value & gate chunks along channel dim (deterministic DeltaNet recurrence proxy)
        v_part = act[..., :out_in_dim]
        g_part = torch.sigmoid(act[..., -out_in_dim:])
        # Causal cumulative gated state update (O(1) per-token linear recurrence)
        decay = 0.9 * g_part
        state = torch.zeros((bsz, out_in_dim), dtype=qkv.dtype, device=qkv.device)
        outs = []
        for t in range(seq_len):
            state = decay[:, t, :] * state + (1.0 - decay[:, t, :]) * v_part[:, t, :]
            outs.append(state)
        return [torch.stack(outs, dim=1)]

    @register_torch_custom_ref("aether.qwen4_full_gqa")
    def _ref_full_gqa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> list[torch.Tensor]:
        bsz, seq_len, _ = q.shape
        qh = q.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2).float()
        kh = k.reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2).float()
        vh = v.reshape(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2).float()
        rep = num_heads // num_kv_heads
        if rep > 1:
            kh = kh.repeat_interleave(rep, dim=1)
            vh = vh.repeat_interleave(rep, dim=1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(head_dim)
        if seq_len > 1:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        out = torch.matmul(F.softmax(scores, dim=-1), vh).transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim)
        return [out.to(q.dtype)]

    @register_torch_custom_ref("aether.qwen4_moe_route_dispatch")
    def _ref_moe_route_dispatch(
        x: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_experts: int,
        top_k: int,
    ) -> list[torch.Tensor]:
        # x: [B, S, H], router_logits: [B, S, E]
        bsz, seq_len, hidden = x.shape
        flat_x = x.reshape(bsz * seq_len, hidden)
        probs = F.softmax(router_logits.reshape(bsz * seq_len, num_experts).float(), dim=-1)
        topk_w, topk_e = torch.topk(probs, k=top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        # Sort routed (token_idx, expert_id) pairs by expert_id to form CSR groups for grouped_matmul!
        tok_idx = torch.arange(bsz * seq_len, device=x.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
        exp_flat = topk_e.reshape(-1)
        w_flat = topk_w.reshape(-1)
        order = torch.argsort(exp_flat, stable=True)

        sorted_tok = tok_idx[order]
        sorted_exp = exp_flat[order]
        sorted_w = w_flat[order]
        routed_x = flat_x[sorted_tok].contiguous()

        counts = torch.bincount(sorted_exp, minlength=num_experts).to(torch.int32)
        offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=x.device)
        offsets[1:] = torch.cumsum(counts, dim=0)
        return [routed_x, offsets, sorted_tok.to(torch.int64), sorted_w]

    @register_torch_custom_ref("aether.qwen4_moe_combine")
    def _ref_moe_combine(
        expert_out: torch.Tensor,
        token_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        ref_x: torch.Tensor,
    ) -> list[torch.Tensor]:
        bsz, seq_len, hidden = ref_x.shape
        out = torch.zeros((bsz * seq_len, hidden), dtype=torch.float32, device=expert_out.device)
        weighted = expert_out.float() * routing_weights.float().unsqueeze(-1)
        out.index_add_(0, token_idx, weighted)
        return [out.to(ref_x.dtype).reshape(bsz, seq_len, hidden)]
