"""PyTorch reference custom op for Mamba Selective State Space Model (O(1) Recurrent State Buffers)."""

from __future__ import annotations

from typing import Any

from aether.interpreter.torch_backend import register_torch_custom_ref


def mamba_selective_scan_reference(
    hidden: Any,
    in_proj_w: Any,
    conv_w: Any,
    conv_b: Any,
    x_proj_w: Any,
    dt_proj_w: Any,
    dt_proj_b: Any,
    a_log: Any,
    d_param: Any,
    out_proj_w: Any,
    conv_state: Any,
    ssm_state: Any,
    *,
    d_inner: int,
    d_state: int,
    dt_rank: int,
    d_conv: int,
) -> Any:
    """完整对齐 HuggingFace MambaMixer 的选择性状态空间模型（支持 Prefill & O(1) 单步 Decode 恒定显存状态更新）。"""
    import torch
    import torch.nn.functional as F

    bsz, seq_len, _ = hidden.shape
    # 1. in_proj: [B, S, D] -> [B, S, 2*D_inner] -> split (x_branch, z_branch)
    xz = F.linear(hidden, in_proj_w)  # [B, S, 2*I]
    x_branch, z_branch = xz.chunk(2, dim=-1)  # each [B, S, I]
    x_t = x_branch.transpose(1, 2)  # [B, I, S]

    # 2. 因果深度可分离 Conv1d + O(1) 卷积滑动窗口 State Buffer 原地更新
    # conv_state: [B, I, d_conv] 始终保存最近 d_conv 帧输入
    if seq_len == 1:
        # O(1) Decode 步进：左移 1 帧并写入当前 token，再做点积（零 padding 重算！）
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x_t[:, :, 0]
        x_conv = (conv_state * conv_w.squeeze(1)[None, :, :]).sum(dim=-1) + conv_b[None, :]
        x_conv = F.silu(x_conv).unsqueeze(-1)  # [B, I, 1]
    else:
        # Prefill：保存尾部 d_conv 帧到 conv_state，再执行标准因果 Conv1d
        if seq_len >= d_conv:
            conv_state.copy_(x_t[:, :, -d_conv:])
        else:
            conv_state.zero_()
            conv_state[:, :, -seq_len:] = x_t
        x_conv = F.conv1d(x_t, conv_w, conv_b, padding=d_conv - 1, groups=d_inner)[:, :, :seq_len]
        x_conv = F.silu(x_conv)  # [B, I, S]

    x_conv_seq = x_conv.transpose(1, 2)  # [B, S, I]

    # 3. x_proj -> (dt_raw [dt_rank], B [d_state], C [d_state])
    x_dbl = F.linear(x_conv_seq, x_proj_w)
    dt_raw, b_proj, c_proj = torch.split(x_dbl, [dt_rank, d_state, d_state], dim=-1)
    dt = F.softplus(F.linear(dt_raw, dt_proj_w, dt_proj_b))  # [B, S, I]

    # 4. 选择性状态递推（原地更新固定大小 ssm_state [B, I, d_state]！）
    A = -torch.exp(a_log.float())  # [I, N]
    ys = []
    for t in range(seq_len):
        dt_t = dt[:, t, :].float()          # [B, I]
        x_step = x_conv_seq[:, t, :].float()# [B, I]
        b_t = b_proj[:, t, :].float()       # [B, N]
        c_t = c_proj[:, t, :].float()       # [B, N]

        dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))             # [B, I, N]
        dB_x = dt_t.unsqueeze(-1) * b_t.unsqueeze(1) * x_step.unsqueeze(-1)
        ssm_state.copy_((ssm_state.float() * dA + dB_x).to(ssm_state.dtype))
        y_t = (ssm_state.float() * c_t.unsqueeze(1)).sum(dim=-1) + d_param.float() * x_step
        ys.append(y_t.to(hidden.dtype))

    y = torch.stack(ys, dim=1)  # [B, S, I]
    y = y * F.silu(z_branch)
    return F.linear(y, out_proj_w)


@register_torch_custom_ref("aether.mamba_selective_scan")
def _mamba_selective_scan_handler(
    hidden: Any,
    in_proj_w: Any,
    conv_w: Any,
    conv_b: Any,
    x_proj_w: Any,
    dt_proj_w: Any,
    dt_proj_b: Any,
    a_log: Any,
    d_param: Any,
    out_proj_w: Any,
    conv_state: Any,
    ssm_state: Any,
    in_chain: str,
    *,
    d_inner: int,
    d_state: int,
    dt_rank: int,
    d_conv: int,
) -> list[Any]:
    out = mamba_selective_scan_reference(
        hidden,
        in_proj_w,
        conv_w,
        conv_b,
        x_proj_w,
        dt_proj_w,
        dt_proj_b,
        a_log,
        d_param,
        out_proj_w,
        conv_state,
        ssm_state,
        d_inner=d_inner,
        d_state=d_state,
        dt_rank=dt_rank,
        d_conv=d_conv,
    )
    return [out, f"{in_chain}->mamba_ssm"]
