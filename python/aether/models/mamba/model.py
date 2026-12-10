"""State-Spaces Mamba-130M (24-Layer Recurrent SSM with O(1) State Buffers) on Aether Graph IR."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorValue, Weight, ops
from aether.models.mamba.config import MambaConfig
import aether.models.mamba.custom_ops  # noqa: F401
from aether.nn import Embedding, Linear, Module, RMSNorm


class MambaBlock(Module):
    """Mamba SSM 残差块：RMSNorm -> Selective Scan (原地更新固定大小 conv_state & ssm_state) -> 残差相加。"""

    def __init__(self, cfg: MambaConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"backbone.layers.{idx}"
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, f"{p}.norm.weight", cfg.layer_norm_epsilon, dtype=dtype, device=dev)
        self.in_proj_w = Weight(f"{p}.mixer.in_proj.weight", dtype, (2 * cfg.intermediate_size, cfg.hidden_size), device=dev)
        self.conv_w = Weight(f"{p}.mixer.conv1d.weight", dtype, (cfg.intermediate_size, 1, cfg.conv_kernel), device=dev)
        self.conv_b = Weight(f"{p}.mixer.conv1d.bias", dtype, (cfg.intermediate_size,), device=dev)
        self.x_proj_w = Weight(f"{p}.mixer.x_proj.weight", dtype, (cfg.time_step_rank + 2 * cfg.state_size, cfg.intermediate_size), device=dev)
        self.dt_proj_w = Weight(f"{p}.mixer.dt_proj.weight", dtype, (cfg.intermediate_size, cfg.time_step_rank), device=dev)
        self.dt_proj_b = Weight(f"{p}.mixer.dt_proj.bias", dtype, (cfg.intermediate_size,), device=dev)
        self.a_log = Weight(f"{p}.mixer.A_log", dtype, (cfg.intermediate_size, cfg.state_size), device=dev)
        self.d_param = Weight(f"{p}.mixer.D", dtype, (cfg.intermediate_size,), device=dev)
        self.out_proj_w = Weight(f"{p}.mixer.out_proj.weight", dtype, (cfg.hidden_size, cfg.intermediate_size), device=dev)

    def forward(self, x: TensorValue, conv_state: BufferValue, ssm_state: BufferValue) -> TensorValue:
        h = self.norm(x)
        y = ops.custom(
            "aether.mamba_selective_scan",
            values=[
                h,
                ops.constant_external(self.in_proj_w),
                ops.constant_external(self.conv_w),
                ops.constant_external(self.conv_b),
                ops.constant_external(self.x_proj_w),
                ops.constant_external(self.dt_proj_w),
                ops.constant_external(self.dt_proj_b),
                ops.constant_external(self.a_log),
                ops.constant_external(self.d_param),
                ops.constant_external(self.out_proj_w),
                conv_state,
                ssm_state,
            ],
            out_types=[x.type],
            parameters={
                "d_inner": self.cfg.intermediate_size,
                "d_state": self.cfg.state_size,
                "dt_rank": self.cfg.time_step_rank,
                "d_conv": self.cfg.conv_kernel,
            },
            has_side_effect=True,
        )[0]
        return x + y


class MambaForCausalLM(Module):
    """完整 Mamba-130M 因果语言模型（O(1) 恒定循环 State Buffer，零 KV Cache 膨胀！）。"""

    def __init__(self, cfg: MambaConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embeddings = Embedding(cfg.vocab_size, cfg.hidden_size, "backbone.embeddings.weight", dtype=dtype, device=dev)
        self.layers = [MambaBlock(cfg, i, dtype=dtype, device=dev) for i in range(cfg.num_hidden_layers)]
        self.norm_f = RMSNorm(cfg.hidden_size, "backbone.norm_f.weight", cfg.layer_norm_epsilon, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev)

    def forward(self, input_ids: TensorValue, *state_buffers: BufferValue) -> TensorValue:
        x = self.embeddings(input_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, state_buffers[2 * idx], state_buffers[2 * idx + 1])
        return self.lm_head(self.norm_f(x))
