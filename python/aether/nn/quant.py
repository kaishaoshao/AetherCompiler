"""Hardware-agnostic Quantized NN Modules (FP8 2D-Block & AWQ INT4 W4A16)."""

from __future__ import annotations

import math

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.nn.module import Module


class FP8BlockLinear(Module):
    """官方 Qwen3-FP8 / DeepSeek-V3 2D 块量化 FP8 Linear（零反量化预展开，保留原生 f8E4M3FN 权重契约）。

    IR 表示：
      `w_deq = aether.quant.dequantize(qweight [out, in] f8E4M3FN, scale_inv [out//bh, in//bw], scheme="fp8_block")`
      `y = aether.matmul(x, aether.transpose(w_deq, [1, 0]))`
    未来支持原生 FP8 TensorCore 的 NPU 中后端可直接将 `quant.dequantize + transpose + matmul` 融合为单条 W8A8/W8A16 FP8 GEMM！
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_name: str,
        scale_inv_name: str,
        bias_name: str | None = None,
        *,
        block_size: tuple[int, int] = (128, 128),
        act_dtype: DType = DType.f32,
        scale_dtype: DType | None = None,
        scheme: str | None = None,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.act_dtype = act_dtype
        self.scale_dtype = scale_dtype or act_dtype
        self.scheme = scheme or (
            "fp8_ue8m0" if self.scale_dtype == DType.fp8_e8m0fnu else "fp8_block"
        )

        bh, bw = block_size
        sh = math.ceil(out_features / bh)
        sw = math.ceil(in_features / bw)

        self.qweight = Weight(weight_name, DType.fp8_e4m3fn, (out_features, in_features), device=dev)
        self.scale_inv = Weight(scale_inv_name, self.scale_dtype, (sh, sw), device=dev)
        self.bias = Weight(bias_name, act_dtype, (out_features,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scale_inv)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            None,
            scheme=self.scheme,
            bits=8,
            group_shape=list(self.block_size),
            out_shape=(self.out_features, self.in_features),
            out_dtype=self.act_dtype,
        )
        w_t = ops.transpose(w_deq, [1, 0])
        y = ops.matmul(x, w_t)
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y


class AWQInt4Linear(Module):
    """官方 AutoAWQ / Qwen2.5-AWQ W4A16 INT4 分组量化 Linear。

    权重布局（零拷贝直连 SafeTensors）：
      - qweight : `[in_features, out_features // 8]` (`i32`, 每 32-bit 打包 8 个 INT4)
      - qzeros  : `[in_features // group_size, out_features // 8]` (`i32`)
      - scales  : `[in_features // group_size, out_features]` (`f32`/`f16`)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prefix: str,
        *,
        has_bias: bool = False,
        group_size: int = 128,
        act_dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.act_dtype = act_dtype

        pack = out_features // 8
        ng = math.ceil(in_features / group_size)
        self.qweight = Weight(f"{prefix}.qweight", DType.i32, (in_features, pack), device=dev)
        self.qzeros = Weight(f"{prefix}.qzeros", DType.i32, (ng, pack), device=dev)
        self.scales = Weight(f"{prefix}.scales", act_dtype, (ng, out_features), device=dev)
        self.bias = Weight(f"{prefix}.bias", act_dtype, (out_features,), device=dev) if has_bias else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scales)
        qz = ops.constant_external(self.qzeros)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            qz,
            scheme="awq_int4",
            bits=4,
            group_shape=[self.group_size],
            out_shape=(self.in_features, self.out_features),
            out_dtype=self.act_dtype,
        )
        y = ops.matmul(x, w_deq)
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y


class MXFP4Linear(Module):
    """OCP Microscaling MXFP4 (`fp4_e2m1fn` + `fp8_e8m0fnu`, group=32) 量化线性层。

    直接匹配 DeepSeek-V4 / DeepSeek-V4.1 / Kimi-K3.1 / NVIDIA Blackwell 原生 MXFP4 权重契约：
      - qweight : `[out_features, in_features // 2]` (`u8` 打包，每字节低/高 4-bit 各存 1 个 E2M1FN 元素)
                  或逻辑声明 `[out_features, in_features]` (`fp4_e2m1fn`)；
      - scales  : `[out_features, ceil(in_features / group_size)]` (`fp8_e8m0fnu` 纯指数 2^(e-127))。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_name: str,
        scale_name: str,
        bias_name: str | None = None,
        *,
        group_size: int = 32,
        packed_u8: bool = True,
        act_dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        if packed_u8 and in_features % 2 != 0:
            raise ValueError(f"MXFP4 packed_u8 requires even in_features, got {in_features}")
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.act_dtype = act_dtype

        qw_dtype = DType.u8 if packed_u8 else DType.fp4_e2m1fn
        qw_shape = (out_features, in_features // 2) if packed_u8 else (out_features, in_features)
        sc_shape = (out_features, math.ceil(in_features / group_size))

        self.qweight = Weight(weight_name, qw_dtype, qw_shape, device=dev)
        self.scales = Weight(scale_name, DType.fp8_e8m0fnu, sc_shape, device=dev)
        self.bias = Weight(bias_name, act_dtype, (out_features,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scales)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            None,
            scheme="mxfp4",
            bits=4,
            group_shape=[1, self.group_size],
            out_shape=(self.out_features, self.in_features),
            out_dtype=self.act_dtype,
        )
        y = ops.matmul(x, ops.transpose(w_deq, [1, 0]))
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y


class GroupedExpertSwiGLU(Module):
    """基于 `aether.grouped_matmul` 的 3D 融合专家 MoE SwiGLU 模块（直接匹配 Qwen4-35B-A3B 布局）。

    SafeTensors 权重原生布局（无需拆分 256 个独立权重名！）：
      - `gate_up_proj`: `[num_experts, 2 * intermediate_size, hidden_size]`
      - `down_proj`   : `[num_experts, hidden_size, intermediate_size]`
    前端构图时显式表达 `transpose([0, 2, 1]) + grouped_matmul`，L3 `FoldExternalWeightTransposePass`
    会自动将 3D 转置折叠进 `aether.weight_plan`，实现零运行时转置开销！
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        gate_up_name: str,
        down_name: str,
        *,
        dtype: DType = DType.bf16,
        transposed_weights: bool = True,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.transposed_weights = transposed_weights

        if transposed_weights:
            gu_shape = (num_experts, 2 * intermediate_size, hidden_size)
            dn_shape = (num_experts, hidden_size, intermediate_size)
        else:
            gu_shape = (num_experts, hidden_size, 2 * intermediate_size)
            dn_shape = (num_experts, intermediate_size, hidden_size)

        self.gate_up = Weight(gate_up_name, dtype, gu_shape, device=dev)
        self.down = Weight(down_name, dtype, dn_shape, device=dev)

    def forward(self, routed_x: TensorValue, expert_offsets: TensorValue) -> TensorValue:
        w_gu = ops.constant_external(self.gate_up)
        w_dn = ops.constant_external(self.down)
        if self.transposed_weights:
            w_gu = ops.transpose(w_gu, [0, 2, 1])
            w_dn = ops.transpose(w_dn, [0, 2, 1])
        gu = ops.grouped_matmul(routed_x, w_gu, expert_offsets)
        gate = ops.slice_axis(gu, axis=1, start=0, end=self.intermediate_size)
        up = ops.slice_axis(gu, axis=1, start=self.intermediate_size, end=2 * self.intermediate_size)
        hidden = ops.mul(ops.silu(gate), up)
        return ops.grouped_matmul(hidden, w_dn, expert_offsets)
