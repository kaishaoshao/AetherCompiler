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
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.act_dtype = act_dtype

        bh, bw = block_size
        sh = math.ceil(out_features / bh)
        sw = math.ceil(in_features / bw)

        self.qweight = Weight(weight_name, DType.fp8_e4m3fn, (out_features, in_features), device=dev)
        self.scale_inv = Weight(scale_inv_name, act_dtype, (sh, sw), device=dev)
        self.bias = Weight(bias_name, act_dtype, (out_features,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scale_inv)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            None,
            scheme="fp8_block",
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
