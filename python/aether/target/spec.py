"""Hardware-agnostic virtual NPU TargetSpec & static Roofline analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from aether.dtype import DType
from aether.graph.ir import GraphModuleIR
from aether.graph.types import TensorType


@dataclass(frozen=True)
class TargetSpec:
    """前端只读目标能力描述：芯片架构定型前用虚拟 Profile，定型后无缝替换。"""

    name: str
    device_kind: str = "npu"
    num_devices: int = 1
    supported_dtypes: frozenset[DType] = field(
        default_factory=lambda: frozenset({DType.f32, DType.f16, DType.bf16, DType.i64})
    )
    peak_tflops: float = 256.0
    hbm_bandwidth_gbps: float = 1600.0
    hbm_capacity_gb: float = 64.0


VIRTUAL_NPU_V0 = TargetSpec(name="virtual_npu_v0")


@dataclass(frozen=True)
class RooflineReport:
    target_name: str
    total_flops: int
    total_weight_bytes: int
    op_counts: dict[str, int]
    arithmetic_intensity: float


def analyze_roofline(
    ir: GraphModuleIR,
    sym_bindings: Mapping[str, int],
    target: TargetSpec = VIRTUAL_NPU_V0,
) -> RooflineReport:
    """在不依赖真实硬件后端的情况下，基于 Layer 1 aether IR 估算模型算力与权重访存。"""
    total_flops = 0
    total_weight_bytes = 0
    op_counts: dict[str, int] = {}

    for op in ir.ops:
        op_counts[op.name] = op_counts.get(op.name, 0) + 1
        if op.name == "aether.constant.external":
            ty = op.result_types[0]
            assert isinstance(ty, TensorType)
            elems = 1
            for d in ty.shape:
                elems *= d.evaluate(sym_bindings)
            total_weight_bytes += int(elems * ty.dtype.itemsize_bytes)
        elif op.name == "aether.matmul":
            lhs_ty = op.operand_types[0]
            rhs_ty = op.operand_types[1]
            assert isinstance(lhs_ty, TensorType) and isinstance(rhs_ty, TensorType)
            l_dims = [d.evaluate(sym_bindings) for d in lhs_ty.shape]
            r_dims = [d.evaluate(sym_bindings) for d in rhs_ty.shape]
            batch = 1
            for b in l_dims[:-2]:
                batch *= b
            m, k, n = l_dims[-2], l_dims[-1], r_dims[-1]
            total_flops += 2 * batch * m * k * n

    ai = (total_flops / total_weight_bytes) if total_weight_bytes > 0 else 0.0
    return RooflineReport(
        target_name=target.name,
        total_flops=total_flops,
        total_weight_bytes=total_weight_bytes,
        op_counts=op_counts,
        arithmetic_intensity=ai,
    )
