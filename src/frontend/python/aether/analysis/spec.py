"""Unified hardware profile loader (single source of truth: `src/midend/profiles/*.json`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

from aether.dtype import DType
from aether.graph.ir import GraphModuleIR
from aether.graph.types import TensorType

# Resolve `src/midend/profiles/` relative to `src/frontend/python/aether/analysis/spec.py`
PROFILES_DIR = Path(__file__).resolve().parents[5] / "src" / "midend" / "profiles"


@dataclass(frozen=True)
class TargetSpec:
    """只读目标能力描述，由 `src/midend/profiles/*.json` 统一加载。"""

    name: str
    device_kind: str = "npu"
    num_devices: int = 1
    supported_dtypes: frozenset[DType] = field(
        default_factory=lambda: frozenset({DType.f32, DType.f16, DType.bf16, DType.fp8_e4m3fn, DType.i64, DType.i32})
    )
    peak_tflops: float = 256.0
    hbm_bandwidth_gbps: float = 1600.0
    hbm_capacity_gb: float = 64.0
    sram_capacity_mb: float = 32.0
    interconnect_bandwidth_gbps: float = 400.0


def load_profile_spec(profile_path: str | Path) -> TargetSpec:
    """Load a `TargetSpec` directly from a canonical midend JSON profile."""
    raw = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    rf = raw.get("roofline", {})
    tiers = {t.get("name", ""): t for t in raw.get("memory_tiers", [])}
    sram_tier = next((t for t in tiers.values() if t.get("space_id") == 1), {})
    main_tier = next((t for t in tiers.values() if t.get("space_id") == 0), {})

    sram_mb = float(rf.get("sram_capacity_mb", sram_tier.get("capacity_bytes", 0) / (1024.0 * 1024.0)))
    hbm_bw = float(rf.get("hbm_bandwidth_gbps", main_tier.get("read_bandwidth_gbs", 128.0)))
    hbm_cap_gb = float(rf.get("hbm_capacity_gb", max(1.0, main_tier.get("capacity_bytes", 0) / (1024.0 ** 3))))
    compute = raw.get("compute", {})
    default_tflops = max(
        1.0,
        float(compute.get("count", 1))
        * float(compute.get("mac_m", 16))
        * float(compute.get("mac_n", 16))
        * float(compute.get("mac_k", 16))
        * 2.0
        / 1000.0,
    )
    return TargetSpec(
        name=str(raw.get("target_id", Path(profile_path).stem)),
        device_kind=str(rf.get("device_kind", "npu")),
        num_devices=int(rf.get("num_devices", compute.get("count", 1))),
        peak_tflops=float(rf.get("peak_tflops", default_tflops)),
        hbm_bandwidth_gbps=hbm_bw,
        hbm_capacity_gb=hbm_cap_gb,
        sram_capacity_mb=sram_mb,
        interconnect_bandwidth_gbps=float(rf.get("interconnect_bandwidth_gbps", 400.0)),
    )


VIRTUAL_NPU_EDGE = load_profile_spec(PROFILES_DIR / "virtual_npu" / "virtual_npu_edge.json")
VIRTUAL_NPU_V0 = load_profile_spec(PROFILES_DIR / "virtual_npu" / "virtual_npu_v0.json")
VIRTUAL_NPU_CLUSTER_8X = load_profile_spec(PROFILES_DIR / "virtual_npu" / "virtual_npu_cluster_8x.json")

TARGET_PRESETS: dict[str, TargetSpec] = {
    "edge": VIRTUAL_NPU_EDGE,
    "v0": VIRTUAL_NPU_V0,
    "cluster8x": VIRTUAL_NPU_CLUSTER_8X,
}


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
