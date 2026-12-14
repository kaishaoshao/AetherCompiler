"""Leaf data types and logical device references (Layer 5 leaf, zero upward deps)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DType(str, Enum):
    """Commercial AI numeric data types supported by the Aether IR contract."""

    f32 = "f32"
    f16 = "f16"
    bf16 = "bf16"
    fp8_e4m3fn = "fp8_e4m3fn"
    fp8_e5m2 = "fp8_e5m2"
    fp8_e8m0fnu = "fp8_e8m0fnu"
    fp4_e2m1fn = "fp4_e2m1fn"
    i64 = "i64"
    i32 = "i32"
    i8 = "i8"
    u8 = "u8"
    i4 = "i4"
    bool = "bool"

    @property
    def itemsize_bytes(self) -> float:
        sizes = {
            DType.f32: 4.0,
            DType.f16: 2.0,
            DType.bf16: 2.0,
            DType.fp8_e4m3fn: 1.0,
            DType.fp8_e5m2: 1.0,
            DType.fp8_e8m0fnu: 1.0,
            DType.fp4_e2m1fn: 0.5,
            DType.i64: 8.0,
            DType.i32: 4.0,
            DType.i8: 1.0,
            DType.u8: 1.0,
            DType.i4: 0.5,
            DType.bool: 1.0,
        }
        return sizes[self]


@dataclass(frozen=True)
class DeviceRef:
    """Hardware-agnostic logical device identifier (#aether.device<kind, id>)."""

    kind: str = "npu"
    id: int = 0

    @classmethod
    def NPU(cls, id: int = 0) -> DeviceRef:
        return cls("npu", id)

    @classmethod
    def CPU(cls, id: int = 0) -> DeviceRef:
        return cls("cpu", id)

    def to_mlir(self) -> str:
        return f'#aether.device<"{self.kind}", {self.id}>'
