"""Layer 1 mirrored Python type descriptors (TensorType, BufferType, ChainType, Weight)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph.dim import Dim, DimLike


def _format_shape_mlir(shape: tuple[Dim, ...]) -> str:
    inner = ", ".join(d.to_mlir() for d in shape)
    return f"#aether_sh.shape<[{inner}]>"


@dataclass(frozen=True)
class TensorType:
    dtype: DType
    shape: tuple[Dim, ...]
    device: DeviceRef = field(default_factory=DeviceRef.NPU)
    metadata: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __init__(
        self,
        dtype: DType,
        shape: Sequence[DimLike],
        device: DeviceRef | None = None,
        metadata: Mapping[str, Any] | None = None,
    ):
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", tuple(Dim.of(d) for d in shape))
        object.__setattr__(self, "device", device or DeviceRef.NPU(0))
        object.__setattr__(self, "metadata", dict(metadata) if metadata else {})

    @property
    def rank(self) -> int:
        return len(self.shape)

    def free_symbols(self) -> set[str]:
        syms: set[str] = set()
        for d in self.shape:
            syms |= d.free_symbols()
        return syms

    def to_mlir(self) -> str:
        return f"!aether.tensor<{_format_shape_mlir(self.shape)}, {self.dtype.value}, {self.device.to_mlir()}>"


@dataclass(frozen=True)
class BufferType:
    dtype: DType
    shape: tuple[Dim, ...]
    device: DeviceRef = field(default_factory=DeviceRef.NPU)

    def __init__(
        self,
        dtype: DType,
        shape: Sequence[DimLike],
        device: DeviceRef | None = None,
    ):
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", tuple(Dim.of(d) for d in shape))
        object.__setattr__(self, "device", device or DeviceRef.NPU(0))

    @property
    def rank(self) -> int:
        return len(self.shape)

    def free_symbols(self) -> set[str]:
        syms: set[str] = set()
        for d in self.shape:
            syms |= d.free_symbols()
        return syms

    def to_mlir(self) -> str:
        return f"!aether.buffer<{_format_shape_mlir(self.shape)}, {self.dtype.value}, {self.device.to_mlir()}>"


@dataclass(frozen=True)
class ChainType:
    def free_symbols(self) -> set[str]:
        return set()

    def to_mlir(self) -> str:
        return "!aether.chain"


@dataclass(frozen=True)
class Weight:
    """外部权重声明描述符（仅在 IR 中发射 aether.constant.external，零内联数据）。"""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    device: DeviceRef = field(default_factory=DeviceRef.NPU)

    def tensor_type(self) -> TensorType:
        return TensorType(self.dtype, self.shape, device=self.device)
