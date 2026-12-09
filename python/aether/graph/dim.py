"""Symbolic dimension algebra mirroring Layer 0 `aether_sh`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Union

_COMMUTATIVE_OPS = frozenset({"add", "mul", "min", "max"})


def _try_cancel_factor(expr: Dim, divisor: Dim) -> Optional[Dim]:
    """尝试在乘积表达式 `expr` 中递归消去精确因子 `divisor`。

    例如：
    - `_try_cancel_factor(mul(batch, 144), batch)` -> `StaticDim(144)`
    - `_try_cancel_factor(mul(mul(batch, seq), 144), batch)` -> `mul(seq, 144)`
    - `_try_cancel_factor(mul(batch, 12), 4)` -> `mul(batch, 3)`
    """
    if expr == divisor:
        return StaticDim(1)
    if isinstance(expr, StaticDim) and isinstance(divisor, StaticDim):
        if divisor.value != 0 and expr.value % divisor.value == 0:
            return StaticDim(expr.value // divisor.value)
        return None
    if isinstance(expr, AlgebraicDim) and expr.op == "mul":
        left_cancel = _try_cancel_factor(expr.lhs, divisor)
        if left_cancel is not None:
            return AlgebraicDim.canonical("mul", left_cancel, expr.rhs)
        right_cancel = _try_cancel_factor(expr.rhs, divisor)
        if right_cancel is not None:
            return AlgebraicDim.canonical("mul", expr.lhs, right_cancel)
    return None


class Dim:
    """Base class for StaticDim / SymbolicDim / AlgebraicDim."""

    @staticmethod
    def of(value: DimLike) -> Dim:
        if isinstance(value, Dim):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return StaticDim(value)
        if isinstance(value, str):
            return SymbolicDim(value)
        raise TypeError(f"Unsupported dimension value: {value!r}")

    def __add__(self, other: DimLike) -> Dim:
        return AlgebraicDim.canonical("add", self, Dim.of(other))

    def __sub__(self, other: DimLike) -> Dim:
        return AlgebraicDim.canonical("sub", self, Dim.of(other))

    def __mul__(self, other: DimLike) -> Dim:
        return AlgebraicDim.canonical("mul", self, Dim.of(other))

    def __floordiv__(self, other: DimLike) -> Dim:
        return AlgebraicDim.canonical("floordiv", self, Dim.of(other))

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        raise NotImplementedError

    def free_symbols(self) -> set[str]:
        raise NotImplementedError

    def to_mlir(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class StaticDim(Dim):
    value: int

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        return self.value

    def free_symbols(self) -> set[str]:
        return set()

    def to_mlir(self) -> str:
        return f"#aether_sh.const<{self.value}>"

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class SymbolicDim(Dim):
    name: str

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        if self.name not in bindings:
            raise KeyError(f"Symbolic dimension '{self.name}' is not bound")
        return bindings[self.name]

    def free_symbols(self) -> set[str]:
        return {self.name}

    def to_mlir(self) -> str:
        return f'#aether_sh.sym<"{self.name}">'

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class AlgebraicDim(Dim):
    op: str
    lhs: Dim
    rhs: Dim

    @classmethod
    def canonical(cls, op: str, lhs: Dim, rhs: Dim) -> Dim:
        """与 C++ ExprDimAttr::getCanonical 保持完全一致的构造期规范化规则。"""
        # 1. 常量折叠：两端均为静态维度时直接求值
        if isinstance(lhs, StaticDim) and isinstance(rhs, StaticDim):
            a, b = lhs.value, rhs.value
            if op == "add":
                return StaticDim(a + b)
            if op == "sub":
                return StaticDim(a - b)
            if op == "mul":
                return StaticDim(a * b)
            if op == "floordiv" and b != 0:
                return StaticDim(a // b)
            if op == "ceildiv" and b > 0:
                return StaticDim((a + b - 1) // b)
            if op == "min":
                return StaticDim(min(a, b))
            if op == "max":
                return StaticDim(max(a, b))

        # 2. 交换律规范序：符号/表达式在前，常量在后；同为符号时按字典序排列
        if op in _COMMUTATIVE_OPS:
            if isinstance(lhs, StaticDim) and not isinstance(rhs, StaticDim):
                lhs, rhs = rhs, lhs
            elif isinstance(lhs, SymbolicDim) and isinstance(rhs, SymbolicDim):
                if rhs.name < lhs.name:
                    lhs, rhs = rhs, lhs

        # 3. 单位元与零元消除
        if isinstance(rhs, StaticDim):
            b = rhs.value
            if op in ("add", "sub") and b == 0:
                return lhs
            if op == "mul" and b == 1:
                return lhs
            if op == "mul" and b == 0:
                return StaticDim(0)
            if op in ("floordiv", "ceildiv") and b == 1:
                return lhs

        # 4. 结合律常量合并：
        #    mul(mul(x, c1), c2) -> mul(x, c1 * c2)
        #    add(add(x, c1), c2) -> add(x, c1 + c2)
        #    并将常量因子统一推向最右侧：mul(mul(x, c1), y) -> mul(mul(x, y), c1)
        if op == "mul" and isinstance(lhs, AlgebraicDim) and lhs.op == "mul":
            if isinstance(lhs.rhs, StaticDim):
                if isinstance(rhs, StaticDim):
                    return cls.canonical("mul", lhs.lhs, StaticDim(lhs.rhs.value * rhs.value))
                return cls.canonical("mul", cls.canonical("mul", lhs.lhs, rhs), lhs.rhs)
        if op == "add" and isinstance(lhs, AlgebraicDim) and lhs.op == "add":
            if isinstance(lhs.rhs, StaticDim) and isinstance(rhs, StaticDim):
                return cls.canonical("add", lhs.lhs, StaticDim(lhs.rhs.value + rhs.value))

        # 5. 符号公因子消元：floordiv(mul(batch, 144), batch) -> 144
        if op == "floordiv":
            cancelled = _try_cancel_factor(lhs, rhs)
            if cancelled is not None:
                return cancelled

        return cls(op, lhs, rhs)

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        a = self.lhs.evaluate(bindings)
        b = self.rhs.evaluate(bindings)
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return a * b
        if self.op == "floordiv":
            return a // b
        if self.op == "ceildiv":
            return (a + b - 1) // b
        if self.op == "min":
            return min(a, b)
        if self.op == "max":
            return max(a, b)
        raise ValueError(f"Unknown dim op: {self.op}")

    def free_symbols(self) -> set[str]:
        return self.lhs.free_symbols() | self.rhs.free_symbols()

    def to_mlir(self) -> str:
        return f'#aether_sh.expr<"{self.op}", {self.lhs.to_mlir()}, {self.rhs.to_mlir()}>'

    def __str__(self) -> str:
        return f"{self.op}({self.lhs}, {self.rhs})"


DimLike = Union[int, str, Dim]


def broadcast_shapes(lhs: tuple[Dim, ...], rhs: tuple[Dim, ...]) -> tuple[Dim, ...]:
    """与 C++ ShapeAttr::broadcastShapes 语义一致的符号广播推导。"""
    out_rank = max(len(lhs), len(rhs))
    result: list[Dim] = []
    for i in range(out_rank):
        l_idx = len(lhs) - out_rank + i
        r_idx = len(rhs) - out_rank + i
        if l_idx < 0:
            result.append(rhs[r_idx])
            continue
        if r_idx < 0:
            result.append(lhs[l_idx])
            continue
        ld, rd = lhs[l_idx], rhs[r_idx]
        if ld == rd:
            result.append(ld)
        elif isinstance(ld, StaticDim) and ld.value == 1:
            result.append(rd)
        elif isinstance(rd, StaticDim) and rd.value == 1:
            result.append(ld)
        else:
            raise ValueError(f"Incompatible broadcast shapes: {lhs} vs {rhs}")
    return tuple(result)
