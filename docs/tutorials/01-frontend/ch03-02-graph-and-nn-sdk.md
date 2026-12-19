# 3.2 节：手把手构建 Modular 风格 Python SDK（`dtype` → `dim` → `types` → `Graph` → `ops` → `nn.Module`）

## 1. 这节课做什么

本节采用**严格从底向上的 6 步动手顺序**，带你从零敲出完整的 Layer 5 & Layer 6 Python 前端 SDK。每一步都只依赖前一步的产物（严格遵守单向依赖 DAG），每一步写完都有对应的原理、避坑点和可运行验证：

```text
Step 1: src/frontend/python/aether/dtype.py          (叶子：DType + 逻辑 DeviceRef)
   │
Step 2: src/frontend/python/aether/graph/dim.py      (镜像 L0 aether_sh：Static/Symbolic/Algebraic Dim + 符号广播)
   │
Step 3: src/frontend/python/aether/graph/types.py    (镜像 L1：TensorType / BufferType / ChainType / Weight)
   │
Step 4: src/frontend/python/aether/graph/graph.py    (构图上下文 Graph + ContextVar + 行号抓取 + 隐式 Chain 串联)
   │
Step 5: src/frontend/python/aether/graph/ops.py      (高层算子：全部优先发射 aether_r 复用统一合法化)
   │
Step 6: src/frontend/python/aether/nn/module.py      (Module / CompiledModel / Embedding / RMSNorm / Linear)
```

---

## Step 1：定义叶子类型 `src/frontend/python/aether/dtype.py`

> **为什么从这里开始？** `DType` 和 `DeviceRef` 是整个 SDK 的最底层叶子，不依赖任何 MLIR 或 PyTorch 模块，这样无论是 `graph`、`weights`、`target` 还是 `interpreter` 都可以安全导入它，绝不产生循环依赖。

新建文件 `src/frontend/python/aether/dtype.py`，完整写入以下代码：

```python
"""Leaf data types and logical device references (Layer 5 leaf, zero upward deps)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DType(str, Enum):
    """商业 AI 完整数值类型集合，字符串值与 MLIR 文本类型严格一一对应。"""

    f32 = "f32"
    f16 = "f16"
    bf16 = "bf16"
    fp8_e4m3fn = "fp8_e4m3fn"
    fp8_e5m2 = "fp8_e5m2"
    i64 = "i64"
    i32 = "i32"
    i8 = "i8"
    u8 = "u8"
    i4 = "i4"
    bool = "bool"

    @property
    def itemsize_bytes(self) -> float:
        """返回单元素字节数（注意 i4 为 0.5 字节，供虚拟芯片 Roofline 估算权重体积）。"""
        sizes = {
            DType.f32: 4.0,
            DType.f16: 2.0,
            DType.bf16: 2.0,
            DType.fp8_e4m3fn: 1.0,
            DType.fp8_e5m2: 1.0,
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
    """硬件无关的逻辑设备标识，直接对应 MLIR 属性 #aether.device<kind, id>。"""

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
```

---

## Step 2：实现符号维度代数 `src/frontend/python/aether/graph/dim.py`

> **难点与注意事项**：Python 侧的 `AlgebraicDim.canonical()` 必须与第 1.2 节 C++ `ExprDimAttr::getCanonical()` **保持 100% 相同的规范化规则**（常量折叠 + 交换律字典序排列 + 单位元/零元消除），否则 Python 侧判等为 `True` 的两个维度下沉到 C++ MLIR Verifier 时可能会报错！

新建文件 `src/frontend/python/aether/graph/dim.py`，完整写入以下代码：

```python
"""Symbolic dimension algebra mirroring Layer 0 `aether_sh`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

_COMMUTATIVE_OPS = frozenset({"add", "mul", "min", "max"})


class Dim:
    """StaticDim / SymbolicDim / AlgebraicDim 的统一基类，支持 +, -, *, // 自然运算。"""

    @staticmethod
    def of(value: DimLike) -> Dim:
        if isinstance(value, Dim):
            return value
        # 【细节坑点】Python 里 bool 是 int 的子类 (isinstance(True, int) == True)！
        # 必须显式排除 bool，防止误把 True 转成 StaticDim(1)。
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
        """与 C++ ExprDimAttr::getCanonical 保持完全一致的三阶段化简规则。"""
        # 阶段 1：常量折叠
        if isinstance(lhs, StaticDim) and isinstance(rhs, StaticDim):
            a, b = lhs.value, rhs.value
            if op == "add": return StaticDim(a + b)
            if op == "sub": return StaticDim(a - b)
            if op == "mul": return StaticDim(a * b)
            if op == "floordiv" and b != 0: return StaticDim(a // b)
            if op == "ceildiv" and b > 0: return StaticDim((a + b - 1) // b)
            if op == "min": return StaticDim(min(a, b))
            if op == "max": return StaticDim(max(a, b))

        # 阶段 2：交换律规范序（符号在前、常量在后；双符号按字典序）
        if op in _COMMUTATIVE_OPS:
            if isinstance(lhs, StaticDim) and not isinstance(rhs, StaticDim):
                lhs, rhs = rhs, lhs
            elif isinstance(lhs, SymbolicDim) and isinstance(rhs, SymbolicDim):
                if rhs.name < lhs.name:
                    lhs, rhs = rhs, lhs

        # 阶段 3：单位元与零元消除
        if isinstance(rhs, StaticDim):
            b = rhs.value
            if op in ("add", "sub") and b == 0: return lhs
            if op == "mul" and b == 1: return lhs
            if op == "mul" and b == 0: return StaticDim(0)
            if op in ("floordiv", "ceildiv") and b == 1: return lhs

        return cls(op, lhs, rhs)

    def evaluate(self, bindings: Mapping[str, int]) -> int:
        a, b = self.lhs.evaluate(bindings), self.rhs.evaluate(bindings)
        if self.op == "add": return a + b
        if self.op == "sub": return a - b
        if self.op == "mul": return a * b
        if self.op == "floordiv": return a // b
        if self.op == "ceildiv": return (a + b - 1) // b
        if self.op == "min": return min(a, b)
        if self.op == "max": return max(a, b)
        raise ValueError(f"Unknown dim op: {self.op}")

    def free_symbols(self) -> set[str]:
        return self.lhs.free_symbols() | self.rhs.free_symbols()

    def to_mlir(self) -> str:
        return f'#aether_sh.expr<"{self.op}", {self.lhs.to_mlir()}, {self.rhs.to_mlir()}>'

    def __str__(self) -> str:
        return f"{self.op}({self.lhs}, {self.rhs})"


DimLike = Union[int, str, Dim]


def broadcast_shapes(lhs: tuple[Dim, ...], rhs: tuple[Dim, ...]) -> tuple[Dim, ...]:
    """与 C++ ShapeAttr::broadcastShapes 完全一致的右对齐符号广播推导。"""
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
```

---

## Step 3：实现类型描述符与图权分离 `Weight`（`src/frontend/python/aether/graph/types.py`）

新建文件 `src/frontend/python/aether/graph/types.py`：

```python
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
    """不可变张量类型；metadata 不参与 hash/compare，预留给未来未知 NPU 后端附加注解。"""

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
    """可变内存缓冲区类型（用于 LLM KV Cache 原地更新）。"""

    dtype: DType
    shape: tuple[Dim, ...]
    device: DeviceRef = field(default_factory=DeviceRef.NPU)

    def __init__(self, dtype: DType, shape: Sequence[DimLike], device: DeviceRef | None = None):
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
    """外部权重声明描述符：构图时只写名字和形状，绝不把几十 GB 权重塞进 IR！"""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    device: DeviceRef = field(default_factory=DeviceRef.NPU)

    def tensor_type(self) -> TensorType:
        return TensorType(self.dtype, self.shape, device=self.device)
```

---

## Step 4：实现构图上下文 `Graph` 与隐式 Chain 串联（`src/frontend/python/aether/graph/graph.py`）

> **三大核心设计点**：
> 1. 用 `ContextVar("CURRENT_GRAPH")` 替代全局变量，支持多线程/异步并发构图；
> 2. `self.sym_params = sorted(sym_set)` 强制字典序排序，彻底防止 Python `PYTHONHASHSEED` 击穿 SHA-256 编译缓存；
> 3. `emit_op(..., has_side_effect=True)` 自动把 `self._current_chain` 串入算子操作数末尾并用新返回的 `ChainValue` 覆盖，让用户代码零负担但 IR 副作用序 100% 严密。

完整代码见 `src/frontend/python/aether/graph/graph.py`：

```python
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import inspect
from typing import Any, Sequence

from aether.graph.ir import GraphModuleIR, OpRecord, TypeLike
from aether.graph.types import BufferType, ChainType, TensorType, Weight

CURRENT_GRAPH: ContextVar[Graph] = ContextVar("CURRENT_GRAPH")


@dataclass
class Value:
    name: str
    type: TypeLike
    graph: Graph


class TensorValue(Value):
    type: TensorType

    def __add__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.add(self, other)

    def __mul__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.mul(self, other)

    def __matmul__(self, other: TensorValue) -> TensorValue:
        from aether.graph import ops
        return ops.matmul(self, other)


class BufferValue(Value):
    type: BufferType


class ChainValue(Value):
    type: ChainType


def capture_user_loc() -> tuple[str, int]:
    """回溯调用栈，跳过 aether 内部模块帧，抓取第一帧用户源码文件与行号。"""
    for frame in inspect.stack()[2:]:
        norm = frame.filename.replace("\\", "/")
        if "/src/frontend/python/aether/" not in norm and not norm.endswith("/aether/graph/ops.py"):
            return frame.filename, frame.lineno
    return "<unknown>", 0


class Graph:
    """Modular 风格显式构图上下文。"""

    def __init__(self, name: str, input_types: Sequence[TensorType | BufferType]):
        self.name = name
        self._val_counter = 0
        self._token = None
        self._ops: list[OpRecord] = []
        self._external_weights: dict[str, TensorType] = {}

        sym_set: set[str] = set()
        for t in input_types:
            sym_set |= t.free_symbols()
        self.sym_params = sorted(sym_set)  # 必须排序，保证跨进程确定性！

        self.arg_names: list[str] = []
        self.arg_types: list[TypeLike] = []
        self.inputs: list[Value] = []

        for idx, ty in enumerate(input_types):
            arg_name = f"%arg{idx}"
            self.arg_names.append(arg_name)
            self.arg_types.append(ty)
            if isinstance(ty, TensorType):
                self.inputs.append(TensorValue(arg_name, ty, self))
            else:
                self.inputs.append(BufferValue(arg_name, ty, self))

        # 入口自动注入一条 !aether.chain 令牌
        self.arg_names.append("%in_chain")
        self.arg_types.append(ChainType())
        self._current_chain = ChainValue("%in_chain", ChainType(), self)
        self._outputs: list[Value] = []

    def __enter__(self) -> Graph:
        self._token = CURRENT_GRAPH.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            CURRENT_GRAPH.reset(self._token)
            self._token = None

    @staticmethod
    def current() -> Graph:
        return CURRENT_GRAPH.get()

    def _next_ssa(self, prefix: str = "v") -> str:
        self._val_counter += 1
        return f"%{prefix}{self._val_counter}"

    def add_weight(self, weight: Weight) -> TensorValue:
        ty = weight.tensor_type()
        self._external_weights[weight.name] = ty
        res_name = self._next_ssa("w")
        self._ops.append(
            OpRecord(
                name="aether.constant.external",
                operands=[],
                operand_types=[],
                results=[res_name],
                result_types=[ty],
                attrs={"weight_name": weight.name},
                loc=capture_user_loc(),
            )
        )
        return TensorValue(res_name, ty, self)

    def emit_op(
        self,
        name: str,
        operands: Sequence[Value],
        result_types: Sequence[TypeLike],
        attrs: dict[str, Any] | None = None,
        has_side_effect: bool = False,
    ) -> list[Value]:
        op_operands = list(operands)
        op_res_types = list(result_types)
        if has_side_effect:
            op_operands.append(self._current_chain)
            op_res_types.append(ChainType())

        res_names = [
            self._next_ssa("ch" if isinstance(rt, ChainType) else "v")
            for rt in op_res_types
        ]
        self._ops.append(
            OpRecord(
                name=name,
                operands=[v.name for v in op_operands],
                operand_types=[v.type for v in op_operands],
                results=res_names,
                result_types=op_res_types,
                attrs=dict(attrs) if attrs else {},
                loc=capture_user_loc(),
            )
        )

        wrapped: list[Value] = []
        for rname, rty in zip(res_names, op_res_types):
            if isinstance(rty, TensorType):
                wrapped.append(TensorValue(rname, rty, self))
            elif isinstance(rty, BufferType):
                wrapped.append(BufferValue(rname, rty, self))
            else:
                wrapped.append(ChainValue(rname, rty, self))

        if has_side_effect:
            self._current_chain = wrapped[-1]  # type: ignore[assignment]
            return wrapped[:-1]
        return wrapped

    def output(self, *values: Value) -> None:
        self._outputs = list(values)

    def build_ir(self, run_pipeline: bool = True) -> GraphModuleIR:
        out_vals = list(self._outputs) + [self._current_chain]
        ir = GraphModuleIR(
            name=self.name,
            sym_params=self.sym_params,
            arg_names=self.arg_names,
            arg_types=self.arg_types,
            ops=list(self._ops),
            output_names=[v.name for v in out_vals],
            output_types=[v.type for v in out_vals],
            external_weights=dict(self._external_weights),
            is_legalized=False,
        )
        return ir.run_frontend_pipeline() if run_pipeline else ir
```

---

## Step 5：实现高层算子库 `src/frontend/python/aether/graph/ops.py`

> **设计要点**：凡是可能出现隐式广播、负轴、`-1` 推导维的算子（`add`/`mul`/`matmul`/`reshape`/`transpose`），全部发射 **`aether_r.*`**，交由统一的前端流水线 `LegalizeRelaxedOps` 展开；其余无歧义算子直接发射 **`aether.*`**。

完整写入 `src/frontend/python/aether/graph/ops.py`：

```python
from __future__ import annotations

from typing import Any, Mapping, Sequence

from aether.graph.dim import Dim, DimLike, broadcast_shapes
from aether.graph.graph import BufferValue, Graph, TensorValue, Value
from aether.graph.types import TensorType, Weight


def constant_external(weight: Weight) -> TensorValue:
    return Graph.current().add_weight(weight)


def add(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.add", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def mul(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    out_shape = broadcast_shapes(lhs.type.shape, rhs.type.shape)
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.mul", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def silu(x: TensorValue) -> TensorValue:
    return Graph.current().emit_op("aether.silu", [x], [x.type])[0]  # type: ignore[return-value]


def matmul(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    if lhs.type.rank < 2 or rhs.type.rank < 2:
        raise ValueError("matmul requires rank >= 2 tensors")
    if lhs.type.shape[-1] != rhs.type.shape[-2]:
        raise ValueError(
            f"matmul contraction dim mismatch: {lhs.type.shape[-1]} vs {rhs.type.shape[-2]}"
        )
    batch = broadcast_shapes(lhs.type.shape[:-2], rhs.type.shape[:-2])
    out_shape = batch + (lhs.type.shape[-2], rhs.type.shape[-1])
    out_ty = TensorType(lhs.type.dtype, out_shape, device=lhs.type.device)
    return Graph.current().emit_op("aether_r.matmul", [lhs, rhs], [out_ty])[0]  # type: ignore[return-value]


def rms_norm(x: TensorValue, weight: TensorValue, eps: float = 1e-6) -> TensorValue:
    return Graph.current().emit_op(
        "aether.rms_norm", [x, weight], [x.type], attrs={"eps": float(eps)}
    )[0]  # type: ignore[return-value]


def softmax(x: TensorValue, axis: int = -1) -> TensorValue:
    norm_axis = axis + x.type.rank if axis < 0 else axis
    return Graph.current().emit_op(
        "aether.softmax", [x], [x.type], attrs={"axis": norm_axis}
    )[0]  # type: ignore[return-value]


def embedding(indices: TensorValue, table: TensorValue) -> TensorValue:
    out_shape = indices.type.shape + (table.type.shape[-1],)
    out_ty = TensorType(table.type.dtype, out_shape, device=table.type.device)
    return Graph.current().emit_op("aether.embedding", [indices, table], [out_ty])[0]  # type: ignore[return-value]


def reshape(x: TensorValue, shape: Sequence[DimLike]) -> TensorValue:
    dims = tuple(Dim.of(d) for d in shape)
    out_ty = TensorType(x.type.dtype, dims, device=x.type.device)
    return Graph.current().emit_op("aether_r.reshape", [x], [out_ty])[0]  # type: ignore[return-value]


def transpose(x: TensorValue, perm: Sequence[int]) -> TensorValue:
    norm_perm = [a + x.type.rank if a < 0 else a for a in perm]
    out_shape = tuple(x.type.shape[p] for p in norm_perm)
    out_ty = TensorType(x.type.dtype, out_shape, device=x.type.device)
    return Graph.current().emit_op(
        "aether_r.transpose", [x], [out_ty], attrs={"perm": list(perm)}
    )[0]  # type: ignore[return-value]


def custom(
    symbol: str,
    values: Sequence[Value],
    out_types: Sequence[TensorType],
    parameters: Mapping[str, Any] | None = None,
    has_side_effect: bool = False,
) -> list[TensorValue]:
    res = Graph.current().emit_op(
        "aether.custom",
        values,
        out_types,
        attrs={"symbol": symbol, "parameters": dict(parameters) if parameters else {}},
        has_side_effect=has_side_effect,
    )
    return [v for v in res]  # type: ignore[return-value]
```

---

## Step 6：封装面向对象模块层 `src/frontend/python/aether/nn/module.py`

新建文件 `src/frontend/python/aether/nn/module.py`，让算法工程师用熟悉的 PyTorch 风格定义网络并一键 `.compile(...)`：

```python
from __future__ import annotations

from typing import Any

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, Graph, GraphModuleIR, TensorType, TensorValue, Weight, ops


class CompiledModel:
    """前端编译产物封装：只允许持有已通过合法化与契约门禁的 Layer 1 IR。"""

    def __init__(self, ir: GraphModuleIR):
        if not ir.is_legalized:
            raise ValueError("CompiledModel must hold a legalized Layer 1 aether IR")
        self.ir = ir

    def dump_ir(self) -> str:
        return self.ir.dump_mlir()

    def content_digest(self) -> str:
        return self.ir.content_digest()

    def load_interpreter(self, weights: dict[str, Any]):
        from aether.interpreter import AetherInterpreter
        return AetherInterpreter(self.ir, weights=weights)


class Module:
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def compile(self, *input_types: TensorType | BufferType, name: str | None = None) -> CompiledModel:
        graph_name = name or self.__class__.__name__.lower()
        with Graph(graph_name, list(input_types)) as g:
            out = self.forward(*g.inputs)
            if isinstance(out, (tuple, list)):
                g.output(*out)
            else:
                g.output(out)
        return CompiledModel(g.build_ir(run_pipeline=True))


class Embedding(Module):
    def __init__(self, vocab_size: int, hidden_size: int, weight_name: str,
                 dtype: DType = DType.f32, device: DeviceRef | None = None):
        self.weight = Weight(weight_name, dtype, (vocab_size, hidden_size), device=device or DeviceRef.NPU(0))

    def forward(self, input_ids: TensorValue) -> TensorValue:
        return ops.embedding(input_ids, ops.constant_external(self.weight))


class RMSNorm(Module):
    def __init__(self, hidden_size: int, weight_name: str, eps: float = 1e-6,
                 dtype: DType = DType.f32, device: DeviceRef | None = None):
        self.eps = eps
        self.weight = Weight(weight_name, dtype, (hidden_size,), device=device or DeviceRef.NPU(0))

    def forward(self, x: TensorValue) -> TensorValue:
        return ops.rms_norm(x, ops.constant_external(self.weight), eps=self.eps)


class Linear(Module):
    """线性层：Aether 约定权重形状为 [in_features, out_features]（HF SafeTensors 在加载时自动转置）。"""

    def __init__(self, in_features: int, out_features: int, weight_name: str,
                 bias_name: str | None = None, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.weight = Weight(weight_name, dtype, (in_features, out_features), device=dev)
        self.bias = Weight(bias_name, dtype, (out_features,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        y = ops.matmul(x, ops.constant_external(self.weight))
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y
```

---

## 本节总验证命令（Checkpoint）

```bash
PYTHONPATH=python python3 -m pytest -v tests/python/test_frontend_end_to_end.py \
  -k "symbolic_dim or broadcast_shapes or legalize or cross_device"
```
