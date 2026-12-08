# 1.2 节：Layer 0 `aether_sh` 符号维度方言与规范化求解（分函数精讲）

## 1. 这节课做什么

实现不依赖任何外部方言的 Layer 0 符号形状系统 `aether_sh`，让编译器用 `#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<256>]>` 替代 MLIR 内置张量缺乏名字信息的 `?`（`kDynamic`），从而在编译期实现 **$O(1)$ 符号形状相等判定**与**静态广播推导**。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `compiler/include/aether/Dialect/AetherSH/AetherSHAttrs.td` | 声明 `aether_sh` 方言及 4 个属性：`ConstDimAttr`、`SymDimAttr`、`ExprDimAttr`、`ShapeAttr`。 |
| `compiler/include/aether/Dialect/AetherSH/AetherSHDialect.h` | 引入 TableGen 自动生成的声明，供上层 `Aether` 与 `AetherR` 方言包含。 |
| `compiler/lib/Dialect/AetherSH/AetherSHDialect.cpp` | 实现方言注册、构造期表达式规范化、广播推导与总元素数符号乘积。 |

## 3. 分函数深度精讲（`AetherSHDialect.cpp`）

### 函数 1：`AetherSHDialect::initialize()`

```cpp
void AetherSHDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"
      >();
}
```

- **职责**：在 `MLIRContext` 加载 `aether_sh` 时注册全部 4 个自定义属性存储结构与解析/打印器。
- **关键点**：因 `.td` 中启用了 `useDefaultAttributePrinterParser = 1`，MLIR 自动根据 `assemblyFormat` 生成 `#aether_sh.const<...>`、`#aether_sh.sym<...>`、`#aether_sh.shape<[...]> ` 的解析与打印逻辑，零手写样板代码。

---

### 函数 2：`ExprDimAttr::getCanonical(MLIRContext *ctx, StringRef kind, Attribute lhs, Attribute rhs)`

- **输入**：运算名 `kind`（`add`/`sub`/`mul`/`floordiv`/`ceildiv`/`mod`/`min`/`max`）及左右维度属性 `lhs`、`rhs`。
- **输出**：规范化后的 `mlir::Attribute`（可能是折叠后的 `ConstDimAttr`、化简后的 `SymDimAttr` 或唯一化后的 `ExprDimAttr`）。
- **内部 3 步化简流水线**：
  1. **常量折叠**：若 `lhs` 与 `rhs` 同为 `ConstDimAttr`，编译期直接求整数结果并返回 `ConstDimAttr`（注意除零保护 `b != 0` / `b > 0`）。
  2. **交换律规范序（Canonical Ordering）**：对 `isCommutativeOp(kind)`（`add`/`mul`/`min`/`max`），强制把**符号放左、常量放右**；若两侧都是 `SymDimAttr`，按字典序 `sRhs.getName() < sLhs.getName()` 排序。
     - **核心收益**：`add(seq, batch)` 与 `add(batch, seq)` 会构造出**同一份 `ExprDimAttr` 指针**！
  3. **单位元与零元消除**：消除 `add(x, 0) → x`、`mul(x, 1) → x`、`mul(x, 0) → 0`、`floordiv(x, 1) → x`。

---

### 函数 3：`ShapeAttr::isStatic()`

- **职责**：判定形状所有维度是否均为非负 `ConstDimAttr`。
- **用途**：供未来后端判断是否可以直接走纯静态规划快路径，也供 `aether.reshape` 区分静态重塑与符号重塑。

---

### 函数 4：`ShapeAttr::broadcastShapes(ShapeAttr lhs, ShapeAttr rhs)`

- **输入**：两个可能包含符号维度的 `ShapeAttr`。
- **输出**：`mlir::FailureOr<ShapeAttr>`——推导成功返回广播后的目标形状，静态冲突返回 `failure()`。
- **逐行算法拆解**：
  1. 取 `outRank = std::max(lDims.size(), rDims.size())`，**从最内维（右对齐）向左遍历**。
  2. 若某一侧已越界（Rank 较小），直接取另一侧维度。
  3. 两侧均有维度 `ld`、`rd` 时：
     - **快速路径 `if (ld == rd)`**：利用 MLIR Attribute Uniquing，静态相同（如 `256 == 256`）与符号相同（如 `sym<"batch"> == sym<"batch">`）都在 **$O(1)$ 一次指针比较** 内通过！
     - **单侧为 1**：若 `ld == 1` 取 `rd`，若 `rd == 1` 取 `ld`。
     - **不兼容**：返回 `failure()`，由调用方 `LegalizeRelaxedOps` 报出带 Python 行号的明确编译错误。

---

### 函数 5：`ShapeAttr::getNumElementsExpr()`

- **职责**：将形状中所有维度依次用 `ExprDimAttr::getCanonical(ctx, "mul", acc, d)` 连乘，返回总元素数的符号表达式。
- **用途**：直接服务于第 2.1 节的 `LegalizeReshapePattern`——把 `aether_r.reshape` 中的 `-1` 维度精确求解为 `floordiv(totalElems, knownProd)`。

## 4. 对应 Python 镜像验证

Python 侧 `python/aether/graph/dim.py` 镜像了完全一致的规范化与广播规则，可立即验证：

```bash
PYTHONPATH=python pytest -q tests/python/test_frontend_end_to_end.py -k "symbolic_dim or broadcast_shapes"
```
