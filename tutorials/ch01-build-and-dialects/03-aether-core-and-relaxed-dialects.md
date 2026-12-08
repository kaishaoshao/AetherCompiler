# 1.3 节：Layer 1 `aether` 核心强类型方言与 Layer 2 `aether_r` 宽松方言（分函数精讲）

## 1. 这节课做什么

实现 Aether 前端最核心的双层 IR：
- **Layer 1 `aether`**：前后端唯一稳定契约层，提供 `TensorType`、`BufferType`、`ChainType`、`OpaqueType` 以及 ~18 个 Phase 1 强校验原子/LLM 核心算子。
- **Layer 2 `aether_r`**：面向前端与导入器的宽松接收层，允许隐式广播、负轴和 `-1` Reshape。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `compiler/include/aether/Dialect/Aether/AetherTypes.td` | 定义 `DeviceRefAttr`、`TensorType`、`BufferType`、`ChainType`、`OpaqueType`。 |
| `compiler/include/aether/Dialect/Aether/AetherOps.td` | 定义 `aether.graph`、`constant.external`、`add`/`mul`/`silu`/`matmul`/`rms_norm`/`softmax`/`buffer.slice_store`/`custom` 等严格算子。 |
| `compiler/lib/Dialect/Aether/AetherDialect.cpp` | 实现方言注册与 6 个强契约 `verify()` 函数。 |
| `compiler/include/aether/Dialect/AetherR/AetherROps.td` | 定义 `aether_r.add`/`mul`/`matmul`/`reshape`/`transpose` 宽松算子。 |

## 3. 分函数深度精讲（`AetherDialect.cpp`）

### 3.1 `AetherDialect::initialize()`
一次性向 MLIRContext 注册本方言的 `Attributes`（`DeviceRefAttr`）、`Types`（4 个核心类型）与 `Operations`（全部强类型算子）。

### 3.2 `CastOp::verify()`
- **校验不变量**：
  1. `inTy.getShape() == outTy.getShape()`：禁止 `cast` 顺带改变形状；
  2. `inTy.getDevice() == outTy.getDevice()`：禁止隐式跨设备拷贝，跨设备必须先显式插入 `aether.transfer`。

### 3.3 `MatmulOp::verify()`
- **逐段检查逻辑**：
  1. **设备一致性**：`lhs`、`rhs`、`result` 必须位于同一 `DeviceRefAttr`；
  2. **最小 Rank 检查**：要求 `lhs` 与 `rhs` 至少 2D（1D 向量乘矩阵属于多态语法糖，必须先走 `aether_r.matmul` 补维）；
  3. **符号级缩并维校验**：直接比较 `lDims[rank - 1] != rDims[rank - 2]`。哪怕 `K` 是符号维 `#aether_sh.sym<"hidden">`，也能在构图期 O(1) 捕获维度错配！
  4. **输出 `(M, N)` 校验**：确认结果最后两维分别等于 `lhs` 倒数第 2 维和 `rhs` 倒数第 1 维。

### 3.4 `RMSNormOp::verify()`
- 校验三件事：`inTy == resTy`（输出形状/精度/设备完全不变）、`weight` 必须是 1D、且 `weight.shape[0] == input.shape[-1]`（保证归一化轴与权重长度严格一致）。

### 3.5 `SoftmaxOp::verify()`
- 强制要求 `0 <= axis < rank`。负轴（如 `axis = -1`）必须在前端构造或 `aether_r` 阶段归一化，保证下游中后端永远不需要重复写 `axis < 0 ? axis + rank : axis`。

### 3.6 `ReshapeOp::verify()`
- 遍历输出 `ShapeAttr` 的每个维度，若发现任何负数 `ConstDimAttr`（尤其是 `-1`），立即报错拒绝。所有 `-1` 推导都必须在 `LegalizeRelaxedOps` 阶段用 `aether_sh` 求解完毕。

### 3.7 `TransposeOp::verify()`
- 校验 `perm.size() == rank`，并用 `SmallVector<bool> seen(rank, false)` 验证 `perm` 是 `[0, rank)` 的合法无重复排列（禁止负轴或越界轴）。

## 4. 关键设计对比：为什么 `aether.add` 不需要手写 `verify()`？

在 `AetherOps.td` 中，我们给 `Aether_AddOp` 和 `Aether_MulOp` 挂上了 MLIR 内置 Trait **`SameOperandsAndResultType`**：
- 该 Trait 会自动校验 `lhs.type == rhs.type == result.type`——由于 `TensorType` 同时封装了 `ShapeAttr`、`elementType`、`DeviceRefAttr` 和 `metadata`，这一个 Trait 一次性锁死了**形状严格相等（无广播）+ 精度一致 + 同设备**三大不变量！
