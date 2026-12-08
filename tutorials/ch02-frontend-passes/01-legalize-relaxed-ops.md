# 2.1 节：`LegalizeRelaxedOps`（`aether_r → aether` 四大降级模式分函数精讲）

## 1. 这节课做什么

实现把宽松前端方言 `aether_r` 彻底消除为强类型 `aether` 方言的 `LegalizeRelaxedOpsPass`。本 Pass 成功后，IR 中**绝不残留任何 `aether_r.*` 算子**，下游 Pass、解释器与未来 NPU 后端从此只需面对干净正交的 Layer 1 契约。

```text
aether_r.add(%x: [batch, seq, 256], %bias: [256])
  ──▶ LegalizeBinaryBroadcastPattern
  ──▶ %b = aether.broadcast_to %bias : [256] -> [batch, seq, 256]
      %y = aether.add %x, %b         : [batch, seq, 256]
```

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `compiler/include/aether/Transforms/Passes.td` | TableGen 声明 `LegalizeRelaxedOps` 与 `ValidateDevices` 两个 Pass。 |
| `compiler/lib/Transforms/LegalizeRelaxedOps.cpp` | 实现 4 个 `OpRewritePattern` 与 `LegalizeRelaxedOpsPass::runOnOperation()`。 |
| `tests/mlir/legalize_broadcast_add.mlir` | `FileCheck` 验证广播加法展开。 |
| `tests/mlir/legalize_reshape_transpose.mlir` | `FileCheck` 验证 `-1` Reshape 消元与负轴 Transpose 归一化。 |

## 3. 分函数深度精讲（`LegalizeRelaxedOps.cpp`）

### 3.1 `LegalizeBinaryBroadcastPattern<RelaxedOp, StrictOp>::matchAndRewrite()`
- **模板设计**：用 C++ 模板统一承接 `aether_r.add → aether.add` 与 `aether_r.mul → aether.mul`，新增二元算子（`sub`/`div`/`max` 等）只需在 `patterns.add<...>()` 里加一行。
- **执行步骤**：
  1. 调用 `sh::ShapeAttr::broadcastShapes(lhsTy.getShape(), rhsTy.getShape())` 计算公共符号广播形状；不兼容时通过 `op.emitOpError(...)` 返回带源码行号的错误；
  2. 仅当 `lhsTy.getShape() != *bcastShape`（或 `rhs` 不等）时，才插入 `aether.broadcast_to`——**避免插入多余的无操作广播**；
  3. 用 `rewriter.replaceOpWithNewOp<StrictOp>(op, lhs, rhs)` 原地替换，保持 SSA Def-Use 链完整。

### 3.2 `LegalizeMatmulPattern::matchAndRewrite()`
- **职责**：处理批量矩阵乘中左侧 `[batch, seq, hidden]` 与右侧 2D 权重 `[hidden, out]` 的批量维对齐。
- **执行步骤**：
  1. 拆分左右操作数的批量前缀 `lBatch = lDims[:-2]`、`rBatch = rDims[:-2]`；
  2. 调用 `broadcastShapes(lBatch, rBatch)` 得到统一批量形状 `bcastBatch`；
  3. 若 `lhs` 或 `rhs` 批量前缀与 `bcastBatch` 不同，分别插入 `aether.broadcast_to` 补齐批量维，再替换为严格 `aether.matmul`。

### 3.3 `LegalizeReshapePattern::matchAndRewrite()`
- **职责**：彻底消除目标形状中的 `-1` 占位维。
- **执行步骤**：
  1. 遍历输出 `ShapeAttr`，定位唯一的 `ConstDimAttr(-1)`（若出现多个 `-1` 立即报错），同时用 `ExprDimAttr::getCanonical(..., "mul", ...)` 累乘其余已知维度得到 `knownProd`；
  2. 调用 `inTy.getShape().getNumElementsExpr()` 拿到输入总元素数符号表达式 `totalElems`；
  3. 计算 `outDims[inferIdx] = ExprDimAttr::getCanonical(ctx, "floordiv", totalElems, knownProd)`——例如输入 `[2, 8]`、目标 `[2, -1, 2]` 时直接常量折叠出 `#aether_sh.const<4>`；
  4. 替换为严格 `aether.reshape`。

### 3.4 `LegalizeTransposePattern::matchAndRewrite()`
- **职责**：把形如 `perm = [0, -1, 1]` 的负轴索引归一化为 `[0, 2, 1]`，同时做越界检查，再降级为 `aether.transpose`。

### 3.5 `LegalizeRelaxedOpsPass::runOnOperation()`
- **关键架构保障**：使用 MLIR `DialectConversion` 框架显式声明：
  - `target.addLegalDialect<AetherDialect, sh::AetherSHDialect>()`
  - `target.addIllegalDialect<r::AetherRDialect>()`
- **为什么用 `applyPartialConversion` 而不是普通 `applyPatternsGreedily`？**
  - 普通贪心重写若漏掉某个 `aether_r` 算子会静默通过；而 `DialectConversion` 配合 `addIllegalDialect<AetherRDialect>()` 会在任何 `aether_r` 算子未能合法化时**强制触发 `signalPassFailure()`**，从根源上杜绝非法 IR 泄漏到 Layer 1 契约层！

## 4. 验证步骤（安装 `libmlir-19-dev` 并编译后执行）

```bash
./build/compiler/tools/aether-opt/aether-opt tests/mlir/legalize_broadcast_add.mlir --aether-frontend-pipeline | FileCheck-19 tests/mlir/legalize_broadcast_add.mlir
./build/compiler/tools/aether-opt/aether-opt tests/mlir/legalize_reshape_transpose.mlir --aether-frontend-pipeline | FileCheck-19 tests/mlir/legalize_reshape_transpose.mlir
```
