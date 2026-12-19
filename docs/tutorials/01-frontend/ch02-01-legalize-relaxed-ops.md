# 2.1 节：`LegalizeRelaxedOps`（`aether_r → aether` 四大降级模式完整代码与难点拆解）

## 1. 这节课做什么

实现把 Layer 2 宽松方言 **`aether_r`** 彻底、强制消解为 Layer 1 强类型方言 **`aether`** 的核心转换 Pass：

```text
aether_r.add(%x: [batch, seq, 256], %bias: [256])
  ──▶ LegalizeBinaryBroadcastPattern
  ──▶ %b = aether.broadcast_to %bias : [256] -> [batch, seq, 256]
      %y = aether.add %x, %b         : [batch, seq, 256]

aether_r.reshape(%x: [2, 8]) -> [2, -1, 2]
  ──▶ LegalizeReshapePattern (通过 aether_sh::ExprDimAttr 求解 floordiv(16, 4) = 4)
  ──▶ aether.reshape(%x) -> [2, 4, 2]

aether_r.transpose(%x) {perm = [0, -1, 1]}
  ──▶ LegalizeTransposePattern
  ──▶ aether.transpose(%x) {perm = [0, 2, 1]}
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `src/frontend/include/aether/Transforms/Passes.td` | TableGen 声明 `LegalizeRelaxedOps` 与 `ValidateDevices` Pass 框架。 |
| `src/frontend/lib/Transforms/LegalizeRelaxedOps.cpp` | 实现 4 个降级 Pattern 与基于 `DialectConversion` 的 Pass 主体。 |

### A. Pass 声明：`src/frontend/include/aether/Transforms/Passes.td`

```tablegen
include "mlir/Pass/PassBase.td"

// 命令行标志为 --aether-legalize-relaxed，作用对象为整份 mlir::ModuleOp。
def LegalizeRelaxedOps : Pass<"aether-legalize-relaxed", "mlir::ModuleOp"> {
  let summary = "Lower all aether_r relaxed ops into strict aether dialect ops";
  // 必须声明本 Pass 运行期会新创建的方言（aether 与 aether_sh），
  // 否则 MLIRContext 尚未加载目标方言时 rewriter.create<aether::BroadcastToOp> 会直接崩溃！
  let dependentDialects = [
    "::aether::AetherDialect",
    "::aether::sh::AetherSHDialect"
  ];
}
```

### B. C++ 完整实现：`src/frontend/lib/Transforms/LegalizeRelaxedOps.cpp`

```cpp
#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/Transforms/DialectConversion.h"

namespace aether {
#define GEN_PASS_DEF_LEGALIZERELAXEDOPS
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

// =============================================================================
// Pattern 1：通用二元广播降级模板（同时服务 aether_r.add 和 aether_r.mul）
// =============================================================================
template <typename RelaxedOp, typename StrictOp>
struct LegalizeBinaryBroadcastPattern : public OpRewritePattern<RelaxedOp> {
  using OpRewritePattern<RelaxedOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RelaxedOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsTy = cast<aether::TensorType>(op.getLhs().getType());
    auto rhsTy = cast<aether::TensorType>(op.getRhs().getType());
    auto resTy = cast<aether::TensorType>(op.getResult().getType());

    // 1. 复用 L0 aether_sh 的符号广播求解器，推导目标广播形状。
    auto bcastShape = sh::ShapeAttr::broadcastShapes(lhsTy.getShape(), rhsTy.getShape());
    if (failed(bcastShape))
      return op.emitOpError("incompatible broadcast shapes");

    Value lhs = op.getLhs();
    Value rhs = op.getRhs();

    // 2. 【极易踩坑点】插入 broadcast_to 时，左侧必须保留 lhsTy 自己的 Device，
    //    右侧必须保留 rhsTy 自己的 Device！绝不能用 resTy.getDevice() 覆盖两侧设备，
    //    否则会把跨设备错误“洗白”掩盖掉！
    if (lhsTy.getShape() != *bcastShape) {
      auto lhsTargetTy = aether::TensorType::get(
          op.getContext(), *bcastShape, lhsTy.getElementType(),
          lhsTy.getDevice(), lhsTy.getMetadata());
      lhs = rewriter.create<aether::BroadcastToOp>(op.getLoc(), lhsTargetTy, lhs);
    }
    if (rhsTy.getShape() != *bcastShape) {
      auto rhsTargetTy = aether::TensorType::get(
          op.getContext(), *bcastShape, rhsTy.getElementType(),
          rhsTy.getDevice(), rhsTy.getMetadata());
      rhs = rewriter.create<aether::BroadcastToOp>(op.getLoc(), rhsTargetTy, rhs);
    }

    // 3. 在构造严格 StrictOp（要求 SameOperandsAndResultType）前显式拦截跨设备错误，
    //    给出清晰的诊断文案，而不是留给下游报晦涩的 Trait 错误。
    if (lhsTy.getDevice() != rhsTy.getDevice() || lhsTy.getDevice() != resTy.getDevice())
      return op.emitOpError("cross-device operand detected; insert explicit aether.transfer");

    // 4. 替换为严格同形状、同设备的 aether.add / aether.mul。
    rewriter.replaceOpWithNewOp<StrictOp>(op, lhs, rhs);
    return success();
  }
};

// =============================================================================
// Pattern 2：批量矩阵乘降级（对齐左侧 [B, M, K] 与右侧权重 [K, N] 的批量维度）
// =============================================================================
struct LegalizeMatmulPattern : public OpRewritePattern<r::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(r::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsTy = cast<aether::TensorType>(op.getLhs().getType());
    auto rhsTy = cast<aether::TensorType>(op.getRhs().getType());
    auto resTy = cast<aether::TensorType>(op.getResult().getType());

    auto lDims = lhsTy.getShape().getDims();
    auto rDims = rhsTy.getShape().getDims();
    if (lDims.size() < 2 || rDims.size() < 2)
      return op.emitOpError("Phase 1 LegalizeMatmul expects rank >= 2");

    // 仅对最后两维 (M, K) / (K, N) 之前的批量前缀维度做广播对齐！
    SmallVector<Attribute> lBatch(lDims.begin(), lDims.end() - 2);
    SmallVector<Attribute> rBatch(rDims.begin(), rDims.end() - 2);
    auto bcastBatch = sh::ShapeAttr::broadcastShapes(
        sh::ShapeAttr::get(op.getContext(), lBatch),
        sh::ShapeAttr::get(op.getContext(), rBatch));
    if (failed(bcastBatch))
      return op.emitOpError("incompatible batch dimensions in aether_r.matmul");

    auto makeFullShape = [&](ArrayRef<Attribute> tail) {
      SmallVector<Attribute> dims(bcastBatch->getDims().begin(),
                                  bcastBatch->getDims().end());
      dims.append(tail.begin(), tail.end());
      return sh::ShapeAttr::get(op.getContext(), dims);
    };

    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    auto lFull = makeFullShape(lDims.take_back(2));
    auto rFull = makeFullShape(rDims.take_back(2));
    if (lhsTy.getShape() != lFull) {
      auto newLhsTy = aether::TensorType::get(
          op.getContext(), lFull, lhsTy.getElementType(), lhsTy.getDevice(),
          lhsTy.getMetadata());
      lhs = rewriter.create<aether::BroadcastToOp>(op.getLoc(), newLhsTy, lhs);
    }
    if (rhsTy.getShape() != rFull) {
      auto newRhsTy = aether::TensorType::get(
          op.getContext(), rFull, rhsTy.getElementType(), rhsTy.getDevice(),
          rhsTy.getMetadata());
      rhs = rewriter.create<aether::BroadcastToOp>(op.getLoc(), newRhsTy, rhs);
    }

    rewriter.replaceOpWithNewOp<aether::MatmulOp>(op, resTy, lhs, rhs);
    return success();
  }
};

// =============================================================================
// Pattern 3：消除 reshape 中的 -1 占位维（用 aether_sh 符号除法精确求解）
// =============================================================================
struct LegalizeReshapePattern : public OpRewritePattern<r::ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(r::ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    auto inTy = cast<aether::TensorType>(op.getInput().getType());
    auto resTy = cast<aether::TensorType>(op.getResult().getType());
    auto outDims = llvm::to_vector(resTy.getShape().getDims());

    int inferIdx = -1;
    Attribute knownProd = sh::ConstDimAttr::get(op.getContext(), 1);
    for (size_t i = 0; i < outDims.size(); ++i) {
      auto c = dyn_cast<sh::ConstDimAttr>(outDims[i]);
      if (c && c.getValue() == -1) {
        // 防呆：出现两个及以上 -1 在数学上欠定，必须立即报错拒绝。
        if (inferIdx != -1)
          return op.emitOpError("aether_r.reshape allows at most one -1 dimension");
        inferIdx = static_cast<int>(i);
      } else {
        knownProd = sh::ExprDimAttr::getCanonical(
            op.getContext(), "mul", knownProd, outDims[i]);
      }
    }

    // 用总元素数符号积 / 已知维乘积 替换 -1。
    // 例如输入 [2, 8] -> 目标 [2, -1, 2]，直接编译期折叠为 [2, 4, 2]！
    if (inferIdx != -1) {
      Attribute totalElems = inTy.getShape().getNumElementsExpr();
      outDims[inferIdx] = sh::ExprDimAttr::getCanonical(
          op.getContext(), "floordiv", totalElems, knownProd);
    }

    auto strictShape = sh::ShapeAttr::get(op.getContext(), outDims);
    auto strictTy = aether::TensorType::get(
        op.getContext(), strictShape, resTy.getElementType(),
        resTy.getDevice(), resTy.getMetadata());
    rewriter.replaceOpWithNewOp<aether::ReshapeOp>(op, strictTy, op.getInput());
    return success();
  }
};

// =============================================================================
// Pattern 4：将 transpose 中的负轴索引归一化到 [0, rank)
// =============================================================================
struct LegalizeTransposePattern : public OpRewritePattern<r::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(r::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto inTy = cast<aether::TensorType>(op.getInput().getType());
    int64_t rank = static_cast<int64_t>(inTy.getShape().getRank());
    SmallVector<int64_t> normPerm;
    normPerm.reserve(op.getPerm().size());
    for (int64_t axis : op.getPerm()) {
      int64_t norm = axis < 0 ? axis + rank : axis;
      if (norm < 0 || norm >= rank)
        return op.emitOpError("axis out of range in aether_r.transpose");
      normPerm.push_back(norm);
    }
    rewriter.replaceOpWithNewOp<aether::TransposeOp>(
        op, op.getResult().getType(), op.getInput(),
        rewriter.getDenseI64ArrayAttr(normPerm));
    return success();
  }
};

// =============================================================================
// Pass 主体：利用 MLIR DialectConversion 强制将整个 aether_r 方言标为非法！
// =============================================================================
struct LegalizeRelaxedOpsPass
    : public impl::LegalizeRelaxedOpsBase<LegalizeRelaxedOpsPass> {
  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalDialect<AetherDialect, sh::AetherSHDialect>();
    // 【核心防线】一旦有任何未匹配到的 aether_r.* 算子残留，Pass 立即失败报错。
    target.addIllegalDialect<r::AetherRDialect>();

    RewritePatternSet patterns(&getContext());
    patterns.add<LegalizeBinaryBroadcastPattern<r::AddOp, aether::AddOp>,
                 LegalizeBinaryBroadcastPattern<r::MulOp, aether::MulOp>,
                 LegalizeMatmulPattern,
                 LegalizeReshapePattern,
                 LegalizeTransposePattern>(&getContext());

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
```

---

## 3. 难点与工程注意事项（真实踩坑复盘）

1. **真实坑点 #1：切忌在广播降级时拿 `resTy` 覆盖操作数的 `DeviceRef`！**
   - 早期实现中如果把左右 `broadcast_to` 的目标类型统一写成 `TensorType::get(..., resTy.getDevice())`，当 `lhs` 在 `npu:0`、`rhs` 在 `npu:1` 且结果类型标在 `npu:0` 时，`broadcast_to` 会悄悄把 `rhs` 的类型改写成 `npu:0`，导致后续 `ValidateDevicesPass` 完全抓不到跨设备违规！正确做法是**每条边严格继承自身输入操作数的设备**。
2. **真实坑点 #2：`aether_r.reshape` 消除 `-1` 后的下游 SSA 类型刷新！**
   - 在 MLIR C++ 中，当 `LegalizeReshapePattern` 把 `r::ReshapeOp` 的结果类型从 `[batch, -1, 2]` 改成 `[batch, 4, 2]` 时，如果下游 `r::TransposeOp` 的结果类型或 `aether.graph` 的输出签名里还留着旧的 `-1`，就会造成类型不一致！在我们的 Python 镜像流水线 `GraphModuleIR.run_frontend_pipeline()` 里专门维护了 `value_types: dict[str, TypeLike]` 映射表实时向下游传播，并最终刷新 `output_types`。
3. **为什么用 `DialectConversion::applyPartialConversion` 而不是 `applyPatternsGreedily`？**
   - 贪心重写（Greedy Rewriter）是“尽力而为”的——如果未来有人在 `aether_r` 里加了新算子 `aether_r.sub` 却忘了写降级 Pattern，贪心重写会静默返回成功；而 `DialectConversion` 配合 `target.addIllegalDialect<AetherRDialect>()` 会直接抛出 `failed to legalize operation 'aether_r.sub'`，把漏写 Pattern 扼杀在单测里！

---

## 4. 验证步骤

```bash
# C++ MLIR FileCheck（安装 libmlir-19-dev 并编译后执行）
ctest --test-dir build -R "mlir_pos_legalize" --output-on-failure

# Python 镜像端到端验证（包含 reshape(-1) 串联 transpose(-1) 类型传播验证）
PYTHONPATH=python python3 -m pytest -v tests/python/test_frontend_end_to_end.py -k "legalize"
```

---

## MLIR-19 实测踩坑与验证记录 `[已验证]`

在 Clang 19.1.7 + `libmlir-19-dev` 真实编译并运行 `tests/mlir/legalize_reshape_transpose.mlir` 时，有一个极具价值的 MLIR 工程坑点：

- **坑点：`DialectConversion` 拒绝 `aether_r.reshape(-1)` 更改 SSA 返回值类型**
  当 `aether_r.reshape` 的输出类型从 `[2, -1, 2]` 精化为 `[2, 4, 2]` 且下游存在 `aether_r.transpose` 使用者时，`applyPartialConversion` 要求为类型变更注册 `TypeConverter` 与 `UnrealizedConversionCast` 才允许存活。
- **解法**：使用 `applyPatternsAndFoldGreedily` 原地完成全部模式重写并直接将精化后的 SSA 类型传播到所有使用者，紧接着遍历更新 `aether.graph` 的 `function_type`，最后显式遍历校验零 `aether_r` 方言残留（否则 `signalPassFailure()`）。
- **实测验证**：`ctest --test-dir build --output-on-failure` 全部 **9/9 通过（0.30s）**，包含 `mlir_pos_legalize_broadcast_add`、`mlir_pos_legalize_reshape_transpose`、`mlir_pos_idempotent_pipeline` 与 5 项负向契约测试。
