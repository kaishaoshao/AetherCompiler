#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace aether {
#define GEN_PASS_DEF_LEGALIZERELAXEDOPS
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

/// 通用二元广播降级模板：将 aether_r.add / aether_r.mul 展开为
/// 可选的 aether.broadcast_to + 严格同形状的 aether.add / aether.mul。
template <typename RelaxedOp, typename StrictOp>
struct LegalizeBinaryBroadcastPattern : public OpRewritePattern<RelaxedOp> {
  using OpRewritePattern<RelaxedOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RelaxedOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsTy = cast<aether::TensorType>(op.getLhs().getType());
    auto rhsTy = cast<aether::TensorType>(op.getRhs().getType());
    auto resTy = cast<aether::TensorType>(op.getResult().getType());

    auto bcastShape = sh::ShapeAttr::broadcastShapes(lhsTy.getShape(), rhsTy.getShape());
    if (failed(bcastShape))
      return op.emitOpError("incompatible broadcast shapes");

    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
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

    if (lhsTy.getDevice() != rhsTy.getDevice() || lhsTy.getDevice() != resTy.getDevice())
      return op.emitOpError("cross-device operand detected; insert explicit aether.transfer");

    rewriter.replaceOpWithNewOp<StrictOp>(op, lhs, rhs);
    return success();
  }
};

/// 将 aether_r.matmul（允许 1D 向量或批量维度广播）规范化为严格 aether.matmul。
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

    // 对齐批量前缀维度（若不相同则插入显式 broadcast_to）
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

/// 将 aether_r.reshape 中的 -1 推导维度解析为精确的 aether_sh 代数表达式，
/// 并原地传播精确类型到所有下游使用者（无需 unrealized_conversion_cast）。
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
        if (inferIdx != -1)
          return op.emitOpError("aether_r.reshape allows at most one -1 dimension");
        inferIdx = static_cast<int>(i);
      } else {
        knownProd = sh::ExprDimAttr::getCanonical(
            op.getContext(), "mul", knownProd, outDims[i]);
      }
    }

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

/// 将 aether_r.transpose 的负轴索引规范化为 [0, rank) 后降级为 aether.transpose。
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

struct LegalizeRelaxedOpsPass
    : public aether::impl::LegalizeRelaxedOpsBase<LegalizeRelaxedOpsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<LegalizeBinaryBroadcastPattern<r::AddOp, aether::AddOp>,
                 LegalizeBinaryBroadcastPattern<r::MulOp, aether::MulOp>,
                 LegalizeMatmulPattern,
                 LegalizeReshapePattern,
                 LegalizeTransposePattern>(&getContext());

    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // 刷新 aether.graph 的 function_type（若 -1 reshape 产物直接作为图输出）
    Builder b(&getContext());
    getOperation().walk([&](aether::GraphOp graphOp) {
      if (graphOp.getBody().empty())
        return;
      Block &entry = graphOp.getBody().front();
      if (auto outOp = dyn_cast_or_null<aether::OutputOp>(entry.getTerminator())) {
        SmallVector<Type> inTypes(entry.getArgumentTypes().begin(),
                                  entry.getArgumentTypes().end());
        SmallVector<Type> outTypes(outOp.getOperandTypes().begin(),
                                   outOp.getOperandTypes().end());
        graphOp.setFunctionTypeAttr(
            TypeAttr::get(b.getFunctionType(inTypes, outTypes)));
      }
    });

    // 强制约束：本 Pass 结束后 IR 中不得残留任何 aether_r 算子
    bool hasIllegal = false;
    getOperation().walk([&](Operation *op) {
      if (op->getDialect() && op->getDialect()->getNamespace() == "aether_r") {
        op->emitOpError("unlegalized aether_r operation remains after LegalizeRelaxedOps");
        hasIllegal = true;
      }
    });
    if (hasIllegal)
      signalPassFailure();
  }
};

} // namespace
