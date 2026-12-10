#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"

#include <cmath>
#include <cstdlib>

namespace aether {
#define GEN_PASS_DEF_ELIMINATEIDENTITYOPS
#define GEN_PASS_DEF_SPECIALIZESHAPES
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

//===----------------------------------------------------------------------===//
// Pass 1: EliminateIdentityOpsPass (Hardware-Agnostic Graph Cleanup & Fusion)
//===----------------------------------------------------------------------===//

struct ElimIdentityBroadcast : public OpRewritePattern<BroadcastToOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(BroadcastToOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityReshape : public OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityCast : public OpRewritePattern<CastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityScale : public OpRewritePattern<ScaleOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ScaleOp op,
                                PatternRewriter &rewriter) const override {
    if (std::fabs(op.getFactor().convertToFloat() - 1.0f) > 1e-7f)
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct SimplifyTranspose : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto perm = op.getPerm();
    bool isIdentity = true;
    for (size_t i = 0; i < perm.size(); ++i) {
      if (perm[i] != static_cast<int64_t>(i)) {
        isIdentity = false;
        break;
      }
    }
    if (isIdentity && op.getInput().getType() == op.getResult().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }

    // 融合连续两次转置：transpose(transpose(x, p1), p2) -> transpose(x, p1[p2])
    if (auto prev = op.getInput().getDefiningOp<TransposeOp>()) {
      auto p1 = prev.getPerm();
      SmallVector<int64_t> composed;
      composed.reserve(perm.size());
      for (int64_t idx : perm)
        composed.push_back(p1[idx]);
      rewriter.replaceOpWithNewOp<TransposeOp>(
          op, op.getResult().getType(), prev.getInput(),
          rewriter.getDenseI64ArrayAttr(composed));
      return success();
    }
    return failure();
  }
};

struct EliminateIdentityOpsPass
    : public aether::impl::EliminateIdentityOpsBase<EliminateIdentityOpsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ElimIdentityBroadcast, ElimIdentityReshape, ElimIdentityCast,
                 ElimIdentityScale, SimplifyTranspose>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Pass 2: SpecializeShapesPass (Symbolic -> Static Specialization for NPU)
//===----------------------------------------------------------------------===//

static Attribute substituteDim(MLIRContext *ctx, Attribute dim,
                               const llvm::StringMap<int64_t> &env) {
  if (auto s = llvm::dyn_cast<sh::SymDimAttr>(dim)) {
    auto it = env.find(s.getName());
    if (it != env.end())
      return sh::ConstDimAttr::get(ctx, it->second);
    return dim;
  }
  if (auto e = llvm::dyn_cast<sh::ExprDimAttr>(dim)) {
    Attribute lhs = substituteDim(ctx, e.getLhs(), env);
    Attribute rhs = substituteDim(ctx, e.getRhs(), env);
    return sh::ExprDimAttr::getCanonical(ctx, e.getKind(), lhs, rhs);
  }
  return dim;
}

static Type specializeType(MLIRContext *ctx, Type ty,
                           const llvm::StringMap<int64_t> &env) {
  if (auto t = llvm::dyn_cast<aether::TensorType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : t.getShape().getDims())
      dims.push_back(substituteDim(ctx, d, env));
    return aether::TensorType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   t.getElementType(), t.getDevice(),
                                   t.getMetadata());
  }
  if (auto b = llvm::dyn_cast<aether::BufferType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : b.getShape().getDims())
      dims.push_back(substituteDim(ctx, d, env));
    return aether::BufferType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   b.getElementType(), b.getDevice(),
                                   b.getMetadata());
  }
  return ty;
}

struct SpecializeShapesPass
    : public aether::impl::SpecializeShapesBase<SpecializeShapesPass> {
  using SpecializeShapesBase::SpecializeShapesBase;

  void runOnOperation() override {
    llvm::StringMap<int64_t> env;
    StringRef spec(bindings);
    while (!spec.empty()) {
      auto [item, rest] = spec.split(',');
      spec = rest;
      item = item.trim();
      if (item.empty())
        continue;
      auto [k, v] = item.split('=');
      k = k.trim();
      v = v.trim();
      int64_t parsed = 0;
      if (k.empty() || v.getAsInteger(10, parsed)) {
        getOperation().emitError("invalid shape binding in aether-specialize-shapes: ")
            << item;
        signalPassFailure();
        return;
      }
      env[k] = parsed;
    }
    if (env.empty())
      return;

    MLIRContext *ctx = &getContext();
    Builder b(ctx);

    getOperation().walk([&](aether::GraphOp graphOp) {
      if (graphOp.getBody().empty())
        return;
      Block &entry = graphOp.getBody().front();
      for (BlockArgument arg : entry.getArguments())
        arg.setType(specializeType(ctx, arg.getType(), env));
      for (Operation &op : entry) {
        for (OpResult res : op.getResults())
          res.setType(specializeType(ctx, res.getType(), env));
      }

      // 更新剩余未绑定 sym_params 与 function_type
      SmallVector<Attribute> remainingSyms;
      for (Attribute a : graphOp.getSymParams()) {
        auto s = llvm::cast<StringAttr>(a);
        if (!env.count(s.getValue()))
          remainingSyms.push_back(s);
      }
      graphOp.setSymParamsAttr(b.getArrayAttr(remainingSyms));

      if (auto outOp = dyn_cast_or_null<aether::OutputOp>(entry.getTerminator())) {
        SmallVector<Type> inTypes(entry.getArgumentTypes().begin(),
                                  entry.getArgumentTypes().end());
        SmallVector<Type> outTypes(outOp.getOperandTypes().begin(),
                                   outOp.getOperandTypes().end());
        graphOp.setFunctionTypeAttr(
            TypeAttr::get(b.getFunctionType(inTypes, outTypes)));
      }
    });

    // 特化后立刻清理因静态化退化为恒等的 broadcast_to / reshape
    RewritePatternSet patterns(ctx);
    patterns.add<ElimIdentityBroadcast, ElimIdentityReshape, ElimIdentityCast,
                 ElimIdentityScale, SimplifyTranspose>(ctx);
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
