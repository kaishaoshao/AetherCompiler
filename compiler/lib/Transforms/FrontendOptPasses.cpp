#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringMap.h"

#include <cmath>
#include <string>

namespace aether {
#define GEN_PASS_DEF_ELIMINATEIDENTITYOPS
#define GEN_PASS_DEF_FOLDEXTERNALWEIGHTTRANSPOSE
#define GEN_PASS_DEF_FUSEHORIZONTALMATMUL
#define GEN_PASS_DEF_SPECIALIZESHAPES
#define GEN_PASS_DEF_INLINECALLS
#define GEN_PASS_DEF_SIMPLIFYWITHCONSTRAINTS
#define GEN_PASS_DEF_AUTOMIXEDPRECISION
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

//===----------------------------------------------------------------------===//
// Pass 1: EliminateIdentityOpsPass
//===----------------------------------------------------------------------===//

struct ElimIdentityBroadcast : public OpRewritePattern<BroadcastToOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(BroadcastToOp op, PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType()) return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityReshape : public OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op, PatternRewriter &rewriter) const override {
    if (op.getInput().getType() == op.getResult().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }
    // 连续 Reshape 合并：Reshape(Reshape(x)) -> Reshape(x)
    if (auto prev = op.getInput().getDefiningOp<ReshapeOp>()) {
      if (prev.getInput().getType() == op.getResult().getType()) {
        rewriter.replaceOp(op, prev.getInput());
        return success();
      }
      rewriter.replaceOpWithNewOp<ReshapeOp>(op, op.getResult().getType(), prev.getInput());
      return success();
    }
    return failure();
  }
};

static bool isLosslessWideningCast(Type srcElem, Type midElem) {
  if (midElem.isF32() && (srcElem.isF16() || srcElem.isBF16())) return true;
  if (auto si = llvm::dyn_cast<IntegerType>(srcElem)) {
    if (auto mi = llvm::dyn_cast<IntegerType>(midElem)) {
      return mi.getWidth() > si.getWidth() && mi.getSignedness() == si.getSignedness();
    }
  }
  return false;
}

struct ElimIdentityCast : public OpRewritePattern<CastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op, PatternRewriter &rewriter) const override {
    if (op.getInput().getType() == op.getResult().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }
    // 无损冗余 Cast 链消除：f16 -> f32 -> f16 或 bf16 -> f32 -> bf16 直接折叠回原张量
    if (auto prev = op.getInput().getDefiningOp<CastOp>()) {
      if (prev.getInput().getType() == op.getResult().getType()) {
        auto origTy = cast<aether::TensorType>(prev.getInput().getType());
        auto midTy = cast<aether::TensorType>(prev.getResult().getType());
        if (isLosslessWideningCast(origTy.getElementType(), midTy.getElementType())) {
          rewriter.replaceOp(op, prev.getInput());
          return success();
        }
      }
    }
    return failure();
  }
};

struct ElimIdentityScale : public OpRewritePattern<ScaleOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ScaleOp op, PatternRewriter &rewriter) const override {
    if (std::fabs(op.getFactor().convertToFloat() - 1.0f) > 1e-7f) return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct SimplifyTranspose : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TransposeOp op, PatternRewriter &rewriter) const override {
    auto perm = op.getPerm();
    bool isIdentity = true;
    for (size_t i = 0; i < perm.size(); ++i) {
      if (perm[i] != static_cast<int64_t>(i)) { isIdentity = false; break; }
    }
    if (isIdentity && op.getInput().getType() == op.getResult().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }
    if (auto prev = op.getInput().getDefiningOp<TransposeOp>()) {
      auto p1 = prev.getPerm();
      SmallVector<int64_t> composed;
      composed.reserve(perm.size());
      for (int64_t idx : perm) composed.push_back(p1[idx]);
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
// Helper: Record Machine-Readable Weight Packing Plan on ModuleOp
//===----------------------------------------------------------------------===//

static void appendWeightPlanEntry(ModuleOp module, DictionaryAttr entry) {
  if (!module) return;
  MLIRContext *ctx = module.getContext();
  Builder b(ctx);
  auto dstAttr = entry.getAs<StringAttr>("dst");
  SmallVector<Attribute> entries;
  if (auto existing = module->getAttrOfType<ArrayAttr>("aether.weight_plan")) {
    for (Attribute a : existing) {
      if (auto d = llvm::dyn_cast<DictionaryAttr>(a)) {
        if (dstAttr && d.getAs<StringAttr>("dst") == dstAttr)
          return; // Deduplicate identical derived weight entry
      }
      entries.push_back(a);
    }
  }
  entries.push_back(entry);
  module->setAttr("aether.weight_plan", b.getArrayAttr(entries));
}

//===----------------------------------------------------------------------===//
// Pass 2: FoldExternalWeightTransposePass (ONNX Gemm transB=1 零运行时转置折叠)
//===----------------------------------------------------------------------===//

struct FoldWeightTransposePattern : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TransposeOp op, PatternRewriter &rewriter) const override {
    auto extOp = op.getInput().getDefiningOp<ConstantExternalOp>();
    if (!extOp) return failure();
    std::string foldedName = extOp.getWeightName().str() + "#transpose";
    for (int64_t p : op.getPerm())
      foldedName += "_" + std::to_string(p);

    if (auto mod = op->getParentOfType<ModuleOp>()) {
      SmallVector<NamedAttribute> planFields;
      planFields.push_back(rewriter.getNamedAttr("dst", rewriter.getStringAttr(foldedName)));
      planFields.push_back(rewriter.getNamedAttr("op", rewriter.getStringAttr("transpose")));
      planFields.push_back(rewriter.getNamedAttr("perm", rewriter.getDenseI64ArrayAttr(op.getPerm())));
      planFields.push_back(rewriter.getNamedAttr(
          "sources", rewriter.getArrayAttr({rewriter.getStringAttr(extOp.getWeightName())})));
      appendWeightPlanEntry(mod, rewriter.getDictionaryAttr(planFields));
    }

    rewriter.replaceOpWithNewOp<ConstantExternalOp>(
        op, op.getResult().getType(), rewriter.getStringAttr(foldedName));
    return success();
  }
};

struct FoldQuantDequantizeTransposePattern : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TransposeOp op, PatternRewriter &rewriter) const override {
    auto perm = op.getPerm();
    if (perm.size() != 2 || perm[0] != 1 || perm[1] != 0)
      return failure();

    auto deqOp = op.getInput().getDefiningOp<QuantDequantizeOp>();
    if (!deqOp || deqOp.getZeros())
      return failure();

    StringRef scheme = deqOp.getScheme();
    if (scheme != "fp8_block" && scheme != "fp8_ue8m0")
      return failure();

    auto gs = deqOp.getGroupShape();
    if (gs.size() != 2)
      return failure();

    auto qwExt = deqOp.getQweight().getDefiningOp<ConstantExternalOp>();
    auto scExt = deqOp.getScales().getDefiningOp<ConstantExternalOp>();
    if (!qwExt || !scExt)
      return failure();

    auto qwTy = cast<aether::TensorType>(qwExt.getResult().getType());
    auto scTy = cast<aether::TensorType>(scExt.getResult().getType());
    auto qwDims = qwTy.getShape().getDims();
    auto scDims = scTy.getShape().getDims();
    if (qwDims.size() != 2 || scDims.size() != 2)
      return failure();

    MLIRContext *ctx = rewriter.getContext();
    auto qwTransShape = aether::sh::ShapeAttr::get(ctx, {qwDims[1], qwDims[0]});
    auto scTransShape = aether::sh::ShapeAttr::get(ctx, {scDims[1], scDims[0]});
    auto qwTransTy = aether::TensorType::get(
        ctx, qwTransShape, qwTy.getElementType(), qwTy.getDevice(), qwTy.getMetadata());
    auto scTransTy = aether::TensorType::get(
        ctx, scTransShape, scTy.getElementType(), scTy.getDevice(), scTy.getMetadata());

    std::string qwFolded = qwExt.getWeightName().str() + "#transpose_1_0";
    std::string scFolded = scExt.getWeightName().str() + "#transpose_1_0";

    if (auto mod = op->getParentOfType<ModuleOp>()) {
      auto permAttr = rewriter.getDenseI64ArrayAttr({1, 0});
      SmallVector<NamedAttribute> qwPlan = {
          rewriter.getNamedAttr("dst", rewriter.getStringAttr(qwFolded)),
          rewriter.getNamedAttr("op", rewriter.getStringAttr("transpose")),
          rewriter.getNamedAttr("perm", permAttr),
          rewriter.getNamedAttr(
              "sources", rewriter.getArrayAttr({rewriter.getStringAttr(qwExt.getWeightName())})),
      };
      appendWeightPlanEntry(mod, rewriter.getDictionaryAttr(qwPlan));

      SmallVector<NamedAttribute> scPlan = {
          rewriter.getNamedAttr("dst", rewriter.getStringAttr(scFolded)),
          rewriter.getNamedAttr("op", rewriter.getStringAttr("transpose")),
          rewriter.getNamedAttr("perm", permAttr),
          rewriter.getNamedAttr(
              "sources", rewriter.getArrayAttr({rewriter.getStringAttr(scExt.getWeightName())})),
      };
      appendWeightPlanEntry(mod, rewriter.getDictionaryAttr(scPlan));
    }

    auto qwNew = rewriter.create<ConstantExternalOp>(
        qwExt.getLoc(), qwTransTy, rewriter.getStringAttr(qwFolded));
    auto scNew = rewriter.create<ConstantExternalOp>(
        scExt.getLoc(), scTransTy, rewriter.getStringAttr(scFolded));
    SmallVector<int64_t> gsTrans = {gs[1], gs[0]};
    rewriter.replaceOpWithNewOp<QuantDequantizeOp>(
        op, op.getResult().getType(), qwNew.getResult(), scNew.getResult(), Value(),
        deqOp.getSchemeAttr(), deqOp.getBitsAttr(), rewriter.getDenseI64ArrayAttr(gsTrans));
    return success();
  }
};

struct FoldExternalWeightTransposePass
    : public aether::impl::FoldExternalWeightTransposeBase<FoldExternalWeightTransposePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldWeightTransposePattern, FoldQuantDequantizeTransposePattern>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Pass 3: FuseHorizontalMatmulPass (QKV / Gate+Up 水平权重融合 -> 单次大 GEMM + Slice)
//===----------------------------------------------------------------------===//

static ConstantExternalOp unwrapExternalWeight(Value v) {
  if (auto bc = v.getDefiningOp<BroadcastToOp>())
    v = bc.getInput();
  return v.getDefiningOp<ConstantExternalOp>();
}

struct FuseHorizontalMatmulPass
    : public aether::impl::FuseHorizontalMatmulBase<FuseHorizontalMatmulPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    getOperation().walk([&](aether::GraphOp graphOp) {
      if (graphOp.getBody().empty()) return;
      Block &entry = graphOp.getBody().front();

      // 按共享激活输入 Value 分组（支持 2D 直接权重与 3D+ broadcast_to 后的权重！）
      llvm::MapVector<Value, SmallVector<MatmulOp>> groups;
      for (Operation &op : entry) {
        auto mm = dyn_cast<MatmulOp>(op);
        if (!mm) continue;
        auto rhsExt = unwrapExternalWeight(mm.getRhs());
        if (!rhsExt) continue;
        auto extTy = cast<aether::TensorType>(rhsExt.getResult().getType());
        if (extTy.getShape().getRank() != 2) continue;
        auto nDim = llvm::dyn_cast<sh::ConstDimAttr>(extTy.getShape().getDims()[1]);
        if (!nDim) continue;
        groups[mm.getLhs()].push_back(mm);
      }

      for (auto &[lhs, matmuls] : groups) {
        if (matmuls.size() < 2) continue;

        auto firstExt = unwrapExternalWeight(matmuls.front().getRhs());
        auto firstExtTy = cast<aether::TensorType>(firstExt.getResult().getType());
        auto firstRhsTy = cast<aether::TensorType>(matmuls.front().getRhs().getType());
        auto firstResTy = cast<aether::TensorType>(matmuls.front().getResult().getType());
        Attribute kDim = firstExtTy.getShape().getDims()[0];

        int64_t totalN = 0;
        std::string fusedWeightName = "fused::";
        bool compatible = true;
        for (size_t i = 0; i < matmuls.size(); ++i) {
          auto ext = unwrapExternalWeight(matmuls[i].getRhs());
          auto eTy = cast<aether::TensorType>(ext.getResult().getType());
          auto oTy = cast<aether::TensorType>(matmuls[i].getResult().getType());
          if (eTy.getElementType() != firstExtTy.getElementType() ||
              eTy.getDevice() != firstExtTy.getDevice() ||
              eTy.getShape().getDims()[0] != kDim ||
              oTy.getShape().getRank() != firstResTy.getShape().getRank()) {
            compatible = false;
            break;
          }
          totalN += llvm::cast<sh::ConstDimAttr>(eTy.getShape().getDims()[1]).getValue();
          if (i > 0) fusedWeightName += "|";
          fusedWeightName += ext.getWeightName().str();
        }
        if (!compatible) continue;

        OpBuilder b(matmuls.front());
        Location loc = matmuls.front().getLoc();

        // 0. 将水平拼接派生规则写入模块级 aether.weight_plan（打通离线权重预打包与 Runtime 加载）
        {
          SmallVector<Attribute> srcNames;
          for (MatmulOp mm : matmuls) {
            auto ext = unwrapExternalWeight(mm.getRhs());
            srcNames.push_back(b.getStringAttr(ext.getWeightName()));
          }
          SmallVector<NamedAttribute> planFields;
          planFields.push_back(b.getNamedAttr("axis", b.getI64IntegerAttr(1)));
          planFields.push_back(b.getNamedAttr("dst", b.getStringAttr(fusedWeightName)));
          planFields.push_back(b.getNamedAttr("op", b.getStringAttr("concat")));
          planFields.push_back(b.getNamedAttr("sources", b.getArrayAttr(srcNames)));
          appendWeightPlanEntry(getOperation(), b.getDictionaryAttr(planFields));
        }

        // 1. 构造融合后的 2D 外部权重 [K, sum(N_i)]；若原 RHS 带 batch 广播则自动补齐 broadcast_to
        auto fusedWShape = sh::ShapeAttr::get(ctx, {kDim, sh::ConstDimAttr::get(ctx, totalN)});
        auto fusedWTy = aether::TensorType::get(
            ctx, fusedWShape, firstExtTy.getElementType(), firstExtTy.getDevice());
        Value fusedRhs = b.create<ConstantExternalOp>(loc, fusedWTy, b.getStringAttr(fusedWeightName));
        if (firstRhsTy.getShape().getRank() > 2) {
          auto bcastDims = llvm::to_vector(firstRhsTy.getShape().getDims());
          bcastDims.back() = sh::ConstDimAttr::get(ctx, totalN);
          auto bcastTy = aether::TensorType::get(
              ctx, sh::ShapeAttr::get(ctx, bcastDims), firstRhsTy.getElementType(), firstRhsTy.getDevice());
          fusedRhs = b.create<BroadcastToOp>(loc, bcastTy, fusedRhs);
        }

        auto outDims = llvm::to_vector(firstResTy.getShape().getDims());
        outDims.back() = sh::ConstDimAttr::get(ctx, totalN);
        auto fusedOutTy = aether::TensorType::get(
            ctx, sh::ShapeAttr::get(ctx, outDims), firstResTy.getElementType(), firstResTy.getDevice());
        Value fusedMM = b.create<MatmulOp>(loc, fusedOutTy, lhs, fusedRhs);

        // 2. 锚定插入点到 fusedMM 之后，用零拷贝 Slice 替换每个分支并清理死算子
        b.setInsertionPointAfter(fusedMM.getDefiningOp());
        int64_t lastAxis = static_cast<int64_t>(outDims.size()) - 1;
        int64_t offset = 0;
        SmallVector<Operation *> oldBcasts;
        SmallVector<ConstantExternalOp> oldWeights;
        for (MatmulOp mm : matmuls) {
          auto ext = unwrapExternalWeight(mm.getRhs());
          auto eTy = cast<aether::TensorType>(ext.getResult().getType());
          int64_t n = llvm::cast<sh::ConstDimAttr>(eTy.getShape().getDims()[1]).getValue();
          auto sliceOp = b.create<SliceOp>(
              mm.getLoc(), mm.getResult().getType(), fusedMM,
              b.getI64IntegerAttr(lastAxis),
              b.getI64IntegerAttr(offset),
              b.getI64IntegerAttr(offset + n));
          if (auto bc = mm.getRhs().getDefiningOp<BroadcastToOp>())
            oldBcasts.push_back(bc);
          oldWeights.push_back(ext);
          mm.getResult().replaceAllUsesWith(sliceOp.getResult());
          offset += n;
        }
        for (MatmulOp mm : matmuls) mm.erase();
        for (Operation *bc : oldBcasts) {
          if (bc && bc->use_empty()) bc->erase();
        }
        for (ConstantExternalOp wOp : oldWeights) {
          if (wOp && wOp.use_empty()) wOp.erase();
        }
      }
    });
  }
};

//===----------------------------------------------------------------------===//
// Pass 4: SpecializeShapesPass
//===----------------------------------------------------------------------===//

static Attribute substituteDim(MLIRContext *ctx, Attribute dim,
                               const llvm::StringMap<int64_t> &env) {
  if (auto s = llvm::dyn_cast<sh::SymDimAttr>(dim)) {
    auto it = env.find(s.getName());
    if (it != env.end()) return sh::ConstDimAttr::get(ctx, it->second);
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
    for (Attribute d : t.getShape().getDims()) dims.push_back(substituteDim(ctx, d, env));
    return aether::TensorType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   t.getElementType(), t.getDevice(), t.getMetadata());
  }
  if (auto b = llvm::dyn_cast<aether::BufferType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : b.getShape().getDims()) dims.push_back(substituteDim(ctx, d, env));
    return aether::BufferType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   b.getElementType(), b.getDevice(), b.getMetadata());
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
      if (item.empty()) continue;
      auto [k, v] = item.split('=');
      k = k.trim();
      v = v.trim();
      int64_t parsed = 0;
      if (k.empty() || v.getAsInteger(10, parsed)) {
        getOperation().emitError("invalid shape binding in aether-specialize-shapes: ") << item;
        signalPassFailure();
        return;
      }
      env[k] = parsed;
    }
    if (env.empty()) return;

    MLIRContext *ctx = &getContext();
    Builder b(ctx);

    getOperation().walk([&](aether::GraphOp graphOp) {
      if (graphOp.getBody().empty()) return;
      Block &entry = graphOp.getBody().front();
      for (BlockArgument arg : entry.getArguments())
        arg.setType(specializeType(ctx, arg.getType(), env));
      for (Operation &op : entry) {
        for (OpResult res : op.getResults())
          res.setType(specializeType(ctx, res.getType(), env));
      }

      SmallVector<Attribute> remainingSyms;
      for (Attribute a : graphOp.getSymParams()) {
        auto s = llvm::cast<StringAttr>(a);
        if (!env.count(s.getValue())) remainingSyms.push_back(s);
      }
      graphOp.setSymParamsAttr(b.getArrayAttr(remainingSyms));

      if (auto outOp = dyn_cast_or_null<aether::OutputOp>(entry.getTerminator())) {
        SmallVector<Type> inTypes(entry.getArgumentTypes().begin(), entry.getArgumentTypes().end());
        SmallVector<Type> outTypes(outOp.getOperandTypes().begin(), outOp.getOperandTypes().end());
        graphOp.setFunctionTypeAttr(TypeAttr::get(b.getFunctionType(inTypes, outTypes)));
      }
    });

    RewritePatternSet patterns(ctx);
    patterns.add<ElimIdentityBroadcast, ElimIdentityReshape, ElimIdentityCast,
                 ElimIdentityScale, SimplifyTranspose>(ctx);
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Pass 5: InlineCallsPass (`--aether-inline-calls`)
//===----------------------------------------------------------------------===//

struct InlineCallsPass
    : public aether::impl::InlineCallsBase<InlineCallsPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SymbolTable symTable(mod);

    // 迭代展开嵌套/顺序 aether.call，上限防止非法自递归死循环
    for (int iter = 0; iter < 64; ++iter) {
      SmallVector<aether::CallOp> calls;
      mod.walk([&](aether::CallOp c) { calls.push_back(c); });
      if (calls.empty()) break;

      for (aether::CallOp callOp : calls) {
        auto callee = symTable.lookup<aether::GraphOp>(callOp.getCallee());
        if (!callee || callee.getBody().empty()) {
          callOp.emitOpError("cannot inline missing or empty callee @") << callOp.getCallee();
          signalPassFailure();
          return;
        }
        if (callOp->getParentOfType<aether::GraphOp>() == callee) {
          callOp.emitOpError("recursive aether.call is forbidden");
          signalPassFailure();
          return;
        }
        Block &calleeBlock = callee.getBody().front();
        IRMapping mapping;
        for (auto [arg, val] : llvm::zip(calleeBlock.getArguments(), callOp.getOperands()))
          mapping.map(arg, val);

        OpBuilder b(callOp);
        SmallVector<Value> mappedOutputs;
        for (Operation &bodyOp : calleeBlock) {
          if (auto outOp = dyn_cast<aether::OutputOp>(bodyOp)) {
            for (Value v : outOp.getOperands())
              mappedOutputs.push_back(mapping.lookupOrDefault(v));
          } else {
            b.clone(bodyOp, mapping);
          }
        }
        for (auto [res, rep] : llvm::zip(callOp.getResults(), mappedOutputs))
          res.replaceAllUsesWith(rep);
        callOp.erase();
      }
    }
  }
};

//===----------------------------------------------------------------------===//
// Pass 6: SimplifyWithConstraintsPass (`--aether-simplify-constraints`)
//===----------------------------------------------------------------------===//

struct SymConstraint {
  std::optional<int64_t> minVal;
  std::optional<int64_t> maxVal;
  std::optional<int64_t> exactVal;
  SmallVector<int64_t> divisors;

  bool isDivisibleBy(int64_t k) const {
    if (k <= 0) return false;
    if (k == 1) return true;
    if (exactVal && (*exactVal % k == 0)) return true;
    for (int64_t d : divisors) {
      if (d % k == 0) return true;
    }
    return false;
  }
};

static bool exprIsDivisibleBy(Attribute dim, int64_t k,
                              const llvm::StringMap<SymConstraint> &table) {
  if (k <= 0) return false;
  if (k == 1) return true;
  if (auto c = llvm::dyn_cast<sh::ConstDimAttr>(dim))
    return c.getValue() % k == 0;
  if (auto s = llvm::dyn_cast<sh::SymDimAttr>(dim)) {
    auto it = table.find(s.getName());
    return it != table.end() && it->second.isDivisibleBy(k);
  }
  if (auto e = llvm::dyn_cast<sh::ExprDimAttr>(dim)) {
    if (e.getKind() == "mul")
      return exprIsDivisibleBy(e.getLhs(), k, table) ||
             exprIsDivisibleBy(e.getRhs(), k, table);
    if (e.getKind() == "add" || e.getKind() == "sub")
      return exprIsDivisibleBy(e.getLhs(), k, table) &&
             exprIsDivisibleBy(e.getRhs(), k, table);
  }
  return false;
}

static Attribute simplifyDimWithConstraints(MLIRContext *ctx, Attribute dim,
                                            const llvm::StringMap<SymConstraint> &table) {
  if (auto s = llvm::dyn_cast<sh::SymDimAttr>(dim)) {
    auto it = table.find(s.getName());
    if (it != table.end() && it->second.exactVal)
      return sh::ConstDimAttr::get(ctx, *it->second.exactVal);
    return dim;
  }
  auto e = llvm::dyn_cast<sh::ExprDimAttr>(dim);
  if (!e) return dim;

  Attribute lhs = simplifyDimWithConstraints(ctx, e.getLhs(), table);
  Attribute rhs = simplifyDimWithConstraints(ctx, e.getRhs(), table);
  StringRef kind = e.getKind();

  // 1. 整除性归约：若 x % k == 0，则 mod(x, k) -> 0，ceildiv(x, k) -> floordiv(x, k)
  if (auto cRhs = llvm::dyn_cast<sh::ConstDimAttr>(rhs)) {
    int64_t k = cRhs.getValue();
    if (kind == "mod" && exprIsDivisibleBy(lhs, k, table))
      return sh::ConstDimAttr::get(ctx, 0);
    if (kind == "ceildiv" && exprIsDivisibleBy(lhs, k, table))
      return sh::ExprDimAttr::getCanonical(ctx, "floordiv", lhs, rhs);

    // 2. 对齐乘除消元：mul(floordiv(x, k), k) -> x（当 x % k == 0）
    if (kind == "mul") {
      if (auto inner = llvm::dyn_cast<sh::ExprDimAttr>(lhs)) {
        if ((inner.getKind() == "floordiv" || inner.getKind() == "ceildiv") &&
            inner.getRhs() == rhs && exprIsDivisibleBy(inner.getLhs(), k, table)) {
          return inner.getLhs();
        }
      }
    }

    // 3. 上下界归约：若 sym >= c，则 max(sym, c) -> sym；若 sym <= c，则 min(sym, c) -> sym
    if (auto sLhs = llvm::dyn_cast<sh::SymDimAttr>(lhs)) {
      auto it = table.find(sLhs.getName());
      if (it != table.end()) {
        if (kind == "max" && it->second.minVal && *it->second.minVal >= k)
          return lhs;
        if (kind == "min" && it->second.maxVal && *it->second.maxVal <= k)
          return lhs;
      }
    }
  }

  return sh::ExprDimAttr::getCanonical(ctx, kind, lhs, rhs);
}

static Type simplifyTypeWithConstraints(MLIRContext *ctx, Type ty,
                                        const llvm::StringMap<SymConstraint> &table) {
  if (auto t = llvm::dyn_cast<aether::TensorType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : t.getShape().getDims())
      dims.push_back(simplifyDimWithConstraints(ctx, d, table));
    return aether::TensorType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   t.getElementType(), t.getDevice(), t.getMetadata());
  }
  if (auto b = llvm::dyn_cast<aether::BufferType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : b.getShape().getDims())
      dims.push_back(simplifyDimWithConstraints(ctx, d, table));
    return aether::BufferType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   b.getElementType(), b.getDevice(), b.getMetadata());
  }
  return ty;
}

struct SimplifyWithConstraintsPass
    : public aether::impl::SimplifyWithConstraintsBase<SimplifyWithConstraintsPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    Builder b(ctx);
    bool hasContradiction = false;

    getOperation().walk([&](aether::GraphOp graphOp) {
      llvm::StringMap<SymConstraint> table;
      graphOp.walk([&](aether::AssumeOp assume) {
        auto &c = table[assume.getSymbol()];
        StringRef pred = assume.getPredicate();
        int64_t val = assume.getRhs();
        if (pred == "ge")
          c.minVal = c.minVal ? std::max(*c.minVal, val) : val;
        else if (pred == "gt")
          c.minVal = c.minVal ? std::max(*c.minVal, val + 1) : (val + 1);
        else if (pred == "le")
          c.maxVal = c.maxVal ? std::min(*c.maxVal, val) : val;
        else if (pred == "lt")
          c.maxVal = c.maxVal ? std::min(*c.maxVal, val - 1) : (val - 1);
        else if (pred == "eq") {
          if (c.exactVal && *c.exactVal != val) {
            assume.emitOpError("contradictory equality assumption for symbol '")
                << assume.getSymbol() << "': " << *c.exactVal << " vs " << val;
            hasContradiction = true;
          }
          c.exactVal = val;
          c.minVal = c.minVal ? std::max(*c.minVal, val) : val;
          c.maxVal = c.maxVal ? std::min(*c.maxVal, val) : val;
        } else if (pred == "divisible_by") {
          c.divisors.push_back(val);
        }
      });

      // 校验区间与整除一致性（编译期尽早拒绝自相矛盾约束）
      for (const auto &entry : table) {
        const auto &c = entry.second;
        if (c.minVal && c.maxVal && *c.minVal > *c.maxVal) {
          graphOp.emitOpError("contradictory aether.assume bounds for symbol '")
              << entry.first() << "': min=" << *c.minVal << " > max=" << *c.maxVal;
          hasContradiction = true;
        }
        if (c.exactVal) {
          for (int64_t d : c.divisors) {
            if (*c.exactVal % d != 0) {
              graphOp.emitOpError("contradictory aether.assume divisibility for symbol '")
                  << entry.first() << "': eq=" << *c.exactVal << " not divisible by " << d;
              hasContradiction = true;
            }
          }
        }
      }
      if (hasContradiction || table.empty()) return;

      graphOp.walk([&](Operation *op) {
        for (Region &reg : op->getRegions())
          for (Block &blk : reg)
            for (BlockArgument arg : blk.getArguments())
              arg.setType(simplifyTypeWithConstraints(ctx, arg.getType(), table));
        for (OpResult res : op->getResults())
          res.setType(simplifyTypeWithConstraints(ctx, res.getType(), table));
      });

      if (!graphOp.getBody().empty()) {
        Block &entry = graphOp.getBody().front();
        if (auto outOp = dyn_cast_or_null<aether::OutputOp>(entry.getTerminator())) {
          SmallVector<Type> inTypes(entry.getArgumentTypes().begin(), entry.getArgumentTypes().end());
          SmallVector<Type> outTypes(outOp.getOperandTypes().begin(), outOp.getOperandTypes().end());
          graphOp.setFunctionTypeAttr(TypeAttr::get(b.getFunctionType(inTypes, outTypes)));
        }
      }
    });

    if (hasContradiction)
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Pass 7: AutoMixedPrecisionPass (`--aether-auto-mixed-precision="dtype=bf16"`)
//===----------------------------------------------------------------------===//

struct AutoMixedPrecisionPass
    : public aether::impl::AutoMixedPrecisionBase<AutoMixedPrecisionPass> {
  using AutoMixedPrecisionBase::AutoMixedPrecisionBase;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    Builder b(ctx);
    Type lowElem;
    if (dtype == "bf16")
      lowElem = b.getBF16Type();
    else if (dtype == "f16")
      lowElem = b.getF16Type();
    else {
      getOperation().emitError("aether-auto-mixed-precision supports dtype=bf16 or f16, got: ") << dtype;
      signalPassFailure();
      return;
    }

    auto makeLowTy = [&](aether::TensorType t) -> aether::TensorType {
      return aether::TensorType::get(ctx, t.getShape(), lowElem, t.getDevice(), t.getMetadata());
    };

    SmallVector<aether::MatmulOp> targetMatmuls;
    getOperation().walk([&](aether::MatmulOp mm) {
      auto lTy = cast<aether::TensorType>(mm.getLhs().getType());
      auto rTy = cast<aether::TensorType>(mm.getRhs().getType());
      auto oTy = cast<aether::TensorType>(mm.getResult().getType());
      if (lTy.getElementType().isF32() && rTy.getElementType().isF32() &&
          oTy.getElementType().isF32()) {
        targetMatmuls.push_back(mm);
      }
    });

    for (aether::MatmulOp mm : targetMatmuls) {
      OpBuilder ob(mm);
      Location loc = mm.getLoc();
      auto lTy = cast<aether::TensorType>(mm.getLhs().getType());
      auto rTy = cast<aether::TensorType>(mm.getRhs().getType());
      auto oTy = cast<aether::TensorType>(mm.getResult().getType());

      Value lLow = ob.create<aether::CastOp>(loc, makeLowTy(lTy), mm.getLhs());
      Value rLow = ob.create<aether::CastOp>(loc, makeLowTy(rTy), mm.getRhs());
      Value mmLow = ob.create<aether::MatmulOp>(loc, makeLowTy(oTy), lLow, rLow);
      Value outF32 = ob.create<aether::CastOp>(loc, oTy, mmLow);
      mm.getResult().replaceAllUsesWith(outF32);
      mm.erase();
    }

    // 清理相邻低精度算子之间的冗余 f32 往返 Cast
    RewritePatternSet patterns(ctx);
    patterns.add<ElimIdentityCast>(ctx);
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
