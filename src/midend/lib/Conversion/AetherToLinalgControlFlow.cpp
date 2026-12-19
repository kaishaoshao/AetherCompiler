//===----------------------------------------------------------------------===//
// AetherToLinalg — Control Flow, Collective & Buffer State Lowering Patterns
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"

using namespace mlir;
using namespace aether;
using namespace aether::midend::detail;

namespace {

struct LowerAllReduceOp : public OpConversionPattern<aether::AllReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllReduceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, inputs[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(inputs.size() + 1, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    StringRef redOp = op.getReduceOp();
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, inputs, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value acc = args[0];
          for (size_t i = 1; i < inputs.size(); ++i) {
            if (redOp == "max")
              acc = nb.create<arith::MaximumFOp>(nloc, acc, args[i]);
            else
              acc = nb.create<arith::AddFOp>(nloc, acc, args[i]);
          }
          nb.create<linalg::YieldOp>(nloc, acc);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_reduce"));
    gen->setAttr("aether.collective_reduce_op", rewriter.getStringAttr(redOp));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(static_cast<int64_t>(inputs.size())));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};

struct LowerAllGatherOp : public OpConversionPattern<aether::AllGatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllGatherOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    auto in0Ty = cast<RankedTensorType>(inputs[0].getType());
    int64_t rank = outTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;
    Location loc = op.getLoc();

    SmallVector<Value> dynDims;
    for (int64_t d = 0; d < rank; ++d) {
      if (outTy.isDynamicDim(d))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, inputs[0], d));
    }
    Value init = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value chunkSize = in0Ty.isDynamicDim(axis)
                          ? Value(rewriter.create<tensor::DimOp>(loc, inputs[0], axis))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, in0Ty.getDimSize(axis)));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps{idMap};
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          SmallVector<Value> idxs;
          for (int64_t d = 0; d < rank; ++d)
            idxs.push_back(nb.create<linalg::IndexOp>(nloc, d));
          Value lane = nb.create<arith::DivUIOp>(nloc, idxs[axis], chunkSize);
          Value localAx = nb.create<arith::RemUIOp>(nloc, idxs[axis], chunkSize);
          idxs[axis] = localAx;
          Value val = nb.create<tensor::ExtractOp>(nloc, inputs[0], idxs);
          for (size_t l = 1; l < inputs.size(); ++l) {
            Value cL = nb.create<arith::ConstantIndexOp>(nloc, static_cast<int64_t>(l));
            Value isL = nb.create<arith::CmpIOp>(nloc, arith::CmpIPredicate::eq, lane, cL);
            Value vL = nb.create<tensor::ExtractOp>(nloc, inputs[l], idxs);
            val = nb.create<arith::SelectOp>(nloc, isL, vL, val);
          }
          nb.create<linalg::YieldOp>(nloc, val);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_gather"));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(static_cast<int64_t>(inputs.size())));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};

struct LowerAllToAllOp : public OpConversionPattern<aether::AllToAllOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllToAllOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, inputs[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(inputs.size() + 1, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    int64_t numLanes = static_cast<int64_t>(inputs.size());
    int64_t dim0 = outTy.isDynamicDim(0) ? numLanes : std::max<int64_t>(numLanes, outTy.getDimSize(0));
    int64_t chunk = std::max<int64_t>(1, dim0 / numLanes);
    Value cChunk = rewriter.create<arith::ConstantIndexOp>(loc, chunk);
    // True multi-lane chunk routing across all N lanes (never folded away by canonicalize!)
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, inputs, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value i0 = nb.create<linalg::IndexOp>(nloc, 0);
          Value srcLane = nb.create<arith::DivUIOp>(nloc, i0, cChunk);
          Value val = args[0];
          for (size_t l = 1; l < inputs.size(); ++l) {
            Value cL = nb.create<arith::ConstantIndexOp>(nloc, static_cast<int64_t>(l));
            Value isL = nb.create<arith::CmpIOp>(nloc, arith::CmpIPredicate::eq, srcLane, cL);
            val = nb.create<arith::SelectOp>(nloc, isL, args[l], val);
          }
          nb.create<linalg::YieldOp>(nloc, val);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_to_all"));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(numLanes));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};


static Value extractScalarI1Predicate(OpBuilder &b, Location loc, Value predTensor) {
  auto predTy = cast<RankedTensorType>(predTensor.getType());
  SmallVector<Value> indices;
  for (int64_t i = 0; i < predTy.getRank(); ++i)
    indices.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
  Value elem = b.create<tensor::ExtractOp>(loc, predTensor, indices);
  Type elemTy = predTy.getElementType();
  if (elemTy.isInteger(1))
    return elem;
  if (isa<FloatType>(elemTy)) {
    Value zero = b.create<arith::ConstantOp>(loc, b.getFloatAttr(elemTy, 0.0));
    return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, elem, zero);
  }
  Value zero = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(elemTy, 0));
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, elem, zero);
}

struct LowerCondOp : public OpConversionPattern<aether::CondOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CondOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> resTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTypes)))
      return failure();

    Value condI1 = extractScalarI1Predicate(rewriter, loc, adaptor.getPred());
    auto ifOp = rewriter.create<scf::IfOp>(loc, resTypes, condI1, /*withElseRegion=*/true);

    // Replace default empty blocks created by scf::IfOp::build with Aether regions
    rewriter.eraseBlock(&ifOp.getThenRegion().front());
    rewriter.eraseBlock(&ifOp.getElseRegion().front());
    rewriter.inlineRegionBefore(op.getThenRegion(), ifOp.getThenRegion(), ifOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), ifOp.getElseRegion(), ifOp.getElseRegion().end());

    if (failed(rewriter.convertRegionTypes(&ifOp.getThenRegion(), *getTypeConverter())) ||
        failed(rewriter.convertRegionTypes(&ifOp.getElseRegion(), *getTypeConverter())))
      return failure();

    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

struct LowerWhileOp : public OpConversionPattern<aether::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::WhileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> resTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTypes)))
      return failure();

    auto whileOp = rewriter.create<scf::WhileOp>(loc, resTypes, adaptor.getInits());
    rewriter.inlineRegionBefore(op.getCondRegion(), whileOp.getBefore(), whileOp.getBefore().end());
    rewriter.inlineRegionBefore(op.getBodyRegion(), whileOp.getAfter(), whileOp.getAfter().end());

    TypeConverter::SignatureConversion beforeConv(op.getInits().size());
    TypeConverter::SignatureConversion afterConv(op.getInits().size());
    for (size_t i = 0; i < resTypes.size(); ++i) {
      beforeConv.addInputs(i, resTypes[i]);
      afterConv.addInputs(i, resTypes[i]);
    }
    if (failed(rewriter.convertRegionTypes(&whileOp.getBefore(), *getTypeConverter(), &beforeConv)) ||
        failed(rewriter.convertRegionTypes(&whileOp.getAfter(), *getTypeConverter(), &afterConv)))
      return failure();

    rewriter.replaceOp(op, whileOp.getResults());
    return success();
  }
};

struct LowerYieldOp : public OpConversionPattern<aether::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::YieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Operation *parent = op->getParentOp();
    if (isa<scf::IfOp>(parent)) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
      return success();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
      if (op->getParentRegion() == &whileOp.getBefore()) {
        if (adaptor.getOperands().empty())
          return failure();
        Value condI1 = extractScalarI1Predicate(rewriter, op.getLoc(), adaptor.getOperands()[0]);
        rewriter.replaceOpWithNewOp<scf::ConditionOp>(op, condI1, op->getBlock()->getArguments());
        return success();
      }
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
      return success();
    }
    return failure();
  }
};


struct LowerChainCreateOp : public OpConversionPattern<aether::ChainCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ChainCreateOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value tok = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 0, 1);
    rewriter.replaceOp(op, tok);
    return success();
  }
};

/// 原地降级 `aether.buffer.slice_store` -> 递归 `scf.for` + `memref.store`
struct LowerBufferSliceStoreOp : public OpConversionPattern<aether::BufferSliceStoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::BufferSliceStoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value buf = adaptor.getBuffer();
    Value val = adaptor.getValue();
    auto valTy = cast<RankedTensorType>(val.getType());
    int64_t rank = valTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;

    // 读取 0-D 起始位置标量 -> index
    Value startScalar = rewriter.create<tensor::ExtractOp>(loc, adaptor.getStartPos(), ValueRange{});
    Value startIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), startScalar);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    SmallVector<Value> ubs;
    for (int64_t i = 0; i < rank; ++i) {
      if (valTy.isDynamicDim(i))
        ubs.push_back(rewriter.create<tensor::DimOp>(loc, val, i));
      else
        ubs.push_back(rewriter.create<arith::ConstantIndexOp>(loc, valTy.getDimSize(i)));
    }

    SmallVector<Value> ivs;
    std::function<void(int64_t)> emitLoops = [&](int64_t dim) {
      if (dim == rank) {
        Value elem = rewriter.create<tensor::ExtractOp>(loc, val, ivs);
        SmallVector<Value> dstIdx = ivs;
        dstIdx[axis] = rewriter.create<arith::AddIOp>(loc, ivs[axis], startIdx);
        rewriter.create<memref::StoreOp>(loc, elem, buf, dstIdx);
        return;
      }
      auto loop = rewriter.create<scf::ForOp>(loc, c0, ubs[dim], c1);
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      ivs.push_back(loop.getInductionVar());
      emitLoops(dim + 1);
      ivs.pop_back();
    };
    emitLoops(0);

    rewriter.replaceOp(op, adaptor.getInChain());
    return success();
  }
};


/// Lowers modular `aether.call @callee(...)` to standard `func.call @callee(...)`.
struct LowerCallOp : public OpConversionPattern<aether::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CallOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<func::CallOp>(
        op, op.getCallee(), resTypes, adaptor.getOperands());
    return success();
  }
};

static std::string sanitizeCustomSymbolName(StringRef raw) {
  std::string out = "aether_custom_";
  for (char ch : raw) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
        (ch >= '0' && ch <= '9') || ch == '_')
      out.push_back(ch);
    else
      out.push_back('_');
  }
  return out;
}

static Value resolveDimExprValue(OpBuilder &b, Location loc, Attribute targetDim,
                                 aether::CustomOp op, ConversionPatternRewriter &rewriter) {
  if (auto c = dyn_cast<aether::sh::ConstDimAttr>(targetDim))
    return b.create<arith::ConstantIndexOp>(loc, c.getValue());

  auto tryMatchValue = [&](Value origVal) -> Value {
    auto aTy = dyn_cast<aether::TensorType>(origVal.getType());
    if (!aTy) return Value();
    auto dList = aTy.getShape().getDims();
    for (int64_t d = 0; d < static_cast<int64_t>(dList.size()); ++d) {
      if (dList[d] == targetDim) {
        if (Value mapped = rewriter.getRemappedValue(origVal)) {
          auto mTy = dyn_cast<RankedTensorType>(mapped.getType());
          if (mTy && d < mTy.getRank())
            return b.create<tensor::DimOp>(loc, mapped, d);
        }
      }
    }
    return Value();
  };

  for (Value opnd : op.getOperands())
    if (Value v = tryMatchValue(opnd))
      return v;
  if (Block *blk = op->getBlock())
    for (Value arg : blk->getArguments())
      if (Value v = tryMatchValue(arg))
        return v;

  if (auto exprAttr = dyn_cast<aether::sh::ExprDimAttr>(targetDim)) {
    Value lv = resolveDimExprValue(b, loc, exprAttr.getLhs(), op, rewriter);
    Value rv = resolveDimExprValue(b, loc, exprAttr.getRhs(), op, rewriter);
    if (lv && rv) {
      StringRef kind = exprAttr.getKind();
      if (kind == "mul") return b.create<arith::MulIOp>(loc, lv, rv);
      if (kind == "add") return b.create<arith::AddIOp>(loc, lv, rv);
      if (kind == "sub") return b.create<arith::SubIOp>(loc, lv, rv);
      if (kind == "div") return b.create<arith::DivUIOp>(loc, lv, rv);
    }
  }
  return Value();
}

static Value resolveDynamicDimForCustomOut(OpBuilder &b, Location loc,
                                           aether::CustomOp op, int64_t outIdx,
                                           int64_t dimIdx,
                                           ConversionPatternRewriter &rewriter) {
  auto outAetherTy = dyn_cast<aether::TensorType>(op.getResultTypes()[outIdx]);
  if (!outAetherTy)
    return Value();
  auto outDims = outAetherTy.getShape().getDims();
  if (dimIdx >= static_cast<int64_t>(outDims.size()))
    return Value();
  return resolveDimExprValue(b, loc, outDims[dimIdx], op, rewriter);
}

/// Low-priority fallback (benefit=0): lowers any unspecialized `aether.custom`
/// op into a destination-passing-style (DPS) external `func.call` taking
/// `memref<...>` inputs + pre-allocated `memref<...>` outputs and returning `()`.
/// This is 100% legal in MLIR-19 `one-shot-bufferize`, preserves exact
/// `aether.custom_symbol` & `aether.custom_params` metadata, and allows
/// `AetherStaticMemoryPlan` to manage output buffers with ZERO hidden heap allocs!
struct LowerGenericCustomOp : public OpConversionPattern<aether::CustomOp> {
  LowerGenericCustomOp(TypeConverter &converter, MLIRContext *ctx)
      : OpConversionPattern<aether::CustomOp>(converter, ctx, /*benefit=*/0) {}

  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> convResTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), convResTypes)))
      return failure();

    // Build DPS memref argument list: [inputs..., outputs...]
    SmallVector<Value> callArgs;
    SmallVector<Type> callArgTypes;
    for (Value inVal : adaptor.getOperands()) {
      if (auto rt = dyn_cast<RankedTensorType>(inVal.getType())) {
        auto memTy = MemRefType::get(rt.getShape(), rt.getElementType());
        Value mr = rewriter.create<bufferization::ToMemrefOp>(loc, memTy, inVal, /*read_only=*/true);
        callArgs.push_back(mr);
        callArgTypes.push_back(memTy);
      } else {
        callArgs.push_back(inVal);
        callArgTypes.push_back(inVal.getType());
      }
    }

    SmallVector<std::pair<RankedTensorType, Value>> outBufs;
    SmallVector<int64_t> outKind; // >=0 index in outBufs, -1 chain token
    for (size_t i = 0; i < convResTypes.size(); ++i) {
      if (convResTypes[i].isInteger(1)) {
        outKind.push_back(-1);
        continue;
      }
      auto rt = dyn_cast<RankedTensorType>(convResTypes[i]);
      if (!rt)
        return rewriter.notifyMatchFailure(op, "generic custom op requires ranked tensor or chain results");
      SmallVector<Value> dynDims;
      for (int64_t d = 0; d < rt.getRank(); ++d) {
        if (rt.isDynamicDim(d)) {
          Value dv = resolveDynamicDimForCustomOut(rewriter, loc, op, static_cast<int64_t>(i), d, rewriter);
          if (!dv)
            return rewriter.notifyMatchFailure(op, "cannot resolve dynamic output dim for custom op");
          dynDims.push_back(dv);
        }
      }
      auto memTy = MemRefType::get(rt.getShape(), rt.getElementType());
      Value outBuf = rewriter.create<memref::AllocOp>(loc, memTy, dynDims);
      callArgs.push_back(outBuf);
      callArgTypes.push_back(memTy);
      outKind.push_back(static_cast<int64_t>(outBufs.size()));
      outBufs.push_back({rt, outBuf});
    }

    auto fnTy = rewriter.getFunctionType(callArgTypes, {});
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    if (!mod)
      return rewriter.notifyMatchFailure(op, "custom op missing enclosing module");

    std::string baseName = sanitizeCustomSymbolName(op.getSymbol());
    std::string declName = baseName;
    int suffix = 0;
    func::FuncOp decl;
    while (true) {
      if (auto existing = mod.lookupSymbol<func::FuncOp>(declName)) {
        if (existing.getFunctionType() == fnTy) {
          decl = existing;
          break;
        }
        declName = baseName + "_" + std::to_string(++suffix);
        continue;
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(mod.getBody());
      decl = rewriter.create<func::FuncOp>(loc, declName, fnTy);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());
      decl->setAttr("aether.custom_symbol", rewriter.getStringAttr(op.getSymbol()));
      if (auto params = op.getParametersAttr(); params && !params.empty())
        decl->setAttr("aether.custom_params", params);
      break;
    }

    auto call = rewriter.create<func::CallOp>(loc, decl.getSymName(), TypeRange{}, callArgs);
    call->setAttr("aether.custom_symbol", rewriter.getStringAttr(op.getSymbol()));
    if (auto params = op.getParametersAttr(); params && !params.empty())
      call->setAttr("aether.custom_params", params);
    SmallVector<Value> outTensors;
    for (int64_t k : outKind) {
      if (k < 0) {
        outTensors.push_back(rewriter.create<arith::ConstantIntOp>(loc, 0, 1));
      } else {
        auto [rt, buf] = outBufs[k];
        outTensors.push_back(rewriter.create<bufferization::ToTensorOp>(
            loc, rt, buf, /*restrict=*/true, /*writable=*/true));
      }
    }
    rewriter.replaceOp(op, outTensors);
    return success();
  }
};

} // namespace

namespace aether {
namespace midend {
namespace detail {

void populateAetherControlFlowPatterns(TypeConverter &converter,
                                       RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<LowerAllReduceOp, LowerAllGatherOp, LowerAllToAllOp,
               LowerCondOp, LowerWhileOp, LowerYieldOp, LowerChainCreateOp,
               LowerBufferSliceStoreOp, LowerCallOp, LowerGenericCustomOp>(converter, ctx);
}

} // namespace detail
} // namespace midend
} // namespace aether
