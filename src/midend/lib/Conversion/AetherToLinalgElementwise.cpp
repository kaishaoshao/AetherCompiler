//===----------------------------------------------------------------------===//
// AetherToLinalg — Elementwise, Activation, Cast & Layout Lowering Patterns
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"

using namespace mlir;
using namespace aether;
using namespace aether::midend::detail;

namespace {

template <typename AetherOp, typename FloatArithOp, typename IntArithOp>
struct LowerBinaryElemOp : public OpConversionPattern<AetherOp> {
  using OpConversionPattern<AetherOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(AetherOp op, typename AetherOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getLhs());
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(3, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    bool isInt = isa<IntegerType>(outTy.getElementType());

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = isInt ? Value(nb.create<IntArithOp>(loc, args[0], args[1]))
                            : Value(nb.create<FloatArithOp>(loc, args[0], args[1]));
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerScaleOp : public OpConversionPattern<aether::ScaleOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ScaleOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value factor = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), op.getFactor().convertToDouble()));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = nb.create<arith::MulFOp>(loc, args[0], factor);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerReluOp : public OpConversionPattern<aether::ReluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value zero = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = nb.create<arith::MaximumFOp>(loc, args[0], zero);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerSiluOp : public OpConversionPattern<aether::SiluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SiluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value one = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), 1.0));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value neg = nb.create<arith::NegFOp>(loc, args[0]);
          Value expv = nb.create<math::ExpOp>(loc, neg);
          Value denom = nb.create<arith::AddFOp>(loc, one, expv);
          Value res = nb.create<arith::DivFOp>(loc, args[0], denom);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerRebindOp : public OpConversionPattern<aether::RebindOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::RebindOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    auto outTy = getTypeConverter()->convertType(op.getResult().getType());
    if (!outTy)
      return failure();
    if (input.getType() == outTy) {
      rewriter.replaceOp(op, input);
      return success();
    }
    if (isa<RankedTensorType>(input.getType()) && isa<RankedTensorType>(outTy)) {
      rewriter.replaceOpWithNewOp<tensor::CastOp>(op, outTy, input);
      return success();
    }
    return rewriter.notifyMatchFailure(op, "unsupported rebind type conversion");
  }
};

struct LowerCastOp : public OpConversionPattern<aether::CastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CastOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    Type srcElem = inTy.getElementType();
    Type dstElem = outTy.getElementType();
    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value v = args[0];
          Value res = v;
          if (dstElem.isInteger(1)) {
            if (isa<FloatType>(srcElem)) {
              Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(srcElem, 0.0));
              res = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, v, zero);
            } else if (isa<IntegerType>(srcElem)) {
              Value zero = nb.create<arith::ConstantOp>(loc, nb.getIntegerAttr(srcElem, 0));
              res = nb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, v, zero);
            }
          } else if (isa<FloatType>(srcElem) && isa<FloatType>(dstElem)) {
            if (srcElem.getIntOrFloatBitWidth() < dstElem.getIntOrFloatBitWidth())
              res = nb.create<arith::ExtFOp>(loc, dstElem, v);
            else if (srcElem.getIntOrFloatBitWidth() > dstElem.getIntOrFloatBitWidth())
              res = nb.create<arith::TruncFOp>(loc, dstElem, v);
          } else if (isa<IntegerType>(srcElem) && isa<FloatType>(dstElem)) {
            res = srcElem.isInteger(1) ? Value(nb.create<arith::UIToFPOp>(loc, dstElem, v))
                                       : Value(nb.create<arith::SIToFPOp>(loc, dstElem, v));
          } else if (isa<FloatType>(srcElem) && isa<IntegerType>(dstElem)) {
            res = nb.create<arith::FPToSIOp>(loc, dstElem, v);
          } else if (isa<IntegerType>(srcElem) && isa<IntegerType>(dstElem)) {
            unsigned sw = srcElem.getIntOrFloatBitWidth();
            unsigned dw = dstElem.getIntOrFloatBitWidth();
            if (sw < dw)
              res = sw == 1 ? Value(nb.create<arith::ExtUIOp>(loc, dstElem, v))
                            : Value(nb.create<arith::ExtSIOp>(loc, dstElem, v));
            else if (sw > dw)
              res = nb.create<arith::TruncIOp>(loc, dstElem, v);
          }
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

static Value findDynamicDimFromUsers(aether::BroadcastToOp op, int64_t dimIdx,
                                     ConversionPatternRewriter &rewriter) {
  for (Operation *user : op.getResult().getUsers()) {
    for (Value opnd : user->getOperands()) {
      if (opnd == op.getResult())
        continue;
      Value mapped = rewriter.getRemappedValue(opnd);
      if (!mapped)
        continue;
      auto mTy = dyn_cast<RankedTensorType>(mapped.getType());
      if (!mTy || mTy.getRank() <= dimIdx)
        continue;
      // Match same axis index when ranks agree, or leading dim for 3D matmul(lhs, broadcast_to(w))
      if (mTy.getRank() == static_cast<int64_t>(cast<aether::TensorType>(op.getResult().getType()).getShape().getDims().size()) ||
          (isa<aether::MatmulOp>(user) && dimIdx == 0)) {
        if (mTy.isDynamicDim(dimIdx))
          return rewriter.create<tensor::DimOp>(op.getLoc(), mapped, dimIdx);
        return rewriter.create<arith::ConstantIndexOp>(op.getLoc(), mTy.getDimSize(dimIdx));
      }
    }
  }
  return Value();
}

struct LowerBroadcastToOp : public OpConversionPattern<aether::BroadcastToOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::BroadcastToOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }
    int64_t inRank = inTy.getRank();
    int64_t outRank = outTy.getRank();
    if (inRank > outRank)
      return rewriter.notifyMatchFailure(op, "broadcast_to input rank exceeds output rank");

    // 仅支持静态输出维或从输入同维继承的动态维
    SmallVector<Value> dynDims;
    int64_t offset = outRank - inRank;
    for (int64_t i = 0; i < outRank; ++i) {
      if (outTy.isDynamicDim(i)) {
        int64_t inIdx = i - offset;
        if (inIdx >= 0 && inTy.getDimSize(inIdx) != 1) {
          dynDims.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getInput(), inIdx));
        } else if (Value inferred = findDynamicDimFromUsers(op, i, rewriter)) {
          dynDims.push_back(inferred);
        } else {
          return rewriter.notifyMatchFailure(op, "cannot infer dynamic broadcast dim without runtime value");
        }
      }
    }
    Value init = rewriter.create<tensor::EmptyOp>(op.getLoc(), outTy, dynDims);

    SmallVector<AffineExpr> inExprs;
    for (int64_t i = 0; i < inRank; ++i) {
      if (inTy.getDimSize(i) == 1 && outTy.getDimSize(i + offset) != 1)
        inExprs.push_back(rewriter.getAffineConstantExpr(0));
      else
        inExprs.push_back(rewriter.getAffineDimExpr(i + offset));
    }
    auto inMap = AffineMap::get(outRank, 0, inExprs, rewriter.getContext());
    auto outMap = rewriter.getMultiDimIdentityMap(outRank);
    SmallVector<AffineMap> maps = {inMap, outMap};
    SmallVector<utils::IteratorType> iters(outRank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          nb.create<linalg::YieldOp>(loc, args[0]);
        });
    generic->setAttr("aether.semantic_op", rewriter.getStringAttr("broadcast_to"));
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerSliceOp : public OpConversionPattern<aether::SliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SliceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    int64_t axis = op.getAxis();
    int64_t start = op.getStart();
    int64_t end = op.getEnd();

    SmallVector<OpFoldResult> offsets, sizes, strides;
    for (int64_t i = 0; i < rank; ++i) {
      strides.push_back(rewriter.getIndexAttr(1));
      if (i == axis) {
        offsets.push_back(rewriter.getIndexAttr(start));
        sizes.push_back(rewriter.getIndexAttr(end - start));
      } else {
        offsets.push_back(rewriter.getIndexAttr(0));
        if (inTy.isDynamicDim(i))
          sizes.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getInput(), i).getResult());
        else
          sizes.push_back(rewriter.getIndexAttr(inTy.getDimSize(i)));
      }
    }
    auto slice = rewriter.create<tensor::ExtractSliceOp>(
        op.getLoc(), outTy, adaptor.getInput(), offsets, sizes, strides);
    rewriter.replaceOp(op, slice.getResult());
    return success();
  }
};


struct LowerUnaryMathOp : public ConversionPattern {
  LowerUnaryMathOp(TypeConverter &tc, MLIRContext *ctx, StringRef opName)
      : ConversionPattern(tc, opName, /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op->getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op->getLoc(), outTy, operands[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    StringRef name = op->getName().getStringRef();

    auto generic = rewriter.create<linalg::GenericOp>(
        op->getLoc(), outTy, ValueRange{operands[0]}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value x = args[0];
          Type et = x.getType();
          Value res = x;
          if (name == "aether.neg") {
            res = nb.create<arith::NegFOp>(loc, x);
          } else if (name == "aether.exp") {
            res = nb.create<math::ExpOp>(loc, x);
          } else if (name == "aether.sqrt") {
            res = nb.create<math::SqrtOp>(loc, x);
          } else if (name == "aether.tanh") {
            // 溢出安全的纯 exp 实现：tanh(x) = select(x < 0, -t, t), t = (1 - exp(-2|x|)) / (1 + exp(-2|x|))
            Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value negTwo = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, -2.0));
            Value ax = nb.create<math::AbsFOp>(loc, x);
            Value e = nb.create<math::ExpOp>(loc, nb.create<arith::MulFOp>(loc, negTwo, ax));
            Value t = nb.create<arith::DivFOp>(
                loc, nb.create<arith::SubFOp>(loc, one, e), nb.create<arith::AddFOp>(loc, one, e));
            Value isNeg = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, zero);
            res = nb.create<arith::SelectOp>(loc, isNeg, nb.create<arith::NegFOp>(loc, t), t);
          } else if (name == "aether.sigmoid") {
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value neg = nb.create<arith::NegFOp>(loc, x);
            Value ex = nb.create<math::ExpOp>(loc, neg);
            res = nb.create<arith::DivFOp>(loc, one, nb.create<arith::AddFOp>(loc, one, ex));
          } else if (name == "aether.gelu") {
            // Fast tanh GELU (freestanding overflow-free exp form, zero libm tanhf dependency)
            Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
            Value half = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.5));
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value negTwo = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, -2.0));
            Value c0 = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.7978845608));
            Value c1 = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.044715));
            Value x2 = nb.create<arith::MulFOp>(loc, x, x);
            Value x3 = nb.create<arith::MulFOp>(loc, x2, x);
            Value inner = nb.create<arith::MulFOp>(loc, c0, nb.create<arith::AddFOp>(loc, x, nb.create<arith::MulFOp>(loc, c1, x3)));
            Value aIn = nb.create<math::AbsFOp>(loc, inner);
            Value e = nb.create<math::ExpOp>(loc, nb.create<arith::MulFOp>(loc, negTwo, aIn));
            Value t = nb.create<arith::DivFOp>(
                loc, nb.create<arith::SubFOp>(loc, one, e), nb.create<arith::AddFOp>(loc, one, e));
            Value isNeg = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, inner, zero);
            Value th = nb.create<arith::SelectOp>(loc, isNeg, nb.create<arith::NegFOp>(loc, t), t);
            res = nb.create<arith::MulFOp>(loc, nb.create<arith::MulFOp>(loc, half, x), nb.create<arith::AddFOp>(loc, one, th));
          }
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerSoftplusCustomOp : public OpConversionPattern<aether::CustomOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getSymbol() != "softplus" || adaptor.getOperands().size() != 1 || op.getNumResults() != 1)
      return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Value inp = adaptor.getOperands()[0];
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, inp);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{inp}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          // 数值稳定无溢出 softplus(x) = max(x, 0) + log(1 + exp(-|x|))
          Value x = args[0];
          Type et = x.getType();
          Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
          Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
          Value maxX0 = nb.create<arith::MaximumFOp>(loc, x, zero);
          Value negAbs = nb.create<arith::NegFOp>(loc, nb.create<math::AbsFOp>(loc, x));
          Value ex = nb.create<math::ExpOp>(loc, negAbs);
          Value lg = nb.create<math::LogOp>(loc, nb.create<arith::AddFOp>(loc, one, ex));
          Value sp = nb.create<arith::AddFOp>(loc, maxX0, lg);
          nb.create<linalg::YieldOp>(loc, sp);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerReshapeOp : public OpConversionPattern<aether::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ReshapeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, input);
      return success();
    }

    // Build shape tensor for tensor.reshape (supports at most 1 dynamic dim inferred from total numel)
    Value totalElems = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    for (int64_t i = 0; i < inTy.getRank(); ++i) {
      Value d = inTy.isDynamicDim(i)
                    ? Value(rewriter.create<tensor::DimOp>(loc, input, i))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, inTy.getDimSize(i)));
      totalElems = rewriter.create<arith::MulIOp>(loc, totalElems, d);
    }
    int64_t dynIdx = -1;
    Value knownProd = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    SmallVector<Value> shapeVals(outTy.getRank());
    for (int64_t i = 0; i < outTy.getRank(); ++i) {
      if (outTy.isDynamicDim(i)) {
        if (dynIdx != -1)
          return rewriter.notifyMatchFailure(op, "reshape lowering supports at most one dynamic dim");
        dynIdx = i;
      } else {
        Value c = rewriter.create<arith::ConstantIndexOp>(loc, outTy.getDimSize(i));
        shapeVals[i] = c;
        knownProd = rewriter.create<arith::MulIOp>(loc, knownProd, c);
      }
    }
    if (dynIdx != -1)
      shapeVals[dynIdx] = rewriter.create<arith::DivUIOp>(loc, totalElems, knownProd);

    SmallVector<Value> shapeI64;
    for (Value v : shapeVals)
      shapeI64.push_back(rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), v));
    Value shapeTensor = rewriter.create<tensor::FromElementsOp>(loc, shapeI64);
    auto reshaped = rewriter.create<tensor::ReshapeOp>(loc, outTy, input, shapeTensor);
    rewriter.replaceOp(op, reshaped.getResult());
    return success();
  }
};

struct LowerConcatOp : public OpConversionPattern<aether::ConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ConcatOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto ins = adaptor.getInputs();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;

    SmallVector<Value> dynDims;
    for (int64_t i = 0; i < rank; ++i) {
      if (!outTy.isDynamicDim(i)) continue;
      if (i == axis) {
        Value sumD = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        for (Value v : ins)
          sumD = rewriter.create<arith::AddIOp>(loc, sumD, rewriter.create<tensor::DimOp>(loc, v, axis));
        dynDims.push_back(sumD);
      } else {
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, ins.front(), i));
      }
    }
    Value acc = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value curOff = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    for (Value v : ins) {
      auto vTy = cast<RankedTensorType>(v.getType());
      SmallVector<OpFoldResult> offsets, sizes, strides;
      Value stepSz = vTy.isDynamicDim(axis)
                         ? Value(rewriter.create<tensor::DimOp>(loc, v, axis))
                         : Value(rewriter.create<arith::ConstantIndexOp>(loc, vTy.getDimSize(axis)));
      for (int64_t i = 0; i < rank; ++i) {
        strides.push_back(rewriter.getIndexAttr(1));
        if (i == axis) {
          offsets.push_back(curOff);
          sizes.push_back(vTy.isDynamicDim(i) ? OpFoldResult(stepSz) : OpFoldResult(rewriter.getIndexAttr(vTy.getDimSize(i))));
        } else {
          offsets.push_back(rewriter.getIndexAttr(0));
          sizes.push_back(vTy.isDynamicDim(i)
                              ? OpFoldResult(rewriter.create<tensor::DimOp>(loc, v, i).getResult())
                              : OpFoldResult(rewriter.getIndexAttr(vTy.getDimSize(i))));
        }
      }
      acc = rewriter.create<tensor::InsertSliceOp>(loc, v, acc, offsets, sizes, strides);
      curOff = rewriter.create<arith::AddIOp>(loc, curOff, stepSz);
    }
    rewriter.replaceOp(op, acc);
    return success();
  }
};

struct LowerTransposeOp : public OpConversionPattern<aether::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::TransposeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    auto perm = op.getPerm();
    Value empty = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput(), perm);
    auto tr = rewriter.create<linalg::TransposeOp>(
        op.getLoc(), adaptor.getInput(), empty, perm);
    rewriter.replaceOp(op, tr.getResult());
    return success();
  }
};

} // namespace

namespace aether {
namespace midend {
namespace detail {

void populateAetherElementwisePatterns(TypeConverter &converter,
                                       RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<LowerBinaryElemOp<aether::AddOp, arith::AddFOp, arith::AddIOp>,
               LowerBinaryElemOp<aether::SubOp, arith::SubFOp, arith::SubIOp>,
               LowerBinaryElemOp<aether::MulOp, arith::MulFOp, arith::MulIOp>,
               LowerBinaryElemOp<aether::DivOp, arith::DivFOp, arith::DivSIOp>,
               LowerScaleOp, LowerReluOp, LowerSiluOp, LowerCastOp, LowerRebindOp,
               LowerBroadcastToOp, LowerSliceOp, LowerSoftplusCustomOp,
               LowerReshapeOp, LowerConcatOp, LowerTransposeOp>(converter, ctx);
  for (StringRef uOp : {"aether.neg", "aether.exp", "aether.sqrt", "aether.tanh",
                        "aether.sigmoid", "aether.gelu"})
    patterns.add<LowerUnaryMathOp>(converter, ctx, uOp);
}

} // namespace detail
} // namespace midend
} // namespace aether
