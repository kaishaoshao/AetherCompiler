//===----------------------------------------------------------------------===//
// AetherToLinalgConvReduce: Lowering for `reduce_sum`, `reduce_mean`,
// `conv1d` (NCL, groups/stride/padding/dilation/bias), `conv2d` (NCHW),
// and cross-device `transfer` ops.
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"

namespace aether {
namespace midend {
namespace detail {

using namespace mlir;

static Value createZeroConstant(OpBuilder &b, Location loc, Type elemTy) {
  if (auto ft = dyn_cast<FloatType>(elemTy))
    return b.create<arith::ConstantOp>(loc, b.getFloatAttr(ft, 0.0));
  if (auto it = dyn_cast<IntegerType>(elemTy))
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(it, 0));
  return Value();
}

static Value createDimIndex(OpBuilder &b, Location loc, Value tensorVal, int64_t dim) {
  auto rt = cast<RankedTensorType>(tensorVal.getType());
  if (!rt.isDynamicDim(dim))
    return b.create<arith::ConstantIndexOp>(loc, rt.getDimSize(dim));
  return b.create<tensor::DimOp>(loc, tensorVal, dim);
}

static Value buildOutputEmptyForReduce(OpBuilder &b, Location loc, RankedTensorType outTy,
                                       Value inVal, int64_t axis, bool keepdims) {
  auto inTy = cast<RankedTensorType>(inVal.getType());
  SmallVector<Value> dynDims;
  int64_t outIdx = 0;
  for (int64_t i = 0; i < inTy.getRank(); ++i) {
    if (i == axis) {
      if (keepdims) {
        if (outTy.isDynamicDim(outIdx))
          dynDims.push_back(b.create<arith::ConstantIndexOp>(loc, 1));
        outIdx++;
      }
      continue;
    }
    if (outTy.isDynamicDim(outIdx))
      dynDims.push_back(b.create<tensor::DimOp>(loc, inVal, i));
    outIdx++;
  }
  return b.create<tensor::EmptyOp>(loc, outTy, dynDims);
}

template <typename ReduceOpTy, bool IsMean>
struct LowerReduceOp : public OpConversionPattern<ReduceOpTy> {
  using OpConversionPattern<ReduceOpTy>::OpConversionPattern;

  LogicalResult matchAndRewrite(ReduceOpTy op,
                                typename OpConversionPattern<ReduceOpTy>::OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;
    bool keepdims = op.getKeepdims();
    Type elemTy = outTy.getElementType();
    bool isFloat = isa<FloatType>(elemTy);

    Value zero = createZeroConstant(rewriter, loc, elemTy);
    if (!zero) return failure();

    Value empty = buildOutputEmptyForReduce(rewriter, loc, outTy, input, axis, keepdims);
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);

    SmallVector<AffineExpr> outExprs;
    SmallVector<utils::IteratorType> iterTypes;
    for (int64_t i = 0; i < rank; ++i) {
      if (i == axis) {
        iterTypes.push_back(utils::IteratorType::reduction);
        if (keepdims)
          outExprs.push_back(rewriter.getAffineConstantExpr(0));
      } else {
        iterTypes.push_back(utils::IteratorType::parallel);
        outExprs.push_back(rewriter.getAffineDimExpr(i));
      }
    }
    AffineMap inMap = rewriter.getMultiDimIdentityMap(rank);
    AffineMap outMap = AffineMap::get(rank, 0, outExprs, rewriter.getContext());

    Value reduced = rewriter
                        .create<linalg::GenericOp>(
                            loc, TypeRange{outTy}, ValueRange{input}, ValueRange{filled},
                            ArrayRef<AffineMap>{inMap, outMap}, iterTypes,
                            [&](OpBuilder &bb, Location bloc, ValueRange args) {
                              Value acc = isFloat
                                              ? bb.create<arith::AddFOp>(bloc, args[0], args[1]).getResult()
                                              : bb.create<arith::AddIOp>(bloc, args[0], args[1]).getResult();
                              bb.create<linalg::YieldOp>(bloc, acc);
                            })
                        .getResult(0);

    if (!IsMean || !isFloat) {
      rewriter.replaceOp(op, reduced);
      return success();
    }

    Value axisDimIdx = createDimIndex(rewriter, loc, input, axis);
    Value axisDimI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), axisDimIdx);
    Value axisDenom = rewriter.create<arith::SIToFPOp>(loc, elemTy, axisDimI64);
    Value meanEmpty = buildOutputEmptyForReduce(rewriter, loc, outTy, input, axis, keepdims);
    AffineMap idOut = rewriter.getMultiDimIdentityMap(outTy.getRank());
    SmallVector<utils::IteratorType> parOut(outTy.getRank(), utils::IteratorType::parallel);
    Value meanVal = rewriter
                        .create<linalg::GenericOp>(
                            loc, TypeRange{outTy}, ValueRange{reduced}, ValueRange{meanEmpty},
                            ArrayRef<AffineMap>{idOut, idOut}, parOut,
                            [&](OpBuilder &bb, Location bloc, ValueRange args) {
                              Value q = bb.create<arith::DivFOp>(bloc, args[0], axisDenom);
                              bb.create<linalg::YieldOp>(bloc, q);
                            })
                        .getResult(0);
    rewriter.replaceOp(op, meanVal);
    return success();
  }
};

static Value maybeAddChannelBias(OpBuilder &b, Location loc, Value convOut, Value bias,
                                 int64_t channelDim) {
  auto outTy = cast<RankedTensorType>(convOut.getType());
  int64_t rank = outTy.getRank();
  AffineMap idMap = b.getMultiDimIdentityMap(rank);
  AffineMap biasMap = AffineMap::get(rank, 0, {b.getAffineDimExpr(channelDim)}, b.getContext());
  SmallVector<utils::IteratorType> par(rank, utils::IteratorType::parallel);
  return b.create<linalg::GenericOp>(
              loc, TypeRange{outTy}, ValueRange{bias}, ValueRange{convOut},
              ArrayRef<AffineMap>{biasMap, idMap}, par,
              [&](OpBuilder &bb, Location bloc, ValueRange args) {
                Value s = bb.create<arith::AddFOp>(bloc, args[1], args[0]);
                bb.create<linalg::YieldOp>(bloc, s);
              })
      .getResult(0);
}

struct LowerConv1dOp : public OpConversionPattern<aether::Conv1dOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::Conv1dOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();   // [B, C_in, L]
    Value weight = adaptor.getWeight(); // [C_out, C_in/G, K]
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    Type elemTy = outTy.getElementType();
    if (!isa<FloatType>(elemTy)) return failure();

    int64_t stride = op.getStride();
    int64_t padding = op.getPadding();
    int64_t dilation = op.getDilation();
    int64_t groups = std::max<int64_t>(1, op.getGroups());

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cStride = rewriter.create<arith::ConstantIndexOp>(loc, stride);
    Value cPad = rewriter.create<arith::ConstantIndexOp>(loc, padding);
    Value cDil = rewriter.create<arith::ConstantIndexOp>(loc, dilation);
    Value cGroups = rewriter.create<arith::ConstantIndexOp>(loc, groups);

    Value bDim = createDimIndex(rewriter, loc, input, 0);
    Value lInDim = createDimIndex(rewriter, loc, input, 2);
    Value cOutDim = createDimIndex(rewriter, loc, weight, 0);
    Value cInPerG = createDimIndex(rewriter, loc, weight, 1);
    Value kDim = createDimIndex(rewriter, loc, weight, 2);
    Value ocPerG = rewriter.create<arith::DivSIOp>(loc, cOutDim, cGroups);

    // Compute L_out = floor((L_in + 2*pad - dil*(K-1) - 1) / stride) + 1
    Value twoPad = rewriter.create<arith::MulIOp>(loc, cPad, rewriter.create<arith::ConstantIndexOp>(loc, 2));
    Value effK = rewriter.create<arith::MulIOp>(loc, cDil, rewriter.create<arith::SubIOp>(loc, kDim, c1));
    Value numer = rewriter.create<arith::SubIOp>(loc, rewriter.create<arith::SubIOp>(loc, rewriter.create<arith::AddIOp>(loc, lInDim, twoPad), effK), c1);
    Value lOutDim = rewriter.create<arith::AddIOp>(loc, rewriter.create<arith::DivSIOp>(loc, numer, cStride), c1);

    SmallVector<Value> outDynDims;
    if (outTy.isDynamicDim(0)) outDynDims.push_back(bDim);
    if (outTy.isDynamicDim(1)) outDynDims.push_back(cOutDim);
    if (outTy.isDynamicDim(2)) outDynDims.push_back(lOutDim);

    Value zero = createZeroConstant(rewriter, loc, elemTy);
    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, outDynDims);
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);

    // Build explicit group-general Conv1d using scf.for loops over (b, oc, ol) with inner reduction (icg, k)
    // Pure SSA tensor.insert inside scf.for lowers cleanly through one-shot-bufferize to in-place memref.store!
    Value convRes = filled;
    Value c1Step = c1;
    // Actually use linalg.generic over output [B, C_out, L_out] for automatic bufferization & fusion!
    AffineMap id3 = rewriter.getMultiDimIdentityMap(3);
    SmallVector<utils::IteratorType> par3(3, utils::IteratorType::parallel);
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, TypeRange{outTy}, ValueRange{}, ValueRange{filled},
        ArrayRef<AffineMap>{id3}, par3,
        [&](OpBuilder &bb, Location bloc, ValueRange) {
          Value bIdx = bb.create<linalg::IndexOp>(bloc, 0);
          Value ocIdx = bb.create<linalg::IndexOp>(bloc, 1);
          Value olIdx = bb.create<linalg::IndexOp>(bloc, 2);
          Value gIdx = bb.create<arith::DivSIOp>(bloc, ocIdx, ocPerG);
          Value icBase = bb.create<arith::MulIOp>(bloc, gIdx, cInPerG);
          Value olStride = bb.create<arith::SubIOp>(bloc, bb.create<arith::MulIOp>(bloc, olIdx, cStride), cPad);

          auto icLoop = bb.create<scf::ForOp>(
              bloc, c0, cInPerG, c1Step, ValueRange{zero},
              [&](OpBuilder &ib, Location iloc, Value icg, ValueRange icAcc) {
                Value ic = ib.create<arith::AddIOp>(iloc, icBase, icg);
                auto kLoop = ib.create<scf::ForOp>(
                    iloc, c0, kDim, c1Step, ValueRange{icAcc[0]},
                    [&](OpBuilder &kb, Location kloc, Value k, ValueRange kAcc) {
                      Value il = kb.create<arith::AddIOp>(kloc, olStride, kb.create<arith::MulIOp>(kloc, k, cDil));
                      Value ge0 = kb.create<arith::CmpIOp>(kloc, arith::CmpIPredicate::sge, il, c0);
                      Value ltL = kb.create<arith::CmpIOp>(kloc, arith::CmpIPredicate::slt, il, lInDim);
                      Value ok = kb.create<arith::AndIOp>(kloc, ge0, ltL);
                      auto ifVal = kb.create<scf::IfOp>(
                          kloc, ok,
                          [&](OpBuilder &tb, Location tloc) {
                            Value xv = tb.create<tensor::ExtractOp>(tloc, input, ValueRange{bIdx, ic, il});
                            Value wv = tb.create<tensor::ExtractOp>(tloc, weight, ValueRange{ocIdx, icg, k});
                            Value prod = tb.create<arith::MulFOp>(tloc, xv, wv);
                            tb.create<scf::YieldOp>(tloc, tb.create<arith::AddFOp>(tloc, kAcc[0], prod).getResult());
                          },
                          [&](OpBuilder &eb, Location eloc) {
                            eb.create<scf::YieldOp>(eloc, kAcc[0]);
                          });
                      kb.create<scf::YieldOp>(kloc, ifVal.getResult(0));
                    });
                ib.create<scf::YieldOp>(iloc, kLoop.getResult(0));
              });
          bb.create<linalg::YieldOp>(bloc, icLoop.getResult(0));
        });
    gen->setAttr("aether.semantic_op", rewriter.getStringAttr("conv1d"));
    convRes = gen.getResult(0);

    if (Value bias = adaptor.getBias())
      convRes = maybeAddChannelBias(rewriter, loc, convRes, bias, /*channelDim=*/1);
    rewriter.replaceOp(op, convRes);
    return success();
  }
};

struct LowerConv2dOp : public OpConversionPattern<aether::Conv2dOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::Conv2dOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();   // [B, C_in, H, W]
    Value weight = adaptor.getWeight(); // [C_out, C_in/G, KH, KW]
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    Type elemTy = outTy.getElementType();
    if (!isa<FloatType>(elemTy)) return failure();

    auto strides = op.getStride();
    auto pads = op.getPadding();
    auto dils = op.getDilation();
    int64_t sh = strides.size() > 0 ? strides[0] : 1;
    int64_t sw = strides.size() > 1 ? strides[1] : sh;
    int64_t ph = pads.size() > 0 ? pads[0] : 0;
    int64_t pw = pads.size() > 1 ? pads[1] : ph;
    int64_t dh = dils.size() > 0 ? dils[0] : 1;
    int64_t dw = dils.size() > 1 ? dils[1] : dh;
    int64_t groups = std::max<int64_t>(1, op.getGroups());

    auto ci = [&](int64_t v) { return rewriter.create<arith::ConstantIndexOp>(loc, v); };
    Value c0 = ci(0), c1 = ci(1), c2 = ci(2);
    Value cSh = ci(sh), cSw = ci(sw), cPh = ci(ph), cPw = ci(pw), cDh = ci(dh), cDw = ci(dw);
    Value cG = ci(groups);

    Value bDim = createDimIndex(rewriter, loc, input, 0);
    Value hInDim = createDimIndex(rewriter, loc, input, 2);
    Value wInDim = createDimIndex(rewriter, loc, input, 3);
    Value cOutDim = createDimIndex(rewriter, loc, weight, 0);
    Value cInPerG = createDimIndex(rewriter, loc, weight, 1);
    Value khDim = createDimIndex(rewriter, loc, weight, 2);
    Value kwDim = createDimIndex(rewriter, loc, weight, 3);
    Value ocPerG = rewriter.create<arith::DivSIOp>(loc, cOutDim, cG);

    auto outDimCalc = [&](Value inD, Value kD, Value pV, Value dV, Value sV) -> Value {
      Value num = rewriter.create<arith::SubIOp>(
          loc,
          rewriter.create<arith::SubIOp>(
              loc, rewriter.create<arith::AddIOp>(loc, inD, rewriter.create<arith::MulIOp>(loc, pV, c2)),
              rewriter.create<arith::MulIOp>(loc, dV, rewriter.create<arith::SubIOp>(loc, kD, c1))),
          c1);
      return rewriter.create<arith::AddIOp>(loc, rewriter.create<arith::DivSIOp>(loc, num, sV), c1);
    };
    Value hOutDim = outDimCalc(hInDim, khDim, cPh, cDh, cSh);
    Value wOutDim = outDimCalc(wInDim, kwDim, cPw, cDw, cSw);

    SmallVector<Value> outDynDims;
    if (outTy.isDynamicDim(0)) outDynDims.push_back(bDim);
    if (outTy.isDynamicDim(1)) outDynDims.push_back(cOutDim);
    if (outTy.isDynamicDim(2)) outDynDims.push_back(hOutDim);
    if (outTy.isDynamicDim(3)) outDynDims.push_back(wOutDim);

    Value zero = createZeroConstant(rewriter, loc, elemTy);
    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, outDynDims);
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);

    AffineMap id4 = rewriter.getMultiDimIdentityMap(4);
    SmallVector<utils::IteratorType> par4(4, utils::IteratorType::parallel);
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, TypeRange{outTy}, ValueRange{}, ValueRange{filled},
        ArrayRef<AffineMap>{id4}, par4,
        [&](OpBuilder &bb, Location bloc, ValueRange) {
          Value bIdx = bb.create<linalg::IndexOp>(bloc, 0);
          Value ocIdx = bb.create<linalg::IndexOp>(bloc, 1);
          Value ohIdx = bb.create<linalg::IndexOp>(bloc, 2);
          Value owIdx = bb.create<linalg::IndexOp>(bloc, 3);
          Value gIdx = bb.create<arith::DivSIOp>(bloc, ocIdx, ocPerG);
          Value icBase = bb.create<arith::MulIOp>(bloc, gIdx, cInPerG);
          Value ohBase = bb.create<arith::SubIOp>(bloc, bb.create<arith::MulIOp>(bloc, ohIdx, cSh), cPh);
          Value owBase = bb.create<arith::SubIOp>(bloc, bb.create<arith::MulIOp>(bloc, owIdx, cSw), cPw);

          auto icLoop = bb.create<scf::ForOp>(
              bloc, c0, cInPerG, c1, ValueRange{zero},
              [&](OpBuilder &ib, Location iloc, Value icg, ValueRange icAcc) {
                Value ic = ib.create<arith::AddIOp>(iloc, icBase, icg);
                auto khLoop = ib.create<scf::ForOp>(
                    iloc, c0, khDim, c1, ValueRange{icAcc[0]},
                    [&](OpBuilder &hb, Location hloc, Value kh, ValueRange hAcc) {
                      Value ih = hb.create<arith::AddIOp>(hloc, ohBase, hb.create<arith::MulIOp>(hloc, kh, cDh));
                      Value ihOk = hb.create<arith::AndIOp>(
                          hloc,
                          hb.create<arith::CmpIOp>(hloc, arith::CmpIPredicate::sge, ih, c0),
                          hb.create<arith::CmpIOp>(hloc, arith::CmpIPredicate::slt, ih, hInDim));
                      auto kwIf = hb.create<scf::IfOp>(
                          hloc, ihOk,
                          [&](OpBuilder &htb, Location htloc) {
                            auto kwLoop = htb.create<scf::ForOp>(
                                htloc, c0, kwDim, c1, ValueRange{hAcc[0]},
                                [&](OpBuilder &wb, Location wloc, Value kw, ValueRange wAcc) {
                                  Value iw = wb.create<arith::AddIOp>(wloc, owBase, wb.create<arith::MulIOp>(wloc, kw, cDw));
                                  Value iwOk = wb.create<arith::AndIOp>(
                                      wloc,
                                      wb.create<arith::CmpIOp>(wloc, arith::CmpIPredicate::sge, iw, c0),
                                      wb.create<arith::CmpIOp>(wloc, arith::CmpIPredicate::slt, iw, wInDim));
                                  auto ifV = wb.create<scf::IfOp>(
                                      wloc, iwOk,
                                      [&](OpBuilder &tb, Location tloc) {
                                        Value xv = tb.create<tensor::ExtractOp>(tloc, input, ValueRange{bIdx, ic, ih, iw});
                                        Value wv = tb.create<tensor::ExtractOp>(tloc, weight, ValueRange{ocIdx, icg, kh, kw});
                                        Value p = tb.create<arith::MulFOp>(tloc, xv, wv);
                                        tb.create<scf::YieldOp>(tloc, tb.create<arith::AddFOp>(tloc, wAcc[0], p).getResult());
                                      },
                                      [&](OpBuilder &eb, Location eloc) {
                                        eb.create<scf::YieldOp>(eloc, wAcc[0]);
                                      });
                                  wb.create<scf::YieldOp>(wloc, ifV.getResult(0));
                                });
                            htb.create<scf::YieldOp>(htloc, kwLoop.getResult(0));
                          },
                          [&](OpBuilder &eb, Location eloc) {
                            eb.create<scf::YieldOp>(eloc, hAcc[0]);
                          });
                      hb.create<scf::YieldOp>(hloc, kwIf.getResult(0));
                    });
                ib.create<scf::YieldOp>(iloc, khLoop.getResult(0));
              });
          bb.create<linalg::YieldOp>(bloc, icLoop.getResult(0));
        });
    gen->setAttr("aether.semantic_op", rewriter.getStringAttr("conv2d"));
    Value convRes = gen.getResult(0);

    if (Value bias = adaptor.getBias())
      convRes = maybeAddChannelBias(rewriter, loc, convRes, bias, /*channelDim=*/1);
    rewriter.replaceOp(op, convRes);
    return success();
  }
};

struct LowerTransferOp : public OpConversionPattern<aether::TransferOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::TransferOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    SmallVector<Value> dynDims;
    for (int64_t i = 0; i < outTy.getRank(); ++i)
      if (outTy.isDynamicDim(i))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, input, i));

    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    AffineMap idMap = rewriter.getMultiDimIdentityMap(outTy.getRank());
    SmallVector<utils::IteratorType> par(outTy.getRank(), utils::IteratorType::parallel);
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, TypeRange{outTy}, ValueRange{input}, ValueRange{empty},
        ArrayRef<AffineMap>{idMap, idMap}, par,
        [&](OpBuilder &bb, Location bloc, ValueRange args) {
          bb.create<linalg::YieldOp>(bloc, args[0]);
        });
    gen->setAttr("aether.semantic_op", rewriter.getStringAttr("transfer"));
    rewriter.replaceOp(op, gen.getResult(0));
    return success();
  }
};

void populateAetherConvReducePatterns(TypeConverter &converter, RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<LowerReduceOp<aether::ReduceSumOp, /*IsMean=*/false>,
               LowerReduceOp<aether::ReduceMeanOp, /*IsMean=*/true>,
               LowerConv1dOp, LowerConv2dOp, LowerTransferOp>(converter, ctx);
}

} // namespace detail
} // namespace midend
} // namespace aether
