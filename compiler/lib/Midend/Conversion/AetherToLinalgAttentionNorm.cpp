//===----------------------------------------------------------------------===//
// AetherToLinalg — Attention, Paged KV, Norm, Embedding & RoPE Lowering Patterns
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"

using namespace mlir;
using namespace aether;
using namespace aether::midend::detail;

namespace {

struct LowerRMSNormOp : public OpConversionPattern<aether::RMSNormOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::RMSNormOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    if (rank < 2)
      return rewriter.notifyMatchFailure(op, "rms_norm reference lowering expects rank >= 2");

    Type elemTy = outTy.getElementType();
    Type f32Ty = rewriter.getF32Type();
    SmallVector<int64_t> redShape(inTy.getShape().drop_back());
    auto redTy = RankedTensorType::get(redShape, f32Ty);

    SmallVector<Value> redDynDims;
    for (int64_t i = 0; i < rank - 1; ++i) {
      if (inTy.isDynamicDim(i))
        redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getInput(), i));
    }
    Value redEmpty = rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims);
    Value zeroF32 = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value redInit = rewriter.create<linalg::FillOp>(loc, zeroF32, redEmpty).getResult(0);

    SmallVector<AffineExpr> redExprs;
    for (int64_t i = 0; i < rank - 1; ++i)
      redExprs.push_back(rewriter.getAffineDimExpr(i));
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());
    SmallVector<utils::IteratorType> redIters(rank - 1, utils::IteratorType::parallel);
    redIters.push_back(utils::IteratorType::reduction);

    auto sumSq = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{adaptor.getInput()}, ValueRange{redInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty)
            x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value sq = nb.create<arith::MulFOp>(nloc, x, x);
          Value acc = nb.create<arith::AddFOp>(nloc, args[1], sq);
          nb.create<linalg::YieldOp>(nloc, acc);
        });

    Value dIdx = rewriter.create<tensor::DimOp>(loc, adaptor.getInput(), rank - 1);
    Value dI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), dIdx);
    Value dF32 = rewriter.create<arith::SIToFPOp>(loc, f32Ty, dI64);
    Value epsF32 = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32FloatAttr(op.getEps().convertToFloat()));

    Value outEmpty = createEmptyLike(rewriter, loc, outTy, adaptor.getInput());
    auto wMap = AffineMap::get(rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);

    auto normed = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{adaptor.getInput(), sumSq.getResult(0), adaptor.getWeight()},
        ValueRange{outEmpty}, ArrayRef<AffineMap>{inMap, redMap, wMap, inMap}, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          Value w = args[2];
          if (x.getType() != f32Ty)
            x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          if (w.getType() != f32Ty)
            w = nb.create<arith::ExtFOp>(nloc, f32Ty, w);
          Value meanSq = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value denom = nb.create<arith::AddFOp>(nloc, meanSq, epsF32);
          Value invRms = nb.create<math::RsqrtOp>(nloc, denom);
          Value scaled = nb.create<arith::MulFOp>(nloc, nb.create<arith::MulFOp>(nloc, x, invRms), w);
          if (elemTy != f32Ty)
            scaled = nb.create<arith::TruncFOp>(nloc, elemTy, scaled);
          nb.create<linalg::YieldOp>(nloc, scaled);
        });
    normed->setAttr("aether.semantic_op", rewriter.getStringAttr("rms_norm"));
    normed->setAttr("aether.norm_eps", rewriter.getF32FloatAttr(op.getEps().convertToFloat()));
    rewriter.replaceOp(op, normed.getResults());
    return success();
  }
};

struct LowerFlashAttentionOp : public OpConversionPattern<aether::MatmulOp> {
  int64_t br;
  int64_t bc;
  FlashAttentionTelemetry *telemetry;

  LowerFlashAttentionOp(TypeConverter &converter, MLIRContext *ctx,
                        int64_t brTile, int64_t bcTile,
                        FlashAttentionTelemetry *tel)
      : OpConversionPattern<aether::MatmulOp>(converter, ctx, /*benefit=*/15),
        br(std::max<int64_t>(1, brTile)),
        bc(std::max<int64_t>(1, bcTile)),
        telemetry(tel) {}

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // 1. 匹配外层 out = matmul(probs, V) 的左操作数为单消费者 aether.softmax(axis=-1)
    auto softmaxOp = op.getLhs().getDefiningOp<aether::SoftmaxOp>();
    if (!softmaxOp || !softmaxOp->hasOneUse())
      return failure();

    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    auto vTy = cast<RankedTensorType>(adaptor.getRhs().getType());
    int64_t rank = outTy.getRank();
    if ((rank != 2 && rank != 3) || !outTy.getElementType().isF32() || !vTy.getElementType().isF32())
      return failure();

    int64_t smAxis = softmaxOp.getAxis();
    if (smAxis < 0) smAxis += rank;
    if (smAxis != rank - 1)
      return failure();

    // 2. 向回追踪可选的 aether.add(mask) 与 aether.scale(factor) -> 内层 qk = aether.matmul(Q, Kt)
    Value cur = softmaxOp.getInput();
    Value origMask;
    float scaleFactor = 1.0f;

    // 支持 add(scale(qk), mask) 或 scale(add(qk, mask)) 或仅 scale / 仅 add / 无修饰
    for (int step = 0; step < 2; ++step) {
      if (auto scOp = cur.getDefiningOp<aether::ScaleOp>()) {
        if (!scOp->hasOneUse())
          return failure();
        scaleFactor *= static_cast<float>(scOp.getFactor().convertToDouble());
        cur = scOp.getInput();
      } else if (auto addOp = cur.getDefiningOp<aether::AddOp>()) {
        if (!addOp->hasOneUse() || origMask)
          return failure();
        // 判断哪一侧来自 matmul/scale 链
        auto isQKBranch = [](Value v) -> bool {
          if (v.getDefiningOp<aether::MatmulOp>()) return true;
          if (auto s = v.getDefiningOp<aether::ScaleOp>())
            return s.getInput().getDefiningOp<aether::MatmulOp>() != nullptr;
          return false;
        };
        if (isQKBranch(addOp.getLhs())) {
          origMask = addOp.getRhs();
          cur = addOp.getLhs();
        } else if (isQKBranch(addOp.getRhs())) {
          origMask = addOp.getLhs();
          cur = addOp.getRhs();
        } else {
          return failure();
        }
      }
    }

    auto qkOp = cur.getDefiningOp<aether::MatmulOp>();
    if (!qkOp || !qkOp->hasOneUse())
      return failure();

    Value qVal = rewriter.getRemappedValue(qkOp.getLhs());
    Value ktVal = rewriter.getRemappedValue(qkOp.getRhs());
    Value vVal = adaptor.getRhs();
    if (!qVal || !ktVal)
      return failure();

    auto qTy = dyn_cast<RankedTensorType>(qVal.getType());
    auto ktTy = dyn_cast<RankedTensorType>(ktVal.getType());
    if (!qTy || !ktTy || qTy.getRank() != rank || ktTy.getRank() != rank ||
        !qTy.getElementType().isF32() || !ktTy.getElementType().isF32())
      return failure();

    Value maskVal;
    RankedTensorType maskTy;
    if (origMask) {
      if (auto bcMask = origMask.getDefiningOp<aether::BroadcastToOp>()) {
        if (bcMask->hasOneUse())
          origMask = bcMask.getInput();
      }
      maskVal = rewriter.getRemappedValue(origMask);
      if (!maskVal)
        return failure();
      maskTy = dyn_cast<RankedTensorType>(maskVal.getType());
      if (!maskTy || !maskTy.getElementType().isF32() ||
          (maskTy.getRank() != 2 && maskTy.getRank() != rank))
        return failure();
    }

    Location loc = op.getLoc();
    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cBr = rewriter.create<arith::ConstantIndexOp>(loc, br);
    Value cBc = rewriter.create<arith::ConstantIndexOp>(loc, bc);

    auto getDimVal = [&](Value t, RankedTensorType ty, int64_t axis) -> Value {
      if (ty.isDynamicDim(axis))
        return rewriter.create<tensor::DimOp>(loc, t, axis);
      return rewriter.create<arith::ConstantIndexOp>(loc, ty.getDimSize(axis));
    };

    const bool hasHead = (rank == 3);
    Value hDim = hasHead ? getDimVal(qVal, qTy, 0) : Value();
    Value sqDim = getDimVal(qVal, qTy, hasHead ? 1 : 0);
    Value dDim = getDimVal(qVal, qTy, hasHead ? 2 : 1);
    Value skDim = getDimVal(ktVal, ktTy, hasHead ? 2 : 1);
    Value dvDim = getDimVal(vVal, vTy, hasHead ? 2 : 1);

    // 仅分配最终输出张量 outBuf([H?, Sq, Dv])，绝不分配 [H?, Sq, Sk]！
    auto outMemTy = MemRefType::get(outTy.getShape(), rewriter.getF32Type());
    SmallVector<Value> dynDims;
    if (hasHead && outTy.isDynamicDim(0)) dynDims.push_back(hDim);
    if (outTy.isDynamicDim(hasHead ? 1 : 0)) dynDims.push_back(sqDim);
    if (outTy.isDynamicDim(hasHead ? 2 : 1)) dynDims.push_back(dvDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    // 片上/栈上微型瓦片缓冲：sTile[Br, Bc] + mVec[Br] + lVec[Br] (Br=Bc=32 时仅 4.25 KB!)
    Value sTile = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br, bc}, rewriter.getF32Type()));
    Value mVec = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br}, rewriter.getF32Type()));
    Value lVec = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br}, rewriter.getF32Type()));

    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value negInfF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-1.0e30f));
    Value scaleC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(scaleFactor));

    auto emitHeadBody = [&](Value hIdx) {
      auto qBlkLoop = rewriter.create<scf::ForOp>(loc, c0, sqDim, cBr);
      OpBuilder::InsertionGuard gQ(rewriter);
      rewriter.setInsertionPointToStart(qBlkLoop.getBody());
      Value q0 = qBlkLoop.getInductionVar();
      Value qEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, q0, cBr), sqDim);
      Value brLen = rewriter.create<arith::SubIOp>(loc, qEnd, q0);

      // 初始化当前 Query 块的状态：mVec = -inf, lVec = 0, outBuf[q0..qEnd, :] = 0
      {
        auto initI = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
        OpBuilder::InsertionGuard gInit(rewriter);
        rewriter.setInsertionPointToStart(initI.getBody());
        Value i = initI.getInductionVar();
        rewriter.create<memref::StoreOp>(loc, negInfF, mVec, ValueRange{i});
        rewriter.create<memref::StoreOp>(loc, zeroF, lVec, ValueRange{i});
        Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);
        auto initD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
        rewriter.setInsertionPointToStart(initD.getBody());
        Value d = initD.getInductionVar();
        SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
        rewriter.create<memref::StoreOp>(loc, zeroF, outBuf, oIdx);
      }

      // 遍历 KV 块 k0 = 0 .. Sk step Bc（片上仅驻留 Br x Bc 瓦片！）
      {
        auto kBlkLoop = rewriter.create<scf::ForOp>(loc, c0, skDim, cBc);
        OpBuilder::InsertionGuard gK(rewriter);
        rewriter.setInsertionPointToStart(kBlkLoop.getBody());
        Value k0 = kBlkLoop.getInductionVar();
        Value kEnd = rewriter.create<arith::MinSIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, k0, cBc), skDim);
        Value bcLen = rewriter.create<arith::SubIOp>(loc, kEnd, k0);

        // Phase 1: 计算瓦片得分 sTile[i, j] = scale * sum_d Q[q0+i, d] * Kt[d, k0+j] + mask
        {
          auto iLoop = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
          OpBuilder::InsertionGuard gS(rewriter);
          rewriter.setInsertionPointToStart(iLoop.getBody());
          Value i = iLoop.getInductionVar();
          Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);

          auto jLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1);
          rewriter.setInsertionPointToStart(jLoop.getBody());
          Value j = jLoop.getInductionVar();
          Value kCol = rewriter.create<arith::AddIOp>(loc, k0, j);

          auto dLoop = rewriter.create<scf::ForOp>(loc, c0, dDim, c1, ValueRange{zeroF});
          {
            OpBuilder::InsertionGuard gD(rewriter);
            rewriter.setInsertionPointToStart(dLoop.getBody());
            Value d = dLoop.getInductionVar();
            Value acc = dLoop.getRegionIterArg(0);
            SmallVector<Value> qIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            SmallVector<Value> ktIdx = hasHead ? SmallVector<Value>{hIdx, d, kCol} : SmallVector<Value>{d, kCol};
            Value qv = rewriter.create<tensor::ExtractOp>(loc, qVal, qIdx);
            Value kv = rewriter.create<tensor::ExtractOp>(loc, ktVal, ktIdx);
            Value nextAcc = rewriter.create<arith::AddFOp>(loc, acc, rewriter.create<arith::MulFOp>(loc, qv, kv));
            rewriter.create<scf::YieldOp>(loc, nextAcc);
          }
          Value sc = rewriter.create<arith::MulFOp>(loc, dLoop.getResult(0), scaleC);
          if (maskVal) {
            SmallVector<Value> mIdx;
            if (maskTy.getRank() == 3) {
              Value mh = (maskTy.getDimSize(0) == 1) ? c0 : hIdx;
              mIdx = {mh, qRow, kCol};
            } else {
              mIdx = {qRow, kCol};
            }
            Value mv = rewriter.create<tensor::ExtractOp>(loc, maskVal, mIdx);
            sc = rewriter.create<arith::AddFOp>(loc, sc, mv);
          }
          rewriter.create<memref::StoreOp>(loc, sc, sTile, ValueRange{i, j});
        }

        // Phase 2: Online-Softmax 递推更新 + 瓦片 P·V 累加（d 维步长 1 连续向量化）
        {
          auto iLoop = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
          OpBuilder::InsertionGuard gU(rewriter);
          rewriter.setInsertionPointToStart(iLoop.getBody());
          Value i = iLoop.getInductionVar();
          Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);

          // 2a. 求当前块行最大值 rowMax
          auto maxLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1, ValueRange{negInfF});
          {
            OpBuilder::InsertionGuard gM(rewriter);
            rewriter.setInsertionPointToStart(maxLoop.getBody());
            Value j = maxLoop.getInductionVar();
            Value curMax = maxLoop.getRegionIterArg(0);
            Value sv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});
            Value nxt = rewriter.create<arith::MaximumFOp>(loc, curMax, sv);
            rewriter.create<scf::YieldOp>(loc, nxt);
          }
          Value mPrev = rewriter.create<memref::LoadOp>(loc, mVec, ValueRange{i});
          Value mNew = rewriter.create<arith::MaximumFOp>(loc, mPrev, maxLoop.getResult(0));
          Value alpha = rewriter.create<math::ExpOp>(loc, rewriter.create<arith::SubFOp>(loc, mPrev, mNew));

          // 2b. 计算 p_ij = exp(s_ij - mNew) 并累加 pSum
          auto expLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1, ValueRange{zeroF});
          {
            OpBuilder::InsertionGuard gE(rewriter);
            rewriter.setInsertionPointToStart(expLoop.getBody());
            Value j = expLoop.getInductionVar();
            Value curSum = expLoop.getRegionIterArg(0);
            Value sv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});
            Value pv = rewriter.create<math::ExpOp>(loc, rewriter.create<arith::SubFOp>(loc, sv, mNew));
            rewriter.create<memref::StoreOp>(loc, pv, sTile, ValueRange{i, j});
            Value nextSum = rewriter.create<arith::AddFOp>(loc, curSum, pv);
            rewriter.create<scf::YieldOp>(loc, ValueRange{nextSum});
          }
          Value pSum = expLoop.getResult(0);

          // 2c. 缩放历史输出累加器 outBuf[qRow, d] *= alpha
          {
            auto rsLoop = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
            OpBuilder::InsertionGuard gRs(rewriter);
            rewriter.setInsertionPointToStart(rsLoop.getBody());
            Value d = rsLoop.getInductionVar();
            SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
            rewriter.create<memref::StoreOp>(loc, rewriter.create<arith::MulFOp>(loc, oldO, alpha), outBuf, oIdx);
          }

          // 2d. 累加当前块 P·V（外层 j、内层 d 步长 1 广播 FMA，利于 RVV/AVX2 向量化）
          {
            auto pvJ = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1);
            OpBuilder::InsertionGuard gPv(rewriter);
            rewriter.setInsertionPointToStart(pvJ.getBody());
            Value j = pvJ.getInductionVar();
            Value kRow = rewriter.create<arith::AddIOp>(loc, k0, j);
            Value pv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});

            auto pvD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
            rewriter.setInsertionPointToStart(pvD.getBody());
            Value d = pvD.getInductionVar();
            SmallVector<Value> vIdx = hasHead ? SmallVector<Value>{hIdx, kRow, d} : SmallVector<Value>{kRow, d};
            SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            Value vv = rewriter.create<tensor::ExtractOp>(loc, vVal, vIdx);
            Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
            Value newO = rewriter.create<arith::AddFOp>(loc, oldO, rewriter.create<arith::MulFOp>(loc, pv, vv));
            rewriter.create<memref::StoreOp>(loc, newO, outBuf, oIdx);
          }

          // 2e. 更新 running lVec 和 mVec
          Value lPrev = rewriter.create<memref::LoadOp>(loc, lVec, ValueRange{i});
          Value lNew = rewriter.create<arith::AddFOp>(
              loc, rewriter.create<arith::MulFOp>(loc, lPrev, alpha), pSum);
          rewriter.create<memref::StoreOp>(loc, lNew, lVec, ValueRange{i});
          rewriter.create<memref::StoreOp>(loc, mNew, mVec, ValueRange{i});
        }
      }

      // Phase 3: 最终归一化 outBuf[q0+i, d] /= lVec[i]
      {
        auto normI = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
        OpBuilder::InsertionGuard gN(rewriter);
        rewriter.setInsertionPointToStart(normI.getBody());
        Value i = normI.getInductionVar();
        Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);
        Value invL = rewriter.create<arith::DivFOp>(
            loc, rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(1.0f)),
            rewriter.create<memref::LoadOp>(loc, lVec, ValueRange{i}));
        auto normD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
        rewriter.setInsertionPointToStart(normD.getBody());
        Value d = normD.getInductionVar();
        SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
        Value ov = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
        rewriter.create<memref::StoreOp>(loc, rewriter.create<arith::MulFOp>(loc, ov, invL), outBuf, oIdx);
      }
    };

    if (hasHead) {
      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, hDim, c1);
      hLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("flash_attention"));
      hLoop->setAttr("aether.flash_scale", rewriter.getF32FloatAttr(scaleFactor));
      hLoop->setAttr("aether.flash_has_head", rewriter.getBoolAttr(true));
      hLoop->setAttr("aether.flash_has_mask", rewriter.getBoolAttr(static_cast<bool>(maskVal)));
      OpBuilder::InsertionGuard gH(rewriter);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      emitHeadBody(hLoop.getInductionVar());
    } else {
      auto qBlk = rewriter.create<scf::ForOp>(loc, c0, c1, c1);
      qBlk->setAttr("aether.semantic_op", rewriter.getStringAttr("flash_attention"));
      qBlk->setAttr("aether.flash_scale", rewriter.getF32FloatAttr(scaleFactor));
      qBlk->setAttr("aether.flash_has_head", rewriter.getBoolAttr(false));
      qBlk->setAttr("aether.flash_has_mask", rewriter.getBoolAttr(static_cast<bool>(maskVal)));
      OpBuilder::InsertionGuard gQ0(rewriter);
      rewriter.setInsertionPointToStart(qBlk.getBody());
      emitHeadBody(Value());
    }

    if (telemetry) {
      Operation *parentFunc = op->getParentOfType<func::FuncOp>();
      if (!parentFunc) parentFunc = op->getParentOfType<aether::GraphOp>();
      if (parentFunc) {
        telemetry->opCounts[parentFunc] += 1;
        int64_t hStatic = hasHead ? (qTy.isDynamicDim(0) ? 1 : qTy.getDimSize(0)) : 1;
        int64_t sqStatic = qTy.isDynamicDim(hasHead ? 1 : 0) ? 0 : qTy.getDimSize(hasHead ? 1 : 0);
        int64_t skStatic = ktTy.isDynamicDim(hasHead ? 2 : 1) ? 0 : ktTy.getDimSize(hasHead ? 2 : 1);
        if (sqStatic > 0 && skStatic > 0) {
          // Naive Attention 至少物化 scores + probs 两张 [H, Sq, Sk] FP32 缓冲（8B/elem）
          telemetry->savedScoreBytes[parentFunc] += hStatic * sqStatic * skStatic * 8;
        }
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

struct LowerEmbeddingOp : public OpConversionPattern<aether::EmbeddingOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::EmbeddingOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value indices = adaptor.getIndices();
    Value table = adaptor.getTable();
    auto idxTy = cast<RankedTensorType>(indices.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t idxRank = idxTy.getRank();
    int64_t outRank = outTy.getRank();

    SmallVector<Value> dynDims;
    for (int64_t i = 0; i < idxRank; ++i) {
      if (outTy.isDynamicDim(i))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, indices, i));
    }
    if (outTy.isDynamicDim(outRank - 1))
      dynDims.push_back(rewriter.create<tensor::DimOp>(loc, table, 1));
    Value init = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);

    auto outMap = rewriter.getMultiDimIdentityMap(outRank);
    SmallVector<utils::IteratorType> iters(outRank, utils::IteratorType::parallel);
    auto generic = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{}, ValueRange{init}, ArrayRef<AffineMap>{outMap}, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange) {
          SmallVector<Value> pos;
          for (int64_t i = 0; i < idxRank; ++i)
            pos.push_back(nb.create<linalg::IndexOp>(nloc, i));
          Value tokInt = nb.create<tensor::ExtractOp>(nloc, indices, pos);
          Value tokIdx = nb.create<arith::IndexCastOp>(nloc, nb.getIndexType(), tokInt);
          Value dIdx = nb.create<linalg::IndexOp>(nloc, outRank - 1);
          Value elem = nb.create<tensor::ExtractOp>(nloc, table, ValueRange{tokIdx, dIdx});
          nb.create<linalg::YieldOp>(nloc, elem);
        });
    generic->setAttr("aether.semantic_op", rewriter.getStringAttr("embedding"));
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

/// Lower `aether.custom "aether.ragged_neox_rope"(x[T, H, D], positions[T]) {rope_theta = ...}`
/// into standard hardware-agnostic `scf.for` + `math.powf`/`math.cos`/`math.sin` (works on x86, RVV, CUDA!).
struct LowerRaggedNeoXRoPECustomOp : public OpConversionPattern<aether::CustomOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getSymbol() != "aether.ragged_neox_rope" ||
        adaptor.getOperands().size() != 2 || op.getNumResults() != 1)
      return failure();
    Location loc = op.getLoc();
    Value xVal = adaptor.getOperands()[0];
    Value posVal = adaptor.getOperands()[1];
    auto xTy = dyn_cast<RankedTensorType>(xVal.getType());
    auto posTy = dyn_cast<RankedTensorType>(posVal.getType());
    if (!xTy || xTy.getRank() != 3 || !posTy || posTy.getRank() != 1)
      return failure();
    Type elemTy = xTy.getElementType();
    if (!elemTy.isF32())
      return failure();

    float ropeTheta = 10000.0f;
    if (auto params = op.getParameters()) {
      if (auto ta = dyn_cast_or_null<FloatAttr>(params.get("rope_theta")))
        ropeTheta = static_cast<float>(ta.getValueAsDouble());
    }

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value c2 = rewriter.create<arith::ConstantIndexOp>(loc, 2);
    Value numTokens = xTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(0)));
    Value nHeads = xTy.isDynamicDim(1)
                       ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 1))
                       : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(1)));
    Value headDim = xTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(2)));
    Value halfDim = rewriter.create<arith::DivSIOp>(loc, headDim, c2);

    auto outMemTy = MemRefType::get(xTy.getShape(), elemTy);
    SmallVector<Value> dynDims;
    if (xTy.isDynamicDim(0)) dynDims.push_back(numTokens);
    if (xTy.isDynamicDim(1)) dynDims.push_back(nHeads);
    if (xTy.isDynamicDim(2)) dynDims.push_back(headDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    Value thetaF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(ropeTheta));
    Value negTwoF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-2.0f));
    Value hdI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), headDim);
    Value hdF = rewriter.create<arith::SIToFPOp>(loc, elemTy, hdI64);

    bool singleTok = !xTy.isDynamicDim(0) && xTy.getDimSize(0) == 1;
    bool singleHead = !xTy.isDynamicDim(1) && xTy.getDimSize(1) == 1;

    auto tLoop = rewriter.create<scf::ForOp>(loc, c0, numTokens, c1);
    if (!singleTok) {
      tLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
      tLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
    }
    {
      OpBuilder::InsertionGuard gT(rewriter);
      rewriter.setInsertionPointToStart(tLoop.getBody());
      Value t = tLoop.getInductionVar();
      Value posRaw = rewriter.create<tensor::ExtractOp>(loc, posVal, ValueRange{t});
      Value posF = rewriter.create<arith::SIToFPOp>(loc, elemTy, posRaw);

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nHeads, c1);
      if (singleTok && !singleHead) {
        hLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
        hLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
      }
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value h = hLoop.getInductionVar();

      auto dLoop = rewriter.create<scf::ForOp>(loc, c0, halfDim, c1);
      if (singleTok && singleHead) {
        dLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
        dLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
      }
      rewriter.setInsertionPointToStart(dLoop.getBody());
      Value i = dLoop.getInductionVar();
      Value iPlusHalf = rewriter.create<arith::AddIOp>(loc, i, halfDim);
      Value iI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), i);
      Value iF = rewriter.create<arith::SIToFPOp>(loc, elemTy, iI64);
      Value exponent = rewriter.create<arith::DivFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, negTwoF, iF), hdF);
      Value invFreq = rewriter.create<math::PowFOp>(loc, thetaF, exponent);
      Value angle = rewriter.create<arith::MulFOp>(loc, posF, invFreq);
      Value cosV = rewriter.create<math::CosOp>(loc, angle);
      Value sinV = rewriter.create<math::SinOp>(loc, angle);
      Value x0 = rewriter.create<tensor::ExtractOp>(loc, xVal, ValueRange{t, h, i});
      Value x1 = rewriter.create<tensor::ExtractOp>(loc, xVal, ValueRange{t, h, iPlusHalf});
      Value y0 = rewriter.create<arith::SubFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, x0, cosV),
          rewriter.create<arith::MulFOp>(loc, x1, sinV));
      Value y1 = rewriter.create<arith::AddFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, x1, cosV),
          rewriter.create<arith::MulFOp>(loc, x0, sinV));
      rewriter.create<memref::StoreOp>(loc, y0, outBuf, ValueRange{t, h, i});
      rewriter.create<memref::StoreOp>(loc, y1, outBuf, ValueRange{t, h, iPlusHalf});
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, /*restrict=*/true, /*writable=*/true);
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

struct LowerSoftmaxOp : public OpConversionPattern<aether::SoftmaxOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SoftmaxOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;
    Type f32Ty = rewriter.getF32Type();
    Type elemTy = outTy.getElementType();

    SmallVector<int64_t> redShape;
    SmallVector<Value> redDynDims;
    SmallVector<AffineExpr> redExprs;
    SmallVector<utils::IteratorType> redIters;
    for (int64_t i = 0; i < rank; ++i) {
      if (i == axis) {
        redIters.push_back(utils::IteratorType::reduction);
      } else {
        redShape.push_back(inTy.getDimSize(i));
        if (inTy.isDynamicDim(i))
          redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, input, i));
        redExprs.push_back(rewriter.getAffineDimExpr(i));
        redIters.push_back(utils::IteratorType::parallel);
      }
    }
    auto redTy = RankedTensorType::get(redShape, f32Ty);
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());

    // 1. Max reduction
    Value negInf = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-3.4028235e+38f));
    Value maxInit = rewriter.create<linalg::FillOp>(
        loc, negInf, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value maxVals = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input}, ValueRange{maxInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::MaximumFOp>(nloc, x, args[1])));
        }).getResult(0);

    // 2. Sum(exp(x - max))
    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value sumInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumVals = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input, maxVals}, ValueRange{sumInit},
        ArrayRef<AffineMap>{inMap, redMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value ex = nb.create<math::ExpOp>(nloc, nb.create<arith::SubFOp>(nloc, x, args[1]));
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[2], ex)));
        }).getResult(0);

    // 3. Normalize exp(x - max) / sum
    Value outEmpty = createEmptyLike(rewriter, loc, outTy, input);
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);
    auto out = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{input, maxVals, sumVals}, ValueRange{outEmpty},
        ArrayRef<AffineMap>{inMap, redMap, redMap, inMap}, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value ex = nb.create<math::ExpOp>(nloc, nb.create<arith::SubFOp>(nloc, x, args[1]));
          Value prob = nb.create<arith::DivFOp>(nloc, ex, args[2]);
          if (elemTy != f32Ty) prob = nb.create<arith::TruncFOp>(nloc, elemTy, prob);
          nb.create<linalg::YieldOp>(nloc, prob);
        });
    out->setAttr("aether.semantic_op", rewriter.getStringAttr("softmax"));
    out->setAttr("aether.softmax_axis", rewriter.getI64IntegerAttr(axis));
    rewriter.replaceOp(op, out.getResults());
    return success();
  }
};

struct LowerLayerNormOp : public OpConversionPattern<aether::LayerNormOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::LayerNormOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    if (rank < 2)
      return rewriter.notifyMatchFailure(op, "layer_norm lowering expects rank >= 2");

    Type f32Ty = rewriter.getF32Type();
    Type elemTy = outTy.getElementType();
    SmallVector<int64_t> redShape(inTy.getShape().drop_back());
    auto redTy = RankedTensorType::get(redShape, f32Ty);
    SmallVector<Value> redDynDims;
    for (int64_t i = 0; i < rank - 1; ++i)
      if (inTy.isDynamicDim(i))
        redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, input, i));

    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    SmallVector<AffineExpr> redExprs;
    for (int64_t i = 0; i < rank - 1; ++i) redExprs.push_back(rewriter.getAffineDimExpr(i));
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());
    auto wMap = AffineMap::get(rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
    SmallVector<utils::IteratorType> redIters(rank - 1, utils::IteratorType::parallel);
    redIters.push_back(utils::IteratorType::reduction);

    Value dIdx = rewriter.create<tensor::DimOp>(loc, input, rank - 1);
    Value dF32 = rewriter.create<arith::SIToFPOp>(
        loc, f32Ty, rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), dIdx));

    // 1. Mean
    Value sumInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumX = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input}, ValueRange{sumInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[1], x)));
        }).getResult(0);

    // 2. Variance sum((x - mean)^2)
    Value varInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumVar = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input, sumX}, ValueRange{varInit},
        ArrayRef<AffineMap>{inMap, redMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value mean = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value diff = nb.create<arith::SubFOp>(nloc, x, mean);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[2], nb.create<arith::MulFOp>(nloc, diff, diff))));
        }).getResult(0);

    // 3. Normalize * weight (+ bias)
    Value epsF32 = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(op.getEps().convertToFloat()));
    Value outEmpty = createEmptyLike(rewriter, loc, outTy, input);
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);
    SmallVector<Value> ins = {input, sumX, sumVar, adaptor.getWeight()};
    SmallVector<AffineMap> maps = {inMap, redMap, redMap, wMap};
    bool hasBias = static_cast<bool>(adaptor.getBias());
    if (hasBias) {
      ins.push_back(adaptor.getBias());
      maps.push_back(wMap);
    }
    maps.push_back(inMap);

    auto out = rewriter.create<linalg::GenericOp>(
        loc, outTy, ins, ValueRange{outEmpty}, maps, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          Value w = args[3];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          if (w.getType() != f32Ty) w = nb.create<arith::ExtFOp>(nloc, f32Ty, w);
          Value mean = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value var = nb.create<arith::DivFOp>(nloc, args[2], dF32);
          Value invStd = nb.create<math::RsqrtOp>(nloc, nb.create<arith::AddFOp>(nloc, var, epsF32));
          Value res = nb.create<arith::MulFOp>(nloc, nb.create<arith::MulFOp>(nloc, nb.create<arith::SubFOp>(nloc, x, mean), invStd), w);
          if (hasBias) {
            Value b = args[4];
            if (b.getType() != f32Ty) b = nb.create<arith::ExtFOp>(nloc, f32Ty, b);
            res = nb.create<arith::AddFOp>(nloc, res, b);
          }
          if (elemTy != f32Ty) res = nb.create<arith::TruncFOp>(nloc, elemTy, res);
          nb.create<linalg::YieldOp>(nloc, res);
        });
    rewriter.replaceOp(op, out.getResults());
    return success();
  }
};

/// 原地降级 `aether.paged_kv_write` -> `scf.for + scf.if(slot >= 0) + memref.store`
/// 零临时分配，直接将 ragged `[num_tokens, n_kv, hd]` 分散写入物理分页 KV 池 `[num_blocks, block_size, n_kv, hd]`。
struct LowerPagedKVWriteOp : public OpConversionPattern<aether::PagedKVWriteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::PagedKVWriteOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value key = adaptor.getKey();
    Value val = adaptor.getValue();
    Value kCache = adaptor.getKCache();
    Value vCache = adaptor.getVCache();
    Value slotMapping = adaptor.getSlotMapping();

    auto keyTy = cast<RankedTensorType>(key.getType());
    auto cacheTy = cast<MemRefType>(kCache.getType());

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numTokens = keyTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, key, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(0)));
    Value nKv = keyTy.isDynamicDim(1)
                    ? Value(rewriter.create<tensor::DimOp>(loc, key, 1))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(1)));
    Value headDim = keyTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, key, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(2)));
    Value blockSize = cacheTy.isDynamicDim(1)
                          ? Value(rewriter.create<memref::DimOp>(loc, kCache, 1))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(1)));

    auto tokLoop = rewriter.create<scf::ForOp>(loc, c0, numTokens, c1);
    bool singleTok = !keyTy.isDynamicDim(0) && keyTy.getDimSize(0) == 1;
    if (!singleTok)
      tokLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));
    {
      OpBuilder::InsertionGuard g1(rewriter);
      rewriter.setInsertionPointToStart(tokLoop.getBody());
      Value t = tokLoop.getInductionVar();
      Value slotRaw = rewriter.create<tensor::ExtractOp>(loc, slotMapping, ValueRange{t});
      Value slot = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), slotRaw);
      Value valid = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, slot, c0);
      auto ifValid = rewriter.create<scf::IfOp>(loc, valid, /*withElseRegion=*/false);
      if (singleTok)
        ifValid->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));
      rewriter.setInsertionPointToStart(&ifValid.getThenRegion().front());
      Value blkId = rewriter.create<arith::DivSIOp>(loc, slot, blockSize);
      Value blkOff = rewriter.create<arith::RemSIOp>(loc, slot, blockSize);

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nKv, c1);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value h = hLoop.getInductionVar();

      auto dLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
      rewriter.setInsertionPointToStart(dLoop.getBody());
      Value d = dLoop.getInductionVar();

      Value kElem = rewriter.create<tensor::ExtractOp>(loc, key, ValueRange{t, h, d});
      Value vElem = rewriter.create<tensor::ExtractOp>(loc, val, ValueRange{t, h, d});
      rewriter.create<memref::StoreOp>(loc, kElem, kCache, ValueRange{blkId, blkOff, h, d});
      rewriter.create<memref::StoreOp>(loc, vElem, vCache, ValueRange{blkId, blkOff, h, d});
    }

    rewriter.replaceOp(op, adaptor.getInChain());
    return success();
  }
};

/// 降级 `aether.paged_attention` -> 零 scores 临时分配的两趟数值稳定 Softmax + GQA PagedAttention！
/// 最内层 `d = 0..head_dim` 连续步长 1 访存，LLVM-19 自动向量化为 RVV 1.0 `vfmacc.vf` / `vle32.v` / `vse32.v`！
struct LowerPagedAttentionOp : public OpConversionPattern<aether::PagedAttentionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::PagedAttentionOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value query = adaptor.getQuery();
    Value kCache = adaptor.getKCache();
    Value vCache = adaptor.getVCache();
    Value blockTables = adaptor.getBlockTables();
    Value contextLens = adaptor.getContextLens();
    Value cuSeqlensQ = adaptor.getCuSeqlensQ();

    auto qTy = cast<RankedTensorType>(query.getType());
    auto cacheTy = cast<MemRefType>(kCache.getType());
    auto ctxTy = cast<RankedTensorType>(contextLens.getType());
    Type elemTy = qTy.getElementType();
    auto outMemRefTy = MemRefType::get(qTy.getShape(), elemTy);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numTokens = qTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, query, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(0)));
    Value nHeads = qTy.isDynamicDim(1)
                       ? Value(rewriter.create<tensor::DimOp>(loc, query, 1))
                       : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(1)));
    Value headDim = qTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, query, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(2)));
    Value blockSize = cacheTy.isDynamicDim(1)
                          ? Value(rewriter.create<memref::DimOp>(loc, kCache, 1))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(1)));
    Value nKv = cacheTy.isDynamicDim(2)
                    ? Value(rewriter.create<memref::DimOp>(loc, kCache, 2))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(2)));
    Value numSeqs = ctxTy.isDynamicDim(0)
                        ? Value(rewriter.create<tensor::DimOp>(loc, contextLens, 0))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, ctxTy.getDimSize(0)));
    Value gqaGroup = rewriter.create<arith::DivSIOp>(loc, nHeads, nKv);

    SmallVector<Value> outDynDims;
    if (qTy.isDynamicDim(0)) outDynDims.push_back(numTokens);
    if (qTy.isDynamicDim(1)) outDynDims.push_back(nHeads);
    if (qTy.isDynamicDim(2)) outDynDims.push_back(headDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemRefTy, outDynDims);

    Value scaleVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, op.getScale().convertToDouble()));
    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, 0.0));
    Value oneF = rewriter.create<arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, 1.0));
    Value negInfF = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, -1.0e30));
    bool isCausal = op.getCausal();

    auto seqLoop = rewriter.create<scf::ForOp>(loc, c0, numSeqs, c1);
    bool singleSeq = !ctxTy.isDynamicDim(0) && ctxTy.getDimSize(0) == 1;
    if (!singleSeq) {
      seqLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_attention"));
      seqLoop->setAttr("aether.paged_scale",
                       rewriter.getF32FloatAttr(static_cast<float>(op.getScale().convertToDouble())));
      seqLoop->setAttr("aether.paged_causal", rewriter.getBoolAttr(isCausal));
    }
    {
      OpBuilder::InsertionGuard gSeq(rewriter);
      rewriter.setInsertionPointToStart(seqLoop.getBody());
      Value sIdx = seqLoop.getInductionVar();
      Value sNext = rewriter.create<arith::AddIOp>(loc, sIdx, c1);

      Value qStartRaw = rewriter.create<tensor::ExtractOp>(loc, cuSeqlensQ, ValueRange{sIdx});
      Value qEndRaw = rewriter.create<tensor::ExtractOp>(loc, cuSeqlensQ, ValueRange{sNext});
      Value qStart = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), qStartRaw);
      Value qEnd = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), qEndRaw);
      Value qLen = rewriter.create<arith::SubIOp>(loc, qEnd, qStart);

      Value ctxLenRaw = rewriter.create<tensor::ExtractOp>(loc, contextLens, ValueRange{sIdx});
      Value ctxLen = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), ctxLenRaw);

      auto qiLoop = rewriter.create<scf::ForOp>(loc, c0, qLen, c1);
      if (singleSeq) {
        qiLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_attention"));
        qiLoop->setAttr("aether.paged_scale",
                        rewriter.getF32FloatAttr(static_cast<float>(op.getScale().convertToDouble())));
        qiLoop->setAttr("aether.paged_causal", rewriter.getBoolAttr(isCausal));
      }
      rewriter.setInsertionPointToStart(qiLoop.getBody());
      Value qi = qiLoop.getInductionVar();
      Value tokPos = rewriter.create<arith::AddIOp>(loc, qStart, qi);

      Value maxK = ctxLen;
      if (isCausal) {
        Value baseCtx = rewriter.create<arith::SubIOp>(loc, ctxLen, qLen);
        Value causalBound = rewriter.create<arith::AddIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, baseCtx, qi), c1);
        maxK = causalBound;
      }

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nHeads, c1);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value hIdx = hLoop.getInductionVar();
      Value kvH = rewriter.create<arith::DivSIOp>(loc, hIdx, gqaGroup);

      // 初始化输出槽 outBuf[tokPos, hIdx, 0..headDim] = 0.0
      {
        auto zLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
        OpBuilder::InsertionGuard gZ(rewriter);
        rewriter.setInsertionPointToStart(zLoop.getBody());
        rewriter.create<memref::StoreOp>(loc, zeroF, outBuf, ValueRange{tokPos, hIdx, zLoop.getInductionVar()});
      }

      // Pass 1: 标量扫描计算 maxScore（零 scratch buffer 分配！）
      auto maxLoop = rewriter.create<scf::ForOp>(loc, c0, maxK, c1, ValueRange{negInfF});
      {
        OpBuilder::InsertionGuard gM(rewriter);
        rewriter.setInsertionPointToStart(maxLoop.getBody());
        Value ki = maxLoop.getInductionVar();
        Value curMax = maxLoop.getRegionIterArg(0);

        Value logicalBlk = rewriter.create<arith::DivSIOp>(loc, ki, blockSize);
        Value blkOff = rewriter.create<arith::RemSIOp>(loc, ki, blockSize);
        Value physBlkRaw = rewriter.create<tensor::ExtractOp>(loc, blockTables, ValueRange{sIdx, logicalBlk});
        Value physBlk = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), physBlkRaw);

        auto dotLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1, ValueRange{zeroF});
        {
          OpBuilder::InsertionGuard gD(rewriter);
          rewriter.setInsertionPointToStart(dotLoop.getBody());
          Value d = dotLoop.getInductionVar();
          Value qv = rewriter.create<tensor::ExtractOp>(loc, query, ValueRange{tokPos, hIdx, d});
          Value kv = rewriter.create<memref::LoadOp>(loc, kCache, ValueRange{physBlk, blkOff, kvH, d});
          Value prod = rewriter.create<arith::MulFOp>(loc, qv, kv);
          Value acc = rewriter.create<arith::AddFOp>(loc, dotLoop.getRegionIterArg(0), prod);
          rewriter.create<scf::YieldOp>(loc, acc);
        }
        Value score = rewriter.create<arith::MulFOp>(loc, dotLoop.getResult(0), scaleVal);
        Value nextMax = rewriter.create<arith::MaximumFOp>(loc, curMax, score);
        rewriter.create<scf::YieldOp>(loc, nextMax);
      }
      Value maxScore = maxLoop.getResult(0);

      // Pass 2: 融合 exp(score - max) 累加分母 sumExp 与加权 V 向量 FMA
      auto accLoop = rewriter.create<scf::ForOp>(loc, c0, maxK, c1, ValueRange{zeroF});
      {
        OpBuilder::InsertionGuard gA(rewriter);
        rewriter.setInsertionPointToStart(accLoop.getBody());
        Value ki = accLoop.getInductionVar();
        Value curSum = accLoop.getRegionIterArg(0);

        Value logicalBlk = rewriter.create<arith::DivSIOp>(loc, ki, blockSize);
        Value blkOff = rewriter.create<arith::RemSIOp>(loc, ki, blockSize);
        Value physBlkRaw = rewriter.create<tensor::ExtractOp>(loc, blockTables, ValueRange{sIdx, logicalBlk});
        Value physBlk = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), physBlkRaw);

        auto dotLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1, ValueRange{zeroF});
        {
          OpBuilder::InsertionGuard gD(rewriter);
          rewriter.setInsertionPointToStart(dotLoop.getBody());
          Value d = dotLoop.getInductionVar();
          Value qv = rewriter.create<tensor::ExtractOp>(loc, query, ValueRange{tokPos, hIdx, d});
          Value kv = rewriter.create<memref::LoadOp>(loc, kCache, ValueRange{physBlk, blkOff, kvH, d});
          Value prod = rewriter.create<arith::MulFOp>(loc, qv, kv);
          Value acc = rewriter.create<arith::AddFOp>(loc, dotLoop.getRegionIterArg(0), prod);
          rewriter.create<scf::YieldOp>(loc, acc);
        }
        Value score = rewriter.create<arith::MulFOp>(loc, dotLoop.getResult(0), scaleVal);
        Value shifted = rewriter.create<arith::SubFOp>(loc, score, maxScore);
        Value weight = rewriter.create<math::ExpOp>(loc, shifted);
        Value nextSum = rewriter.create<arith::AddFOp>(loc, curSum, weight);

        auto vLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
        {
          OpBuilder::InsertionGuard gV(rewriter);
          rewriter.setInsertionPointToStart(vLoop.getBody());
          Value d = vLoop.getInductionVar();
          Value vv = rewriter.create<memref::LoadOp>(loc, vCache, ValueRange{physBlk, blkOff, kvH, d});
          Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{tokPos, hIdx, d});
          Value updO = rewriter.create<arith::AddFOp>(loc, oldO, rewriter.create<arith::MulFOp>(loc, weight, vv));
          rewriter.create<memref::StoreOp>(loc, updO, outBuf, ValueRange{tokPos, hIdx, d});
        }
        rewriter.create<scf::YieldOp>(loc, nextSum);
      }

      // 归一化：outBuf[tokPos, hIdx, d] *= (1.0 / sumExp)
      Value invSum = rewriter.create<arith::DivFOp>(loc, oneF, accLoop.getResult(0));
      auto normLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
      {
        OpBuilder::InsertionGuard gN(rewriter);
        rewriter.setInsertionPointToStart(normLoop.getBody());
        Value d = normLoop.getInductionVar();
        Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{tokPos, hIdx, d});
        Value finO = rewriter.create<arith::MulFOp>(loc, oldO, invSum);
        rewriter.create<memref::StoreOp>(loc, finO, outBuf, ValueRange{tokPos, hIdx, d});
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, ValueRange{outTensor, adaptor.getInChain()});
    return success();
  }
};


/// Route H++: Lower `aether.custom "aether.argmax_last_dim"(logits[T, V]) -> tensor<[T], i32>`
/// into an `scf.for` loop with B=1 canonicalize immunity (`memref.dim(x, 0)`) tagged
/// `aether.semantic_op = "argmax_last_dim"` so CPU/RVV execute natively and CUDA outlines
/// directly to `@aether_cuda_argmax_f32_i32` (eliminating multi-MB logits DtoH!).
struct LowerArgmaxLastDimCustomOp : public OpConversionPattern<aether::CustomOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getSymbol() != "aether.argmax_last_dim")
      return failure();
    if (adaptor.getOperands().size() != 1 || op.getNumResults() != 1)
      return failure();

    Location loc = op.getLoc();
    Value x = adaptor.getOperands()[0];
    auto xTy = dyn_cast<RankedTensorType>(x.getType());
    auto outTy = dyn_cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    if (!xTy || !outTy || xTy.getRank() != 2 || outTy.getRank() != 1 ||
        !xTy.getElementType().isF32() || !outTy.getElementType().isInteger(32))
      return failure();

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    auto xMemTy = MemRefType::get(xTy.getShape(), xTy.getElementType());
    Value xMem = rewriter.create<bufferization::ToMemrefOp>(loc, xMemTy, x);
    auto outMemTy = MemRefType::get(outTy.getShape(), outTy.getElementType());
    SmallVector<Value> dynOut;
    if (outTy.isDynamicDim(0))
      dynOut.push_back(rewriter.create<tensor::DimOp>(loc, x, c0));
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynOut);

    // Use memref.dim on dynamic/static T with an opaque runtime upper bound via memref.dim
    // (for static T==1, canonicalize could fold scf.for if upper bound is arith.constant 1;
    // casting xMem to dynamic dim-0 memref keeps memref.dim opaque to canonicalize!).
    auto dynXMemTy = MemRefType::get({ShapedType::kDynamic, xTy.getDimSize(1)}, xTy.getElementType());
    Value xDyn = rewriter.create<memref::CastOp>(loc, dynXMemTy, xMem);
    Value dimT = rewriter.create<memref::DimOp>(loc, xDyn, c0);
    Value dimV = rewriter.create<memref::DimOp>(loc, xDyn, c1);

    auto tLoop = rewriter.create<scf::ForOp>(loc, c0, dimT, c1);
    tLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("argmax_last_dim"));
    {
      OpBuilder::InsertionGuard gT(rewriter);
      rewriter.setInsertionPointToStart(tLoop.getBody());
      Value t = tLoop.getInductionVar();
      Value initVal = rewriter.create<memref::LoadOp>(loc, xMem, ValueRange{t, c0});
      Value initIdx = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      auto vLoop = rewriter.create<scf::ForOp>(loc, c1, dimV, c1, ValueRange{initVal, initIdx});
      vLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("argmax_last_dim_inner"));
      {
        OpBuilder::InsertionGuard gV(rewriter);
        rewriter.setInsertionPointToStart(vLoop.getBody());
        Value v = vLoop.getInductionVar();
        Value curBestVal = vLoop.getRegionIterArg(0);
        Value curBestIdx = vLoop.getRegionIterArg(1);
        Value val = rewriter.create<memref::LoadOp>(loc, xMem, ValueRange{t, v});
        Value gt = rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, val, curBestVal);
        Value vI32 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), v);
        Value nextVal = rewriter.create<arith::SelectOp>(loc, gt, val, curBestVal);
        Value nextIdx = rewriter.create<arith::SelectOp>(loc, gt, vI32, curBestIdx);
        rewriter.create<scf::YieldOp>(loc, ValueRange{nextVal, nextIdx});
      }
      rewriter.create<memref::StoreOp>(loc, vLoop.getResult(1), outBuf, ValueRange{t});
    }
    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

} // namespace

namespace aether {
namespace midend {
namespace detail {

void populateAetherAttentionNormPatterns(TypeConverter &converter,
                                         RewritePatternSet &patterns,
                                         bool flashAttention, int64_t flashBr,
                                         int64_t flashBc,
                                         FlashAttentionTelemetry *flashTel) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<LowerRMSNormOp, LowerEmbeddingOp, LowerRaggedNeoXRoPECustomOp,
               LowerSoftmaxOp, LowerLayerNormOp, LowerPagedKVWriteOp,
               LowerPagedAttentionOp, LowerArgmaxLastDimCustomOp>(converter, ctx);
  if (flashAttention)
    patterns.add<LowerFlashAttentionOp>(converter, ctx, flashBr, flashBc,
                                        flashTel);
}

} // namespace detail
} // namespace midend
} // namespace aether
