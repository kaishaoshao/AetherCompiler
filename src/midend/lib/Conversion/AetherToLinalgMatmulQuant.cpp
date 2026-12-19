//===----------------------------------------------------------------------===//
// AetherToLinalg — Matmul, Grouped-MoE & Quantized Dequant Lowering Patterns
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"

using namespace mlir;
using namespace aether;
using namespace aether::midend::detail;

namespace {


/// 无分支精确 FP8 E4M3FN (1s, 4e bias=7, 3m) 字节 -> f32 解码（零 libm 依赖，可自动向量化为 RVV 1.0）。
static Value decodeFP8E4M3FNToF32(OpBuilder &b, Location loc, Value byteI8) {
  Type i32Ty = b.getI32Type();
  Type f32Ty = b.getF32Type();
  Value u32 = b.create<arith::ExtUIOp>(loc, i32Ty, byteI8);
  Value c7 = b.create<arith::ConstantIntOp>(loc, 7, 32);
  Value c3 = b.create<arith::ConstantIntOp>(loc, 3, 32);
  Value c15 = b.create<arith::ConstantIntOp>(loc, 15, 32);
  Value c0 = b.create<arith::ConstantIntOp>(loc, 0, 32);
  Value c120 = b.create<arith::ConstantIntOp>(loc, 120, 32);
  Value c20 = b.create<arith::ConstantIntOp>(loc, 20, 32);
  Value c23 = b.create<arith::ConstantIntOp>(loc, 23, 32);
  Value c31 = b.create<arith::ConstantIntOp>(loc, 31, 32);

  Value signBit = b.create<arith::ShRUIOp>(loc, u32, c7);
  Value expRaw = b.create<arith::AndIOp>(loc, b.create<arith::ShRUIOp>(loc, u32, c3), c15);
  Value mantRaw = b.create<arith::AndIOp>(loc, u32, c7);

  // Normal path (exp > 0): (sign << 31) | ((exp + 120) << 23) | (mant << 20)
  Value signShift = b.create<arith::ShLIOp>(loc, signBit, c31);
  Value expShift = b.create<arith::ShLIOp>(loc, b.create<arith::AddIOp>(loc, expRaw, c120), c23);
  Value mantShift = b.create<arith::ShLIOp>(loc, mantRaw, c20);
  Value normBits = b.create<arith::OrIOp>(loc, signShift, b.create<arith::OrIOp>(loc, expShift, mantShift));
  Value normF = b.create<arith::BitcastOp>(loc, f32Ty, normBits);

  // Subnormal / zero path (exp == 0): +/- mant * 2^-9
  Value mantF = b.create<arith::SIToFPOp>(loc, f32Ty, mantRaw);
  Value subScale = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f / 512.0f));
  Value subMag = b.create<arith::MulFOp>(loc, mantF, subScale);
  Value subNeg = b.create<arith::NegFOp>(loc, subMag);
  Value isNeg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, signBit, c0);
  Value subF = b.create<arith::SelectOp>(loc, isNeg, subNeg, subMag);

  Value isNormal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, expRaw, c0);
  return b.create<arith::SelectOp>(loc, isNormal, normF, subF);
}

/// 路线 A 核心 Pass：Zero-Materialization 融合反量化矩阵乘（`quant.dequantize` + `matmul`）！
///
/// 消除中间 `[K, N]` FP32 权重张量物化（例如 Qwen3-0.6B-FP8 单矩阵直接省去 12 MB 内存写读），
/// 按量化块 `[gk, gn]` 提早加载并解码 1 次 scale（128x128 块内复用 16,384 次），
/// 最内层 `n` 维连续步长 1 访存，便于 LLVM-19 向量化至 RVV 1.0 `vfmacc.vf`！
struct LowerFusedDequantMatmulOp : public OpConversionPattern<aether::MatmulOp> {
  LowerFusedDequantMatmulOp(TypeConverter &converter, MLIRContext *ctx)
      : OpConversionPattern<aether::MatmulOp>(converter, ctx, /*benefit=*/10) {}

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto deqOp = op.getRhs().getDefiningOp<aether::QuantDequantizeOp>();
    if (!deqOp || !deqOp->hasOneUse())
      return failure();

    StringRef scheme = deqOp.getScheme();
    if (scheme != "fp8_block" && scheme != "fp8_ue8m0" && scheme != "symmetric_int8")
      return failure();

    auto lhsTy = cast<RankedTensorType>(adaptor.getLhs().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (lhsTy.getRank() != 2 || outTy.getRank() != 2 || !outTy.getElementType().isF32())
      return failure();

    auto origQwTy = cast<aether::TensorType>(deqOp.getQweight().getType());
    bool isFP8Weight = llvm::isa<Float8E4M3FNType>(origQwTy.getElementType());
    bool isUE8M0Scale = (scheme == "fp8_ue8m0");

    // 获取转换后的 qweight 与 scales SSA 值（via type converter materialization）
    Value qw = rewriter.getRemappedValue(deqOp.getQweight());
    Value sc = rewriter.getRemappedValue(deqOp.getScales());
    if (!qw || !sc)
      return failure();
    auto qwTy = cast<RankedTensorType>(qw.getType());
    auto scTy = cast<RankedTensorType>(sc.getType());
    if (qwTy.getRank() != 2)
      return failure();

    int64_t gk = 1, gn = 1;
    auto gs = deqOp.getGroupShape();
    if (gs.size() >= 2) {
      gk = std::max<int64_t>(1, gs[0]);
      gn = std::max<int64_t>(1, gs[1]);
    } else if (gs.size() == 1) {
      gk = std::max<int64_t>(1, gs[0]);
    }

    Location loc = op.getLoc();
    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cGk = rewriter.create<arith::ConstantIndexOp>(loc, gk);
    Value cGn = rewriter.create<arith::ConstantIndexOp>(loc, gn);

    Value mDim = lhsTy.isDynamicDim(0)
                     ? Value(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, lhsTy.getDimSize(0)));
    Value kDim = qwTy.isDynamicDim(0)
                     ? Value(rewriter.create<tensor::DimOp>(loc, qw, 0))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, qwTy.getDimSize(0)));
    Value nDim = qwTy.isDynamicDim(1)
                     ? Value(rewriter.create<tensor::DimOp>(loc, qw, 1))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, qwTy.getDimSize(1)));

    // 分配输出缓冲（零中间 [K, N] FP32 权重分配！）
    auto outMemTy = MemRefType::get(outTy.getShape(), rewriter.getF32Type());
    SmallVector<Value> dynDims;
    if (outTy.isDynamicDim(0)) dynDims.push_back(mDim);
    if (outTy.isDynamicDim(1)) dynDims.push_back(nDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    {
      auto initM = rewriter.create<scf::ForOp>(loc, c0, mDim, c1);
      bool singleM = !outTy.isDynamicDim(0) && outTy.getDimSize(0) == 1;
      if (!singleM) initM->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());
      OpBuilder::InsertionGuard gInit(rewriter);
      rewriter.setInsertionPointToStart(initM.getBody());
      auto initN = rewriter.create<scf::ForOp>(loc, c0, nDim, c1);
      if (singleM) initN->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(initN.getBody());
      rewriter.create<memref::StoreOp>(loc, zeroF, outBuf,
                                       ValueRange{initM.getInductionVar(), initN.getInductionVar()});
    }

    // 栈上 1 行微型解码缓冲（<= 512 字节常驻 L1D，零 .bss / 零 [K, N] 权重物化）：
    // 每个 k 仅解码 1 次权重行，随后所有 m 行纯 FP32 Broadcast-FMA 复用（减少 M 倍位解码开销！）
    int64_t tileN = std::min<int64_t>(gn, 128);
    Value cTileN = rewriter.create<arith::ConstantIndexOp>(loc, tileN);
    auto wRowTy = MemRefType::get({tileN}, rewriter.getF32Type());
    Value wRow = rewriter.create<memref::AllocaOp>(loc, wRowTy);

    auto kbLoop = rewriter.create<scf::ForOp>(loc, c0, kDim, cGk);
    if (isFP8Weight && !isUE8M0Scale && scTy.getElementType().isF32() && scTy.getRank() == 2) {
      kbLoop->setAttr("aether.fused_dequant_gemm", rewriter.getStringAttr("fp8_e4m3_block"));
      kbLoop->setAttr("aether.fused_dequant_gk", rewriter.getI64IntegerAttr(gk));
      kbLoop->setAttr("aether.fused_dequant_gn", rewriter.getI64IntegerAttr(gn));
    }
    {
      OpBuilder::InsertionGuard gKb(rewriter);
      rewriter.setInsertionPointToStart(kbLoop.getBody());
      Value k0 = kbLoop.getInductionVar();
      Value kEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, k0, cGk), kDim);
      Value kbIdx = rewriter.create<arith::DivSIOp>(loc, k0, cGk);

      auto nbLoop = rewriter.create<scf::ForOp>(loc, c0, nDim, cGn);
      rewriter.setInsertionPointToStart(nbLoop.getBody());
      Value n0 = nbLoop.getInductionVar();
      Value nEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, n0, cGn), nDim);
      Value nbIdx = rewriter.create<arith::DivSIOp>(loc, n0, cGn);

      // 提早加载并解码当前 [gk, gn] 量化块的缩放因子（16384x 复用！）
      Value scRaw;
      if (scTy.getRank() == 2)
        scRaw = rewriter.create<tensor::ExtractOp>(loc, sc, ValueRange{kbIdx, nbIdx});
      else
        scRaw = rewriter.create<tensor::ExtractOp>(loc, sc, ValueRange{nbIdx});

      Value scF32 = scRaw;
      if (isUE8M0Scale) {
        Value u32 = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), scRaw);
        Value c23 = rewriter.create<arith::ConstantIntOp>(loc, 23, 32);
        Value shifted = rewriter.create<arith::ShLIOp>(loc, u32, c23);
        scF32 = rewriter.create<arith::BitcastOp>(loc, rewriter.getF32Type(), shifted);
      } else if (isa<FloatType>(scRaw.getType()) && !scRaw.getType().isF32()) {
        scF32 = rewriter.create<arith::ExtFOp>(loc, rewriter.getF32Type(), scRaw);
      }

      auto nChunkLoop = rewriter.create<scf::ForOp>(loc, n0, nEnd, cTileN);
      rewriter.setInsertionPointToStart(nChunkLoop.getBody());
      Value nChunk = nChunkLoop.getInductionVar();
      Value nChunkEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, nChunk, cTileN), nEnd);
      Value nChunkLen = rewriter.create<arith::SubIOp>(loc, nChunkEnd, nChunk);

      auto kLoop = rewriter.create<scf::ForOp>(loc, k0, kEnd, c1);
      rewriter.setInsertionPointToStart(kLoop.getBody());
      Value k = kLoop.getInductionVar();

      // Phase 1: 解码当前 1 行 tileN 个 FP8/INT8 权重到 512B 栈上 L1 缓冲（所有 M 行共享，零重复解码！）
      {
        auto decLoop = rewriter.create<scf::ForOp>(loc, c0, nChunkLen, c1);
        OpBuilder::InsertionGuard gDec(rewriter);
        rewriter.setInsertionPointToStart(decLoop.getBody());
        Value nOff = decLoop.getInductionVar();
        Value n = rewriter.create<arith::AddIOp>(loc, nChunk, nOff);
        Value qwRaw = rewriter.create<tensor::ExtractOp>(loc, qw, ValueRange{k, n});
        Value wF32;
        if (isFP8Weight)
          wF32 = decodeFP8E4M3FNToF32(rewriter, loc, qwRaw);
        else if (isa<IntegerType>(qwRaw.getType()))
          wF32 = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), qwRaw);
        else
          wF32 = qwRaw;
        Value wScaled = rewriter.create<arith::MulFOp>(loc, wF32, scF32);
        rewriter.create<memref::StoreOp>(loc, wScaled, wRow, ValueRange{nOff});
      }

      // Phase 2: 纯 FP32 Broadcast-FMA（无任何整型解码干扰，stride-1 连续向量化至 RVV vfmacc.vf！）
      {
        auto mLoop = rewriter.create<scf::ForOp>(loc, c0, mDim, c1);
        OpBuilder::InsertionGuard gM(rewriter);
        rewriter.setInsertionPointToStart(mLoop.getBody());
        Value m = mLoop.getInductionVar();
        Value xVal = rewriter.create<tensor::ExtractOp>(loc, adaptor.getLhs(), ValueRange{m, k});

        auto fmaLoop = rewriter.create<scf::ForOp>(loc, c0, nChunkLen, c1);
        rewriter.setInsertionPointToStart(fmaLoop.getBody());
        Value nOff = fmaLoop.getInductionVar();
        Value n = rewriter.create<arith::AddIOp>(loc, nChunk, nOff);
        Value wVal = rewriter.create<memref::LoadOp>(loc, wRow, ValueRange{nOff});
        Value oldC = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{m, n});
        Value prod = rewriter.create<arith::MulFOp>(loc, xVal, wVal);
        Value newC = rewriter.create<arith::AddFOp>(loc, oldC, prod);
        rewriter.create<memref::StoreOp>(loc, newC, outBuf, ValueRange{m, n});
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

struct LowerMatmulOp : public OpConversionPattern<aether::MatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    if (rank != 2 && rank != 3)
      return rewriter.notifyMatchFailure(op, "reference lowering handles 2D and 3D batched matmul");

    SmallVector<Value> dynDims;
    if (rank == 2) {
      if (outTy.isDynamicDim(0))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0));
      if (outTy.isDynamicDim(1))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getRhs(), 1));
    } else {
      if (outTy.isDynamicDim(0))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0));
      if (outTy.isDynamicDim(1))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 1));
      if (outTy.isDynamicDim(2))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getRhs(), 2));
    }

    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);
    if (rank == 2) {
      auto mm = rewriter.create<linalg::MatmulOp>(
          loc, TypeRange{outTy}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
          ValueRange{filled});
      rewriter.replaceOp(op, mm.getResults());
    } else {
      auto bmm = rewriter.create<linalg::BatchMatmulOp>(
          loc, TypeRange{outTy}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
          ValueRange{filled});
      rewriter.replaceOp(op, bmm.getResults());
    }
    return success();
  }
};

struct LowerGroupedMatmulOp : public OpConversionPattern<aether::GroupedMatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::GroupedMatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto offsets = adaptor.getExpertOffsets();

    auto lhsTy = cast<RankedTensorType>(lhs.getType());
    auto rhsTy = cast<RankedTensorType>(rhs.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));

    SmallVector<Value> outDynDims;
    if (outTy.isDynamicDim(0))
      outDynDims.push_back(rewriter.create<tensor::DimOp>(loc, lhs, 0));
    if (outTy.isDynamicDim(1))
      outDynDims.push_back(rewriter.create<tensor::DimOp>(loc, rhs, 2));

    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, outDynDims);
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numExperts = rewriter.create<tensor::DimOp>(loc, rhs, 0);
    Value kDimVal = rewriter.create<tensor::DimOp>(loc, lhs, 1);
    Value nDimVal = rewriter.create<tensor::DimOp>(loc, rhs, 2);

    int64_t kStatic = lhsTy.getDimSize(1);
    int64_t nStatic = rhsTy.getDimSize(2);
    auto xSliceTy = RankedTensorType::get({ShapedType::kDynamic, kStatic}, lhsTy.getElementType());
    auto wSliceTy = RankedTensorType::get({kStatic, nStatic}, rhsTy.getElementType());
    auto ySliceTy = RankedTensorType::get({ShapedType::kDynamic, nStatic}, outTy.getElementType());

    auto loop = rewriter.create<scf::ForOp>(
        loc, c0, numExperts, c1, ValueRange{filled},
        [&](OpBuilder &lb, Location lloc, Value e, ValueRange iterArgs) {
          Value acc = iterArgs[0];
          Value ePlus1 = lb.create<arith::AddIOp>(lloc, e, c1);
          Value sInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{e});
          Value tInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{ePlus1});
          Value sIdx = lb.create<arith::IndexCastOp>(lloc, lb.getIndexType(), sInt);
          Value tIdx = lb.create<arith::IndexCastOp>(lloc, lb.getIndexType(), tInt);
          Value len = lb.create<arith::SubIOp>(lloc, tIdx, sIdx);
          Value hasToks = lb.create<arith::CmpIOp>(lloc, arith::CmpIPredicate::sgt, len, c0);

          auto ifOp = lb.create<scf::IfOp>(
              lloc, hasToks,
              [&](OpBuilder &tb, Location tloc) {
                OpFoldResult kSize = ShapedType::isDynamic(kStatic)
                                         ? OpFoldResult(kDimVal)
                                         : OpFoldResult(tb.getIndexAttr(kStatic));
                OpFoldResult nSize = ShapedType::isDynamic(nStatic)
                                         ? OpFoldResult(nDimVal)
                                         : OpFoldResult(tb.getIndexAttr(nStatic));

                Value xSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, xSliceTy, lhs,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, kSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                Value wSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, wSliceTy, rhs,
                    ArrayRef<OpFoldResult>{e, tb.getIndexAttr(0), tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), kSize, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1), tb.getIndexAttr(1)});
                // 原地提取目标切片作为 linalg.matmul 的 outs，配合 one-shot-bufferize 达成零循环内堆分配！
                Value dstSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, ySliceTy, acc,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                Value yMm = tb.create<linalg::MatmulOp>(
                    tloc, TypeRange{ySliceTy}, ValueRange{xSlice, wSlice}, ValueRange{dstSlice}).getResult(0);
                Value updated = tb.create<tensor::InsertSliceOp>(
                    tloc, yMm, acc,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                tb.create<scf::YieldOp>(tloc, updated);
              },
              [&](OpBuilder &eb, Location eloc) {
                eb.create<scf::YieldOp>(eloc, acc);
              });
          lb.create<scf::YieldOp>(lloc, ifOp.getResults());
        });
    loop->setAttr("aether.semantic_op", rewriter.getStringAttr("grouped_matmul"));

    rewriter.replaceOp(op, loop.getResults());
    return success();
  }
};

struct LowerQuantDequantizeOp : public OpConversionPattern<aether::QuantDequantizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::QuantDequantizeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    StringRef scheme = op.getScheme();
    if ((scheme != "fp8_block" && scheme != "fp8_ue8m0") || op.getZeros())
      return rewriter.notifyMatchFailure(
          op, "reference linalg lowering handles 2D fp8_block / fp8_ue8m0 without zeros");

    auto gs = op.getGroupShape();
    auto qw = adaptor.getQweight();
    auto sc = adaptor.getScales();
    auto qwTy = cast<RankedTensorType>(qw.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (qwTy.getRank() != 2 || gs.size() != 2)
      return rewriter.notifyMatchFailure(op, "expected rank-2 qweight and 2D group_shape");

    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, qw);
    Value cBh = rewriter.create<arith::ConstantIndexOp>(loc, gs[0]);
    Value cBw = rewriter.create<arith::ConstantIndexOp>(loc, gs[1]);
    Type f32Ty = rewriter.getF32Type();
    Type dstElem = outTy.getElementType();
    bool isUE8M0 = (scheme == "fp8_ue8m0");
    bool isFP8Weight =
        llvm::isa<Float8E4M3FNType>(cast<aether::TensorType>(op.getQweight().getType()).getElementType());

    auto idMap = rewriter.getMultiDimIdentityMap(2);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{qw}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value i = nb.create<linalg::IndexOp>(nloc, 0);
          Value j = nb.create<linalg::IndexOp>(nloc, 1);
          Value si = nb.create<arith::DivUIOp>(nloc, i, cBh);
          Value sj = nb.create<arith::DivUIOp>(nloc, j, cBw);
          Value sRaw = nb.create<tensor::ExtractOp>(nloc, sc, ValueRange{si, sj});

          Value sF32 = sRaw;
          if (isUE8M0 && sRaw.getType().isInteger(8)) {
            // IEEE-754 单指令精确解码 2^(e - 127): bitcast<f32>(zext(e) << 23)
            Value e32 = nb.create<arith::ExtUIOp>(nloc, nb.getI32Type(), sRaw);
            Value c23 = nb.create<arith::ConstantIntOp>(nloc, 23, 32);
            Value bits = nb.create<arith::ShLIOp>(nloc, e32, c23);
            sF32 = nb.create<arith::BitcastOp>(nloc, f32Ty, bits);
          } else if (isa<FloatType>(sRaw.getType()) && sRaw.getType() != f32Ty) {
            sF32 = nb.create<arith::ExtFOp>(nloc, f32Ty, sRaw);
          }

          Value qVal = args[0];
          Value qF32 = qVal;
          if (isFP8Weight) {
            qF32 = decodeFP8E4M3FNToF32(nb, nloc, qVal);
          } else if (isa<FloatType>(qVal.getType()) && qVal.getType() != f32Ty) {
            qF32 = nb.create<arith::ExtFOp>(nloc, f32Ty, qVal);
          } else if (isa<IntegerType>(qVal.getType())) {
            qF32 = nb.create<arith::SIToFPOp>(nloc, f32Ty, qVal);
          }

          Value prod = nb.create<arith::MulFOp>(nloc, qF32, sF32);
          if (dstElem != f32Ty)
            prod = nb.create<arith::TruncFOp>(nloc, dstElem, prod);
          nb.create<linalg::YieldOp>(nloc, prod);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

} // namespace

namespace aether {
namespace midend {
namespace detail {

void populateAetherMatmulQuantPatterns(TypeConverter &converter,
                                       RewritePatternSet &patterns,
                                       bool fuseDequantMatmul) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<LowerMatmulOp, LowerGroupedMatmulOp, LowerQuantDequantizeOp>(
      converter, ctx);
  if (fuseDequantMatmul)
    patterns.add<LowerFusedDequantMatmulOp>(converter, ctx);
}

} // namespace detail
} // namespace midend
} // namespace aether
