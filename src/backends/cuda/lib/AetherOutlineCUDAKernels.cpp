//===----------------------------------------------------------------------===//
// Pluggable CUDA Backend Pass: `--aether-outline-cuda-kernels`
//
// Modularized across 3 compilation units:
//   - CUDAPatternMatchers.cpp       (IR matchers for FP8, FlashAttn, PagedKV, Embed, RoPE)
//   - CUDAHorizontalFusion.cpp      (Horizontal FP32/FP8 MLP, FP8 QKV & Add+RMSNorm fusion)
//   - AetherOutlineCUDAKernels.cpp  (Core pass orchestration & outlining driver)
//===----------------------------------------------------------------------===//

#include "CUDAOutlineInternal.h"
#include "aether/Backends/CUDA/Passes.h"

namespace aether {
namespace backends {
namespace cuda {
#define GEN_PASS_DEF_AETHEROUTLINECUDAKERNELS
#include "aether/Backends/CUDA/Passes.h.inc"
} // namespace cuda
} // namespace backends
} // namespace aether

using namespace mlir;
using namespace aether::backends::cuda::detail;

namespace {

struct CUDATypeCache {
  MemRefType dynF32_1D, dynF32_2D, dynI8_2D, dynF32_3D, dynF32_4D;
  MemRefType dynI32_1D, dynI64_1D, dynI32_2D;
  Float32Type f32Ty;
  IntegerType i32Ty;

  static CUDATypeCache build(MLIRContext *ctx) {
    CUDATypeCache t;
    auto l1 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {1});
    auto l2 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, 1});
    auto l3 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, 1});
    auto l4 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, 1});
    t.f32Ty = Float32Type::get(ctx);
    t.i32Ty = IntegerType::get(ctx, 32);
    auto i8Ty = IntegerType::get(ctx, 8);
    auto i64Ty = IntegerType::get(ctx, 64);
    t.dynF32_1D = MemRefType::get({ShapedType::kDynamic}, t.f32Ty, l1);
    t.dynF32_2D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, t.f32Ty, l2);
    t.dynI8_2D  = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, i8Ty, l2);
    t.dynF32_3D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, t.f32Ty, l3);
    t.dynF32_4D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, t.f32Ty, l4);
    t.dynI32_1D = MemRefType::get({ShapedType::kDynamic}, t.i32Ty, l1);
    t.dynI64_1D = MemRefType::get({ShapedType::kDynamic}, i64Ty, l1);
    t.dynI32_2D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, t.i32Ty, l2);
    return t;
  }
};

struct EwiseWork {
  linalg::GenericOp op;
  EwiseKind kind;
};

struct FuncWork {
  func::FuncOp funcOp;
  SmallVector<linalg::LinalgOp> fp32Ops;
  SmallVector<FusedFP8CUDAMatch> fp8Ops;
  SmallVector<linalg::GenericOp> rmsOps;
  SmallVector<linalg::GenericOp> softmaxOps;
  SmallVector<EwiseWork> ewiseOps;
  SmallVector<FlashAttnCUDAMatch> flashOps;
  SmallVector<PagedKVWriteCUDAMatch> pagedKvOps;
  SmallVector<PagedAttnCUDAMatch> pagedAttnOps;
  SmallVector<linalg::GenericOp> rms3DOps;
  SmallVector<EmbedCUDAMatch> embedOps;
  SmallVector<NeoXRoPECUDAMatch> ropeOps;
  SmallVector<ArgmaxCUDAMatch> argmaxOps;
  SmallVector<GroupedMatmulCUDAMatch> groupedMmOps;

  bool empty() const {
    return fp32Ops.empty() && fp8Ops.empty() && rmsOps.empty() && rms3DOps.empty() &&
           softmaxOps.empty() && ewiseOps.empty() && flashOps.empty() &&
           pagedKvOps.empty() && pagedAttnOps.empty() && embedOps.empty() &&
           ropeOps.empty() && argmaxOps.empty() && groupedMmOps.empty();
  }
};

struct NeededExternFlags {
  bool fp32 = false, fp32Zero = false, fp8 = false, fp8Zero = false;
  bool pagedKv = false, pagedAttn = false, rms = false, rms3D = false;
  bool silu = false, swiglu = false, add = false, mul = false;
  bool sm = false, flash = false, argmax = false;
  bool embedI32 = false, embedI64 = false, ropeI32 = false, ropeI64 = false;
  bool groupedMmI32 = false, groupedMmI64 = false;
};

static void classifyLinalgOpForCUDA(linalg::LinalgOp op, int64_t minElems, FuncWork &w) {
  bool isGemm = isa<linalg::MatmulOp>(op.getOperation());
  if (!isGemm) {
    if (auto gen = dyn_cast<linalg::GenericOp>(op.getOperation()))
      isGemm = is2DContractionGeneric(gen);
  }
  if (isGemm) {
    for (Operation *p = op->getParentOp(); p && !isa<func::FuncOp>(p); p = p->getParentOp()) {
      if (auto sem = p->getAttrOfType<StringAttr>("aether.semantic_op"))
        if (sem.getValue() == "grouped_matmul") return;
    }
    auto aTy = dyn_cast<MemRefType>(op.getDpsInputs()[0].getType());
    auto bTy = dyn_cast<MemRefType>(op.getDpsInputs()[1].getType());
    auto cTy = dyn_cast<MemRefType>(op.getDpsInits()[0].getType());
    if (!isRowMajorRank2(aTy, false) || !isRowMajorRank2(bTy, false) || !isRowMajorRank2(cTy, false))
      return;
    if (minElems > 0 && aTy.hasStaticShape() && bTy.hasStaticShape()) {
      int64_t vol = aTy.getDimSize(0) * aTy.getDimSize(1) * bTy.getDimSize(1);
      if (vol < minElems) return;
    }
    w.fp32Ops.push_back(op);
    return;
  }
  auto gen = dyn_cast<linalg::GenericOp>(op.getOperation());
  if (!gen) return;
  if (auto sem = gen->getAttrOfType<StringAttr>("aether.semantic_op")) {
    StringRef sv = sem.getValue();
    if (sv == "rms_norm" && gen.getNumDpsInputs() == 3 && gen.getNumDpsInits() == 1) {
      auto xTy = dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType());
      auto wTy = dyn_cast<MemRefType>(gen.getDpsInputs()[2].getType());
      auto yTy = dyn_cast<MemRefType>(gen.getDpsInits()[0].getType());
      if (isRowMajorRankN(wTy, 1, false)) {
        if (isRowMajorRank2(xTy, false) && isRowMajorRank2(yTy, false)) { w.rmsOps.push_back(gen); return; }
        if (isRowMajorRankN(xTy, 3, false) && isRowMajorRankN(yTy, 3, false)) { w.rms3DOps.push_back(gen); return; }
      }
    }
    if (auto em = matchEmbeddingOp(gen)) { w.embedOps.push_back(*em); return; }
    if (sv == "softmax" && gen.getNumDpsInputs() == 3 && gen.getNumDpsInits() == 1) {
      auto axisAttr = gen->getAttrOfType<IntegerAttr>("aether.softmax_axis");
      if (axisAttr && axisAttr.getInt() == 1 &&
          isRowMajorRank2(dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType()), false) &&
          isRowMajorRank2(dyn_cast<MemRefType>(gen.getDpsInits()[0].getType()), false)) {
        w.softmaxOps.push_back(gen);
        return;
      }
    }
  }
  EwiseKind ek = classifySiluOrSwiGLU(gen);
  if (ek != EwiseKind::None) w.ewiseOps.push_back({gen, ek});
}

static void collectFuncOutlineWork(func::FuncOp funcOp, int64_t minElems,
                                   FuncWork &w, NeededExternFlags &f) {
  funcOp.walk([&](linalg::LinalgOp op) { classifyLinalgOpForCUDA(op, minElems, w); });
  funcOp.walk([&](scf::ForOp loop) {
    if (auto m = matchFusedFP8Loop(loop)) { w.fp8Ops.push_back(*m); return; }
    if (auto fm = matchFlashAttnLoop(loop)) { w.flashOps.push_back(*fm); return; }
    if (auto kv = matchPagedKVWriteOp(loop.getOperation())) { w.pagedKvOps.push_back(*kv); return; }
    if (auto pa = matchPagedAttnLoop(loop)) { w.pagedAttnOps.push_back(*pa); return; }
    if (auto rp = matchNeoXRoPELoop(loop)) { w.ropeOps.push_back(*rp); return; }
    if (auto am = matchArgmaxLoop(loop)) { w.argmaxOps.push_back(*am); return; }
    if (auto gm = matchGroupedMatmulLoop(loop)) { w.groupedMmOps.push_back(*gm); return; }
  });
  funcOp.walk([&](scf::IfOp ifOp) {
    if (auto kv = matchPagedKVWriteOp(ifOp.getOperation())) w.pagedKvOps.push_back(*kv);
  });
  if (w.empty()) return;

  for (linalg::LinalgOp op : w.fp32Ops) {
    if (findDominantZeroInitBefore(op, op.getDpsInits()[0])) f.fp32Zero = true;
    else f.fp32 = true;
  }
  for (auto &m : w.fp8Ops) { if (m.zeroInitLoop) f.fp8Zero = true; else f.fp8 = true; }
  f.pagedKv |= !w.pagedKvOps.empty();
  f.pagedAttn |= !w.pagedAttnOps.empty();
  f.rms |= !w.rmsOps.empty();
  f.rms3D |= !w.rms3DOps.empty();
  f.sm |= !w.softmaxOps.empty();
  f.flash |= !w.flashOps.empty();
  f.argmax |= !w.argmaxOps.empty();
  for (auto &em : w.embedOps) { if (em.isI64) f.embedI64 = true; else f.embedI32 = true; }
  for (auto &rp : w.ropeOps) { if (rp.isI64) f.ropeI64 = true; else f.ropeI32 = true; }
  for (auto &gm : w.groupedMmOps) { if (gm.isI64Offsets) f.groupedMmI64 = true; else f.groupedMmI32 = true; }
  for (auto &ew : w.ewiseOps) {
    if (ew.kind == EwiseKind::Silu) f.silu = true;
    else if (ew.kind == EwiseKind::Add) f.add = true;
    else if (ew.kind == EwiseKind::Mul) f.mul = true;
    else f.swiglu = true;
  }
}

static void declareNeededCUDAExterns(
    const NeededExternFlags &f, const CUDATypeCache &t,
    StringRef s32, StringRef s32z, StringRef s8, StringRef s8z,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl) {
  if (f.fp32) ensureDecl(s32, {t.dynF32_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.fp32Zero) ensureDecl(s32z, {t.dynF32_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.fp8) ensureDecl(s8, {t.dynF32_2D, t.dynI8_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.fp8Zero) ensureDecl(s8z, {t.dynF32_2D, t.dynI8_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.pagedKv) ensureDecl("aether_cuda_paged_kv_write_f32", {t.dynF32_3D, t.dynF32_3D, t.dynF32_4D, t.dynF32_4D, t.dynI32_1D});
  if (f.pagedAttn) ensureDecl("aether_cuda_paged_attention_f32", {t.dynF32_3D, t.dynF32_4D, t.dynF32_4D, t.dynI32_2D, t.dynI32_1D, t.dynI32_1D, t.dynF32_3D, t.f32Ty, t.i32Ty});
  if (f.rms) ensureDecl("aether_cuda_rmsnorm_f32", {t.dynF32_2D, t.dynF32_1D, t.dynF32_2D, t.f32Ty});
  if (f.rms3D) ensureDecl("aether_cuda_rmsnorm_3d_f32", {t.dynF32_3D, t.dynF32_1D, t.dynF32_3D, t.f32Ty});
  if (f.embedI32) ensureDecl("aether_cuda_embed_i32_f32", {t.dynI32_1D, t.dynF32_2D, t.dynF32_2D});
  if (f.embedI64) ensureDecl("aether_cuda_embed_i64_f32", {t.dynI64_1D, t.dynF32_2D, t.dynF32_2D});
  if (f.ropeI32) ensureDecl("aether_cuda_neox_rope_i32_f32", {t.dynF32_3D, t.dynI32_1D, t.dynF32_3D, t.f32Ty});
  if (f.ropeI64) ensureDecl("aether_cuda_neox_rope_i64_f32", {t.dynF32_3D, t.dynI64_1D, t.dynF32_3D, t.f32Ty});
  if (f.argmax) ensureDecl("aether_cuda_argmax_f32_i32", {t.dynF32_2D, t.dynI32_1D});
  if (f.groupedMmI32) ensureDecl("aether_cuda_grouped_matmul_i32_f32", {t.dynF32_2D, t.dynF32_3D, t.dynI32_1D, t.dynF32_2D});
  if (f.groupedMmI64) ensureDecl("aether_cuda_grouped_matmul_i64_f32", {t.dynF32_2D, t.dynF32_3D, t.dynI64_1D, t.dynF32_2D});
  if (f.silu) ensureDecl("aether_cuda_silu_f32", {t.dynF32_2D, t.dynF32_2D});
  if (f.swiglu) ensureDecl("aether_cuda_swiglu_f32", {t.dynF32_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.add) ensureDecl("aether_cuda_add_f32", {t.dynF32_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.mul) ensureDecl("aether_cuda_mul_f32", {t.dynF32_2D, t.dynF32_2D, t.dynF32_2D});
  if (f.sm) ensureDecl("aether_cuda_softmax_f32", {t.dynF32_2D, t.dynF32_2D});
  if (f.flash) ensureDecl("aether_cuda_flash_attention_f32", {t.dynF32_3D, t.dynF32_3D, t.dynF32_3D, t.dynF32_2D, t.dynF32_3D, t.f32Ty, t.i32Ty});
}

static bool isDeadZeroInit(Operation *zi, Value buf, StringRef s32z) {
  auto baseOf = [](Value v) -> Value {
    if (auto c = v.getDefiningOp<memref::CastOp>()) return c.getSource();
    return v;
  };
  for (Operation *after = zi->getNextNode(); after; after = after->getNextNode()) {
    if (auto call = dyn_cast<func::CallOp>(after)) {
      if (call.getCallee() == s32z && call.getNumOperands() == 3 &&
          baseOf(call.getOperand(2)) == buf &&
          baseOf(call.getOperand(0)) != buf && baseOf(call.getOperand(1)) != buf)
        return true;
    }
    if (isa<memref::CastOp>(after)) continue;
    bool usesBuf = false;
    for (Value v : after->getOperands())
      if (baseOf(v) == buf) { usesBuf = true; break; }
    if (!usesBuf) continue;
    if (auto cp = dyn_cast<memref::CopyOp>(after))
      if (cp.getTarget() == buf && cp.getSource() != buf) return true;
    return false;
  }
  return true;
}

static int64_t outlineFP32MatmulsAndCleanup(FuncWork &w, IRRewriter &rewriter,
                                           const CUDATypeCache &t, StringRef s32, StringRef s32z) {
  int64_t n32 = 0;
  SmallVector<Operation *, 8> zeroInitsToClean;
  for (linalg::LinalgOp op : w.fp32Ops) {
    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    Value cVal = op.getDpsInits()[0];
    Operation *zeroInit = findDominantZeroInitBefore(op, cVal);
    Value aC = castIf(rewriter, loc, op.getDpsInputs()[0], t.dynF32_2D);
    Value bC = castIf(rewriter, loc, op.getDpsInputs()[1], t.dynF32_2D);
    Value cC = castIf(rewriter, loc, cVal, t.dynF32_2D);
    rewriter.create<func::CallOp>(loc, zeroInit ? s32z : s32, TypeRange{}, ValueRange{aC, bC, cC});
    rewriter.eraseOp(op);
    if (zeroInit) zeroInitsToClean.push_back(zeroInit);
    n32++;
  }
  for (int pass = 0; pass < 2; ++pass) {
    for (Operation *zi : zeroInitsToClean) {
      if (!zi || !zi->getBlock()) continue;
      bool isCopy = isa<memref::CopyOp>(zi);
      if ((pass == 0 && !isCopy) || (pass == 1 && isCopy)) continue;
      Value buf = isCopy ? cast<memref::CopyOp>(zi).getTarget()
                         : cast<linalg::FillOp>(zi).getDpsInits()[0];
      if (isDeadZeroInit(zi, buf, s32z)) rewriter.eraseOp(zi);
    }
  }
  return n32;
}

struct OutlinedOpCounts {
  int64_t n32 = 0, n8 = 0, nRms = 0, nSwi = 0, nSm = 0;
  int64_t nFlash = 0, nPagedKv = 0, nPagedAttn = 0;
  int64_t nEmbed = 0, nRope = 0, nArgmax = 0, nGroupedMm = 0;
};

static void outlineFP8NormEmbedRopeSoftmaxEwise(FuncWork &w, IRRewriter &rewriter,
                                                const CUDATypeCache &t,
                                                StringRef s8, StringRef s8z,
                                                OutlinedOpCounts &cnt) {
  for (auto &m : w.fp8Ops) {
    Location loc = m.k0Loop.getLoc();
    rewriter.setInsertionPoint(m.k0Loop);
    Value aC = castIf(rewriter, loc, m.lhs, t.dynF32_2D);
    Value qC = castIf(rewriter, loc, m.qw, t.dynI8_2D);
    Value sC = castIf(rewriter, loc, m.sc, t.dynF32_2D);
    Value cC = castIf(rewriter, loc, m.outBuf, t.dynF32_2D);
    rewriter.create<func::CallOp>(loc, m.zeroInitLoop ? s8z : s8, TypeRange{}, ValueRange{aC, qC, sC, cC});
    rewriter.eraseOp(m.k0Loop);
    if (m.zeroInitLoop && m.zeroInitLoop->getBlock()) rewriter.eraseOp(m.zeroInitLoop);
    if (m.deadWRow && m.deadWRow->use_empty()) rewriter.eraseOp(m.deadWRow);
    cnt.n8++;
  }

  SmallVector<std::pair<Block *, Value>, 4> rmsTmpBufs;
  auto emitRms = [&](linalg::GenericOp gen, MemRefType ioTy, StringRef sym) {
    Location loc = gen.getLoc();
    Block *blk = gen->getBlock();
    Value sumSqBuf = gen.getDpsInputs()[1];
    float eps = 1e-6f;
    if (auto ea = gen->getAttrOfType<FloatAttr>("aether.norm_eps"))
      eps = static_cast<float>(ea.getValueAsDouble());
    rewriter.setInsertionPoint(gen);
    Value xC = castIf(rewriter, loc, gen.getDpsInputs()[0], ioTy);
    Value wC = castIf(rewriter, loc, gen.getDpsInputs()[2], t.dynF32_1D);
    Value yC = castIf(rewriter, loc, gen.getDpsInits()[0], ioTy);
    Value epsC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(eps));
    rewriter.create<func::CallOp>(loc, sym, TypeRange{}, ValueRange{xC, wC, yC, epsC});
    eraseDeadWritersOf(blk, sumSqBuf, gen, rewriter);
    rmsTmpBufs.push_back({blk, sumSqBuf});
    rewriter.eraseOp(gen);
    cnt.nRms++;
  };
  for (linalg::GenericOp gen : w.rmsOps) emitRms(gen, t.dynF32_2D, "aether_cuda_rmsnorm_f32");
  for (linalg::GenericOp gen : w.rms3DOps) emitRms(gen, t.dynF32_3D, "aether_cuda_rmsnorm_3d_f32");
  for (auto &[blk, tmpBuf] : rmsTmpBufs) eraseDeadWritersOf(blk, tmpBuf, nullptr, rewriter);

  for (auto &em : w.embedOps) {
    Location loc = em.op.getLoc();
    rewriter.setInsertionPoint(em.op);
    Value idxC = castIf(rewriter, loc, em.indices, em.isI64 ? t.dynI64_1D : t.dynI32_1D);
    Value tblC = castIf(rewriter, loc, em.table, t.dynF32_2D);
    Value outC = castIf(rewriter, loc, em.outBuf, t.dynF32_2D);
    rewriter.create<func::CallOp>(loc, em.isI64 ? "aether_cuda_embed_i64_f32" : "aether_cuda_embed_i32_f32",
                                  TypeRange{}, ValueRange{idxC, tblC, outC});
    rewriter.eraseOp(em.op);
    cnt.nEmbed++;
  }
  for (auto &rp : w.ropeOps) {
    Location loc = rp.rootLoop.getLoc();
    rewriter.setInsertionPoint(rp.rootLoop);
    Value xC = castIf(rewriter, loc, rp.xVal, t.dynF32_3D);
    Value pC = castIf(rewriter, loc, rp.posVal, rp.isI64 ? t.dynI64_1D : t.dynI32_1D);
    Value yC = castIf(rewriter, loc, rp.outBuf, t.dynF32_3D);
    Value thC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(rp.ropeTheta));
    rewriter.create<func::CallOp>(loc, rp.isI64 ? "aether_cuda_neox_rope_i64_f32" : "aether_cuda_neox_rope_i32_f32",
                                  TypeRange{}, ValueRange{xC, pC, yC, thC});
    rewriter.eraseOp(rp.rootLoop);
    cnt.nRope++;
  }
  for (linalg::GenericOp gen : w.softmaxOps) {
    Location loc = gen.getLoc();
    Block *blk = gen->getBlock();
    rewriter.setInsertionPoint(gen);
    Value xC = castIf(rewriter, loc, gen.getDpsInputs()[0], t.dynF32_2D);
    Value yC = castIf(rewriter, loc, gen.getDpsInits()[0], t.dynF32_2D);
    rewriter.create<func::CallOp>(loc, "aether_cuda_softmax_f32", TypeRange{}, ValueRange{xC, yC});
    eraseDeadWritersOf(blk, gen.getDpsInputs()[2], gen, rewriter);
    eraseDeadWritersOf(blk, gen.getDpsInputs()[1], gen, rewriter);
    rewriter.eraseOp(gen);
    cnt.nSm++;
  }
  for (auto &ew : w.ewiseOps) {
    Location loc = ew.op.getLoc();
    rewriter.setInsertionPoint(ew.op);
    Value yC = castIf(rewriter, loc, ew.op.getDpsInits()[0], t.dynF32_2D);
    if (ew.kind == EwiseKind::Silu) {
      Value xC = castIf(rewriter, loc, ew.op.getDpsInputs()[0], t.dynF32_2D);
      rewriter.create<func::CallOp>(loc, "aether_cuda_silu_f32", TypeRange{}, ValueRange{xC, yC});
    } else if (ew.kind == EwiseKind::Add || ew.kind == EwiseKind::Mul) {
      Value aC = castIf(rewriter, loc, ew.op.getDpsInputs()[0], t.dynF32_2D);
      Value bC = castIf(rewriter, loc, ew.op.getDpsInputs()[1], t.dynF32_2D);
      rewriter.create<func::CallOp>(loc, ew.kind == EwiseKind::Add ? "aether_cuda_add_f32" : "aether_cuda_mul_f32",
                                    TypeRange{}, ValueRange{aC, bC, yC});
    } else {
      Value gC = castIf(rewriter, loc, ew.op.getDpsInputs()[ew.kind == EwiseKind::SwiGLU01 ? 0 : 1], t.dynF32_2D);
      Value uC = castIf(rewriter, loc, ew.op.getDpsInputs()[ew.kind == EwiseKind::SwiGLU01 ? 1 : 0], t.dynF32_2D);
      rewriter.create<func::CallOp>(loc, "aether_cuda_swiglu_f32", TypeRange{}, ValueRange{gC, uC, yC});
    }
    rewriter.eraseOp(ew.op);
    cnt.nSwi++;
  }
}

static void outlineAttentionCopiesAndArgmax(
    FuncWork &w, IRRewriter &rewriter, const CUDATypeCache &t,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    OutlinedOpCounts &cnt) {
  for (auto &fm : w.flashOps) {
    Location loc = fm.outerLoop.getLoc();
    rewriter.setInsertionPoint(fm.outerLoop);
    Value qC = castIf(rewriter, loc, fm.qVal, t.dynF32_3D);
    Value ktC = castIf(rewriter, loc, fm.ktVal, t.dynF32_3D);
    Value vC = castIf(rewriter, loc, fm.vVal, t.dynF32_3D);
    Value outC = castIf(rewriter, loc, fm.outBuf, t.dynF32_3D);
    Value maskC = fm.hasMask
        ? castIf(rewriter, loc, fm.maskVal, t.dynF32_2D)
        : castIf(rewriter, loc, rewriter.create<memref::AllocaOp>(loc, MemRefType::get({1, 1}, t.f32Ty)), t.dynF32_2D);
    Value scC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(fm.scale));
    Value hmC = rewriter.create<arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(fm.hasMask ? 1 : 0));
    rewriter.create<func::CallOp>(loc, "aether_cuda_flash_attention_f32", TypeRange{},
                                  ValueRange{qC, ktC, vC, maskC, outC, scC, hmC});
    rewriter.eraseOp(fm.outerLoop);
    for (auto al : fm.deadAllocas)
      if (al && al->use_empty()) rewriter.eraseOp(al);
    cnt.nFlash++;
  }
  for (auto &kv : w.pagedKvOps) {
    Location loc = kv.tokLoop->getLoc();
    rewriter.setInsertionPoint(kv.tokLoop);
    rewriter.create<func::CallOp>(
        loc, "aether_cuda_paged_kv_write_f32", TypeRange{},
        ValueRange{castIf(rewriter, loc, kv.keyVal, t.dynF32_3D),
                   castIf(rewriter, loc, kv.valVal, t.dynF32_3D),
                   castIf(rewriter, loc, kv.kCache, t.dynF32_4D),
                   castIf(rewriter, loc, kv.vCache, t.dynF32_4D),
                   castIf(rewriter, loc, kv.slotMapping, t.dynI32_1D)});
    rewriter.eraseOp(kv.tokLoop);
    cnt.nPagedKv++;
  }
  for (auto &pa : w.pagedAttnOps) {
    Location loc = pa.seqLoop.getLoc();
    rewriter.setInsertionPoint(pa.seqLoop);
    rewriter.create<func::CallOp>(
        loc, "aether_cuda_paged_attention_f32", TypeRange{},
        ValueRange{castIf(rewriter, loc, pa.qVal, t.dynF32_3D),
                   castIf(rewriter, loc, pa.kCache, t.dynF32_4D),
                   castIf(rewriter, loc, pa.vCache, t.dynF32_4D),
                   castIf(rewriter, loc, pa.blockTables, t.dynI32_2D),
                   castIf(rewriter, loc, pa.contextLens, t.dynI32_1D),
                   castIf(rewriter, loc, pa.cuSeqlensQ, t.dynI32_1D),
                   castIf(rewriter, loc, pa.outBuf, t.dynF32_3D),
                   rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(pa.scale)),
                   rewriter.create<arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(pa.causal ? 1 : 0))});
    rewriter.eraseOp(pa.seqLoop);
    cnt.nPagedAttn++;
  }

  for (GroupedMatmulCUDAMatch &gm : w.groupedMmOps) {
    Location loc = gm.loop.getLoc();
    Operation *zeroInit = findDominantZeroInitBefore(gm.loop, gm.outBuf);
    rewriter.setInsertionPoint(gm.loop);
    StringRef sym = gm.isI64Offsets ? "aether_cuda_grouped_matmul_i64_f32"
                                    : "aether_cuda_grouped_matmul_i32_f32";
    MemRefType offTy = gm.isI64Offsets ? t.dynI64_1D : t.dynI32_1D;
    rewriter.create<func::CallOp>(
        loc, sym, TypeRange{},
        ValueRange{castIf(rewriter, loc, gm.lhs, t.dynF32_2D),
                   castIf(rewriter, loc, gm.rhs, t.dynF32_3D),
                   castIf(rewriter, loc, gm.offsets, offTy),
                   castIf(rewriter, loc, gm.outBuf, t.dynF32_2D)});
    if (gm.loop.getNumResults() == 1)
      rewriter.replaceAllUsesWith(gm.loop.getResult(0), gm.outBuf);
    rewriter.eraseOp(gm.loop);
    if (zeroInit && zeroInit->getBlock()) rewriter.eraseOp(zeroInit);
    cnt.nGroupedMm++;
  }

  auto outlineRankCopies = [&](int rank, MemRefType ty, StringRef sym) {
    SmallVector<memref::CopyOp, 4> copies;
    w.funcOp.walk([&](memref::CopyOp cp) {
      auto sTy = dyn_cast<MemRefType>(cp.getSource().getType());
      auto dTy = dyn_cast<MemRefType>(cp.getTarget().getType());
      bool ok = (rank == 2) ? (isRowMajorRank2(sTy, false) && isRowMajorRank2(dTy, false))
                            : (isRowMajorRankN(sTy, rank, false) && isRowMajorRankN(dTy, rank, false));
      if (ok) copies.push_back(cp);
    });
    if (copies.empty()) return;
    ensureDecl(sym, {ty, ty});
    for (memref::CopyOp cp : copies) {
      Location loc = cp.getLoc();
      rewriter.setInsertionPoint(cp);
      rewriter.create<func::CallOp>(loc, sym, TypeRange{},
                                    ValueRange{castIf(rewriter, loc, cp.getSource(), ty),
                                               castIf(rewriter, loc, cp.getTarget(), ty)});
      rewriter.eraseOp(cp);
    }
  };
  outlineRankCopies(3, t.dynF32_3D, "aether_cuda_copy_3d_f32");
  outlineRankCopies(2, t.dynF32_2D, "aether_cuda_copy_f32");

  for (ArgmaxCUDAMatch &am : w.argmaxOps) {
    Location loc = am.loop.getLoc();
    Value dstBuf = am.outBuf;
    memref::CopyOp copyToErase = nullptr;
    for (Operation *u : am.outBuf.getUsers()) {
      if (auto cp = dyn_cast<memref::CopyOp>(u)) {
        if (cp.getSource() == am.outBuf) { dstBuf = cp.getTarget(); copyToErase = cp; break; }
      }
    }
    rewriter.setInsertionPoint(am.loop);
    rewriter.create<func::CallOp>(loc, "aether_cuda_argmax_f32_i32", TypeRange{},
                                  ValueRange{castIf(rewriter, loc, am.xBuf, t.dynF32_2D),
                                             castIf(rewriter, loc, dstBuf, t.dynI32_1D)});
    if (copyToErase) rewriter.eraseOp(copyToErase);
    if (am.trailingStore) rewriter.eraseOp(am.trailingStore);
    rewriter.eraseOp(am.loop);
    cnt.nArgmax++;
  }
}

static void annotateOutlinedCUDAAttrs(func::FuncOp funcOp, IRRewriter &rewriter,
                                      const OutlinedOpCounts &cnt,
                                      const CUDAFusionCounts &fc) {
  int64_t total = fc.n32 + fc.n8 + fc.nRms + fc.nSwi + cnt.nSm + cnt.nFlash +
                  cnt.nPagedKv + cnt.nPagedAttn + cnt.nEmbed + cnt.nRope + cnt.nArgmax + cnt.nGroupedMm +
                  fc.nFusedGateUp + fc.nFusedAddRms + fc.nFusedFp8GateUp + fc.nFusedFp8Qkv;
  funcOp->setAttr("aether.outlined_cuda_embed_calls", rewriter.getI64IntegerAttr(cnt.nEmbed));
  funcOp->setAttr("aether.outlined_cuda_rope_calls", rewriter.getI64IntegerAttr(cnt.nRope));
  funcOp->setAttr("aether.outlined_cuda_argmax_calls", rewriter.getI64IntegerAttr(cnt.nArgmax));
  funcOp->setAttr("aether.outlined_cuda_grouped_matmul_calls", rewriter.getI64IntegerAttr(cnt.nGroupedMm));
  funcOp->setAttr("aether.outlined_cuda_fused_fp8_gate_up_swiglu_calls", rewriter.getI64IntegerAttr(fc.nFusedFp8GateUp));
  funcOp->setAttr("aether.outlined_cuda_fused_fp8_qkv_calls", rewriter.getI64IntegerAttr(fc.nFusedFp8Qkv));
  funcOp->setAttr("aether.outlined_cuda_calls", rewriter.getI64IntegerAttr(total));
  funcOp->setAttr("aether.outlined_cuda_fused_gate_up_swiglu_calls", rewriter.getI64IntegerAttr(fc.nFusedGateUp));
  funcOp->setAttr("aether.outlined_cuda_fused_add_rmsnorm_calls", rewriter.getI64IntegerAttr(fc.nFusedAddRms));
  funcOp->setAttr("aether.outlined_cuda_fp32_calls", rewriter.getI64IntegerAttr(fc.n32));
  funcOp->setAttr("aether.outlined_cuda_fp8_calls", rewriter.getI64IntegerAttr(fc.n8));
  funcOp->setAttr("aether.outlined_cuda_rmsnorm_calls", rewriter.getI64IntegerAttr(fc.nRms));
  funcOp->setAttr("aether.outlined_cuda_swiglu_calls", rewriter.getI64IntegerAttr(fc.nSwi));
  funcOp->setAttr("aether.outlined_cuda_softmax_calls", rewriter.getI64IntegerAttr(cnt.nSm));
  funcOp->setAttr("aether.outlined_cuda_flash_attn_calls", rewriter.getI64IntegerAttr(cnt.nFlash));
  funcOp->setAttr("aether.outlined_cuda_paged_kv_calls", rewriter.getI64IntegerAttr(cnt.nPagedKv));
  funcOp->setAttr("aether.outlined_cuda_paged_attn_calls", rewriter.getI64IntegerAttr(cnt.nPagedAttn));
  int64_t remainingCpuCompute = 0;
  funcOp.walk([&](Operation *remOp) {
    if (isa<linalg::LinalgOp, scf::ForOp>(remOp)) remainingCpuCompute++;
  });
  funcOp->setAttr("aether.cuda_full_graph", rewriter.getBoolAttr(total > 0 && remainingCpuCompute == 0));
  funcOp->setAttr("aether.cuda_remaining_cpu_ops", rewriter.getI64IntegerAttr(remainingCpuCompute));
  int64_t customCalls = 0;
  funcOp.walk([&](func::CallOp c) {
    if (c->hasAttr("aether.custom_symbol"))
      customCalls++;
  });
  if (customCalls > 0)
    funcOp->setAttr("aether.cuda_custom_calls", rewriter.getI64IntegerAttr(customCalls));
}

struct AetherOutlineCUDAKernelsPass
    : public aether::backends::cuda::impl::AetherOutlineCUDAKernelsBase<AetherOutlineCUDAKernelsPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();
    CUDATypeCache t = CUDATypeCache::build(ctx);

    SmallVector<FuncWork, 4> workList;
    NeededExternFlags flags;
    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty()) return;
      FuncWork w{funcOp, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
      collectFuncOutlineWork(funcOp, minElems, w, flags);
      if (!w.empty()) workList.push_back(std::move(w));
    });
    if (workList.empty()) return;

    std::string s32 = fp32Symbol.empty() ? "aether_cuda_gemm_f32" : fp32Symbol.getValue();
    std::string s32z = s32 + "_zero";
    std::string s8 = fp8Symbol.empty() ? "aether_cuda_fp8_e4m3_gemm_b128" : fp8Symbol.getValue();
    std::string s8z = s8 + "_zero";

    auto ensureDecl = [&](StringRef name, ArrayRef<Type> ins) {
      if (!mod.lookupSymbol<func::FuncOp>(name)) {
        OpBuilder mb(mod.getBodyRegion());
        auto decl = mb.create<func::FuncOp>(mod.getLoc(), name, mb.getFunctionType(ins, {}));
        decl.setPrivate();
        decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
      }
    };
    declareNeededCUDAExterns(flags, t, s32, s32z, s8, s8z, ensureDecl);

    for (auto &w : workList) {
      IRRewriter rewriter(ctx);
      OutlinedOpCounts cnt;
      cnt.n32 = outlineFP32MatmulsAndCleanup(w, rewriter, t, s32, s32z);
      outlineFP8NormEmbedRopeSoftmaxEwise(w, rewriter, t, s8, s8z, cnt);
      outlineAttentionCopiesAndArgmax(w, rewriter, t, ensureDecl, cnt);

      CUDAFusionCounts fCounts{cnt.n32, cnt.n8, cnt.nRms, cnt.nSwi};
      runCUDAHorizontalFusions(
          w.funcOp, rewriter, fuseHorizontalMlp, fuseHorizontalQkv, fuseAddRmsNorm,
          s32z, s8z, t.dynF32_1D, t.dynF32_2D, t.dynI8_2D, t.f32Ty, ensureDecl, fCounts);
      annotateOutlinedCUDAAttrs(w.funcOp, rewriter, cnt, fCounts);
    }
  }
};

} // namespace

namespace aether {
namespace backends {
namespace cuda {

#define GEN_PASS_REGISTRATION
#include "aether/Backends/CUDA/Passes.h.inc"

void registerCUDABackendPasses() {
  registerAetherBackendCUDAPasses();
}

} // namespace cuda
} // namespace backends
} // namespace aether
