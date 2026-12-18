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

struct AetherOutlineCUDAKernelsPass
    : public aether::backends::cuda::impl::AetherOutlineCUDAKernelsBase<AetherOutlineCUDAKernelsPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();

    auto dynLayout1 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {1});
    auto dynLayout2 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, 1});
    auto dynLayout3 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, 1});
    auto dynF32_1D = MemRefType::get({ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout1);
    auto dynF32_2D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout2);
    auto dynI8_2D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, IntegerType::get(ctx, 8), dynLayout2);
    auto dynF32_3D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout3);
    auto dynLayout4 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, 1});
    auto dynF32_4D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout4);
    auto dynI32_1D = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 32), dynLayout1);
    auto dynI64_1D = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 64), dynLayout1);
    auto dynI32_2D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, IntegerType::get(ctx, 32), dynLayout2);
    auto f32Ty = Float32Type::get(ctx);
    auto i32Ty = IntegerType::get(ctx, 32);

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
    };
    SmallVector<FuncWork, 4> workList;
    bool anyFp32 = false, anyFp32Zero = false, anyFp8 = false, anyFp8Zero = false, anyPagedKv = false, anyPagedAttn = false;
    bool anyRms = false, anyRms3D = false, anySilu = false, anySwiglu = false, anyAdd = false, anyMul = false, anySm = false, anyFlash = false;
    bool anyEmbedI32 = false, anyEmbedI64 = false, anyRopeI32 = false, anyRopeI64 = false, anyArgmax = false;

    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty())
        return;
      FuncWork w{funcOp, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
      funcOp.walk([&](linalg::LinalgOp op) {
        // 1. FP32 GEMM
        bool isGemm = isa<linalg::MatmulOp>(op.getOperation());
        if (!isGemm) {
          if (auto gen = dyn_cast<linalg::GenericOp>(op.getOperation()))
            isGemm = is2DContractionGeneric(gen);
        }
        if (isGemm) {
          auto aTy = dyn_cast<MemRefType>(op.getDpsInputs()[0].getType());
          auto bTy = dyn_cast<MemRefType>(op.getDpsInputs()[1].getType());
          auto cTy = dyn_cast<MemRefType>(op.getDpsInits()[0].getType());
          if (!isRowMajorRank2(aTy, false) || !isRowMajorRank2(bTy, false) || !isRowMajorRank2(cTy, false))
            return;
          if (minElems > 0 && aTy.hasStaticShape() && bTy.hasStaticShape()) {
            int64_t vol = aTy.getDimSize(0) * aTy.getDimSize(1) * bTy.getDimSize(1);
            if (vol < minElems)
              return;
          }
          w.fp32Ops.push_back(op);
          return;
        }
        // 2. Semantic GPU Ops (RMSNorm / Softmax / SiLU / SwiGLU)
        auto gen = dyn_cast<linalg::GenericOp>(op.getOperation());
        if (!gen)
          return;
        if (auto sem = gen->getAttrOfType<StringAttr>("aether.semantic_op")) {
          if (sem.getValue() == "rms_norm" && gen.getNumDpsInputs() == 3 && gen.getNumDpsInits() == 1) {
            if (isRowMajorRank2(dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType()), false) &&
                isRowMajorRankN(dyn_cast<MemRefType>(gen.getDpsInputs()[2].getType()), 1, false) &&
                isRowMajorRank2(dyn_cast<MemRefType>(gen.getDpsInits()[0].getType()), false)) {
              w.rmsOps.push_back(gen);
              return;
            }
          }
          if (sem.getValue() == "rms_norm" && gen.getNumDpsInputs() == 3 && gen.getNumDpsInits() == 1) {
            if (isRowMajorRankN(dyn_cast<MemRefType>(gen.getDpsInputs()[0].getType()), 3, false) &&
                isRowMajorRankN(dyn_cast<MemRefType>(gen.getDpsInputs()[2].getType()), 1, false) &&
                isRowMajorRankN(dyn_cast<MemRefType>(gen.getDpsInits()[0].getType()), 3, false)) {
              w.rms3DOps.push_back(gen);
              return;
            }
          }
          if (auto em = matchEmbeddingOp(gen)) {
            w.embedOps.push_back(*em);
            return;
          }
          if (sem.getValue() == "softmax" && gen.getNumDpsInputs() == 3 && gen.getNumDpsInits() == 1) {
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
        if (ek != EwiseKind::None)
          w.ewiseOps.push_back({gen, ek});
      });

      funcOp.walk([&](scf::ForOp loop) {
        if (auto m = matchFusedFP8Loop(loop)) {
          w.fp8Ops.push_back(*m);
          return;
        }
        if (auto fm = matchFlashAttnLoop(loop)) {
          w.flashOps.push_back(*fm);
          return;
        }
        if (auto kv = matchPagedKVWriteOp(loop.getOperation())) {
          w.pagedKvOps.push_back(*kv);
          return;
        }
        if (auto pa = matchPagedAttnLoop(loop)) {
          w.pagedAttnOps.push_back(*pa);
          return;
        }
        if (auto rp = matchNeoXRoPELoop(loop)) {
          w.ropeOps.push_back(*rp);
          return;
        }
        if (auto am = matchArgmaxLoop(loop)) {
          anyArgmax = true;
          w.argmaxOps.push_back(*am);
          return;
        }
      });
      funcOp.walk([&](scf::IfOp ifOp) {
        if (auto kv = matchPagedKVWriteOp(ifOp.getOperation())) {
          w.pagedKvOps.push_back(*kv);
          return;
        }
      });

      if (!w.fp32Ops.empty() || !w.fp8Ops.empty() || !w.rmsOps.empty() || !w.rms3DOps.empty() ||
          !w.softmaxOps.empty() || !w.ewiseOps.empty() || !w.flashOps.empty() ||
          !w.pagedKvOps.empty() || !w.pagedAttnOps.empty() || !w.embedOps.empty() || !w.ropeOps.empty() || !w.argmaxOps.empty()) {
        for (linalg::LinalgOp op : w.fp32Ops) {
          if (findDominantZeroInitBefore(op, op.getDpsInits()[0]) != nullptr)
            anyFp32Zero = true;
          else
            anyFp32 = true;
        }
        for (auto &m : w.fp8Ops) {
          if (m.zeroInitLoop) anyFp8Zero = true;
          else anyFp8 = true;
        }
        anyPagedKv |= !w.pagedKvOps.empty();
        anyPagedAttn |= !w.pagedAttnOps.empty();
        anyRms |= !w.rmsOps.empty();
        anyRms3D |= !w.rms3DOps.empty();
        for (auto &em : w.embedOps) { if (em.isI64) anyEmbedI64 = true; else anyEmbedI32 = true; }
        for (auto &rp : w.ropeOps) { if (rp.isI64) anyRopeI64 = true; else anyRopeI32 = true; }
        anySm |= !w.softmaxOps.empty();
        anyFlash |= !w.flashOps.empty();
        for (auto &ew : w.ewiseOps) {
          if (ew.kind == EwiseKind::Silu)
            anySilu = true;
          else if (ew.kind == EwiseKind::Add)
            anyAdd = true;
          else if (ew.kind == EwiseKind::Mul)
            anyMul = true;
          else
            anySwiglu = true;
        }
        workList.push_back(std::move(w));
      }
    });

    if (workList.empty())
      return;

    std::string s32 = fp32Symbol.empty() ? "aether_cuda_gemm_f32" : fp32Symbol.getValue();
    std::string s32z = s32 + "_zero";
    std::string s8 = fp8Symbol.empty() ? "aether_cuda_fp8_e4m3_gemm_b128" : fp8Symbol.getValue();

    auto ensureDecl = [&](StringRef name, TypeRange ins) {
      if (!mod.lookupSymbol<func::FuncOp>(name)) {
        OpBuilder mb(mod.getBodyRegion());
        auto decl = mb.create<func::FuncOp>(mod.getLoc(), name, mb.getFunctionType(ins, {}));
        decl.setPrivate();
        decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
      }
    };

    if (anyFp32) ensureDecl(s32, {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anyFp32Zero) ensureDecl(s32z, {dynF32_2D, dynF32_2D, dynF32_2D});
    std::string s8z = s8 + "_zero";
    if (anyFp8) ensureDecl(s8, {dynF32_2D, dynI8_2D, dynF32_2D, dynF32_2D});
    if (anyFp8Zero) ensureDecl(s8z, {dynF32_2D, dynI8_2D, dynF32_2D, dynF32_2D});
    if (anyPagedKv) ensureDecl("aether_cuda_paged_kv_write_f32", {dynF32_3D, dynF32_3D, dynF32_4D, dynF32_4D, dynI32_1D});
    if (anyPagedAttn) ensureDecl("aether_cuda_paged_attention_f32", {dynF32_3D, dynF32_4D, dynF32_4D, dynI32_2D, dynI32_1D, dynI32_1D, dynF32_3D, f32Ty, i32Ty});
    if (anyRms) ensureDecl("aether_cuda_rmsnorm_f32", {dynF32_2D, dynF32_1D, dynF32_2D, f32Ty});
    if (anyRms3D) ensureDecl("aether_cuda_rmsnorm_3d_f32", {dynF32_3D, dynF32_1D, dynF32_3D, f32Ty});
    if (anyEmbedI32) ensureDecl("aether_cuda_embed_i32_f32", {dynI32_1D, dynF32_2D, dynF32_2D});
    if (anyEmbedI64) ensureDecl("aether_cuda_embed_i64_f32", {dynI64_1D, dynF32_2D, dynF32_2D});
    if (anyRopeI32) ensureDecl("aether_cuda_neox_rope_i32_f32", {dynF32_3D, dynI32_1D, dynF32_3D, f32Ty});
    if (anyRopeI64) ensureDecl("aether_cuda_neox_rope_i64_f32", {dynF32_3D, dynI64_1D, dynF32_3D, f32Ty});
    if (anyArgmax) ensureDecl("aether_cuda_argmax_f32_i32", {dynF32_2D, dynI32_1D});
    if (anySilu) ensureDecl("aether_cuda_silu_f32", {dynF32_2D, dynF32_2D});
    if (anySwiglu) ensureDecl("aether_cuda_swiglu_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anyAdd) ensureDecl("aether_cuda_add_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anyMul) ensureDecl("aether_cuda_mul_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anySm) ensureDecl("aether_cuda_softmax_f32", {dynF32_2D, dynF32_2D});
    if (anyFlash) ensureDecl("aether_cuda_flash_attention_f32",
                             {dynF32_3D, dynF32_3D, dynF32_3D, dynF32_2D, dynF32_3D, f32Ty, i32Ty});


    for (auto &w : workList) {
      IRRewriter rewriter(ctx);
      int64_t n32 = 0, n8 = 0, nRms = 0, nSwi = 0, nSm = 0, nFlash = 0;

      SmallVector<Operation *, 8> zeroInitsToClean;
      for (linalg::LinalgOp op : w.fp32Ops) {
        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);
        Value aVal = op.getDpsInputs()[0];
        Value bVal = op.getDpsInputs()[1];
        Value cVal = op.getDpsInits()[0];
        Operation *zeroInit = findDominantZeroInitBefore(op, cVal);
        bool fusedZero = (zeroInit != nullptr);
        Value aC = castIf(rewriter, loc, aVal, dynF32_2D);
        Value bC = castIf(rewriter, loc, bVal, dynF32_2D);
        Value cC = castIf(rewriter, loc, cVal, dynF32_2D);
        rewriter.create<func::CallOp>(loc, fusedZero ? s32z : s32, TypeRange{}, ValueRange{aC, bC, cC});
        rewriter.eraseOp(op);
        if (fusedZero) {
          zeroInitsToClean.push_back(zeroInit);
        }
        n32++;
      }
      // Clean up dead zero-copies first, then dead zero-fills (only if no remaining reader!)
      for (int pass = 0; pass < 2; ++pass) {
        for (Operation *zi : zeroInitsToClean) {
          if (!zi || !zi->getBlock())
            continue;
          bool isCopy = isa<memref::CopyOp>(zi);
          if ((pass == 0 && !isCopy) || (pass == 1 && isCopy))
            continue;
          Value buf = isCopy ? cast<memref::CopyOp>(zi).getTarget()
                             : cast<linalg::FillOp>(zi).getDpsInits()[0];
          // Safe to erase if no later op in the block reads `buf` before an overwrite
          bool hasReader = false;
          for (Operation *after = zi->getNextNode(); after; after = after->getNextNode()) {
            if (auto call = dyn_cast<func::CallOp>(after)) {
              // Calls to `*_zero` overwrite their 3rd arg (cast of buf) without reading it
              bool isOverwriteOnly = false;
              if (call.getCallee() == s32z && call.getNumOperands() == 3) {
                Value outArg = call.getOperand(2);
                if (auto castOp = outArg.getDefiningOp<memref::CastOp>())
                  outArg = castOp.getSource();
                if (outArg == buf) {
                  isOverwriteOnly = true;
                  // Also check it's not used as input A or B
                  for (unsigned k = 0; k < 2; ++k) {
                    Value inArg = call.getOperand(k);
                    if (auto c2 = inArg.getDefiningOp<memref::CastOp>()) inArg = c2.getSource();
                    if (inArg == buf) isOverwriteOnly = false;
                  }
                }
              }
              if (isOverwriteOnly)
                break;
            }
            if (isa<memref::CastOp>(after))
              continue;
            bool usesBuf = false;
            for (Value v : after->getOperands()) {
              Value base = v;
              if (auto cOp = base.getDefiningOp<memref::CastOp>()) base = cOp.getSource();
              if (base == buf) { usesBuf = true; break; }
            }
            if (usesBuf) {
              if (auto cp = dyn_cast<memref::CopyOp>(after)) {
                if (cp.getTarget() == buf && cp.getSource() != buf) break;
              }
              hasReader = true;
              break;
            }
          }
          if (!hasReader) {
            rewriter.eraseOp(zi);
            zi = nullptr;
          }
        }
      }

      for (auto &m : w.fp8Ops) {
        Location loc = m.k0Loop.getLoc();
        rewriter.setInsertionPoint(m.k0Loop);
        Value aC = castIf(rewriter, loc, m.lhs, dynF32_2D);
        Value qC = castIf(rewriter, loc, m.qw, dynI8_2D);
        Value sC = castIf(rewriter, loc, m.sc, dynF32_2D);
        Value cC = castIf(rewriter, loc, m.outBuf, dynF32_2D);
        rewriter.create<func::CallOp>(loc, m.zeroInitLoop ? s8z : s8, TypeRange{}, ValueRange{aC, qC, sC, cC});
        rewriter.eraseOp(m.k0Loop);
        if (m.zeroInitLoop && m.zeroInitLoop->getBlock())
          rewriter.eraseOp(m.zeroInitLoop);
        if (m.deadWRow && m.deadWRow->use_empty())
          rewriter.eraseOp(m.deadWRow);
        n8++;
      }

      SmallVector<std::pair<Block *, Value>, 4> rmsTmpBufs;
      for (linalg::GenericOp gen : w.rmsOps) {
        Location loc = gen.getLoc();
        Block *blk = gen->getBlock();
        Value xVal = gen.getDpsInputs()[0];
        Value sumSqBuf = gen.getDpsInputs()[1];
        Value wVal = gen.getDpsInputs()[2];
        Value yVal = gen.getDpsInits()[0];
        float eps = 1e-6f;
        if (auto ea = gen->getAttrOfType<FloatAttr>("aether.norm_eps"))
          eps = static_cast<float>(ea.getValueAsDouble());
        rewriter.setInsertionPoint(gen);
        Value xC = castIf(rewriter, loc, xVal, dynF32_2D);
        Value wC = castIf(rewriter, loc, wVal, dynF32_1D);
        Value yC = castIf(rewriter, loc, yVal, dynF32_2D);
        Value epsC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(eps));
        rewriter.create<func::CallOp>(loc, "aether_cuda_rmsnorm_f32", TypeRange{}, ValueRange{xC, wC, yC, epsC});
        eraseDeadWritersOf(blk, sumSqBuf, gen, rewriter);
        rmsTmpBufs.push_back({blk, sumSqBuf});
        rewriter.eraseOp(gen);
        nRms++;
      }
      for (linalg::GenericOp gen : w.rms3DOps) {
        Location loc = gen.getLoc();
        Block *blk = gen->getBlock();
        Value xVal = gen.getDpsInputs()[0];
        Value sumSqBuf = gen.getDpsInputs()[1];
        Value wVal = gen.getDpsInputs()[2];
        Value yVal = gen.getDpsInits()[0];
        float eps = 1e-6f;
        if (auto ea = gen->getAttrOfType<FloatAttr>("aether.norm_eps"))
          eps = static_cast<float>(ea.getValueAsDouble());
        rewriter.setInsertionPoint(gen);
        Value xC = castIf(rewriter, loc, xVal, dynF32_3D);
        Value wC = castIf(rewriter, loc, wVal, dynF32_1D);
        Value yC = castIf(rewriter, loc, yVal, dynF32_3D);
        Value epsC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(eps));
        rewriter.create<func::CallOp>(loc, "aether_cuda_rmsnorm_3d_f32", TypeRange{}, ValueRange{xC, wC, yC, epsC});
        eraseDeadWritersOf(blk, sumSqBuf, gen, rewriter);
        rmsTmpBufs.push_back({blk, sumSqBuf});
        rewriter.eraseOp(gen);
        nRms++;
      }
      for (auto &[blk, tmpBuf] : rmsTmpBufs) {
        eraseDeadWritersOf(blk, tmpBuf, nullptr, rewriter);
      }
      int64_t nEmbed = 0, nRope = 0, nArgmax = 0;
      for (auto &em : w.embedOps) {
        Location loc = em.op.getLoc();
        rewriter.setInsertionPoint(em.op);
        Value idxC = castIf(rewriter, loc, em.indices, em.isI64 ? dynI64_1D : dynI32_1D);
        Value tblC = castIf(rewriter, loc, em.table, dynF32_2D);
        Value outC = castIf(rewriter, loc, em.outBuf, dynF32_2D);
        rewriter.create<func::CallOp>(loc, em.isI64 ? "aether_cuda_embed_i64_f32" : "aether_cuda_embed_i32_f32",
                                      TypeRange{}, ValueRange{idxC, tblC, outC});
        rewriter.eraseOp(em.op);
        nEmbed++;
      }
      for (auto &rp : w.ropeOps) {
        Location loc = rp.rootLoop.getLoc();
        rewriter.setInsertionPoint(rp.rootLoop);
        Value xC = castIf(rewriter, loc, rp.xVal, dynF32_3D);
        Value pC = castIf(rewriter, loc, rp.posVal, rp.isI64 ? dynI64_1D : dynI32_1D);
        Value yC = castIf(rewriter, loc, rp.outBuf, dynF32_3D);
        Value thC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(rp.ropeTheta));
        rewriter.create<func::CallOp>(loc, rp.isI64 ? "aether_cuda_neox_rope_i64_f32" : "aether_cuda_neox_rope_i32_f32",
                                      TypeRange{}, ValueRange{xC, pC, yC, thC});
        rewriter.eraseOp(rp.rootLoop);
        nRope++;
      }

      for (linalg::GenericOp gen : w.softmaxOps) {
        Location loc = gen.getLoc();
        Block *blk = gen->getBlock();
        Value xVal = gen.getDpsInputs()[0];
        Value maxBuf = gen.getDpsInputs()[1];
        Value sumBuf = gen.getDpsInputs()[2];
        Value yVal = gen.getDpsInits()[0];
        rewriter.setInsertionPoint(gen);
        Value xC = castIf(rewriter, loc, xVal, dynF32_2D);
        Value yC = castIf(rewriter, loc, yVal, dynF32_2D);
        rewriter.create<func::CallOp>(loc, "aether_cuda_softmax_f32", TypeRange{}, ValueRange{xC, yC});
        eraseDeadWritersOf(blk, sumBuf, gen, rewriter);
        eraseDeadWritersOf(blk, maxBuf, gen, rewriter);
        rewriter.eraseOp(gen);
        nSm++;
      }

      for (auto &ew : w.ewiseOps) {
        Location loc = ew.op.getLoc();
        rewriter.setInsertionPoint(ew.op);
        Value yC = castIf(rewriter, loc, ew.op.getDpsInits()[0], dynF32_2D);
        if (ew.kind == EwiseKind::Silu) {
          Value xC = castIf(rewriter, loc, ew.op.getDpsInputs()[0], dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_silu_f32", TypeRange{}, ValueRange{xC, yC});
        } else if (ew.kind == EwiseKind::Add || ew.kind == EwiseKind::Mul) {
          Value aC = castIf(rewriter, loc, ew.op.getDpsInputs()[0], dynF32_2D);
          Value bC = castIf(rewriter, loc, ew.op.getDpsInputs()[1], dynF32_2D);
          const char *sym = ew.kind == EwiseKind::Add ? "aether_cuda_add_f32" : "aether_cuda_mul_f32";
          rewriter.create<func::CallOp>(loc, sym, TypeRange{}, ValueRange{aC, bC, yC});
        } else {
          Value gVal = ew.op.getDpsInputs()[ew.kind == EwiseKind::SwiGLU01 ? 0 : 1];
          Value uVal = ew.op.getDpsInputs()[ew.kind == EwiseKind::SwiGLU01 ? 1 : 0];
          Value gC = castIf(rewriter, loc, gVal, dynF32_2D);
          Value uC = castIf(rewriter, loc, uVal, dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_swiglu_f32", TypeRange{}, ValueRange{gC, uC, yC});
        }
        rewriter.eraseOp(ew.op);
        nSwi++;
      }

      for (auto &fm : w.flashOps) {
        Location loc = fm.outerLoop.getLoc();
        rewriter.setInsertionPoint(fm.outerLoop);
        Value qC = castIf(rewriter, loc, fm.qVal, dynF32_3D);
        Value ktC = castIf(rewriter, loc, fm.ktVal, dynF32_3D);
        Value vC = castIf(rewriter, loc, fm.vVal, dynF32_3D);
        Value outC = castIf(rewriter, loc, fm.outBuf, dynF32_3D);
        Value maskC;
        if (fm.hasMask) {
          maskC = castIf(rewriter, loc, fm.maskVal, dynF32_2D);
        } else {
          Value dummy = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({1, 1}, f32Ty));
          maskC = castIf(rewriter, loc, dummy, dynF32_2D);
        }
        Value scC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(fm.scale));
        Value hmC = rewriter.create<arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(fm.hasMask ? 1 : 0));
        rewriter.create<func::CallOp>(loc, "aether_cuda_flash_attention_f32", TypeRange{},
                                      ValueRange{qC, ktC, vC, maskC, outC, scC, hmC});
        rewriter.eraseOp(fm.outerLoop);
        for (auto al : fm.deadAllocas) {
          if (al && al->use_empty())
            rewriter.eraseOp(al);
        }
        nFlash++;
      }

      int64_t nPagedKv = 0, nPagedAttn = 0;
      for (auto &kv : w.pagedKvOps) {
        Location loc = kv.tokLoop->getLoc();
        rewriter.setInsertionPoint(kv.tokLoop);
        Value kC = castIf(rewriter, loc, kv.keyVal, dynF32_3D);
        Value vC = castIf(rewriter, loc, kv.valVal, dynF32_3D);
        Value kcC = castIf(rewriter, loc, kv.kCache, dynF32_4D);
        Value vcC = castIf(rewriter, loc, kv.vCache, dynF32_4D);
        Value smC = castIf(rewriter, loc, kv.slotMapping, dynI32_1D);
        rewriter.create<func::CallOp>(loc, "aether_cuda_paged_kv_write_f32",
                                      TypeRange{}, ValueRange{kC, vC, kcC, vcC, smC});
        rewriter.eraseOp(kv.tokLoop);
        nPagedKv++;
      }

      for (auto &pa : w.pagedAttnOps) {
        Location loc = pa.seqLoop.getLoc();
        rewriter.setInsertionPoint(pa.seqLoop);
        Value qC = castIf(rewriter, loc, pa.qVal, dynF32_3D);
        Value kcC = castIf(rewriter, loc, pa.kCache, dynF32_4D);
        Value vcC = castIf(rewriter, loc, pa.vCache, dynF32_4D);
        Value btC = castIf(rewriter, loc, pa.blockTables, dynI32_2D);
        Value clC = castIf(rewriter, loc, pa.contextLens, dynI32_1D);
        Value cuC = castIf(rewriter, loc, pa.cuSeqlensQ, dynI32_1D);
        Value oC = castIf(rewriter, loc, pa.outBuf, dynF32_3D);
        Value scC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(pa.scale));
        Value csC = rewriter.create<arith::ConstantOp>(loc, rewriter.getI32IntegerAttr(pa.causal ? 1 : 0));
        rewriter.create<func::CallOp>(loc, "aether_cuda_paged_attention_f32",
                                      TypeRange{}, ValueRange{qC, kcC, vcC, btC, clC, cuC, oC, scC, csC});
        rewriter.eraseOp(pa.seqLoop);
        nPagedAttn++;
      }

      // Outline any remaining 3D row-major f32 `memref.copy` -> `@aether_cuda_copy_3d_f32`
      SmallVector<memref::CopyOp, 4> copies3D;
      w.funcOp.walk([&](memref::CopyOp cp) {
        auto sTy = dyn_cast<MemRefType>(cp.getSource().getType());
        auto dTy = dyn_cast<MemRefType>(cp.getTarget().getType());
        if (isRowMajorRankN(sTy, 3, false) && isRowMajorRankN(dTy, 3, false))
          copies3D.push_back(cp);
      });
      if (!copies3D.empty()) {
        ensureDecl("aether_cuda_copy_3d_f32", {dynF32_3D, dynF32_3D});
        for (memref::CopyOp cp : copies3D) {
          Location loc = cp.getLoc();
          rewriter.setInsertionPoint(cp);
          Value sC = castIf(rewriter, loc, cp.getSource(), dynF32_3D);
          Value dC = castIf(rewriter, loc, cp.getTarget(), dynF32_3D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_copy_3d_f32", TypeRange{}, ValueRange{sC, dC});
          rewriter.eraseOp(cp);
        }
      }

      // Outline any remaining 2D row-major f32 `memref.copy` to GPU DtoD copy
      // (`@aether_cuda_copy_f32`) so LLVM lowering never emits a host `llvm.memcpy`
      // that bypasses GPU-resident activations!
      SmallVector<memref::CopyOp, 4> copiesToOutline;
      w.funcOp.walk([&](memref::CopyOp cp) {
        auto sTy = dyn_cast<MemRefType>(cp.getSource().getType());
        auto dTy = dyn_cast<MemRefType>(cp.getTarget().getType());
        if (isRowMajorRank2(sTy, false) && isRowMajorRank2(dTy, false))
          copiesToOutline.push_back(cp);
      });
      if (!copiesToOutline.empty()) {
        ensureDecl("aether_cuda_copy_f32", {dynF32_2D, dynF32_2D});
        for (memref::CopyOp cp : copiesToOutline) {
          Location loc = cp.getLoc();
          rewriter.setInsertionPoint(cp);
          Value sC = castIf(rewriter, loc, cp.getSource(), dynF32_2D);
          Value dC = castIf(rewriter, loc, cp.getTarget(), dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_copy_f32", TypeRange{}, ValueRange{sC, dC});
          rewriter.eraseOp(cp);
        }
      }

      for (ArgmaxCUDAMatch &am : w.argmaxOps) {
        Location loc = am.loop.getLoc();
        Value dstBuf = am.outBuf;
        memref::CopyOp copyToErase = nullptr;
        for (Operation *u : am.outBuf.getUsers()) {
          if (auto cp = dyn_cast<memref::CopyOp>(u)) {
            if (cp.getSource() == am.outBuf) {
              dstBuf = cp.getTarget();
              copyToErase = cp;
              break;
            }
          }
        }
        rewriter.setInsertionPoint(am.loop);
        Value xC = castIf(rewriter, loc, am.xBuf, dynF32_2D);
        Value outC = castIf(rewriter, loc, dstBuf, dynI32_1D);
        rewriter.create<func::CallOp>(loc, "aether_cuda_argmax_f32_i32", TypeRange{}, ValueRange{xC, outC});
        if (copyToErase) rewriter.eraseOp(copyToErase);
        if (am.trailingStore) rewriter.eraseOp(am.trailingStore);
        rewriter.eraseOp(am.loop);
        nArgmax++;
      }

      CUDAFusionCounts fCounts{n32, n8, nRms, nSwi};
      runCUDAHorizontalFusions(
          w.funcOp, rewriter, fuseHorizontalMlp, fuseHorizontalQkv,
          fuseAddRmsNorm, s32z, s8z, dynF32_1D, dynF32_2D, dynI8_2D, f32Ty,
          ensureDecl, fCounts);
      int64_t nFusedGateUp = fCounts.nFusedGateUp;
      int64_t nFusedAddRms = fCounts.nFusedAddRms;
      int64_t nFusedFp8GateUp = fCounts.nFusedFp8GateUp;
      int64_t nFusedFp8Qkv = fCounts.nFusedFp8Qkv;
      int64_t total = n32 + n8 + nRms + nSwi + nSm + nFlash + nPagedKv + nPagedAttn +
                      nEmbed + nRope + nArgmax + nFusedGateUp + nFusedAddRms + nFusedFp8GateUp + nFusedFp8Qkv;
      w.funcOp->setAttr("aether.outlined_cuda_embed_calls", rewriter.getI64IntegerAttr(nEmbed));
      w.funcOp->setAttr("aether.outlined_cuda_rope_calls", rewriter.getI64IntegerAttr(nRope));
      w.funcOp->setAttr("aether.outlined_cuda_argmax_calls", rewriter.getI64IntegerAttr(nArgmax));
      w.funcOp->setAttr("aether.outlined_cuda_fused_fp8_gate_up_swiglu_calls",
                        rewriter.getI64IntegerAttr(nFusedFp8GateUp));
      w.funcOp->setAttr("aether.outlined_cuda_fused_fp8_qkv_calls",
                        rewriter.getI64IntegerAttr(nFusedFp8Qkv));
      w.funcOp->setAttr("aether.outlined_cuda_calls", rewriter.getI64IntegerAttr(total));
      w.funcOp->setAttr("aether.outlined_cuda_fused_gate_up_swiglu_calls",
                        rewriter.getI64IntegerAttr(nFusedGateUp));
      w.funcOp->setAttr("aether.outlined_cuda_fused_add_rmsnorm_calls",
                        rewriter.getI64IntegerAttr(nFusedAddRms));
      w.funcOp->setAttr("aether.outlined_cuda_fp32_calls", rewriter.getI64IntegerAttr(n32));
      w.funcOp->setAttr("aether.outlined_cuda_fp8_calls", rewriter.getI64IntegerAttr(n8));
      w.funcOp->setAttr("aether.outlined_cuda_rmsnorm_calls", rewriter.getI64IntegerAttr(nRms));
      w.funcOp->setAttr("aether.outlined_cuda_swiglu_calls", rewriter.getI64IntegerAttr(nSwi));
      w.funcOp->setAttr("aether.outlined_cuda_softmax_calls", rewriter.getI64IntegerAttr(nSm));
      w.funcOp->setAttr("aether.outlined_cuda_flash_attn_calls", rewriter.getI64IntegerAttr(nFlash));
      w.funcOp->setAttr("aether.outlined_cuda_paged_kv_calls", rewriter.getI64IntegerAttr(nPagedKv));
      w.funcOp->setAttr("aether.outlined_cuda_paged_attn_calls", rewriter.getI64IntegerAttr(nPagedAttn));
      int64_t remainingCpuCompute = 0;
      w.funcOp.walk([&](Operation *remOp) {
        if (isa<linalg::LinalgOp>(remOp) || isa<scf::ForOp>(remOp))
          remainingCpuCompute++;
      });
      w.funcOp->setAttr("aether.cuda_full_graph", rewriter.getBoolAttr(total > 0 && remainingCpuCompute == 0));
      w.funcOp->setAttr("aether.cuda_remaining_cpu_ops", rewriter.getI64IntegerAttr(remainingCpuCompute));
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
