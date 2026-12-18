//===----------------------------------------------------------------------===//
// AetherBackendCUDA — Compiler-Driven Horizontal & Residual Fusion Engine
//===----------------------------------------------------------------------===//

#include "CUDAOutlineInternal.h"

namespace aether {
namespace backends {
namespace cuda {
namespace detail {

void runCUDAHorizontalFusions(
    func::FuncOp funcOp,
    IRRewriter &rewriter,
    bool fuseHorizontalMlp,
    bool fuseHorizontalQkv,
    bool fuseAddRmsNorm,
    StringRef s32z,
    StringRef s8z,
    MemRefType dynF32_1D,
    MemRefType dynF32_2D,
    MemRefType dynI8_2D,
    Float32Type f32Ty,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
                  auto stripCast = [](Value v) -> Value {
        if (auto c = v.getDefiningOp<memref::CastOp>())
          return c.getSource();
        return v;
      };


      // Route J: Fuse separate `silu(Gate) -> Tmp` + `mul(Tmp, Up) -> Act` into
      // `@aether_cuda_swiglu_f32(Gate, Up, Act)` (unlocks horizontal FP8 Gate+Up+SwiGLU
      // fusion for dynamic-shape graphs where linalg-fuse keeps silu/mul distinct!).
      if (fuseHorizontalMlp) {
        SmallVector<func::CallOp, 8> mulCalls;
        funcOp.walk([&](func::CallOp c) {
          if (c.getCallee() == "aether_cuda_mul_f32" && c.getNumOperands() == 3)
            mulCalls.push_back(c);
        });
        for (func::CallOp mulC : mulCalls) {
          if (!mulC->getBlock()) continue;
          Value lhs = stripCast(mulC.getOperand(0));
          Value rhs = stripCast(mulC.getOperand(1));
          Value act = stripCast(mulC.getOperand(2));
          func::CallOp siluC = nullptr;
          Value gateBuf, upBuf;
          for (Operation *cur = mulC->getPrevNode(); cur; cur = cur->getPrevNode()) {
            if (auto call = dyn_cast<func::CallOp>(cur)) {
              if (call.getCallee() == "aether_cuda_silu_f32" && call.getNumOperands() == 2) {
                Value sOut = stripCast(call.getOperand(1));
                if (sOut == lhs) { siluC = call; gateBuf = stripCast(call.getOperand(0)); upBuf = rhs; break; }
                if (sOut == rhs) { siluC = call; gateBuf = stripCast(call.getOperand(0)); upBuf = lhs; break; }
              }
            }
          }
          if (!siluC) continue;
          ensureDecl("aether_cuda_swiglu_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
          Location loc = mulC.getLoc();
          rewriter.setInsertionPoint(mulC);
          Value gC = castIf(rewriter, loc, gateBuf, dynF32_2D);
          Value uC = castIf(rewriter, loc, upBuf, dynF32_2D);
          Value aC = castIf(rewriter, loc, act, dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_swiglu_f32", TypeRange{}, ValueRange{gC, uC, aC});
          rewriter.eraseOp(mulC);
          rewriter.eraseOp(siluC);
          counts.nSwi -= 1;
        }
      }

      // Compiler-Driven Horizontal Fusion (`fuse-horizontal-mlp=true`):
      //   Gate = H @ W_gate, Up = H @ W_up, Act = SwiGLU(Gate, Up)
      //   -> @aether_cuda_fused_gate_up_swiglu_f32(H, W_gate, W_up, Act)
      if (fuseHorizontalMlp) {
        SmallVector<func::CallOp, 4> swiCalls;
        funcOp.walk([&](func::CallOp c) {
          if (c.getCallee() == "aether_cuda_swiglu_f32" && c.getNumOperands() == 3)
            swiCalls.push_back(c);
        });
        for (func::CallOp swi : swiCalls) {
          if (!swi->getBlock()) continue;
          Value gateBuf = stripCast(swi.getOperand(0));
          Value upBuf = stripCast(swi.getOperand(1));
          Value actBuf = stripCast(swi.getOperand(2));
          if (gateBuf == upBuf) continue;

          func::CallOp gateGemm = nullptr, upGemm = nullptr;
          bool safe = true;
          for (Operation *cur = swi->getPrevNode(); cur; cur = cur->getPrevNode()) {
            if (auto call = dyn_cast<func::CallOp>(cur)) {
              if (call.getCallee() == s32z && call.getNumOperands() == 3) {
                Value outB = stripCast(call.getOperand(2));
                if (!gateGemm && outB == gateBuf) { gateGemm = call; continue; }
                if (!upGemm && outB == upBuf) { upGemm = call; continue; }
              }
            }
            if (gateGemm && upGemm) break;
            if (!isa<memref::CastOp>(cur)) {
              for (Value opnd : cur->getOperands()) {
                Value b = stripCast(opnd);
                if ((b == gateBuf && !gateGemm) || (b == upBuf && !upGemm)) {
                  safe = false;
                  break;
                }
              }
              if (!safe) break;
            }
          }
          if (!safe || !gateGemm || !upGemm) continue;
          Value hGate = stripCast(gateGemm.getOperand(0));
          Value hUp = stripCast(upGemm.getOperand(0));
          if (hGate != hUp) continue;

          // Live Boundary Preservation check (InferGen §7.1)
          bool hasExtReader = false;
          for (Operation *after = swi->getNextNode(); after; after = after->getNextNode()) {
            if (isa<memref::CastOp>(after)) continue;
            for (Value opnd : after->getOperands()) {
              Value b = stripCast(opnd);
              if ((b == gateBuf && gateBuf != actBuf) || (b == upBuf && upBuf != actBuf)) {
                hasExtReader = true;
                break;
              }
            }
            if (hasExtReader) break;
          }
          if (hasExtReader) continue;

          ensureDecl("aether_cuda_fused_gate_up_swiglu_f32",
                     {dynF32_2D, dynF32_2D, dynF32_2D, dynF32_2D});
          Location loc = swi.getLoc();
          rewriter.setInsertionPoint(swi);
          Value hC = castIf(rewriter, loc, hGate, dynF32_2D);
          Value wgC = castIf(rewriter, loc, stripCast(gateGemm.getOperand(1)), dynF32_2D);
          Value wuC = castIf(rewriter, loc, stripCast(upGemm.getOperand(1)), dynF32_2D);
          Value actC = castIf(rewriter, loc, actBuf, dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_fused_gate_up_swiglu_f32",
                                        TypeRange{}, ValueRange{hC, wgC, wuC, actC});
          rewriter.eraseOp(gateGemm);
          rewriter.eraseOp(upGemm);
          rewriter.eraseOp(swi);
          counts.n32 -= 2;
          counts.nSwi -= 1;
          counts.nFusedGateUp++;
        }
      }

      // Route H+: Compiler-Driven Horizontal FP8 Gate+Up+SwiGLU Fusion (`fuse-horizontal-mlp=true`):
      //   Gate = FP8_GEMM_ZERO(H, Wg_q, Wg_s); Up = FP8_GEMM_ZERO(H, Wu_q, Wu_s);
      //   Act  = SwiGLU(Gate, Up)
      //   -> @aether_cuda_fused_fp8_gate_up_swiglu(H, Wg_q, Wg_s, Wu_q, Wu_s, Act)
      if (fuseHorizontalMlp) {
        SmallVector<func::CallOp, 8> swiCalls;
        funcOp.walk([&](func::CallOp c) {
          if (c.getCallee() == "aether_cuda_swiglu_f32" && c.getNumOperands() == 3)
            swiCalls.push_back(c);
        });
        for (func::CallOp swi : swiCalls) {
          if (!swi->getBlock()) continue;
          Value gateBuf = stripCast(swi.getOperand(0));
          Value upBuf = stripCast(swi.getOperand(1));
          Value actBuf = stripCast(swi.getOperand(2));
          func::CallOp gateGemm = nullptr, upGemm = nullptr;
          for (Operation *cur = swi->getPrevNode(); cur; cur = cur->getPrevNode()) {
            if (auto c = dyn_cast<func::CallOp>(cur)) {
              if (c.getCallee() == s8z && c.getNumOperands() == 4) {
                Value outB = stripCast(c.getOperand(3));
                if (!gateGemm && outB == gateBuf) gateGemm = c;
                else if (!upGemm && outB == upBuf) upGemm = c;
              }
            }
            if (gateGemm && upGemm) break;
          }
          if (!gateGemm || !upGemm) continue;
          Value hGate = stripCast(gateGemm.getOperand(0));
          Value hUp = stripCast(upGemm.getOperand(0));
          if (hGate != hUp) continue;
          bool hasExtReader = false;
          for (Value tmp : {gateBuf, upBuf}) {
            for (Operation *u : tmp.getUsers()) {
              Operation *eff = u;
              if (auto castU = dyn_cast<memref::CastOp>(u)) {
                for (Operation *cu : castU.getResult().getUsers()) {
                  if (cu != gateGemm && cu != upGemm && cu != swi) { hasExtReader = true; break; }
                }
              } else if (eff != gateGemm && eff != upGemm && eff != swi && !isa<memref::DeallocOp>(eff)) {
                hasExtReader = true;
              }
              if (hasExtReader) break;
            }
            if (hasExtReader) break;
          }
          if (hasExtReader) continue;

          ensureDecl("aether_cuda_fused_fp8_gate_up_swiglu",
                     {dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D, dynF32_2D});
          Location loc = swi.getLoc();
          rewriter.setInsertionPoint(swi);
          Value hC = castIf(rewriter, loc, hGate, dynF32_2D);
          Value wgC = castIf(rewriter, loc, stripCast(gateGemm.getOperand(1)), dynI8_2D);
          Value sgC = castIf(rewriter, loc, stripCast(gateGemm.getOperand(2)), dynF32_2D);
          Value wuC = castIf(rewriter, loc, stripCast(upGemm.getOperand(1)), dynI8_2D);
          Value suC = castIf(rewriter, loc, stripCast(upGemm.getOperand(2)), dynF32_2D);
          Value actC = castIf(rewriter, loc, actBuf, dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_fused_fp8_gate_up_swiglu",
                                        TypeRange{}, ValueRange{hC, wgC, sgC, wuC, suC, actC});
          rewriter.eraseOp(gateGemm);
          rewriter.eraseOp(upGemm);
          rewriter.eraseOp(swi);
          counts.n8 -= 2;
          counts.nSwi -= 1;
          counts.nFusedFp8GateUp++;
        }
      }

      // Route H+: Compiler-Driven Horizontal FP8 Q+K+V Fusion (`fuse-horizontal-qkv=true`):
      //   Q = FP8_GEMM_ZERO(H, Wq, Sq); K = FP8_GEMM_ZERO(H, Wk, Sk); V = FP8_GEMM_ZERO(H, Wv, Sv)
      //   with no intervening CallOps -> @aether_cuda_fused_fp8_qkv(...)
      if (fuseHorizontalQkv) {
        SmallVector<func::CallOp, 16> fp8Calls;
        funcOp.walk([&](func::CallOp c) {
          if (c.getCallee() == s8z && c.getNumOperands() == 4)
            fp8Calls.push_back(c);
        });
        for (size_t i = 0; i + 2 < fp8Calls.size(); ) {
          func::CallOp c0 = fp8Calls[i], c1 = fp8Calls[i + 1], c2 = fp8Calls[i + 2];
          if (!c0->getBlock() || c0->getBlock() != c1->getBlock() || c1->getBlock() != c2->getBlock()) {
            ++i; continue;
          }
          Value h0 = stripCast(c0.getOperand(0));
          Value h1 = stripCast(c1.getOperand(0));
          Value h2 = stripCast(c2.getOperand(0));
          if (h0 != h1 || h1 != h2) { ++i; continue; }
          // Ensure no intervening func::CallOp between c0..c2 (memref.view/cast/reshape/const are metadata!)
          bool cleanSpan = true;
          for (Operation *cur = c0->getNextNode(); cur && cur != c2; cur = cur->getNextNode()) {
            if (cur == c1) continue;
            if (isa<func::CallOp>(cur) || isa<linalg::LinalgOp>(cur) || isa<scf::ForOp>(cur) || isa<scf::IfOp>(cur)) {
              cleanSpan = false; break;
            }
          }
          Value o0 = stripCast(c0.getOperand(3));
          Value o1 = stripCast(c1.getOperand(3));
          Value o2 = stripCast(c2.getOperand(3));
          if (!cleanSpan || o0 == o1 || o1 == o2 || o0 == o2 || o0 == h0 || o1 == h0 || o2 == h0) {
            ++i; continue;
          }
          ensureDecl("aether_cuda_fused_fp8_qkv",
                     {dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D,
                      dynF32_2D, dynF32_2D, dynF32_2D});
          Location loc = c2.getLoc();
          rewriter.setInsertionPoint(c2);
          Value hC  = castIf(rewriter, loc, h0, dynF32_2D);
          Value wqC = castIf(rewriter, loc, stripCast(c0.getOperand(1)), dynI8_2D);
          Value sqC = castIf(rewriter, loc, stripCast(c0.getOperand(2)), dynF32_2D);
          Value wkC = castIf(rewriter, loc, stripCast(c1.getOperand(1)), dynI8_2D);
          Value skC = castIf(rewriter, loc, stripCast(c1.getOperand(2)), dynF32_2D);
          Value wvC = castIf(rewriter, loc, stripCast(c2.getOperand(1)), dynI8_2D);
          Value svC = castIf(rewriter, loc, stripCast(c2.getOperand(2)), dynF32_2D);
          Value qC  = castIf(rewriter, loc, o0, dynF32_2D);
          Value kC  = castIf(rewriter, loc, o1, dynF32_2D);
          Value vC  = castIf(rewriter, loc, o2, dynF32_2D);
          rewriter.create<func::CallOp>(loc, "aether_cuda_fused_fp8_qkv", TypeRange{},
                                        ValueRange{hC, wqC, sqC, wkC, skC, wvC, svC, qC, kC, vC});
          rewriter.eraseOp(c0);
          rewriter.eraseOp(c1);
          rewriter.eraseOp(c2);
          counts.n8 -= 3;
          counts.nFusedFp8Qkv++;
          i += 3;
        }
      }

      // Compiler-Driven Residual Add + RMSNorm Fusion (`fuse-add-rmsnorm=true`):
      //   Sum = Add(A, B); Norm = RMSNorm(Sum, W, eps)
      //   -> @aether_cuda_add_rmsnorm_f32(A, B, W, Sum, Norm, eps)
      if (fuseAddRmsNorm) {
        SmallVector<func::CallOp, 4> rmsCalls;
        funcOp.walk([&](func::CallOp c) {
          if (c.getCallee() == "aether_cuda_rmsnorm_f32" && c.getNumOperands() == 4)
            rmsCalls.push_back(c);
        });
        for (func::CallOp rms : rmsCalls) {
          if (!rms->getBlock()) continue;
          Value inBuf = stripCast(rms.getOperand(0));
          func::CallOp addCall = nullptr;
          for (Operation *cur = rms->getPrevNode(); cur; cur = cur->getPrevNode()) {
            if (isa<memref::CastOp>(cur) || isa<arith::ConstantOp>(cur) || isa<memref::ViewOp>(cur)) continue;
            if (auto c = dyn_cast<func::CallOp>(cur)) {
              if (c.getCallee() == "aether_cuda_add_f32" && c.getNumOperands() == 3 &&
                  stripCast(c.getOperand(2)) == inBuf) {
                addCall = c;
              }
            }
            break;
          }
          if (!addCall) continue;
          ensureDecl("aether_cuda_add_rmsnorm_f32",
                     {dynF32_2D, dynF32_2D, dynF32_1D, dynF32_2D, dynF32_2D, f32Ty});
          Location loc = rms.getLoc();
          rewriter.setInsertionPoint(rms);
          Value aC = castIf(rewriter, loc, stripCast(addCall.getOperand(0)), dynF32_2D);
          Value bC = castIf(rewriter, loc, stripCast(addCall.getOperand(1)), dynF32_2D);
          Value wC = castIf(rewriter, loc, stripCast(rms.getOperand(1)), dynF32_1D);
          Value sumC = castIf(rewriter, loc, inBuf, dynF32_2D);
          Value normC = castIf(rewriter, loc, stripCast(rms.getOperand(2)), dynF32_2D);
          Value epsC = rms.getOperand(3);
          rewriter.create<func::CallOp>(loc, "aether_cuda_add_rmsnorm_f32",
                                        TypeRange{}, ValueRange{aC, bC, wC, sumC, normC, epsC});
          rewriter.eraseOp(addCall);
          rewriter.eraseOp(rms);
          counts.nSwi -= 1;
          counts.nRms -= 1;
          counts.nFusedAddRms++;
        }
      }

      // Sweep dead linalg.fill ops targeting internal scratch views/allocs
      // left unused after CSE zero-fill copies were folded into *_zero GEMMs.
      SmallVector<linalg::FillOp, 8> deadFills;
      funcOp.walk([&](linalg::FillOp fillOp) {
        if (fillOp.getNumDpsInits() != 1) return;
        Value dst = stripCast(fillOp.getDpsInits()[0]);
        Operation *def = dst.getDefiningOp();
        if (!def || (!isa<memref::ViewOp>(def) && !isa<memref::AllocOp>(def)))
          return;
        if (dst.hasOneUse()) deadFills.push_back(fillOp);
      });
      for (linalg::FillOp f : deadFills) rewriter.eraseOp(f);


}

} // namespace detail
} // namespace cuda
} // namespace backends
} // namespace aether
