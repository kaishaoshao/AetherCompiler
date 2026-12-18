//===----------------------------------------------------------------------===//
// AetherBackendCUDA — Compiler-Driven Horizontal & Residual Fusion Engine
// Modularized into focused per-pattern fusion passes (low CC, high clarity).
//===----------------------------------------------------------------------===//

#include "CUDAOutlineInternal.h"

namespace aether {
namespace backends {
namespace cuda {
namespace detail {

namespace {

static Value stripMemrefCast(Value v) {
  if (auto c = v.getDefiningOp<memref::CastOp>())
    return c.getSource();
  return v;
}

static bool hasExternalBufferReader(ArrayRef<Value> bufs,
                                    ArrayRef<Operation *> allowedOps) {
  auto isAllowed = [&](Operation *op) {
    for (Operation *a : allowedOps)
      if (op == a) return true;
    return false;
  };
  for (Value tmp : bufs) {
    for (Operation *u : tmp.getUsers()) {
      if (auto castU = dyn_cast<memref::CastOp>(u)) {
        for (Operation *cu : castU.getResult().getUsers())
          if (!isAllowed(cu)) return true;
      } else if (!isAllowed(u) && !isa<memref::DeallocOp>(u)) {
        return true;
      }
    }
  }
  return false;
}

// 1. Fuse `silu(Gate) -> Tmp` + `mul(Tmp, Up) -> Act` into `@aether_cuda_swiglu_f32`
static void fuseSiluMulToSwiGLU(
    func::FuncOp funcOp, IRRewriter &rewriter, MemRefType dynF32_2D,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
  SmallVector<func::CallOp, 8> mulCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_mul_f32" && c.getNumOperands() == 3)
      mulCalls.push_back(c);
  });
  for (func::CallOp mulC : mulCalls) {
    if (!mulC->getBlock()) continue;
    Value lhs = stripMemrefCast(mulC.getOperand(0));
    Value rhs = stripMemrefCast(mulC.getOperand(1));
    Value act = stripMemrefCast(mulC.getOperand(2));
    func::CallOp siluC = nullptr;
    Value gateBuf, upBuf;
    for (Operation *cur = mulC->getPrevNode(); cur; cur = cur->getPrevNode()) {
      auto call = dyn_cast<func::CallOp>(cur);
      if (!call || call.getCallee() != "aether_cuda_silu_f32" || call.getNumOperands() != 2)
        continue;
      Value sOut = stripMemrefCast(call.getOperand(1));
      if (sOut == lhs) { siluC = call; gateBuf = stripMemrefCast(call.getOperand(0)); upBuf = rhs; break; }
      if (sOut == rhs) { siluC = call; gateBuf = stripMemrefCast(call.getOperand(0)); upBuf = lhs; break; }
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

static bool hasLaterBlockReader(Operation *anchor, Value gateBuf, Value upBuf, Value actBuf) {
  for (Operation *after = anchor->getNextNode(); after; after = after->getNextNode()) {
    if (isa<memref::CastOp>(after)) continue;
    for (Value opnd : after->getOperands()) {
      Value b = stripMemrefCast(opnd);
      if ((b == gateBuf && gateBuf != actBuf) || (b == upBuf && upBuf != actBuf))
        return true;
    }
  }
  return false;
}

// 2. Horizontal FP32 Gate+Up+SwiGLU Fusion
static void fuseFP32GateUpSwiGLU(
    func::FuncOp funcOp, IRRewriter &rewriter, StringRef s32z, MemRefType dynF32_2D,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
  SmallVector<func::CallOp, 4> swiCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_swiglu_f32" && c.getNumOperands() == 3)
      swiCalls.push_back(c);
  });
  for (func::CallOp swi : swiCalls) {
    if (!swi->getBlock()) continue;
    Value gateBuf = stripMemrefCast(swi.getOperand(0));
    Value upBuf = stripMemrefCast(swi.getOperand(1));
    Value actBuf = stripMemrefCast(swi.getOperand(2));
    if (gateBuf == upBuf) continue;

    func::CallOp gateGemm = nullptr, upGemm = nullptr;
    bool safe = true;
    for (Operation *cur = swi->getPrevNode(); cur; cur = cur->getPrevNode()) {
      if (auto call = dyn_cast<func::CallOp>(cur)) {
        if (call.getCallee() == s32z && call.getNumOperands() == 3) {
          Value outB = stripMemrefCast(call.getOperand(2));
          if (!gateGemm && outB == gateBuf) { gateGemm = call; continue; }
          if (!upGemm && outB == upBuf) { upGemm = call; continue; }
        }
      }
      if (gateGemm && upGemm) break;
      if (!isa<memref::CastOp>(cur)) {
        for (Value opnd : cur->getOperands()) {
          Value b = stripMemrefCast(opnd);
          if ((b == gateBuf && !gateGemm) || (b == upBuf && !upGemm)) {
            safe = false;
            break;
          }
        }
        if (!safe) break;
      }
    }
    if (!safe || !gateGemm || !upGemm) continue;
    Value hGate = stripMemrefCast(gateGemm.getOperand(0));
    if (hGate != stripMemrefCast(upGemm.getOperand(0))) continue;
    if (hasLaterBlockReader(swi, gateBuf, upBuf, actBuf)) continue;

    ensureDecl("aether_cuda_fused_gate_up_swiglu_f32", {dynF32_2D, dynF32_2D, dynF32_2D, dynF32_2D});
    Location loc = swi.getLoc();
    rewriter.setInsertionPoint(swi);
    Value hC = castIf(rewriter, loc, hGate, dynF32_2D);
    Value wgC = castIf(rewriter, loc, stripMemrefCast(gateGemm.getOperand(1)), dynF32_2D);
    Value wuC = castIf(rewriter, loc, stripMemrefCast(upGemm.getOperand(1)), dynF32_2D);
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

// 3. Horizontal FP8 Gate+Up+SwiGLU Fusion
static void fuseFP8GateUpSwiGLU(
    func::FuncOp funcOp, IRRewriter &rewriter, StringRef s8z,
    MemRefType dynF32_2D, MemRefType dynI8_2D,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
  SmallVector<func::CallOp, 8> swiCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_swiglu_f32" && c.getNumOperands() == 3)
      swiCalls.push_back(c);
  });
  for (func::CallOp swi : swiCalls) {
    if (!swi->getBlock()) continue;
    Value gateBuf = stripMemrefCast(swi.getOperand(0));
    Value upBuf = stripMemrefCast(swi.getOperand(1));
    Value actBuf = stripMemrefCast(swi.getOperand(2));
    func::CallOp gateGemm = nullptr, upGemm = nullptr;
    for (Operation *cur = swi->getPrevNode(); cur; cur = cur->getPrevNode()) {
      if (auto c = dyn_cast<func::CallOp>(cur)) {
        if (c.getCallee() == s8z && c.getNumOperands() == 4) {
          Value outB = stripMemrefCast(c.getOperand(3));
          if (!gateGemm && outB == gateBuf) gateGemm = c;
          else if (!upGemm && outB == upBuf) upGemm = c;
        }
      }
      if (gateGemm && upGemm) break;
    }
    if (!gateGemm || !upGemm) continue;
    Value hGate = stripMemrefCast(gateGemm.getOperand(0));
    if (hGate != stripMemrefCast(upGemm.getOperand(0))) continue;
    if (hasExternalBufferReader({gateBuf, upBuf}, {gateGemm, upGemm, swi})) continue;

    ensureDecl("aether_cuda_fused_fp8_gate_up_swiglu",
               {dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D, dynF32_2D});
    Location loc = swi.getLoc();
    rewriter.setInsertionPoint(swi);
    Value hC = castIf(rewriter, loc, hGate, dynF32_2D);
    Value wgC = castIf(rewriter, loc, stripMemrefCast(gateGemm.getOperand(1)), dynI8_2D);
    Value sgC = castIf(rewriter, loc, stripMemrefCast(gateGemm.getOperand(2)), dynF32_2D);
    Value wuC = castIf(rewriter, loc, stripMemrefCast(upGemm.getOperand(1)), dynI8_2D);
    Value suC = castIf(rewriter, loc, stripMemrefCast(upGemm.getOperand(2)), dynF32_2D);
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

// 4. Horizontal FP8 Q+K+V Fusion
static void fuseFP8QKV(
    func::FuncOp funcOp, IRRewriter &rewriter, StringRef s8z,
    MemRefType dynF32_2D, MemRefType dynI8_2D,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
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
    Value h0 = stripMemrefCast(c0.getOperand(0));
    if (h0 != stripMemrefCast(c1.getOperand(0)) || h0 != stripMemrefCast(c2.getOperand(0))) {
      ++i; continue;
    }
    bool cleanSpan = true;
    for (Operation *cur = c0->getNextNode(); cur && cur != c2; cur = cur->getNextNode()) {
      if (cur == c1) continue;
      if (isa<func::CallOp, linalg::LinalgOp, scf::ForOp, scf::IfOp>(cur)) {
        cleanSpan = false; break;
      }
    }
    Value o0 = stripMemrefCast(c0.getOperand(3));
    Value o1 = stripMemrefCast(c1.getOperand(3));
    Value o2 = stripMemrefCast(c2.getOperand(3));
    if (!cleanSpan || o0 == o1 || o1 == o2 || o0 == o2 || o0 == h0 || o1 == h0 || o2 == h0) {
      ++i; continue;
    }
    ensureDecl("aether_cuda_fused_fp8_qkv",
               {dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D, dynI8_2D, dynF32_2D,
                dynF32_2D, dynF32_2D, dynF32_2D});
    Location loc = c2.getLoc();
    rewriter.setInsertionPoint(c2);
    Value hC  = castIf(rewriter, loc, h0, dynF32_2D);
    Value wqC = castIf(rewriter, loc, stripMemrefCast(c0.getOperand(1)), dynI8_2D);
    Value sqC = castIf(rewriter, loc, stripMemrefCast(c0.getOperand(2)), dynF32_2D);
    Value wkC = castIf(rewriter, loc, stripMemrefCast(c1.getOperand(1)), dynI8_2D);
    Value skC = castIf(rewriter, loc, stripMemrefCast(c1.getOperand(2)), dynF32_2D);
    Value wvC = castIf(rewriter, loc, stripMemrefCast(c2.getOperand(1)), dynI8_2D);
    Value svC = castIf(rewriter, loc, stripMemrefCast(c2.getOperand(2)), dynF32_2D);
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

// 5. Residual Add + RMSNorm Fusion (skipping dynamic shape/alloc metadata ops)
static void fuseResidualAddRMSNorm(
    func::FuncOp funcOp, IRRewriter &rewriter,
    MemRefType dynF32_1D, MemRefType dynF32_2D, Float32Type f32Ty,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
  SmallVector<func::CallOp, 4> rmsCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_rmsnorm_f32" && c.getNumOperands() == 4)
      rmsCalls.push_back(c);
  });
  for (func::CallOp rms : rmsCalls) {
    if (!rms->getBlock()) continue;
    Value inBuf = stripMemrefCast(rms.getOperand(0));
    func::CallOp addCall = nullptr;
    for (Operation *cur = rms->getPrevNode(); cur; cur = cur->getPrevNode()) {
      if (isa<memref::CastOp, memref::ViewOp, memref::AllocOp, memref::DeallocOp,
              memref::DimOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
              memref::ReinterpretCastOp, memref::SubViewOp,
              arith::ConstantOp, arith::IndexCastOp, arith::MulIOp, arith::AddIOp>(cur))
        continue;
      if (auto c = dyn_cast<func::CallOp>(cur)) {
        if (c.getCallee() == "aether_cuda_add_f32" && c.getNumOperands() == 3 &&
            stripMemrefCast(c.getOperand(2)) == inBuf)
          addCall = c;
      }
      break;
    }
    if (!addCall) continue;
    ensureDecl("aether_cuda_add_rmsnorm_f32",
               {dynF32_2D, dynF32_2D, dynF32_1D, dynF32_2D, dynF32_2D, f32Ty});
    Location loc = rms.getLoc();
    rewriter.setInsertionPoint(rms);
    Value aC = castIf(rewriter, loc, stripMemrefCast(addCall.getOperand(0)), dynF32_2D);
    Value bC = castIf(rewriter, loc, stripMemrefCast(addCall.getOperand(1)), dynF32_2D);
    Value wC = castIf(rewriter, loc, stripMemrefCast(rms.getOperand(1)), dynF32_1D);
    Value sumC = castIf(rewriter, loc, inBuf, dynF32_2D);
    Value normC = castIf(rewriter, loc, stripMemrefCast(rms.getOperand(2)), dynF32_2D);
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


// True if `buf` is never READ after `anchor` before being fully overwritten: every later
// use (through memref.cast) must be as the OUTPUT operand of rmsnorm_3d / neox_rope
// (operand #2). Buffers are reused across layers by the static planner, so a plain
// "no other users" check would wrongly reject the fusion.
static bool bufferDeadAfter(Value buf, Operation *anchor, ArrayRef<Operation *> chain) {
  auto inChain = [&](Operation *op) {
    for (Operation *c : chain) if (c == op) return true;
    return false;
  };
  SmallVector<Value, 4> aliases{buf};
  for (Operation *u : buf.getUsers())
    if (auto c = dyn_cast<memref::CastOp>(u)) aliases.push_back(c.getResult());
  // Find the EARLIEST later (non-chain) use in program order; it must be a full overwrite.
  Operation *first = nullptr;
  unsigned firstOperand = 0;
  for (Value a : aliases) {
    for (OpOperand &use : a.getUses()) {
      Operation *u = use.getOwner();
      if (isa<memref::CastOp, memref::DeallocOp, memref::DimOp>(u) || inChain(u)) continue;
      if (u->getBlock() != anchor->getBlock() || !anchor->isBeforeInBlock(u)) return false;
      if (!first || u->isBeforeInBlock(first)) { first = u; firstOperand = use.getOperandNumber(); }
    }
  }
  if (!first) return true;
  auto call = dyn_cast<func::CallOp>(first);
  if (!call) return false;
  StringRef cal = call.getCallee();
  if ((cal == "aether_cuda_rmsnorm_3d_f32" || cal == "aether_cuda_neox_rope_i32_f32" ||
       cal == "aether_cuda_neox_rope_i64_f32") && firstOperand == 2)
    return true;
  if (cal == "aether_cuda_matmul_fp8_e4m3_b128_zero" && firstOperand == 3)
    return true;
  if (cal == "aether_cuda_add_rmsnorm_f32" && (firstOperand == 3 || firstOperand == 4))
    return true;
  if (cal == "aether_cuda_matmul_fp8_b128_add_rmsnorm_f32" && (firstOperand == 5 || firstOperand == 6))
    return true;
  if (cal == "aether_cuda_fused_fp8_gate_up_swiglu" && firstOperand == 5)
    return true;
  if (cal == "aether_cuda_fused_fp8_qkv" && (firstOperand >= 7 && firstOperand <= 9))
    return true;
  if ((cal == "aether_cuda_grouped_matmul_i32_f32" || cal == "aether_cuda_grouped_matmul_i64_f32") &&
      firstOperand == 3)
    return true;
  return false;
}

// 5b. Fused Q/K 3D RMSNorm + NeoX RoPE + Paged KV Write (5 calls -> 1 call per layer!)
//   Q_n = rmsnorm_3d(Q, Wq, eps); K_n = rmsnorm_3d(K, Wk, eps);
//   Q_r = neox_rope(Q_n, pos, theta); K_r = neox_rope(K_n, pos, theta);
//   paged_kv_write(K_r, V, K_cache, V_cache, slot_map)
//   -> @aether_cuda_fused_qk_norm_rope_kv_write_{i32,i64}(...)
static void fuseQKNormRoPEAndKVWrite(
    func::FuncOp funcOp, IRRewriter &rewriter,
    MemRefType dynF32_1D, Float32Type f32Ty,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts) {
  MLIRContext *ctx = funcOp.getContext();
  auto l1 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {1});
  auto l3 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, 1});
  auto l4 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, 1});
  auto dynF32_3D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, f32Ty, l3);
  auto dynF32_4D = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic}, f32Ty, l4);
  auto dynI32_1D = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 32), l1);
  auto dynI64_1D = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 64), l1);

  SmallVector<func::CallOp, 16> kvCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_paged_kv_write_f32" && c.getNumOperands() == 5)
      kvCalls.push_back(c);
  });

  for (func::CallOp kvC : kvCalls) {
    if (!kvC->getBlock()) continue;
    // Collect the immediately preceding 4 func::CallOps (ignoring metadata ops)
    SmallVector<func::CallOp, 4> prevCalls;
    for (Operation *cur = kvC->getPrevNode(); cur && prevCalls.size() < 4; cur = cur->getPrevNode()) {
      if (auto c = dyn_cast<func::CallOp>(cur)) {
        prevCalls.push_back(c);
      } else if (isa<linalg::LinalgOp, scf::ForOp, scf::IfOp>(cur)) {
        break;
      }
    }
    if (prevCalls.size() < 4) continue;
    // Reverse order: [rmsQ, rmsK, ropeQ, ropeK]
    func::CallOp ropeK = prevCalls[0], ropeQ = prevCalls[1];
    func::CallOp rmsK = prevCalls[2], rmsQ = prevCalls[3];
    if (rmsQ.getCallee() != "aether_cuda_rmsnorm_3d_f32" || rmsK.getCallee() != "aether_cuda_rmsnorm_3d_f32")
      continue;
    bool isI32 = (ropeQ.getCallee() == "aether_cuda_neox_rope_i32_f32" && ropeK.getCallee() == "aether_cuda_neox_rope_i32_f32");
    bool isI64 = (ropeQ.getCallee() == "aether_cuda_neox_rope_i64_f32" && ropeK.getCallee() == "aether_cuda_neox_rope_i64_f32");
    if (!isI32 && !isI64) continue;

    Value qNorm = stripMemrefCast(rmsQ.getOperand(2));
    Value kNorm = stripMemrefCast(rmsK.getOperand(2));
    Value kRot = stripMemrefCast(ropeK.getOperand(2));
    if (stripMemrefCast(ropeQ.getOperand(0)) != qNorm ||
        stripMemrefCast(ropeK.getOperand(0)) != kNorm ||
        stripMemrefCast(kvC.getOperand(0)) != kRot)
      continue;
    Value posQ = stripMemrefCast(ropeQ.getOperand(1));
    if (posQ != stripMemrefCast(ropeK.getOperand(1))) continue;
    // Ensure intermediate Q_norm, K_norm, K_rot are not read outside this 5-op chain
    SmallVector<Operation *, 5> chain{rmsQ, rmsK, ropeQ, ropeK, kvC};
    if (!bufferDeadAfter(qNorm, kvC, chain) || !bufferDeadAfter(kNorm, kvC, chain) ||
        !bufferDeadAfter(kRot, kvC, chain))
      continue;

    MemRefType posTy = isI64 ? dynI64_1D : dynI32_1D;
    StringRef sym = isI64 ? "aether_cuda_fused_qk_norm_rope_kv_write_i64"
                          : "aether_cuda_fused_qk_norm_rope_kv_write_i32";
    ensureDecl(sym, {dynF32_3D, dynF32_1D, dynF32_3D, dynF32_1D, dynF32_3D,
                     posTy, dynF32_4D, dynF32_4D, dynI32_1D, dynF32_3D, f32Ty, f32Ty});
    Location loc = kvC.getLoc();
    rewriter.setInsertionPoint(kvC);
    rewriter.create<func::CallOp>(
        loc, sym, TypeRange{},
        ValueRange{castIf(rewriter, loc, stripMemrefCast(rmsQ.getOperand(0)), dynF32_3D),
                   castIf(rewriter, loc, stripMemrefCast(rmsQ.getOperand(1)), dynF32_1D),
                   castIf(rewriter, loc, stripMemrefCast(rmsK.getOperand(0)), dynF32_3D),
                   castIf(rewriter, loc, stripMemrefCast(rmsK.getOperand(1)), dynF32_1D),
                   castIf(rewriter, loc, stripMemrefCast(kvC.getOperand(1)), dynF32_3D),
                   castIf(rewriter, loc, posQ, posTy),
                   castIf(rewriter, loc, stripMemrefCast(kvC.getOperand(2)), dynF32_4D),
                   castIf(rewriter, loc, stripMemrefCast(kvC.getOperand(3)), dynF32_4D),
                   castIf(rewriter, loc, stripMemrefCast(kvC.getOperand(4)), dynI32_1D),
                   castIf(rewriter, loc, stripMemrefCast(ropeQ.getOperand(2)), dynF32_3D),
                   rmsQ.getOperand(3),
                   ropeQ.getOperand(3)});
    rewriter.eraseOp(kvC);
    rewriter.eraseOp(ropeK);
    rewriter.eraseOp(ropeQ);
    rewriter.eraseOp(rmsK);
    rewriter.eraseOp(rmsQ);
    counts.nRms -= 2;
  }
}


// 5c. Fused FP8 Block-128 Matmul + Residual Add + RMSNorm (O_proj / Down_proj):
//   call @aether_cuda_matmul_fp8_e4m3_b128_zero(%A, %W, %S, %C)
//   call @aether_cuda_add_rmsnorm_f32(%res, %C, %normW, %sumOut, %normOut, %eps)
//   -> call @aether_cuda_matmul_fp8_b128_add_rmsnorm_f32(%A, %W, %S, %res, %normW, %sumOut, %normOut, %eps)
//   Eliminates 56 separate Split-K reduce launches + 56 intermediate C round-trips!
static void fuseFP8MatmulAddRMSNorm(
    func::FuncOp funcOp, IRRewriter &rewriter, StringRef s8z,
    MemRefType dynF32_1D, MemRefType dynF32_2D, MemRefType dynI8_2D, Float32Type f32Ty,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl) {
  SmallVector<func::CallOp, 32> addRmsCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_add_rmsnorm_f32" && c.getNumOperands() == 6)
      addRmsCalls.push_back(c);
  });
  for (func::CallOp ar : addRmsCalls) {
    if (!ar->getBlock()) continue;
    Value arA = stripMemrefCast(ar.getOperand(0));
    Value arB = stripMemrefCast(ar.getOperand(1));
    func::CallOp mmCall = nullptr;
    for (Operation *cur = ar->getPrevNode(); cur; cur = cur->getPrevNode()) {
      if (isa<memref::CastOp, memref::ViewOp, memref::AllocOp, memref::DeallocOp,
              memref::DimOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
              memref::ReinterpretCastOp, memref::SubViewOp,
              arith::ConstantOp, arith::IndexCastOp, arith::MulIOp, arith::AddIOp>(cur))
        continue;
      if (auto c = dyn_cast<func::CallOp>(cur)) {
        if (c.getCallee() == s8z && c.getNumOperands() == 4) {
          Value mmOut = stripMemrefCast(c.getOperand(3));
          if (mmOut == arB || mmOut == arA)
            mmCall = c;
        }
      }
      break;
    }
    if (!mmCall) continue;
    Value mmOut = stripMemrefCast(mmCall.getOperand(3));
    Value resBuf = (mmOut == arB) ? arA : arB;
    if (resBuf == mmOut) continue;
    SmallVector<Operation *, 2> chain{mmCall, ar};
    if (!bufferDeadAfter(mmOut, ar, chain)) continue;

    ensureDecl("aether_cuda_matmul_fp8_b128_add_rmsnorm_f32",
               {dynF32_2D, dynI8_2D, dynF32_2D, dynF32_2D, dynF32_1D, dynF32_2D, dynF32_2D, f32Ty});
    Location loc = ar.getLoc();
    rewriter.setInsertionPoint(ar);
    rewriter.create<func::CallOp>(
        loc, "aether_cuda_matmul_fp8_b128_add_rmsnorm_f32", TypeRange{},
        ValueRange{castIf(rewriter, loc, stripMemrefCast(mmCall.getOperand(0)), dynF32_2D),
                   castIf(rewriter, loc, stripMemrefCast(mmCall.getOperand(1)), dynI8_2D),
                   castIf(rewriter, loc, stripMemrefCast(mmCall.getOperand(2)), dynF32_2D),
                   castIf(rewriter, loc, resBuf, dynF32_2D),
                   castIf(rewriter, loc, stripMemrefCast(ar.getOperand(2)), dynF32_1D),
                   castIf(rewriter, loc, stripMemrefCast(ar.getOperand(3)), dynF32_2D),
                   castIf(rewriter, loc, stripMemrefCast(ar.getOperand(4)), dynF32_2D),
                   ar.getOperand(5)});
    rewriter.eraseOp(ar);
    rewriter.eraseOp(mmCall);
  }
}


// 5d. Fused LM-Head Matmul + Argmax (eliminates M*V FP32 logits round-trip!)
//   call @aether_cuda_matmul_f32_zero(%A, %B, %logits)
//   call @aether_cuda_argmax_f32_i32(%logits, %out)
//   -> call @aether_cuda_matmul_argmax_f32_i32(%A, %B, %out)
static void fuseMatmulArgmax(
    func::FuncOp funcOp, IRRewriter &rewriter, StringRef s32z,
    MemRefType dynF32_2D,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl) {
  MLIRContext *ctx = funcOp.getContext();
  auto l1 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {1});
  auto dynI32_1D = MemRefType::get({ShapedType::kDynamic}, IntegerType::get(ctx, 32), l1);

  SmallVector<func::CallOp, 4> amCalls;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() == "aether_cuda_argmax_f32_i32" && c.getNumOperands() == 2)
      amCalls.push_back(c);
  });
  for (func::CallOp am : amCalls) {
    if (!am->getBlock()) continue;
    Value logits = stripMemrefCast(am.getOperand(0));
    func::CallOp mmCall = nullptr;
    for (Operation *cur = am->getPrevNode(); cur; cur = cur->getPrevNode()) {
      if (isa<memref::CastOp, memref::ViewOp, memref::AllocOp, memref::DeallocOp,
              memref::DimOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
              memref::ReinterpretCastOp, memref::SubViewOp,
              arith::ConstantOp, arith::IndexCastOp, arith::MulIOp, arith::AddIOp>(cur))
        continue;
      if (auto c = dyn_cast<func::CallOp>(cur)) {
        if (c.getCallee() == s32z && c.getNumOperands() == 3 &&
            stripMemrefCast(c.getOperand(2)) == logits)
          mmCall = c;
      }
      break;
    }
    if (!mmCall) continue;
    SmallVector<Operation *, 2> chain{mmCall, am};
    if (!bufferDeadAfter(logits, am, chain)) continue;

    ensureDecl("aether_cuda_matmul_argmax_f32_i32", {dynF32_2D, dynF32_2D, dynI32_1D});
    Location loc = am.getLoc();
    rewriter.setInsertionPoint(am);
    rewriter.create<func::CallOp>(
        loc, "aether_cuda_matmul_argmax_f32_i32", TypeRange{},
        ValueRange{castIf(rewriter, loc, stripMemrefCast(mmCall.getOperand(0)), dynF32_2D),
                   castIf(rewriter, loc, stripMemrefCast(mmCall.getOperand(1)), dynF32_2D),
                   castIf(rewriter, loc, stripMemrefCast(am.getOperand(1)), dynI32_1D)});
    rewriter.eraseOp(am);
    rewriter.eraseOp(mmCall);
  }
}

// 6. Sweep dead scratch copies and linalg.fill ops overwritten by outlined CUDA calls
static void sweepDeadScratchFills(func::FuncOp funcOp, IRRewriter &rewriter) {
  SmallVector<func::CallOp, 8> deadCopies;
  funcOp.walk([&](func::CallOp c) {
    if (c.getCallee() != "aether_cuda_copy_f32" || c.getNumOperands() != 2) return;
    Value dst = stripMemrefCast(c.getOperand(1));
    Operation *def = dst.getDefiningOp();
    if (!def || !isa<memref::ViewOp, memref::AllocOp>(def)) return;
    SmallVector<Operation *, 1> selfChain{c};
    if (bufferDeadAfter(dst, c, selfChain)) deadCopies.push_back(c);
  });
  for (func::CallOp c : deadCopies) rewriter.eraseOp(c);

  SmallVector<linalg::FillOp, 8> deadFills;
  funcOp.walk([&](linalg::FillOp fillOp) {
    if (fillOp.getNumDpsInits() != 1) return;
    Value dst = stripMemrefCast(fillOp.getDpsInits()[0]);
    Operation *def = dst.getDefiningOp();
    if (!def || !isa<memref::ViewOp, memref::AllocOp>(def)) return;
    SmallVector<Operation *, 1> selfChain{fillOp};
    if (dst.hasOneUse() || bufferDeadAfter(dst, fillOp, selfChain)) deadFills.push_back(fillOp);
  });
  for (linalg::FillOp f : deadFills) rewriter.eraseOp(f);
}

} // namespace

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
  if (fuseHorizontalMlp) {
    fuseSiluMulToSwiGLU(funcOp, rewriter, dynF32_2D, ensureDecl, counts);
    fuseFP32GateUpSwiGLU(funcOp, rewriter, s32z, dynF32_2D, ensureDecl, counts);
    fuseFP8GateUpSwiGLU(funcOp, rewriter, s8z, dynF32_2D, dynI8_2D, ensureDecl, counts);
  }
  if (fuseHorizontalQkv)
    fuseFP8QKV(funcOp, rewriter, s8z, dynF32_2D, dynI8_2D, ensureDecl, counts);
  if (fuseAddRmsNorm) {
    fuseResidualAddRMSNorm(funcOp, rewriter, dynF32_1D, dynF32_2D, f32Ty, ensureDecl, counts);
    fuseFP8MatmulAddRMSNorm(funcOp, rewriter, s8z, dynF32_1D, dynF32_2D, dynI8_2D, f32Ty, ensureDecl);
    fuseQKNormRoPEAndKVWrite(funcOp, rewriter, dynF32_1D, f32Ty, ensureDecl, counts);
    fuseMatmulArgmax(funcOp, rewriter, s32z, dynF32_2D, ensureDecl);
  }
  sweepDeadScratchFills(funcOp, rewriter);
}

} // namespace detail
} // namespace cuda
} // namespace backends
} // namespace aether
