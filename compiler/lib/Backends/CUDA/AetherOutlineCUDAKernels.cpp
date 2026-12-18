//===----------------------------------------------------------------------===//
// AetherOutlineCUDAKernels v2: Full-Graph Pluggable NVIDIA GPU Backend Pass
//
// 严格消费中端契约 #2 (`.mid.mlir`)，将全部热点算子外提为 NVIDIA GPU 核函数：
//   1. FP32 GEMM (`linalg.matmul` / 2D contraction) -> `@aether_cuda_gemm_f32`
//      （若紧邻前置 `linalg.fill(0.0, C)`，融合擦除 CPU 清零循环 -> `@aether_cuda_gemm_f32_zero`）
//   2. Fused FP8 E4M3FN Block-128 `scf.for` -> `@aether_cuda_fp8_e4m3_gemm_b128`
//   3. 2D RMSNorm (`aether.semantic_op = "rms_norm"`) -> `@aether_cuda_rmsnorm_f32`
//   4. 2D SiLU / Fused SwiGLU (`silu(gate) * up`) -> `@aether_cuda_silu_f32` / `@aether_cuda_swiglu_f32`
//   5. 2D Last-Axis Softmax (`aether.semantic_op = "softmax"`) -> `@aether_cuda_softmax_f32`
//   6. 3D Online-Softmax FlashAttention (`aether.semantic_op = "flash_attention"`)
//      -> `@aether_cuda_flash_attention_f32`
//===----------------------------------------------------------------------===//

#include "aether/Backends/CUDA/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace aether {
namespace backends {
namespace cuda {
#define GEN_PASS_DEF_AETHEROUTLINECUDAKERNELS
#include "aether/Backends/CUDA/Passes.h.inc"
} // namespace cuda
} // namespace backends
} // namespace aether

using namespace mlir;

namespace {

static bool isRowMajorRankN(MemRefType mt, int64_t rank, bool wantI8) {
  if (!mt || mt.getRank() != rank)
    return false;
  if (wantI8 ? !mt.getElementType().isInteger(8) : !mt.getElementType().isF32())
    return false;
  if (mt.getLayout().isIdentity())
    return true;
  if (auto strided = dyn_cast<StridedLayoutAttr>(mt.getLayout())) {
    auto strides = strided.getStrides();
    return static_cast<int64_t>(strides.size()) == rank && strides.back() == 1;
  }
  return false;
}

static bool isRowMajorRank2(MemRefType mt, bool wantI8) {
  return isRowMajorRankN(mt, 2, wantI8);
}

static bool is2DContractionGeneric(linalg::GenericOp gen) {
  if (gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1)
    return false;
  return gen.getNumLoops() == 3 && gen.getNumReductionLoops() == 1 && gen.getNumParallelLoops() == 2;
}

static bool isAllParallel2DF32Generic(linalg::GenericOp gen) {
  if (gen.getNumLoops() != 2 || gen.getNumParallelLoops() != 2 || gen.getNumDpsInits() != 1)
    return false;
  if (!isRowMajorRank2(dyn_cast<MemRefType>(gen.getDpsInits()[0].getType()), false))
    return false;
  for (Value v : gen.getDpsInputs()) {
    if (!isRowMajorRank2(dyn_cast<MemRefType>(v.getType()), false))
      return false;
  }
  return true;
}

/// Match `silu(x) = x / (1.0 + exp(-x))` inside a 1-input 2D parallel linalg.generic
static bool isSiluExpr(Value v, Value arg0) {
  auto div = v.getDefiningOp<arith::DivFOp>();
  if (!div || div.getLhs() != arg0)
    return false;
  auto add = div.getRhs().getDefiningOp<arith::AddFOp>();
  if (!add)
    return false;
  Value a = add.getLhs(), b = add.getRhs();
  auto isOne = [](Value x) {
    if (auto c = x.getDefiningOp<arith::ConstantOp>())
      if (auto fa = dyn_cast<FloatAttr>(c.getValue()))
        return fa.getValueAsDouble() == 1.0;
    return false;
  };
  Value expCand = isOne(a) ? b : (isOne(b) ? a : Value());
  if (!expCand)
    return false;
  auto expOp = expCand.getDefiningOp<math::ExpOp>();
  if (!expOp)
    return false;
  auto negOp = expOp.getOperand().getDefiningOp<arith::NegFOp>();
  return negOp && negOp.getOperand() == arg0;
}

enum class EwiseKind { None, Silu, SwiGLU01, SwiGLU10, Add, Mul };

static bool hasAllIdentityIndexingMaps(linalg::GenericOp gen) {
  for (AffineMap m : gen.getIndexingMapsArray()) {
    if (!m.isIdentity())
      return false;
  }
  return true;
}

static EwiseKind classifySiluOrSwiGLU(linalg::GenericOp gen) {
  if (!isAllParallel2DF32Generic(gen))
    return EwiseKind::None;
  Block *body = gen.getBody();
  auto yieldOp = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yieldOp || yieldOp.getNumOperands() != 1)
    return EwiseKind::None;
  Value res = yieldOp.getOperand(0);
  if (gen.getNumDpsInputs() == 1) {
    if (isSiluExpr(res, body->getArgument(0)))
      return EwiseKind::Silu;
    return EwiseKind::None;
  }
  if (gen.getNumDpsInputs() == 2) {
    Value a0 = body->getArgument(0), a1 = body->getArgument(1);
    if (auto mul = res.getDefiningOp<arith::MulFOp>()) {
      if (isSiluExpr(mul.getLhs(), a0) && mul.getRhs() == a1)
        return EwiseKind::SwiGLU01;
      if (isSiluExpr(mul.getRhs(), a0) && mul.getLhs() == a1)
        return EwiseKind::SwiGLU01;
      if (isSiluExpr(mul.getLhs(), a1) && mul.getRhs() == a0)
        return EwiseKind::SwiGLU10;
      if (isSiluExpr(mul.getRhs(), a1) && mul.getLhs() == a0)
        return EwiseKind::SwiGLU10;
      if (hasAllIdentityIndexingMaps(gen) &&
          ((mul.getLhs() == a0 && mul.getRhs() == a1) ||
           (mul.getLhs() == a1 && mul.getRhs() == a0)))
        return EwiseKind::Mul;
    }
    if (auto add = res.getDefiningOp<arith::AddFOp>()) {
      if (hasAllIdentityIndexingMaps(gen) &&
          ((add.getLhs() == a0 && add.getRhs() == a1) ||
           (add.getLhs() == a1 && add.getRhs() == a0)))
        return EwiseKind::Add;
    }
  }
  return EwiseKind::None;
}

static bool isZeroFillOf(Operation *op, Value targetBuf) {
  auto fill = dyn_cast_or_null<linalg::FillOp>(op);
  if (!fill || fill.getDpsInits().size() != 1 || fill.getDpsInits()[0] != targetBuf)
    return false;
  auto cst = fill.getDpsInputs()[0].getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
    return fa.getValueAsDouble() == 0.0;
  return false;
}

/// Trace whether `targetBuf` is guaranteed zero-initialized immediately prior to
/// `gemmOp` in the same block via either:
///   (a) a prior `linalg.fill(0.0, targetBuf)` with no intervening use of `targetBuf`, or
///   (b) a prior `memref.copy(src, targetBuf)` where `src` itself was zero-filled by
///       `linalg.fill(0.0, src)` with no intervening write to `src` or `targetBuf`.
/// This handles CSE'd zero-fills shared across parallel Gate+Up / Q+K+V projections!
static Operation *findDominantZeroInitBefore(Operation *gemmOp, Value targetBuf) {
  Block *blk = gemmOp->getBlock();
  if (!blk)
    return nullptr;
  for (Operation *cur = gemmOp->getPrevNode(); cur; cur = cur->getPrevNode()) {
    if (isZeroFillOf(cur, targetBuf))
      return cur;
    if (auto cp = dyn_cast<memref::CopyOp>(cur)) {
      if (cp.getTarget() == targetBuf) {
        if (findDominantZeroInitBefore(cp, cp.getSource()) != nullptr)
          return cp;
        return nullptr;
      }
      if (cp.getSource() == targetBuf)
        continue; // reading targetBuf before overwrite does not invalidate prior fill
    }
    // Any other op referencing targetBuf conservatively stops the trace
    bool touches = false;
    for (Value operand : cur->getOperands()) {
      if (operand == targetBuf) {
        touches = true;
        break;
      }
    }
    if (touches)
      return nullptr;
  }
  return nullptr;
}

struct FusedFP8CUDAMatch {
  scf::ForOp k0Loop;
  Value lhs, qw, sc, outBuf;
  memref::AllocaOp deadWRow;
  scf::ForOp zeroInitLoop;
};

static std::optional<FusedFP8CUDAMatch> matchFusedFP8Loop(scf::ForOp k0Loop) {
  auto tag = k0Loop->getAttrOfType<StringAttr>("aether.fused_dequant_gemm");
  if (!tag || tag.getValue() != "fp8_e4m3_block")
    return std::nullopt;
  auto gkAttr = k0Loop->getAttrOfType<IntegerAttr>("aether.fused_dequant_gk");
  auto gnAttr = k0Loop->getAttrOfType<IntegerAttr>("aether.fused_dequant_gn");
  if (!gkAttr || !gnAttr || gkAttr.getInt() != 128 || gnAttr.getInt() != 128)
    return std::nullopt;

  Value scVal, qwVal, outVal, lhsVal;
  memref::AllocaOp wRowAlloca;
  for (Operation &op : k0Loop.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(&op)) {
      if (isRowMajorRank2(dyn_cast<MemRefType>(ld.getMemRef().getType()), false)) {
        scVal = ld.getMemRef();
        break;
      }
    }
  }
  if (!scVal) {
    for (Operation &op : k0Loop.getBody()->without_terminator()) {
      if (auto n0Loop = dyn_cast<scf::ForOp>(&op)) {
        for (Operation &inner : n0Loop.getBody()->without_terminator()) {
          if (auto ld = dyn_cast<memref::LoadOp>(&inner)) {
            if (isRowMajorRank2(dyn_cast<MemRefType>(ld.getMemRef().getType()), false)) {
              scVal = ld.getMemRef();
              break;
            }
          }
        }
        if (scVal)
          break;
      }
    }
  }
  if (!scVal)
    return std::nullopt;

  k0Loop.walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
      if (isRowMajorRank2(mt, true))
        qwVal = ld.getMemRef();
      else if (mt && mt.getRank() == 1 && mt.getElementType().isF32()) {
        if (auto alloca = ld.getMemRef().getDefiningOp<memref::AllocaOp>())
          wRowAlloca = alloca;
      }
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (isRowMajorRank2(dyn_cast<MemRefType>(st.getMemRef().getType()), false))
        outVal = st.getMemRef();
    }
  });
  if (!qwVal || !outVal)
    return std::nullopt;

  k0Loop.walk([&](memref::LoadOp ld) {
    Value mr = ld.getMemRef();
    if (mr != scVal && mr != outVal && isRowMajorRank2(dyn_cast<MemRefType>(mr.getType()), false))
      lhsVal = mr;
  });
  if (!lhsVal)
    return std::nullopt;

  scf::ForOp zInit = nullptr;
  for (Operation *prev = k0Loop->getPrevNode(); prev; prev = prev->getPrevNode()) {
    if (auto f = dyn_cast<scf::ForOp>(prev)) {
      if (f->hasAttr("aether.fp8_zero_init")) {
        bool writesOut = false;
        f.walk([&](memref::StoreOp st) {
          if (st.getMemRef() == outVal) writesOut = true;
        });
        if (writesOut) zInit = f;
      }
      break;
    }
    if (isa<memref::AllocaOp, arith::ConstantOp, memref::ViewOp, memref::CastOp>(prev))
      continue;
    break;
  }
  return FusedFP8CUDAMatch{k0Loop, lhsVal, qwVal, scVal, outVal, wRowAlloca, zInit};
}

struct FlashAttnCUDAMatch {
  scf::ForOp outerLoop;
  Value qVal, ktVal, vVal, maskVal, outBuf;
  float scale;
  bool hasMask;
  SmallVector<memref::AllocaOp> deadAllocas;
};

static std::optional<FlashAttnCUDAMatch> matchFlashAttnLoop(scf::ForOp loop) {
  auto tag = loop->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!tag || tag.getValue() != "flash_attention")
    return std::nullopt;
  auto hasHeadAttr = loop->getAttrOfType<BoolAttr>("aether.flash_has_head");
  if (!hasHeadAttr || !hasHeadAttr.getValue())
    return std::nullopt; // 3D [H, S, D]
  auto scaleAttr = loop->getAttrOfType<FloatAttr>("aether.flash_scale");
  auto maskAttr = loop->getAttrOfType<BoolAttr>("aether.flash_has_mask");
  float scale = scaleAttr ? static_cast<float>(scaleAttr.getValueAsDouble()) : 1.0f;
  bool hasMask = maskAttr && maskAttr.getValue();

  Value outBuf, maskVal;
  SmallVector<Value> rank3Loads;
  SmallVector<memref::AllocaOp> allocas;
  loop.walk([&](Operation *op) {
    if (auto st = dyn_cast<memref::StoreOp>(op)) {
      auto mt = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (isRowMajorRankN(mt, 3, false))
        outBuf = st.getMemRef();
      else if (auto al = st.getMemRef().getDefiningOp<memref::AllocaOp>()) {
        if (!llvm::is_contained(allocas, al))
          allocas.push_back(al);
      }
    } else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      Value mr = ld.getMemRef();
      auto mt = dyn_cast<MemRefType>(mr.getType());
      if (isRowMajorRankN(mt, 3, false)) {
        if (!llvm::is_contained(rank3Loads, mr))
          rank3Loads.push_back(mr);
      } else if (hasMask && isRowMajorRank2(mt, false)) {
        if (!mr.getDefiningOp<memref::AllocaOp>())
          maskVal = mr;
      }
    }
  });
  if (!outBuf)
    return std::nullopt;
  // Filter out outBuf from rank3Loads; order of first appearance in FlashAttention body is Q, Kt, V!
  SmallVector<Value> inputs3;
  for (Value v : rank3Loads) {
    if (v != outBuf)
      inputs3.push_back(v);
  }
  if (inputs3.size() != 3)
    return std::nullopt;
  if (hasMask && !maskVal)
    return std::nullopt;
  return FlashAttnCUDAMatch{loop, inputs3[0], inputs3[1], inputs3[2], maskVal, outBuf, scale, hasMask, allocas};
}


struct PagedKVWriteCUDAMatch {
  Operation *tokLoop;
  Value keyVal, valVal, kCache, vCache, slotMapping;
};

static Value trace1DI32LoadMemref(Value v, int depth = 6) {
  if (!v || depth <= 0) return Value();
  Operation *def = v.getDefiningOp();
  if (!def) return Value();
  if (auto ld = dyn_cast<memref::LoadOp>(def)) {
    auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
    if (mt && mt.getRank() == 1 && mt.getElementType().isInteger(32))
      return ld.getMemRef();
    return Value();
  }
  for (Value oper : def->getOperands()) {
    if (Value m = trace1DI32LoadMemref(oper, depth - 1))
      return m;
  }
  return Value();
}

static std::optional<PagedKVWriteCUDAMatch> matchPagedKVWriteOp(Operation *rootOp) {
  auto tag = rootOp->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!tag || tag.getValue() != "paged_kv_write")
    return std::nullopt;
  SmallVector<Value> loads3D;
  SmallVector<Value> stores4D;
  Value slotMap;
  if (auto ifOp = dyn_cast<scf::IfOp>(rootOp))
    slotMap = trace1DI32LoadMemref(ifOp.getCondition());
  rootOp->walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
      if (!mt) return;
      if (mt.getRank() == 1 && mt.getElementType().isInteger(32) && !slotMap)
        slotMap = ld.getMemRef();
      else if (mt.getRank() == 3 && mt.getElementType().isF32()) {
        if (!llvm::is_contained(loads3D, ld.getMemRef()))
          loads3D.push_back(ld.getMemRef());
      }
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      auto mt = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (mt && mt.getRank() == 4 && mt.getElementType().isF32()) {
        if (!llvm::is_contained(stores4D, st.getMemRef()))
          stores4D.push_back(st.getMemRef());
      }
    }
  });
  if (loads3D.size() != 2 || stores4D.size() != 2 || !slotMap)
    return std::nullopt;
  return PagedKVWriteCUDAMatch{rootOp, loads3D[0], loads3D[1], stores4D[0], stores4D[1], slotMap};
}

struct PagedAttnCUDAMatch {
  scf::ForOp seqLoop;
  Value qVal, kCache, vCache, blockTables, contextLens, cuSeqlensQ, outBuf;
  float scale;
  bool causal;
};

static std::optional<PagedAttnCUDAMatch> matchPagedAttnLoop(scf::ForOp loop) {
  auto tag = loop->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!tag || tag.getValue() != "paged_attention")
    return std::nullopt;
  auto scAttr = loop->getAttrOfType<FloatAttr>("aether.paged_scale");
  auto csAttr = loop->getAttrOfType<BoolAttr>("aether.paged_causal");
  float scale = scAttr ? static_cast<float>(scAttr.getValueAsDouble()) : 1.0f;
  bool causal = csAttr ? csAttr.getValue() : true;

  SmallVector<Value> loads1DI32;
  Value blockTables, outBuf, qVal;
  SmallVector<Value> loads4D;
  SmallVector<Value> loads3D;
  if (Value cu = trace1DI32LoadMemref(loop.getUpperBound()))
    loads1DI32.push_back(cu);
  loop.walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
      if (!mt) return;
      if (mt.getRank() == 1 && mt.getElementType().isInteger(32)) {
        if (!llvm::is_contained(loads1DI32, ld.getMemRef()))
          loads1DI32.push_back(ld.getMemRef());
      } else if (mt.getRank() == 2 && mt.getElementType().isInteger(32) && !blockTables) {
        blockTables = ld.getMemRef();
      } else if (mt.getRank() == 4 && mt.getElementType().isF32()) {
        if (!llvm::is_contained(loads4D, ld.getMemRef()))
          loads4D.push_back(ld.getMemRef());
      } else if (mt.getRank() == 3 && mt.getElementType().isF32()) {
        if (!llvm::is_contained(loads3D, ld.getMemRef()))
          loads3D.push_back(ld.getMemRef());
      }
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      auto mt = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (mt && mt.getRank() == 3 && mt.getElementType().isF32() && !outBuf)
        outBuf = st.getMemRef();
    } else if (loads1DI32.size() < 2) {
      for (Value oper : op->getOperands()) {
        if (Value m = trace1DI32LoadMemref(oper, 4)) {
          if (!llvm::is_contained(loads1DI32, m))
            loads1DI32.push_back(m);
        }
      }
    }
  });
  for (Value v : loads3D) {
    if (v != outBuf) { qVal = v; break; }
  }
  if (!qVal || !outBuf || loads4D.size() != 2 || !blockTables || loads1DI32.size() != 2)
    return std::nullopt;
  return PagedAttnCUDAMatch{
      loop, qVal, loads4D[0], loads4D[1], blockTables, loads1DI32[1], loads1DI32[0], outBuf, scale, causal};
}

struct EmbedCUDAMatch {
  linalg::GenericOp op;
  Value indices, table, outBuf;
  bool isI64;
};

static std::optional<EmbedCUDAMatch> matchEmbeddingOp(linalg::GenericOp gen) {
  auto tag = gen->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!tag || tag.getValue() != "embedding" || gen.getNumDpsInits() != 1)
    return std::nullopt;
  Value outBuf = gen.getDpsInits()[0];
  auto outTy = dyn_cast<MemRefType>(outBuf.getType());
  if (!isRowMajorRank2(outTy, false))
    return std::nullopt;
  Value indices, table;
  bool isI64 = false;
  gen.walk([&](memref::LoadOp ld) {
    auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
    if (!mt) return;
    if (mt.getRank() == 1 && (mt.getElementType().isInteger(32) || mt.getElementType().isInteger(64)) && !indices) {
      indices = ld.getMemRef();
      isI64 = mt.getElementType().isInteger(64);
    } else if (isRowMajorRank2(mt, false) && !table) {
      table = ld.getMemRef();
    }
  });
  if (!indices || !table)
    return std::nullopt;
  return EmbedCUDAMatch{gen, indices, table, outBuf, isI64};
}

struct NeoXRoPECUDAMatch {
  scf::ForOp rootLoop;
  Value xVal, posVal, outBuf;
  float ropeTheta;
  bool isI64;
};

static Value trace1DIntLoadMemref(Value v, bool &isI64, int depth = 6) {
  if (!v || depth <= 0) return Value();
  Operation *def = v.getDefiningOp();
  if (!def) return Value();
  if (auto ld = dyn_cast<memref::LoadOp>(def)) {
    auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
    if (mt && mt.getRank() == 1 &&
        (mt.getElementType().isInteger(32) || mt.getElementType().isInteger(64))) {
      isI64 = mt.getElementType().isInteger(64);
      return ld.getMemRef();
    }
    return Value();
  }
  for (Value oper : def->getOperands()) {
    if (Value m = trace1DIntLoadMemref(oper, isI64, depth - 1))
      return m;
  }
  return Value();
}

static std::optional<NeoXRoPECUDAMatch> matchNeoXRoPELoop(scf::ForOp loop) {
  auto tag = loop->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!tag || tag.getValue() != "ragged_neox_rope")
    return std::nullopt;
  float theta = 10000.0f;
  if (auto ta = loop->getAttrOfType<FloatAttr>("aether.rope_theta"))
    theta = static_cast<float>(ta.getValueAsDouble());
  Value xVal, posVal, outBuf;
  bool isI64 = false;
  loop.walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
      if (!mt) return;
      if (mt.getRank() == 1 && (mt.getElementType().isInteger(32) || mt.getElementType().isInteger(64)) && !posVal) {
        posVal = ld.getMemRef();
        isI64 = mt.getElementType().isInteger(64);
      } else if (isRowMajorRankN(mt, 3, false) && !xVal) {
        xVal = ld.getMemRef();
      }
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      auto mt = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (isRowMajorRankN(mt, 3, false) && !outBuf)
        outBuf = st.getMemRef();
    } else if (!posVal) {
      if (auto mul = dyn_cast<arith::MulFOp>(op)) {
        for (Value oper : mul->getOperands()) {
          if (Value m = trace1DIntLoadMemref(oper, isI64, 4)) {
            posVal = m;
            break;
          }
        }
      }
    }
  });
  if (!xVal || !posVal || !outBuf)
    return std::nullopt;
  return NeoXRoPECUDAMatch{loop, xVal, posVal, outBuf, theta, isI64};
}

/// Live Boundary Preservation (InferGen §7.1): erase temporary reduction writers of `buf`
/// ONLY when no external reader outside `stopBefore` / `toErase` observes `buf`!
static void eraseDeadWritersOf(Block *blk, Value buf, Operation *stopBefore, IRRewriter &rw) {
  SmallVector<Operation *> toErase;
  for (Operation &op : *blk) {
    if (&op == stopBefore)
      break;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(&op)) {
      if (linalgOp.getDpsInits().size() == 1 && linalgOp.getDpsInits()[0] == buf)
        toErase.push_back(&op);
    } else if (auto cp = dyn_cast<memref::CopyOp>(&op)) {
      if (cp.getTarget() == buf)
        toErase.push_back(&op);
    }
  }
  for (Operation *user : buf.getUsers()) {
    if (user == stopBefore || llvm::is_contained(toErase, user))
      continue;
    if (isa<memref::DeallocOp>(user))
      continue;
    return; // Live boundary read by another consumer -> preserve writers!
  }
  for (Operation *op : llvm::reverse(toErase))
    rw.eraseOp(op);
}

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
    };
    SmallVector<FuncWork, 4> workList;
    bool anyFp32 = false, anyFp32Zero = false, anyFp8 = false, anyFp8Zero = false, anyPagedKv = false, anyPagedAttn = false;
    bool anyRms = false, anyRms3D = false, anySilu = false, anySwiglu = false, anyAdd = false, anyMul = false, anySm = false, anyFlash = false;
    bool anyEmbedI32 = false, anyEmbedI64 = false, anyRopeI32 = false, anyRopeI64 = false;

    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty())
        return;
      FuncWork w{funcOp, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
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
      });
      funcOp.walk([&](scf::IfOp ifOp) {
        if (auto kv = matchPagedKVWriteOp(ifOp.getOperation())) {
          w.pagedKvOps.push_back(*kv);
          return;
        }
      });

      if (!w.fp32Ops.empty() || !w.fp8Ops.empty() || !w.rmsOps.empty() || !w.rms3DOps.empty() ||
          !w.softmaxOps.empty() || !w.ewiseOps.empty() || !w.flashOps.empty() ||
          !w.pagedKvOps.empty() || !w.pagedAttnOps.empty() || !w.embedOps.empty() || !w.ropeOps.empty()) {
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
    if (anySilu) ensureDecl("aether_cuda_silu_f32", {dynF32_2D, dynF32_2D});
    if (anySwiglu) ensureDecl("aether_cuda_swiglu_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anyAdd) ensureDecl("aether_cuda_add_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anyMul) ensureDecl("aether_cuda_mul_f32", {dynF32_2D, dynF32_2D, dynF32_2D});
    if (anySm) ensureDecl("aether_cuda_softmax_f32", {dynF32_2D, dynF32_2D});
    if (anyFlash) ensureDecl("aether_cuda_flash_attention_f32",
                             {dynF32_3D, dynF32_3D, dynF32_3D, dynF32_2D, dynF32_3D, f32Ty, i32Ty});

    auto castIf = [](IRRewriter &rw, Location loc, Value v, MemRefType tgt) -> Value {
      return (v.getType() == tgt) ? v : rw.create<memref::CastOp>(loc, tgt, v).getResult();
    };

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
      int64_t nEmbed = 0, nRope = 0;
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

      int64_t nFusedGateUp = 0;
      int64_t nFusedAddRms = 0;
      auto stripCast = [](Value v) -> Value {
        if (auto c = v.getDefiningOp<memref::CastOp>())
          return c.getSource();
        return v;
      };

      // Compiler-Driven Horizontal Fusion (`fuse-horizontal-mlp=true`):
      //   Gate = H @ W_gate, Up = H @ W_up, Act = SwiGLU(Gate, Up)
      //   -> @aether_cuda_fused_gate_up_swiglu_f32(H, W_gate, W_up, Act)
      if (fuseHorizontalMlp) {
        SmallVector<func::CallOp, 4> swiCalls;
        w.funcOp.walk([&](func::CallOp c) {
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
          n32 -= 2;
          nSwi -= 1;
          nFusedGateUp++;
        }
      }

      // Route H+: Compiler-Driven Horizontal FP8 Gate+Up+SwiGLU Fusion (`fuse-horizontal-mlp=true`):
      //   Gate = FP8_GEMM_ZERO(H, Wg_q, Wg_s); Up = FP8_GEMM_ZERO(H, Wu_q, Wu_s);
      //   Act  = SwiGLU(Gate, Up)
      //   -> @aether_cuda_fused_fp8_gate_up_swiglu(H, Wg_q, Wg_s, Wu_q, Wu_s, Act)
      int64_t nFusedFp8GateUp = 0, nFusedFp8Qkv = 0;
      if (fuseHorizontalMlp) {
        SmallVector<func::CallOp, 8> swiCalls;
        w.funcOp.walk([&](func::CallOp c) {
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
          n8 -= 2;
          nSwi -= 1;
          nFusedFp8GateUp++;
        }
      }

      // Route H+: Compiler-Driven Horizontal FP8 Q+K+V Fusion (`fuse-horizontal-qkv=true`):
      //   Q = FP8_GEMM_ZERO(H, Wq, Sq); K = FP8_GEMM_ZERO(H, Wk, Sk); V = FP8_GEMM_ZERO(H, Wv, Sv)
      //   with no intervening CallOps -> @aether_cuda_fused_fp8_qkv(...)
      if (fuseHorizontalQkv) {
        SmallVector<func::CallOp, 16> fp8Calls;
        w.funcOp.walk([&](func::CallOp c) {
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
          n8 -= 3;
          nFusedFp8Qkv++;
          i += 3;
        }
      }

      // Compiler-Driven Residual Add + RMSNorm Fusion (`fuse-add-rmsnorm=true`):
      //   Sum = Add(A, B); Norm = RMSNorm(Sum, W, eps)
      //   -> @aether_cuda_add_rmsnorm_f32(A, B, W, Sum, Norm, eps)
      if (fuseAddRmsNorm) {
        SmallVector<func::CallOp, 4> rmsCalls;
        w.funcOp.walk([&](func::CallOp c) {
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
          nSwi -= 1;
          nRms -= 1;
          nFusedAddRms++;
        }
      }

      // Sweep dead linalg.fill ops targeting internal scratch views/allocs
      // left unused after CSE zero-fill copies were folded into *_zero GEMMs.
      SmallVector<linalg::FillOp, 8> deadFills;
      w.funcOp.walk([&](linalg::FillOp fillOp) {
        if (fillOp.getNumDpsInits() != 1) return;
        Value dst = stripCast(fillOp.getDpsInits()[0]);
        Operation *def = dst.getDefiningOp();
        if (!def || (!isa<memref::ViewOp>(def) && !isa<memref::AllocOp>(def)))
          return;
        if (dst.hasOneUse()) deadFills.push_back(fillOp);
      });
      for (linalg::FillOp f : deadFills) rewriter.eraseOp(f);

      int64_t total = n32 + n8 + nRms + nSwi + nSm + nFlash + nPagedKv + nPagedAttn +
                      nEmbed + nRope + nFusedGateUp + nFusedAddRms + nFusedFp8GateUp + nFusedFp8Qkv;
      w.funcOp->setAttr("aether.outlined_cuda_embed_calls", rewriter.getI64IntegerAttr(nEmbed));
      w.funcOp->setAttr("aether.outlined_cuda_rope_calls", rewriter.getI64IntegerAttr(nRope));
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
