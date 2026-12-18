//===----------------------------------------------------------------------===//
// AetherBackendCUDA — Semantic & Quantized IR Pattern Matchers
//===----------------------------------------------------------------------===//

#include "CUDAOutlineInternal.h"

namespace aether {
namespace backends {
namespace cuda {
namespace detail {


bool isRowMajorRankN(MemRefType mt, int64_t rank, bool wantI8) {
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

bool isRowMajorRank2(MemRefType mt, bool wantI8) {
  return isRowMajorRankN(mt, 2, wantI8);
}

bool is2DContractionGeneric(linalg::GenericOp gen) {
  if (gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1)
    return false;
  return gen.getNumLoops() == 3 && gen.getNumReductionLoops() == 1 && gen.getNumParallelLoops() == 2;
}

bool isAllParallel2DF32Generic(linalg::GenericOp gen) {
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
bool isSiluExpr(Value v, Value arg0) {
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

bool hasAllIdentityIndexingMaps(linalg::GenericOp gen) {
  for (AffineMap m : gen.getIndexingMapsArray()) {
    if (!m.isIdentity())
      return false;
  }
  return true;
}

EwiseKind classifySiluOrSwiGLU(linalg::GenericOp gen) {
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

bool isZeroFillOf(Operation *op, Value targetBuf) {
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
Operation *findDominantZeroInitBefore(Operation *gemmOp, Value targetBuf) {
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

std::optional<FusedFP8CUDAMatch> matchFusedFP8Loop(scf::ForOp k0Loop) {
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

std::optional<FlashAttnCUDAMatch> matchFlashAttnLoop(scf::ForOp loop) {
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

std::optional<PagedKVWriteCUDAMatch> matchPagedKVWriteOp(Operation *rootOp) {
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

std::optional<PagedAttnCUDAMatch> matchPagedAttnLoop(scf::ForOp loop) {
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

std::optional<EmbedCUDAMatch> matchEmbeddingOp(linalg::GenericOp gen) {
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

std::optional<NeoXRoPECUDAMatch> matchNeoXRoPELoop(scf::ForOp loop) {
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
void eraseDeadWritersOf(Block *blk, Value buf, Operation *stopBefore, IRRewriter &rw) {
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
    if (isa<memref::DeallocOp, memref::DimOp>(user))
      continue;
    return; // Live boundary read by another consumer -> preserve writers!
  }
  for (Operation *op : llvm::reverse(toErase))
    rw.eraseOp(op);
}



std::optional<ArgmaxCUDAMatch> matchArgmaxLoop(scf::ForOp loop) {
  auto sem = loop->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!sem) return std::nullopt;
  bool isOuter = (sem.getValue() == "argmax_last_dim");
  bool isInner = (sem.getValue() == "argmax_last_dim_inner");
  if (!isOuter && !isInner) return std::nullopt;

  Value xBuf, outBuf;
  Operation *trailingStore = nullptr;
  loop.walk([&](memref::LoadOp ld) {
    if (!xBuf) {
      if (auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType()))
        if (mt.getRank() == 2 && mt.getElementType().isF32())
          xBuf = ld.getMemRef();
    }
  });
  if (isOuter) {
    loop.walk([&](memref::StoreOp st) {
      if (!outBuf) {
        if (auto mt = dyn_cast<MemRefType>(st.getMemRef().getType()))
          if (mt.getRank() == 1 && mt.getElementType().isInteger(32))
            outBuf = st.getMemRef();
      }
    });
  } else {
    if (loop->getParentOfType<scf::ForOp>()) return std::nullopt;
    // T==1 canonicalize folded outer tLoop; find the single memref.store user of vLoop.getResult(1)
    if (loop.getNumResults() < 2) return std::nullopt;
    for (Operation *u : loop.getResult(1).getUsers()) {
      if (auto st = dyn_cast<memref::StoreOp>(u)) {
        if (auto mt = dyn_cast<MemRefType>(st.getMemRef().getType())) {
          if (mt.getRank() == 1 && mt.getElementType().isInteger(32)) {
            outBuf = st.getMemRef();
            trailingStore = st;
            break;
          }
        }
      }
    }
  }
  if (!xBuf || !outBuf)
    return std::nullopt;
  return ArgmaxCUDAMatch{loop, xBuf, outBuf, trailingStore};
}


std::optional<GroupedMatmulCUDAMatch> matchGroupedMatmulLoop(scf::ForOp loop) {
  auto sem = loop->getAttrOfType<StringAttr>("aether.semantic_op");
  if (!sem || sem.getValue() != "grouped_matmul") return std::nullopt;

  linalg::MatmulOp mmOp = nullptr;
  Value offsetsVal;
  bool isI64Off = false;
  loop.getBody()->walk([&](Operation *inner) {
    if (auto mm = dyn_cast<linalg::MatmulOp>(inner)) {
      mmOp = mm;
    } else if (auto ld = dyn_cast<memref::LoadOp>(inner)) {
      if (!offsetsVal) {
        auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
        if (mt && mt.getRank() == 1 &&
            (mt.getElementType().isInteger(32) || mt.getElementType().isInteger(64))) {
          offsetsVal = ld.getMemRef();
          isI64Off = mt.getElementType().isInteger(64);
        }
      }
    }
  });
  if (!mmOp || !offsetsVal) return std::nullopt;

  auto xSv = mmOp.getDpsInputs()[0].getDefiningOp<memref::SubViewOp>();
  auto wSv = mmOp.getDpsInputs()[1].getDefiningOp<memref::SubViewOp>();
  auto ySv = mmOp.getDpsInits()[0].getDefiningOp<memref::SubViewOp>();
  if (!xSv || !wSv || !ySv) return std::nullopt;

  Value lhs = xSv.getSource();
  Value rhs = wSv.getSource();
  Value outBuf = ySv.getSource();
  for (unsigned idx = 0; idx < loop.getRegionIterArgs().size(); ++idx) {
    if (outBuf == loop.getRegionIterArgs()[idx]) {
      outBuf = loop.getInitArgs()[idx];
      break;
    }
  }
  auto lhsTy = dyn_cast<MemRefType>(lhs.getType());
  auto rhsTy = dyn_cast<MemRefType>(rhs.getType());
  auto outTy = dyn_cast<MemRefType>(outBuf.getType());
  if (!isRowMajorRank2(lhsTy, false) || !isRowMajorRankN(rhsTy, 3, false) ||
      !isRowMajorRank2(outTy, false))
    return std::nullopt;

  GroupedMatmulCUDAMatch m;
  m.loop = loop;
  m.lhs = lhs;
  m.rhs = rhs;
  m.offsets = offsetsVal;
  m.outBuf = outBuf;
  m.isI64Offsets = isI64Off;
  return m;
}

} // namespace detail
} // namespace cuda
} // namespace backends
} // namespace aether
