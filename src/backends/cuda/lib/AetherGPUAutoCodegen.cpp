//===----------------------------------------------------------------------===//
// AetherGPUAutoCodegen: Generic MLIR `linalg.generic -> gpu.module -> NVVM -> PTX`
//
// Eliminates handwritten kernel dependency for arbitrary parallel elementwise,
// broadcast, transpose, and fused arith/math chains (e.g., GELU, Softplus,
// Tanh, Erf, Sub, Div, Pow, 3D/4D ops, custom fused chains):
//   - Emits self-contained `gpu.func @aether_auto_kernel_<id>` kernels with
//     inline PTX SFU ops (`ex2.approx.f32`, `lg2.approx.f32`, `rsqrt.approx.f32`,
//     `sqrt.approx.f32`, `sin.approx.f32`, `cos.approx.f32`) — ZERO `libdevice`!
//   - Replaces each matched `linalg.generic` on the host with a uniform call to
//     `@aether_cuda_launch_auto_kernel`, sharing GPU-resident buffers & Graphs.
//===----------------------------------------------------------------------===//

#include "aether/Backends/CUDA/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>

namespace aether {
namespace backends {
namespace cuda {
#define GEN_PASS_DEF_AETHERGPUAUTOCODEGEN
#include "aether/Backends/CUDA/Passes.h.inc"
} // namespace cuda
} // namespace backends
} // namespace aether

using namespace mlir;

namespace {

static constexpr int64_t kBarePtrLen = 1073741824; // 1G elements for bare-ptr NVVM ABI

static bool isSupportedElementType(Type t) {
  return t.isF32() || t.isInteger(32);
}

static bool isSimpleAffineMap(AffineMap map) {
  for (AffineExpr e : map.getResults()) {
    if (!isa<AffineDimExpr, AffineConstantExpr>(e))
      return false;
  }
  return true;
}

static bool isSupportedBodyOp(Operation *op) {
  if (isa<linalg::YieldOp>(op))
    return true;
  if (op->getNumRegions() != 0)
    return false;
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::NegFOp,
          arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
          arith::CmpFOp, arith::SelectOp, arith::ConstantOp,
          arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::CmpIOp,
          arith::SIToFPOp, arith::FPToSIOp,
          math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op, math::Log1pOp,
          math::TanhOp, math::SqrtOp, math::RsqrtOp, math::AbsFOp,
          math::SinOp, math::CosOp, math::ErfOp, math::PowFOp>(op))
    return true;
  return false;
}

static bool isAutoCodegenEligible(linalg::GenericOp gen) {
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  if (rank < 1 || rank > 4)
    return false;
  if (gen.getNumReductionLoops() != 0 || gen.getNumParallelLoops() != rank)
    return false;
  if (gen.getNumDpsInputs() < 1 || gen.getNumDpsInits() < 1)
    return false;
  if (gen.getNumDpsInputs() + gen.getNumDpsInits() > 12)
    return false;
  for (Value v : gen.getDpsInputs()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt || mt.getRank() < 1 || mt.getRank() > 4 || !isSupportedElementType(mt.getElementType()))
      return false;
  }
  for (Value v : gen.getDpsInits()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt || mt.getRank() < 1 || mt.getRank() > 4 || !isSupportedElementType(mt.getElementType()))
      return false;
  }
  for (AffineMap m : gen.getIndexingMapsArray()) {
    if (!isSimpleAffineMap(m))
      return false;
  }
  for (Operation &inner : gen.getRegion().front()) {
    if (!isSupportedBodyOp(&inner))
      return false;
    for (Value opnd : inner.getOperands()) {
      if (!gen.getRegion().isAncestor(opnd.getParentRegion())) {
        if (!opnd.getDefiningOp<arith::ConstantOp>())
          return false;
      }
    }
  }
  return true;
}

static Value emitPtxUnaryF32(OpBuilder &b, Location loc, StringRef ptxInst, Value x) {
  auto f32Ty = b.getF32Type();
  auto asmOp = b.create<LLVM::InlineAsmOp>(
      loc, f32Ty, ValueRange{x}, ptxInst, "=f,f",
      /*has_side_effects=*/false, /*is_align_stack=*/false,
      LLVM::AsmDialectAttr::get(b.getContext(), LLVM::AsmDialect::AD_ATT),
      ArrayAttr());
  return asmOp.getRes();
}

static Value emitSafeExpF32(OpBuilder &b, Location loc, Value x) {
  Value lo = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-88.0f));
  Value hi = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(88.0f));
  Value log2e = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.4426950408889634f));
  Value xc = b.create<arith::MaximumFOp>(loc, lo, b.create<arith::MinimumFOp>(loc, hi, x));
  Value scaled = b.create<arith::MulFOp>(loc, xc, log2e);
  return emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", scaled);
}

static Value emitSafeTanhF32(OpBuilder &b, Location loc, Value x) {
  // Branchless overflow-safe tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
  Value c0 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
  Value c1 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f));
  Value cm2 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-2.0f));
  Value ax = emitPtxUnaryF32(b, loc, "abs.f32 $0, $1;", x);
  Value e = emitSafeExpF32(b, loc, b.create<arith::MulFOp>(loc, cm2, ax));
  Value mag = b.create<arith::DivFOp>(
      loc, b.create<arith::SubFOp>(loc, c1, e), b.create<arith::AddFOp>(loc, c1, e));
  Value isNeg = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, c0);
  return b.create<arith::SelectOp>(loc, isNeg, b.create<arith::NegFOp>(loc, mag), mag);
}

static Value emitErfF32(OpBuilder &b, Location loc, Value x) {
  // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, 100% PTX self-contained)
  Value c0 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
  Value c1 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f));
  Value p  = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.3275911f));
  Value a1 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.254829592f));
  Value a2 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-0.284496736f));
  Value a3 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.421413741f));
  Value a4 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-1.453152027f));
  Value a5 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.061405429f));

  Value ax = emitPtxUnaryF32(b, loc, "abs.f32 $0, $1;", x);
  Value t = b.create<arith::DivFOp>(loc, c1, b.create<arith::AddFOp>(loc, c1, b.create<arith::MulFOp>(loc, p, ax)));
  Value poly = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, a5, t), a4);
  poly = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, poly, t), a3);
  poly = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, poly, t), a2);
  poly = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, poly, t), a1);
  poly = b.create<arith::MulFOp>(loc, poly, t);
  Value negX2 = b.create<arith::NegFOp>(loc, b.create<arith::MulFOp>(loc, ax, ax));
  Value mag = b.create<arith::SubFOp>(loc, c1, b.create<arith::MulFOp>(loc, poly, emitSafeExpF32(b, loc, negX2)));
  Value isNeg = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, c0);
  return b.create<arith::SelectOp>(loc, isNeg, b.create<arith::NegFOp>(loc, mag), mag);
}

static Value lowerMathOpForPtx(OpBuilder &b, Location loc, Operation *op, IRMapping &vmap) {
  auto ln2 = [&]() { return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.6931471805599453f)); };
  auto mapped = [&](unsigned idx) { return vmap.lookupOrDefault(op->getOperand(idx)); };
  if (isa<math::ExpOp>(op))   return emitSafeExpF32(b, loc, mapped(0));
  if (isa<math::Exp2Op>(op))  return emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", mapped(0));
  if (isa<math::Log2Op>(op))  return emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0));
  if (isa<math::LogOp>(op))   return b.create<arith::MulFOp>(loc, emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0)), ln2());
  if (isa<math::Log1pOp>(op)) {
    Value c1 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f));
    return b.create<arith::MulFOp>(loc, emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", b.create<arith::AddFOp>(loc, c1, mapped(0))), ln2());
  }
  if (isa<math::TanhOp>(op))  return emitSafeTanhF32(b, loc, mapped(0));
  if (isa<math::SqrtOp>(op))  return emitPtxUnaryF32(b, loc, "sqrt.approx.f32 $0, $1;", mapped(0));
  if (isa<math::RsqrtOp>(op)) return emitPtxUnaryF32(b, loc, "rsqrt.approx.f32 $0, $1;", mapped(0));
  if (isa<math::AbsFOp>(op))  return emitPtxUnaryF32(b, loc, "abs.f32 $0, $1;", mapped(0));
  if (isa<math::SinOp>(op))   return emitPtxUnaryF32(b, loc, "sin.approx.f32 $0, $1;", mapped(0));
  if (isa<math::CosOp>(op))   return emitPtxUnaryF32(b, loc, "cos.approx.f32 $0, $1;", mapped(0));
  if (isa<math::ErfOp>(op))   return emitErfF32(b, loc, mapped(0));
  if (isa<math::PowFOp>(op)) {
    Value lg = emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0));
    return emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", b.create<arith::MulFOp>(loc, mapped(1), lg));
  }
  return Value();
}

static Value computeLinearOffset(OpBuilder &b, Location loc, AffineMap map,
                                 ArrayRef<Value> coords, ArrayRef<Value> strides) {
  Value off = b.create<arith::ConstantIntOp>(loc, 0, 64);
  for (unsigned j = 0; j < map.getNumResults(); ++j) {
    AffineExpr expr = map.getResult(j);
    Value idxVal;
    if (auto d = dyn_cast<AffineDimExpr>(expr)) {
      idxVal = coords[d.getPosition()];
    } else if (auto c = dyn_cast<AffineConstantExpr>(expr)) {
      idxVal = b.create<arith::ConstantIntOp>(loc, c.getValue(), 64);
    }
    Value term = b.create<arith::MulIOp>(loc, idxVal, strides[j]);
    off = b.create<arith::AddIOp>(loc, off, term);
  }
  return b.create<arith::IndexCastOp>(loc, b.getIndexType(), off);
}

static void buildAutoGpuKernelFunc(gpu::GPUModuleOp gpuMod, linalg::GenericOp gen, int64_t kid) {
  MLIRContext *ctx = gpuMod.getContext();
  Location loc = gen.getLoc();
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  int64_t nIn = static_cast<int64_t>(gen.getNumDpsInputs());
  int64_t nOut = static_cast<int64_t>(gen.getNumDpsInits());
  auto i64Ty = IntegerType::get(ctx, 64);

  SmallVector<Type> argTypes;
  for (Value v : gen.getDpsInputs())
    argTypes.push_back(MemRefType::get({kBarePtrLen}, cast<MemRefType>(v.getType()).getElementType()));
  for (Value v : gen.getDpsInits())
    argTypes.push_back(MemRefType::get({kBarePtrLen}, cast<MemRefType>(v.getType()).getElementType()));
  for (int64_t r = 0; r < rank; ++r)
    argTypes.push_back(i64Ty);
  for (Value v : gen.getDpsInputs())
    for (int64_t j = 0; j < cast<MemRefType>(v.getType()).getRank(); ++j)
      argTypes.push_back(i64Ty);
  for (Value v : gen.getDpsInits())
    for (int64_t j = 0; j < cast<MemRefType>(v.getType()).getRank(); ++j)
      argTypes.push_back(i64Ty);

  OpBuilder mb = OpBuilder::atBlockTerminator(gpuMod.getBody());
  auto fnType = FunctionType::get(ctx, argTypes, {});
  auto gpuFn = mb.create<gpu::GPUFuncOp>(loc, "aether_auto_kernel_" + std::to_string(kid), fnType);
  gpuFn->setAttr(gpu::GPUDialect::getKernelFuncAttrName(), UnitAttr::get(ctx));

  Block &entry = gpuFn.getBody().front();
  OpBuilder b(&entry, entry.begin());

  unsigned argPos = 0;
  SmallVector<Value> inPtrs, outPtrs, dims;
  for (int64_t i = 0; i < nIn; ++i) inPtrs.push_back(entry.getArgument(argPos++));
  for (int64_t i = 0; i < nOut; ++i) outPtrs.push_back(entry.getArgument(argPos++));
  for (int64_t r = 0; r < rank; ++r) dims.push_back(entry.getArgument(argPos++));

  SmallVector<SmallVector<Value>> inStrides(nIn), outStrides(nOut);
  for (int64_t i = 0; i < nIn; ++i) {
    int64_t r = cast<MemRefType>(gen.getDpsInputs()[i].getType()).getRank();
    for (int64_t j = 0; j < r; ++j) inStrides[i].push_back(entry.getArgument(argPos++));
  }
  for (int64_t i = 0; i < nOut; ++i) {
    int64_t r = cast<MemRefType>(gen.getDpsInits()[i].getType()).getRank();
    for (int64_t j = 0; j < r; ++j) outStrides[i].push_back(entry.getArgument(argPos++));
  }

  Value total = dims[0];
  for (int64_t r = 1; r < rank; ++r)
    total = b.create<arith::MulIOp>(loc, total, dims[r]);

  Value bid = b.create<gpu::BlockIdOp>(loc, gpu::Dimension::x);
  Value bdim = b.create<gpu::BlockDimOp>(loc, gpu::Dimension::x);
  Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
  Value gidIdx = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, bid, bdim), tid);
  Value gid = b.create<arith::IndexCastOp>(loc, i64Ty, gidIdx);
  Value inBounds = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, gid, total);

  b.create<scf::IfOp>(loc, inBounds, [&](OpBuilder &tb, Location tloc) {
    SmallVector<Value> coords(rank);
    Value rem = gid;
    for (int64_t r = rank - 1; r >= 0; --r) {
      coords[r] = tb.create<arith::RemSIOp>(tloc, rem, dims[r]);
      if (r > 0) rem = tb.create<arith::DivSIOp>(tloc, rem, dims[r]);
    }

    auto maps = gen.getIndexingMapsArray();
    IRMapping vmap;
    Block &srcBlk = gen.getRegion().front();
    for (int64_t i = 0; i < nIn; ++i) {
      Value off = computeLinearOffset(tb, tloc, maps[i], coords, inStrides[i]);
      Value val = tb.create<memref::LoadOp>(tloc, inPtrs[i], ValueRange{off});
      vmap.map(srcBlk.getArgument(i), val);
    }
    for (int64_t i = 0; i < nOut; ++i) {
      Value off = computeLinearOffset(tb, tloc, maps[nIn + i], coords, outStrides[i]);
      Value val = tb.create<memref::LoadOp>(tloc, outPtrs[i], ValueRange{off});
      vmap.map(srcBlk.getArgument(nIn + i), val);
    }

    for (Operation &inner : srcBlk) {
      for (Value opnd : inner.getOperands()) {
        if (!vmap.contains(opnd) && !gen.getRegion().isAncestor(opnd.getParentRegion())) {
          if (auto cst = opnd.getDefiningOp<arith::ConstantOp>())
            vmap.map(opnd, tb.clone(*cst)->getResult(0));
        }
      }
      if (auto yld = dyn_cast<linalg::YieldOp>(inner)) {
        for (int64_t i = 0; i < nOut; ++i) {
          Value off = computeLinearOffset(tb, tloc, maps[nIn + i], coords, outStrides[i]);
          tb.create<memref::StoreOp>(tloc, vmap.lookupOrDefault(yld.getOperand(i)), outPtrs[i], ValueRange{off});
        }
        break;
      }
      if (Value mathRes = lowerMathOpForPtx(tb, tloc, &inner, vmap)) {
        vmap.map(inner.getResult(0), mathRes);
      } else {
        tb.clone(inner, vmap);
      }
    }
    tb.create<scf::YieldOp>(tloc);
  });
  b.create<gpu::ReturnOp>(loc);
}

static Value extractBufferBytePtrAndDims(OpBuilder &b, Location loc, Value mem,
                                         SmallVectorImpl<Value> &dimsOut,
                                         SmallVectorImpl<Value> &stridesOut,
                                         Value &nbytesOut) {
  auto mt = cast<MemRefType>(mem.getType());
  auto i64Ty = b.getI64Type();
  int64_t elemBytes = std::max<int64_t>(1, (mt.getElementType().getIntOrFloatBitWidth() + 7) / 8);

  auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, mem);
  Value baseIdx = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, meta.getBaseBuffer());
  Value baseI64 = b.create<arith::IndexCastOp>(loc, i64Ty, baseIdx);
  Value offI64 = b.create<arith::IndexCastOp>(loc, i64Ty, meta.getOffset());
  Value ebVal = b.create<arith::ConstantIntOp>(loc, elemBytes, 64);
  Value bytePtr = b.create<arith::AddIOp>(loc, baseI64, b.create<arith::MulIOp>(loc, offI64, ebVal));

  Value prod = b.create<arith::ConstantIntOp>(loc, 1, 64);
  for (Value sz : meta.getSizes()) {
    Value s64 = b.create<arith::IndexCastOp>(loc, i64Ty, sz);
    dimsOut.push_back(s64);
    prod = b.create<arith::MulIOp>(loc, prod, s64);
  }
  for (Value st : meta.getStrides())
    stridesOut.push_back(b.create<arith::IndexCastOp>(loc, i64Ty, st));
  nbytesOut = b.create<arith::MulIOp>(loc, prod, ebVal);
  return bytePtr;
}

static void emitHostAutoKernelLaunch(linalg::GenericOp gen, int64_t kid,
                                     IRRewriter &rw, MemRefType dynI64_1D) {
  Location loc = gen.getLoc();
  rw.setInsertionPoint(gen);
  auto i32Ty = rw.getI32Type();
  auto i64Ty = rw.getI64Type();
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  int64_t nIn = static_cast<int64_t>(gen.getNumDpsInputs());
  int64_t nOut = static_cast<int64_t>(gen.getNumDpsInits());

  SmallVector<Value> ptrVals, nbytesVals, allStrides;
  SmallVector<Value> loopDims(rank, Value());
  auto maps = gen.getIndexingMapsArray();

  auto processOperand = [&](Value v, AffineMap map) {
    SmallVector<Value> d, st;
    Value nb;
    ptrVals.push_back(extractBufferBytePtrAndDims(rw, loc, v, d, st, nb));
    nbytesVals.push_back(nb);
    allStrides.append(st.begin(), st.end());
    for (unsigned j = 0; j < map.getNumResults(); ++j) {
      if (auto dimExpr = dyn_cast<AffineDimExpr>(map.getResult(j))) {
        unsigned pos = dimExpr.getPosition();
        if (!loopDims[pos]) loopDims[pos] = d[j];
      }
    }
  };
  for (int64_t i = 0; i < nIn; ++i) processOperand(gen.getDpsInputs()[i], maps[i]);
  for (int64_t i = 0; i < nOut; ++i) processOperand(gen.getDpsInits()[i], maps[nIn + i]);

  Value total = loopDims[0];
  for (int64_t r = 1; r < rank; ++r)
    total = rw.create<arith::MulIOp>(loc, total, loopDims[r]);

  SmallVector<Value> metaVals;
  metaVals.append(nbytesVals.begin(), nbytesVals.end());
  metaVals.append(loopDims.begin(), loopDims.end());
  metaVals.append(allStrides.begin(), allStrides.end());

  Value ptrsBuf = rw.create<memref::AllocaOp>(loc, MemRefType::get({static_cast<int64_t>(ptrVals.size())}, i64Ty));
  for (size_t i = 0; i < ptrVals.size(); ++i)
    rw.create<memref::StoreOp>(loc, ptrVals[i], ptrsBuf, ValueRange{rw.create<arith::ConstantIndexOp>(loc, i)});

  Value metaBuf = rw.create<memref::AllocaOp>(loc, MemRefType::get({static_cast<int64_t>(metaVals.size())}, i64Ty));
  for (size_t i = 0; i < metaVals.size(); ++i)
    rw.create<memref::StoreOp>(loc, metaVals[i], metaBuf, ValueRange{rw.create<arith::ConstantIndexOp>(loc, i)});

  Value ptrsCast = rw.create<memref::CastOp>(loc, dynI64_1D, ptrsBuf);
  Value metaCast = rw.create<memref::CastOp>(loc, dynI64_1D, metaBuf);

  rw.create<func::CallOp>(
      loc, "aether_cuda_launch_auto_kernel", TypeRange{},
      ValueRange{rw.create<arith::ConstantIntOp>(loc, kid, i32Ty),
                 total,
                 rw.create<arith::ConstantIntOp>(loc, nIn, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, nOut, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, rank, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, static_cast<int64_t>(metaVals.size()), i32Ty),
                 ptrsCast, metaCast});
  rw.eraseOp(gen);
}

struct AetherGPUAutoCodegenPass
    : public aether::backends::cuda::impl::AetherGPUAutoCodegenBase<AetherGPUAutoCodegenPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();
    IRRewriter rw(ctx);

    SmallVector<std::pair<func::FuncOp, SmallVector<linalg::GenericOp>>> work;
    int64_t totalMatched = 0;
    mod.walk([&](func::FuncOp fn) {
      if (fn.isExternal() || fn.getBody().empty())
        return;
      SmallVector<linalg::GenericOp> ops;
      fn.walk([&](linalg::GenericOp gen) {
        if (isAutoCodegenEligible(gen))
          ops.push_back(gen);
      });
      if (!ops.empty()) {
        totalMatched += static_cast<int64_t>(ops.size());
        work.push_back({fn, std::move(ops)});
      }
    });

    if (totalMatched == 0)
      return;

    // Declare @aether_cuda_launch_auto_kernel on host module
    auto i32Ty = IntegerType::get(ctx, 32);
    auto i64Ty = IntegerType::get(ctx, 64);
    auto l1 = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {1});
    auto dynI64_1D = MemRefType::get({ShapedType::kDynamic}, i64Ty, l1);
    if (!mod.lookupSymbol("aether_cuda_launch_auto_kernel")) {
      OpBuilder mb(mod.getBody(), mod.getBody()->begin());
      auto fnTy = FunctionType::get(ctx, {i32Ty, i64Ty, i32Ty, i32Ty, i32Ty, i32Ty, dynI64_1D, dynI64_1D}, {});
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), "aether_cuda_launch_auto_kernel", fnTy);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", UnitAttr::get(ctx));
    }

    // Create gpu.module @aether_auto_gpu_kernels at module end
    mod->setAttr(gpu::GPUDialect::getContainerModuleAttrName(), UnitAttr::get(ctx));
    OpBuilder modEnd(mod.getBody(), mod.getBody()->end());
    auto gpuMod = modEnd.create<gpu::GPUModuleOp>(mod.getLoc(), "aether_auto_gpu_kernels");

    int64_t nextKid = 0;
    for (auto &[fn, ops] : work) {
      int64_t fnAuto = 0;
      for (linalg::GenericOp gen : ops) {
        int64_t kid = nextKid++;
        buildAutoGpuKernelFunc(gpuMod, gen, kid);
        emitHostAutoKernelLaunch(gen, kid, rw, dynI64_1D);
        fnAuto++;
      }
      fn->setAttr("aether.auto_codegen_gpu_kernels", rw.getI64IntegerAttr(fnAuto));
      int64_t rem = 0;
      fn.walk([&](Operation *op) {
        if (isa<linalg::LinalgOp, scf::ForOp>(op))
          rem++;
      });
      fn->setAttr("aether.cuda_remaining_cpu_ops", rw.getI64IntegerAttr(rem));
      fn->setAttr("aether.cuda_full_graph", rw.getBoolAttr(rem == 0));
    }
  }
};

} // namespace
