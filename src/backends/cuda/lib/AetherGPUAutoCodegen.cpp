//===----------------------------------------------------------------------===//
// AetherGPUAutoCodegen: Generic MLIR `linalg.generic -> gpu.module -> NVVM -> PTX`
//
// Supports BOTH:
//   1. Arbitrary parallel `linalg.generic` (rank 1..4, broadcast, transpose,
//      fused arith/math chains, f32/f16/bf16/i32/i64).
//   2. Arbitrary 1-axis reduction `linalg.generic` (rank 1..4, any reduction axis,
//      addf/mulf/maximumf/maxnumf/minimumf/minnumf/addi + fused pre-reduction ops
//      such as RMSNorm sum-of-squares or Softmax max/exp-sum) lowered via
//      zero-SMEM, zero-barrier, zero-spill 1-warp-per-row `gpu.shuffle xor`!
//
// Emits self-contained inline PTX SFU ops — ZERO `libdevice`, ZERO `nvcc`!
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
static constexpr int32_t kReductionLaunchFlag = 0x100;

enum class RedKind { None, AddF, MulF, MaxF, MinF, AddI };

static bool isSupportedParallelElemType(Type t) {
  return t.isF32() || t.isF16() || t.isBF16() || t.isInteger(32) || t.isInteger(64);
}

static bool isSupportedReductionElemType(Type t) {
  return t.isF32() || t.isF16() || t.isBF16() || t.isInteger(32);
}

static bool isHalfOrBF16(Type t) { return t.isF16() || t.isBF16(); }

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
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::NegFOp,
             arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
             arith::CmpFOp, arith::SelectOp, arith::ConstantOp,
             arith::ExtFOp, arith::TruncFOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::CmpIOp,
             arith::SIToFPOp, arith::FPToSIOp,
             math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op, math::Log1pOp,
             math::TanhOp, math::SqrtOp, math::RsqrtOp, math::AbsFOp,
             math::SinOp, math::CosOp, math::ErfOp, math::PowFOp>(op);
}

static bool hasValidBodyAndConstants(linalg::GenericOp gen) {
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

static RedKind classifyCombiner(Operation *combOp) {
  if (isa<arith::AddFOp>(combOp)) return RedKind::AddF;
  if (isa<arith::MulFOp>(combOp)) return RedKind::MulF;
  if (isa<arith::MaximumFOp, arith::MaxNumFOp>(combOp)) return RedKind::MaxF;
  if (isa<arith::MinimumFOp, arith::MinNumFOp>(combOp)) return RedKind::MinF;
  if (isa<arith::AddIOp>(combOp)) return RedKind::AddI;
  return RedKind::None;
}

struct AutoCandidate {
  linalg::GenericOp op;
  bool isReduction = false;
  int64_t redAxis = -1;
  RedKind redKind = RedKind::None;
  Operation *combOp = nullptr;
  int accOperandIdx = -1; // 0 or 1 in combOp
};

static bool matchReductionCandidate(linalg::GenericOp gen, AutoCandidate &cand) {
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  if (rank < 1 || rank > 4 || gen.getNumReductionLoops() != 1)
    return false;
  if (gen.getNumDpsInputs() < 1 || gen.getNumDpsInits() != 1)
    return false;
  if (gen.getNumDpsInputs() + gen.getNumDpsInits() > 12)
    return false;
  for (Value v : gen.getDpsInputs()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt || mt.getRank() < 1 || mt.getRank() > 4 || !isSupportedReductionElemType(mt.getElementType()))
      return false;
  }
  auto outMt = dyn_cast<MemRefType>(gen.getDpsInits()[0].getType());
  if (!outMt || outMt.getRank() > 4 || !isSupportedReductionElemType(outMt.getElementType()))
    return false;
  for (AffineMap m : gen.getIndexingMapsArray())
    if (!isSimpleAffineMap(m))
      return false;
  if (!hasValidBodyAndConstants(gen))
    return false;

  int64_t redAxis = -1;
  auto iters = gen.getIteratorTypesArray();
  for (int64_t r = 0; r < rank; ++r)
    if (iters[r] == utils::IteratorType::reduction)
      redAxis = r;
  if (redAxis < 0)
    return false;

  Block &blk = gen.getRegion().front();
  auto yld = dyn_cast<linalg::YieldOp>(blk.getTerminator());
  if (!yld || yld.getNumOperands() != 1)
    return false;
  Operation *combOp = yld.getOperand(0).getDefiningOp();
  if (!combOp || combOp->getNumOperands() != 2)
    return false;
  RedKind rk = classifyCombiner(combOp);
  if (rk == RedKind::None)
    return false;

  Value accArg = blk.getArgument(gen.getNumDpsInputs());
  int accIdx = -1;
  if (combOp->getOperand(0) == accArg) accIdx = 0;
  else if (combOp->getOperand(1) == accArg) accIdx = 1;
  if (accIdx < 0)
    return false;

  cand = AutoCandidate{gen, true, redAxis, rk, combOp, accIdx};
  return true;
}

static bool matchAutoCandidate(linalg::GenericOp gen, AutoCandidate &cand) {
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  if (rank < 1 || rank > 4)
    return false;
  if (gen.getNumReductionLoops() == 1)
    return matchReductionCandidate(gen, cand);
  if (gen.getNumReductionLoops() != 0 || gen.getNumParallelLoops() != rank)
    return false;
  if (gen.getNumDpsInputs() < 1 || gen.getNumDpsInits() < 1)
    return false;
  if (gen.getNumDpsInputs() + gen.getNumDpsInits() > 12)
    return false;
  for (Value v : gen.getDpsInputs()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt || mt.getRank() < 1 || mt.getRank() > 4 || !isSupportedParallelElemType(mt.getElementType()))
      return false;
  }
  for (Value v : gen.getDpsInits()) {
    auto mt = dyn_cast<MemRefType>(v.getType());
    if (!mt || mt.getRank() < 1 || mt.getRank() > 4 || !isSupportedParallelElemType(mt.getElementType()))
      return false;
  }
  for (AffineMap m : gen.getIndexingMapsArray())
    if (!isSimpleAffineMap(m))
      return false;
  if (!hasValidBodyAndConstants(gen))
    return false;
  cand = AutoCandidate{gen, false, -1, RedKind::None, nullptr, -1};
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
  return emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", b.create<arith::MulFOp>(loc, xc, log2e));
}

static Value emitSafeTanhF32(OpBuilder &b, Location loc, Value x) {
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

static Value promoteToF32IfHalf(OpBuilder &b, Location loc, Value v) {
  if (isHalfOrBF16(v.getType()))
    return b.create<arith::ExtFOp>(loc, b.getF32Type(), v);
  return v;
}

static Value demoteFromF32IfHalf(OpBuilder &b, Location loc, Value v, Type origTy) {
  if (isHalfOrBF16(origTy) && v.getType().isF32())
    return b.create<arith::TruncFOp>(loc, origTy, v);
  return v;
}

static Value lowerMathOpForPtx(OpBuilder &b, Location loc, Operation *op, IRMapping &vmap) {
  auto ln2 = [&]() { return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.6931471805599453f)); };
  auto mapped = [&](unsigned idx) { return promoteToF32IfHalf(b, loc, vmap.lookupOrDefault(op->getOperand(idx))); };
  auto wrap = [&](Value r) { return demoteFromF32IfHalf(b, loc, r, op->getResult(0).getType()); };
  if (isa<math::ExpOp>(op))   return wrap(emitSafeExpF32(b, loc, mapped(0)));
  if (isa<math::Exp2Op>(op))  return wrap(emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::Log2Op>(op))  return wrap(emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::LogOp>(op))   return wrap(b.create<arith::MulFOp>(loc, emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0)), ln2()));
  if (isa<math::Log1pOp>(op)) {
    Value c1 = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f));
    return wrap(b.create<arith::MulFOp>(loc, emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", b.create<arith::AddFOp>(loc, c1, mapped(0))), ln2()));
  }
  if (isa<math::TanhOp>(op))  return wrap(emitSafeTanhF32(b, loc, mapped(0)));
  if (isa<math::SqrtOp>(op))  return wrap(emitPtxUnaryF32(b, loc, "sqrt.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::RsqrtOp>(op)) return wrap(emitPtxUnaryF32(b, loc, "rsqrt.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::AbsFOp>(op))  return wrap(emitPtxUnaryF32(b, loc, "abs.f32 $0, $1;", mapped(0)));
  if (isa<math::SinOp>(op))   return wrap(emitPtxUnaryF32(b, loc, "sin.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::CosOp>(op))   return wrap(emitPtxUnaryF32(b, loc, "cos.approx.f32 $0, $1;", mapped(0)));
  if (isa<math::ErfOp>(op))   return wrap(emitErfF32(b, loc, mapped(0)));
  if (isa<math::PowFOp>(op)) {
    Value lg = emitPtxUnaryF32(b, loc, "lg2.approx.f32 $0, $1;", mapped(0));
    return wrap(emitPtxUnaryF32(b, loc, "ex2.approx.f32 $0, $1;", b.create<arith::MulFOp>(loc, mapped(1), lg)));
  }
  return Value();
}

static Value emitReductionIdentity(OpBuilder &b, Location loc, RedKind rk, Type elemTy) {
  Type workTy = isHalfOrBF16(elemTy) ? b.getF32Type() : elemTy;
  if (rk == RedKind::AddF) return b.create<arith::ConstantOp>(loc, b.getFloatAttr(workTy, 0.0));
  if (rk == RedKind::MulF) return b.create<arith::ConstantOp>(loc, b.getFloatAttr(workTy, 1.0));
  if (rk == RedKind::MaxF) return b.create<arith::ConstantOp>(loc, b.getFloatAttr(workTy, -3.40282347e+38));
  if (rk == RedKind::MinF) return b.create<arith::ConstantOp>(loc, b.getFloatAttr(workTy, 3.40282347e+38));
  return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(workTy, 0));
}

static Value emitCombine(OpBuilder &b, Location loc, RedKind rk, Value a, Value c) {
  if (rk == RedKind::AddF) return b.create<arith::AddFOp>(loc, a, c);
  if (rk == RedKind::MulF) return b.create<arith::MulFOp>(loc, a, c);
  if (rk == RedKind::MaxF) return b.create<arith::MaximumFOp>(loc, a, c);
  if (rk == RedKind::MinF) return b.create<arith::MinimumFOp>(loc, a, c);
  return b.create<arith::AddIOp>(loc, a, c);
}

static Value computeLinearOffset(OpBuilder &b, Location loc, AffineMap map,
                                 ArrayRef<Value> coords, ArrayRef<Value> strides) {
  Value off = b.create<arith::ConstantIntOp>(loc, 0, 64);
  for (unsigned j = 0; j < map.getNumResults(); ++j) {
    AffineExpr expr = map.getResult(j);
    Value idxVal = isa<AffineDimExpr>(expr)
                       ? coords[cast<AffineDimExpr>(expr).getPosition()]
                       : b.create<arith::ConstantIntOp>(loc, cast<AffineConstantExpr>(expr).getValue(), 64).getResult();
    off = b.create<arith::AddIOp>(loc, off, b.create<arith::MulIOp>(loc, idxVal, strides[j]));
  }
  return b.create<arith::IndexCastOp>(loc, b.getIndexType(), off);
}

static Value buildKernelArgSignature(gpu::GPUModuleOp gpuMod, linalg::GenericOp gen, int64_t kid,
                                     SmallVectorImpl<Value> &inPtrs, SmallVectorImpl<Value> &outPtrs,
                                     SmallVectorImpl<Value> &dims,
                                     SmallVectorImpl<SmallVector<Value>> &inStrides,
                                     SmallVectorImpl<SmallVector<Value>> &outStrides,
                                     gpu::GPUFuncOp &outFn) {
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
  outFn = mb.create<gpu::GPUFuncOp>(loc, "aether_auto_kernel_" + std::to_string(kid),
                                    FunctionType::get(ctx, argTypes, {}));
  outFn->setAttr(gpu::GPUDialect::getKernelFuncAttrName(), UnitAttr::get(ctx));

  Block &entry = outFn.getBody().front();
  unsigned argPos = 0;
  for (int64_t i = 0; i < nIn; ++i) inPtrs.push_back(entry.getArgument(argPos++));
  for (int64_t i = 0; i < nOut; ++i) outPtrs.push_back(entry.getArgument(argPos++));
  for (int64_t r = 0; r < rank; ++r) dims.push_back(entry.getArgument(argPos++));
  inStrides.resize(nIn);
  outStrides.resize(nOut);
  for (int64_t i = 0; i < nIn; ++i) {
    int64_t r = cast<MemRefType>(gen.getDpsInputs()[i].getType()).getRank();
    for (int64_t j = 0; j < r; ++j) inStrides[i].push_back(entry.getArgument(argPos++));
  }
  for (int64_t i = 0; i < nOut; ++i) {
    int64_t r = cast<MemRefType>(gen.getDpsInits()[i].getType()).getRank();
    for (int64_t j = 0; j < r; ++j) outStrides[i].push_back(entry.getArgument(argPos++));
  }
  return Value();
}

static void buildParallelKernelFunc(gpu::GPUModuleOp gpuMod, const AutoCandidate &cand, int64_t kid) {
  linalg::GenericOp gen = cand.op;
  Location loc = gen.getLoc();
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  int64_t nIn = static_cast<int64_t>(gen.getNumDpsInputs());
  int64_t nOut = static_cast<int64_t>(gen.getNumDpsInits());
  auto i64Ty = IntegerType::get(gpuMod.getContext(), 64);

  SmallVector<Value> inPtrs, outPtrs, dims;
  SmallVector<SmallVector<Value>> inStrides, outStrides;
  gpu::GPUFuncOp gpuFn;
  buildKernelArgSignature(gpuMod, gen, kid, inPtrs, outPtrs, dims, inStrides, outStrides, gpuFn);

  Block &entry = gpuFn.getBody().front();
  OpBuilder b(&entry, entry.begin());
  Value total = dims[0];
  for (int64_t r = 1; r < rank; ++r) total = b.create<arith::MulIOp>(loc, total, dims[r]);

  Value bid = b.create<gpu::BlockIdOp>(loc, gpu::Dimension::x);
  Value bdim = b.create<gpu::BlockDimOp>(loc, gpu::Dimension::x);
  Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
  Value gid = b.create<arith::IndexCastOp>(loc, i64Ty, b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, bid, bdim), tid));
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
      vmap.map(srcBlk.getArgument(i), tb.create<memref::LoadOp>(tloc, inPtrs[i], ValueRange{off}));
    }
    for (int64_t i = 0; i < nOut; ++i) {
      Value off = computeLinearOffset(tb, tloc, maps[nIn + i], coords, outStrides[i]);
      vmap.map(srcBlk.getArgument(nIn + i), tb.create<memref::LoadOp>(tloc, outPtrs[i], ValueRange{off}));
    }
    for (Operation &inner : srcBlk) {
      for (Value opnd : inner.getOperands()) {
        if (!vmap.contains(opnd) && !gen.getRegion().isAncestor(opnd.getParentRegion()))
          if (auto cst = opnd.getDefiningOp<arith::ConstantOp>())
            vmap.map(opnd, tb.clone(*cst)->getResult(0));
      }
      if (auto yld = dyn_cast<linalg::YieldOp>(inner)) {
        for (int64_t i = 0; i < nOut; ++i) {
          Value off = computeLinearOffset(tb, tloc, maps[nIn + i], coords, outStrides[i]);
          tb.create<memref::StoreOp>(tloc, vmap.lookupOrDefault(yld.getOperand(i)), outPtrs[i], ValueRange{off});
        }
        break;
      }
      if (Value mathRes = lowerMathOpForPtx(tb, tloc, &inner, vmap))
        vmap.map(inner.getResult(0), mathRes);
      else
        tb.clone(inner, vmap);
    }
    tb.create<scf::YieldOp>(tloc);
  });
  b.create<gpu::ReturnOp>(loc);
}

static void buildReductionKernelFunc(gpu::GPUModuleOp gpuMod, const AutoCandidate &cand, int64_t kid) {
  linalg::GenericOp gen = cand.op;
  Location loc = gen.getLoc();
  int64_t rank = static_cast<int64_t>(gen.getNumLoops());
  int64_t nIn = static_cast<int64_t>(gen.getNumDpsInputs());
  auto i64Ty = IntegerType::get(gpuMod.getContext(), 64);
  auto i32Ty = IntegerType::get(gpuMod.getContext(), 32);

  SmallVector<Value> inPtrs, outPtrs, dims;
  SmallVector<SmallVector<Value>> inStrides, outStrides;
  gpu::GPUFuncOp gpuFn;
  buildKernelArgSignature(gpuMod, gen, kid, inPtrs, outPtrs, dims, inStrides, outStrides, gpuFn);

  Block &entry = gpuFn.getBody().front();
  OpBuilder b(&entry, entry.begin());

  // Compute total parallel output rows = prod(dims[r] for r != redAxis)
  SmallVector<int64_t> parAxes;
  Value outerTotal = b.create<arith::ConstantIntOp>(loc, 1, 64);
  for (int64_t r = 0; r < rank; ++r) {
    if (r == cand.redAxis) continue;
    parAxes.push_back(r);
    outerTotal = b.create<arith::MulIOp>(loc, outerTotal, dims[r]);
  }
  Value rowIdx = b.create<gpu::BlockIdOp>(loc, gpu::Dimension::x);
  Value row = b.create<arith::IndexCastOp>(loc, i64Ty, rowIdx);
  Value inRow = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, outerTotal);
  Type outElemTy = cast<MemRefType>(gen.getDpsInits()[0].getType()).getElementType();
  bool promoteOut = isHalfOrBF16(outElemTy);

  b.create<scf::IfOp>(loc, inRow, [&](OpBuilder &tb, Location tloc) {
    SmallVector<Value> coords(rank, tb.create<arith::ConstantIntOp>(tloc, 0, 64).getResult());
    Value rem = row;
    for (int64_t idx = static_cast<int64_t>(parAxes.size()) - 1; idx >= 0; --idx) {
      int64_t ax = parAxes[idx];
      coords[ax] = tb.create<arith::RemSIOp>(tloc, rem, dims[ax]);
      if (idx > 0) rem = tb.create<arith::DivSIOp>(tloc, rem, dims[ax]);
    }
    Value tidIdx = tb.create<gpu::ThreadIdOp>(tloc, gpu::Dimension::x);
    Value lane = tb.create<arith::IndexCastOp>(tloc, i64Ty, tidIdx);
    Value redDimIdx = tb.create<arith::IndexCastOp>(tloc, tb.getIndexType(), dims[cand.redAxis]);
    Value c32Idx = tb.create<arith::ConstantIndexOp>(tloc, 32);
    Value initAcc = emitReductionIdentity(tb, tloc, cand.redKind, outElemTy);
    auto maps = gen.getIndexingMapsArray();
    Block &srcBlk = gen.getRegion().front();
    int contribIdx = (cand.accOperandIdx == 0) ? 1 : 0;

    auto redLoop = tb.create<scf::ForOp>(
        tloc, tidIdx, redDimIdx, c32Idx, ValueRange{initAcc},
        [&](OpBuilder &lb, Location lloc, Value kIdx, ValueRange iterArgs) {
          SmallVector<Value> kCoords = coords;
          kCoords[cand.redAxis] = lb.create<arith::IndexCastOp>(lloc, i64Ty, kIdx);
          IRMapping vmap;
          for (int64_t i = 0; i < nIn; ++i) {
            Value off = computeLinearOffset(lb, lloc, maps[i], kCoords, inStrides[i]);
            vmap.map(srcBlk.getArgument(i), lb.create<memref::LoadOp>(lloc, inPtrs[i], ValueRange{off}));
          }
          vmap.map(srcBlk.getArgument(nIn), iterArgs[0]);
          for (Operation &inner : srcBlk) {
            if (&inner == cand.combOp || isa<linalg::YieldOp>(inner))
              continue;
            for (Value opnd : inner.getOperands()) {
              if (!vmap.contains(opnd) && !gen.getRegion().isAncestor(opnd.getParentRegion()))
                if (auto cst = opnd.getDefiningOp<arith::ConstantOp>())
                  vmap.map(opnd, lb.clone(*cst)->getResult(0));
            }
            if (Value mathRes = lowerMathOpForPtx(lb, lloc, &inner, vmap))
              vmap.map(inner.getResult(0), mathRes);
            else
              lb.clone(inner, vmap);
          }
          Value contrib = vmap.lookupOrDefault(cand.combOp->getOperand(contribIdx));
          if (promoteOut && isHalfOrBF16(contrib.getType()))
            contrib = lb.create<arith::ExtFOp>(lloc, lb.getF32Type(), contrib);
          lb.create<scf::YieldOp>(lloc, emitCombine(lb, lloc, cand.redKind, iterArgs[0], contrib));
        });

    Value acc = redLoop.getResult(0);
    Value w32 = tb.create<arith::ConstantIntOp>(tloc, 32, i32Ty);
    for (int32_t off : {16, 8, 4, 2, 1}) {
      Value offVal = tb.create<arith::ConstantIntOp>(tloc, off, i32Ty);
      auto shfl = tb.create<gpu::ShuffleOp>(tloc, acc, offVal, w32, gpu::ShuffleMode::XOR);
      acc = emitCombine(tb, tloc, cand.redKind, acc, shfl.getShuffleResult());
    }
    Value isLane0 = tb.create<arith::CmpIOp>(tloc, arith::CmpIPredicate::eq, lane, tb.create<arith::ConstantIntOp>(tloc, 0, i64Ty));
    tb.create<scf::IfOp>(tloc, isLane0, [&](OpBuilder &sb, Location sloc) {
      Value outOff = computeLinearOffset(sb, sloc, maps[nIn], coords, outStrides[0]);
      Value storeVal = promoteOut ? sb.create<arith::TruncFOp>(sloc, outElemTy, acc).getResult() : acc;
      sb.create<memref::StoreOp>(sloc, storeVal, outPtrs[0], ValueRange{outOff});
      sb.create<scf::YieldOp>(sloc);
    });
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

static void emitHostAutoKernelLaunch(const AutoCandidate &cand, int64_t kid,
                                     IRRewriter &rw, MemRefType dynI64_1D) {
  linalg::GenericOp gen = cand.op;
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

  Value total = rw.create<arith::ConstantIntOp>(loc, 1, 64);
  for (int64_t r = 0; r < rank; ++r) {
    if (cand.isReduction && r == cand.redAxis) continue;
    total = rw.create<arith::MulIOp>(loc, total, loopDims[r]);
  }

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

  int32_t encodedRank = static_cast<int32_t>(rank) | (cand.isReduction ? kReductionLaunchFlag : 0);
  rw.create<func::CallOp>(
      loc, "aether_cuda_launch_auto_kernel", TypeRange{},
      ValueRange{rw.create<arith::ConstantIntOp>(loc, kid, i32Ty),
                 total,
                 rw.create<arith::ConstantIntOp>(loc, nIn, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, nOut, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, encodedRank, i32Ty),
                 rw.create<arith::ConstantIntOp>(loc, static_cast<int64_t>(metaVals.size()), i32Ty),
                 rw.create<memref::CastOp>(loc, dynI64_1D, ptrsBuf),
                 rw.create<memref::CastOp>(loc, dynI64_1D, metaBuf)});
  rw.eraseOp(gen);
}

struct AetherGPUAutoCodegenPass
    : public aether::backends::cuda::impl::AetherGPUAutoCodegenBase<AetherGPUAutoCodegenPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();
    IRRewriter rw(ctx);

    SmallVector<std::pair<func::FuncOp, SmallVector<AutoCandidate>>> work;
    int64_t totalMatched = 0;
    mod.walk([&](func::FuncOp fn) {
      if (fn.isExternal() || fn.getBody().empty()) return;
      SmallVector<AutoCandidate> cands;
      fn.walk([&](linalg::GenericOp gen) {
        AutoCandidate c;
        if (matchAutoCandidate(gen, c)) cands.push_back(c);
      });
      if (!cands.empty()) {
        totalMatched += static_cast<int64_t>(cands.size());
        work.push_back({fn, std::move(cands)});
      }
    });
    if (totalMatched == 0) return;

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

    mod->setAttr(gpu::GPUDialect::getContainerModuleAttrName(), UnitAttr::get(ctx));
    OpBuilder modEnd(mod.getBody(), mod.getBody()->end());
    auto gpuMod = modEnd.create<gpu::GPUModuleOp>(mod.getLoc(), "aether_auto_gpu_kernels");

    int64_t nextKid = 0;
    for (auto &[fn, cands] : work) {
      int64_t fnAuto = 0, fnRed = 0;
      for (const AutoCandidate &c : cands) {
        int64_t kid = nextKid++;
        if (c.isReduction) { buildReductionKernelFunc(gpuMod, c, kid); fnRed++; }
        else { buildParallelKernelFunc(gpuMod, c, kid); }
        emitHostAutoKernelLaunch(c, kid, rw, dynI64_1D);
        fnAuto++;
      }
      fn->setAttr("aether.auto_codegen_gpu_kernels", rw.getI64IntegerAttr(fnAuto));
      if (fnRed > 0) fn->setAttr("aether.auto_codegen_gpu_reductions", rw.getI64IntegerAttr(fnRed));
      int64_t rem = 0;
      fn.walk([&](Operation *op) { if (isa<linalg::LinalgOp, scf::ForOp>(op)) rem++; });
      fn->setAttr("aether.cuda_remaining_cpu_ops", rw.getI64IntegerAttr(rem));
      fn->setAttr("aether.cuda_full_graph", rw.getBoolAttr(rem == 0));
    }
  }
};

} // namespace
