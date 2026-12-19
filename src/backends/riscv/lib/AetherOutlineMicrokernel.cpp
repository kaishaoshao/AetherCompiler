//===----------------------------------------------------------------------===//
// AetherOutlineMicrokernel: Commercial MLIR -> Handwritten RVV 1.0 UKernel Pass
//
// 核心机制（对齐 IREE UKernel / TVM Microkernel 商业部署路径）：
//   1. FP32 GEMM/GEMV 外提：
//      匹配行主序连续（stride[-1] == 1）的 rank-2 FP32 `linalg.matmul` 与 `(M, K, N)`
//      收缩 `linalg.generic`（兼容顶层连续 memref 与 L1 分块 `memref.subview`），
//      原地替换为 `memref.cast` + `func.call @aether_ukernel_gemm_f32`。
//   2. FP8 E4M3FN Block-128 融合反量化矩阵乘外提（Zero-Materialization）：
//      匹配 `--aether-to-linalg=fuse-dequant-matmul=true` 产出的带
//      `aether.fused_dequant_gemm = "fp8_e4m3_block"`（128x128）语义标记的 `scf.for`，
//      原地替换为 `func.call @aether_ukernel_fp8_e4m3_gemm_b128(%A, %QW, %Sc, %C)`，
//      直连 `src/backends/riscv/runtime/rvv_microkernel.c` 手写 RVV 1.0 向量解码 + FMA 微核！
//===----------------------------------------------------------------------===//

#include "aether/Backends/RISCV/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace aether {
namespace backends {
namespace riscv {
#define GEN_PASS_DEF_AETHEROUTLINEMICROKERNEL
#include "aether/Backends/RISCV/Passes.h.inc"
} // namespace riscv
} // namespace backends
} // namespace aether

using namespace mlir;

namespace {

static bool isRowMajorRank2(MemRefType mt, bool wantI8) {
  if (!mt || mt.getRank() != 2)
    return false;
  if (wantI8) {
    if (!mt.getElementType().isInteger(8))
      return false;
  } else {
    if (!mt.getElementType().isF32())
      return false;
  }
  if (mt.getLayout().isIdentity())
    return true;
  if (auto strided = dyn_cast<StridedLayoutAttr>(mt.getLayout())) {
    auto strides = strided.getStrides();
    return strides.size() == 2 && strides[1] == 1;
  }
  return false;
}

static bool is2DContractionGeneric(linalg::GenericOp gen) {
  if (gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1)
    return false;
  return gen.getNumLoops() == 3 && gen.getNumReductionLoops() == 1 && gen.getNumParallelLoops() == 2;
}

struct FusedFP8Match {
  scf::ForOp k0Loop;
  Value lhs;
  Value qw;
  Value sc;
  Value outBuf;
  memref::AllocaOp deadWRow;
};

static std::optional<FusedFP8Match> matchFusedFP8Block128Loop(scf::ForOp k0Loop) {
  auto tag = k0Loop->getAttrOfType<StringAttr>("aether.fused_dequant_gemm");
  if (!tag || tag.getValue() != "fp8_e4m3_block")
    return std::nullopt;
  auto gkAttr = k0Loop->getAttrOfType<IntegerAttr>("aether.fused_dequant_gk");
  auto gnAttr = k0Loop->getAttrOfType<IntegerAttr>("aether.fused_dequant_gn");
  if (!gkAttr || !gnAttr || gkAttr.getInt() != 128 || gnAttr.getInt() != 128)
    return std::nullopt;

  // Locate direct child n0Loop (loads scales directly in its body)
  scf::ForOp n0Loop;
  for (Operation &op : k0Loop.getBody()->without_terminator()) {
    if (auto f = dyn_cast<scf::ForOp>(&op)) {
      n0Loop = f;
      break;
    }
  }
  if (!n0Loop)
    return std::nullopt;

  Value scVal, qwVal, outVal, lhsVal;
  memref::AllocaOp wRowAlloca;

  // 1. Scale memref: loaded directly in n0Loop body (rank-2 f32)
  for (Operation &op : n0Loop.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(&op)) {
      if (isRowMajorRank2(dyn_cast<MemRefType>(ld.getMemRef().getType()), /*wantI8=*/false)) {
        scVal = ld.getMemRef();
        break;
      }
    }
  }
  if (!scVal)
    return std::nullopt;

  // 2. Scan nested ops in k0Loop for QW (rank-2 i8 load), C (rank-2 f32 store),
  //    and optional local 1D wRow alloca
  k0Loop.walk([&](Operation *op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto mt = dyn_cast<MemRefType>(ld.getMemRef().getType());
      if (isRowMajorRank2(mt, /*wantI8=*/true)) {
        qwVal = ld.getMemRef();
      } else if (mt && mt.getRank() == 1 && mt.getElementType().isF32()) {
        if (auto alloca = ld.getMemRef().getDefiningOp<memref::AllocaOp>())
          wRowAlloca = alloca;
      }
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      auto mt = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (isRowMajorRank2(mt, /*wantI8=*/false))
        outVal = st.getMemRef();
    }
  });
  if (!qwVal || !outVal)
    return std::nullopt;

  // 3. LHS memref: rank-2 f32 load that is neither scales nor outBuf
  k0Loop.walk([&](memref::LoadOp ld) {
    Value mr = ld.getMemRef();
    if (mr == scVal || mr == outVal)
      return;
    if (isRowMajorRank2(dyn_cast<MemRefType>(mr.getType()), /*wantI8=*/false))
      lhsVal = mr;
  });
  if (!lhsVal)
    return std::nullopt;

  return FusedFP8Match{k0Loop, lhsVal, qwVal, scVal, outVal, wRowAlloca};
}

struct AetherOutlineMicrokernelPass
    : public aether::backends::riscv::impl::AetherOutlineMicrokernelBase<AetherOutlineMicrokernelPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();

    auto dynLayout = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, 1});
    auto dynF32Ty = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout);
    auto dynI8Ty = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, IntegerType::get(ctx, 8), dynLayout);

    struct FuncWork {
      func::FuncOp funcOp;
      SmallVector<linalg::LinalgOp> fp32Ops;
      SmallVector<FusedFP8Match> fp8Ops;
    };
    SmallVector<FuncWork> workList;
    bool anyFp32 = false;
    bool anyFp8 = false;

    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty())
        return;
      FuncWork w{funcOp, {}, {}};

      // 1. Collect FP32 matmul / 2D contraction candidates
      funcOp.walk([&](linalg::LinalgOp op) {
        bool match = isa<linalg::MatmulOp>(op.getOperation());
        if (!match) {
          if (auto gen = dyn_cast<linalg::GenericOp>(op.getOperation()))
            match = is2DContractionGeneric(gen);
        }
        if (!match)
          return;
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
      });

      // 2. Collect fused FP8 E4M3FN block-128x128 dequant-matmul loop candidates
      if (outlineFp8) {
        funcOp.walk([&](scf::ForOp loop) {
          if (auto m = matchFusedFP8Block128Loop(loop))
            w.fp8Ops.push_back(*m);
        });
      }

      if (!w.fp32Ops.empty() || !w.fp8Ops.empty()) {
        anyFp32 |= !w.fp32Ops.empty();
        anyFp8 |= !w.fp8Ops.empty();
        workList.push_back(std::move(w));
      }
    });

    if (!anyFp32 && !anyFp8)
      return;

    std::string fp32Sym = symbolName.empty() ? "aether_ukernel_gemm_f32" : symbolName.getValue();
    std::string fp8Sym = fp8SymbolName.empty() ? "aether_ukernel_fp8_e4m3_gemm_b128" : fp8SymbolName.getValue();

    if (anyFp32 && !mod.lookupSymbol<func::FuncOp>(fp32Sym)) {
      OpBuilder mb(mod.getBodyRegion());
      auto fnTy = mb.getFunctionType({dynF32Ty, dynF32Ty, dynF32Ty}, {});
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), fp32Sym, fnTy);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
    }
    if (anyFp8 && !mod.lookupSymbol<func::FuncOp>(fp8Sym)) {
      OpBuilder mb(mod.getBodyRegion());
      auto fnTy = mb.getFunctionType({dynF32Ty, dynI8Ty, dynF32Ty, dynF32Ty}, {});
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), fp8Sym, fnTy);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
    }

    auto castIfNeeded = [](IRRewriter &rw, Location loc, Value v, MemRefType targetTy) -> Value {
      return (v.getType() == targetTy) ? v : rw.create<memref::CastOp>(loc, targetTy, v).getResult();
    };

    for (auto &w : workList) {
      IRRewriter rewriter(ctx);
      int64_t fp32Count = 0;
      for (linalg::LinalgOp op : w.fp32Ops) {
        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);
        Value aCast = castIfNeeded(rewriter, loc, op.getDpsInputs()[0], dynF32Ty);
        Value bCast = castIfNeeded(rewriter, loc, op.getDpsInputs()[1], dynF32Ty);
        Value cCast = castIfNeeded(rewriter, loc, op.getDpsInits()[0], dynF32Ty);
        rewriter.create<func::CallOp>(loc, fp32Sym, TypeRange{}, ValueRange{aCast, bCast, cCast});
        rewriter.eraseOp(op);
        fp32Count++;
      }

      int64_t fp8Count = 0;
      for (auto &m : w.fp8Ops) {
        Location loc = m.k0Loop.getLoc();
        rewriter.setInsertionPoint(m.k0Loop);
        Value aCast = castIfNeeded(rewriter, loc, m.lhs, dynF32Ty);
        Value qwCast = castIfNeeded(rewriter, loc, m.qw, dynI8Ty);
        Value scCast = castIfNeeded(rewriter, loc, m.sc, dynF32Ty);
        Value cCast = castIfNeeded(rewriter, loc, m.outBuf, dynF32Ty);
        rewriter.create<func::CallOp>(loc, fp8Sym, TypeRange{}, ValueRange{aCast, qwCast, scCast, cCast});
        rewriter.eraseOp(m.k0Loop);
        if (m.deadWRow && m.deadWRow->use_empty())
          rewriter.eraseOp(m.deadWRow);
        fp8Count++;
      }

      w.funcOp->setAttr("aether.outlined_ukernel_calls", rewriter.getI64IntegerAttr(fp32Count + fp8Count));
      w.funcOp->setAttr("aether.outlined_fp32_ukernel_calls", rewriter.getI64IntegerAttr(fp32Count));
      w.funcOp->setAttr("aether.outlined_fp8_ukernel_calls", rewriter.getI64IntegerAttr(fp8Count));
      if (fp32Count > 0)
        w.funcOp->setAttr("aether.outlined_ukernel_symbol", rewriter.getStringAttr(fp32Sym));
      if (fp8Count > 0)
        w.funcOp->setAttr("aether.outlined_fp8_ukernel_symbol", rewriter.getStringAttr(fp8Sym));
    }
  }
};

} // namespace

namespace aether {
namespace backends {
namespace riscv {

#define GEN_PASS_REGISTRATION
#include "aether/Backends/RISCV/Passes.h.inc"

void registerRISCVBackendPasses() {
  registerAetherBackendRISCVPasses();
}

} // namespace riscv
} // namespace backends
} // namespace aether
