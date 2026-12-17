//===----------------------------------------------------------------------===//
// AetherOutlineCUDAKernels: Pluggable NVIDIA GPU (NVPTX / CUDA) Backend Pass
//
// 严格消费中端契约 #2 (`.mid.mlir`)，将热点 GEMM 与零物化 FP8 融合矩阵乘自动
// 外提为 NVIDIA GPU 核函数启动桩（带 `llvm.emit_c_interface`）：
//   - FP32 `linalg.matmul` / 2D contraction `linalg.generic` -> `@aether_cuda_gemm_f32`
//   - Fused FP8 E4M3FN Block-128 `scf.for` -> `@aether_cuda_fp8_e4m3_gemm_b128`
// 底层由 LLVM-19 NVPTX64 后端生成的 PTX 8.5 + `libcuda.so.1` Driver API 执行！
//===----------------------------------------------------------------------===//

#include "aether/Backends/CUDA/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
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

static bool isRowMajorRank2(MemRefType mt, bool wantI8) {
  if (!mt || mt.getRank() != 2)
    return false;
  if (wantI8 ? !mt.getElementType().isInteger(8) : !mt.getElementType().isF32())
    return false;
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

struct FusedFP8CUDAMatch {
  scf::ForOp k0Loop;
  Value lhs, qw, sc, outBuf;
  memref::AllocaOp deadWRow;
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
  // When N <= 128, --canonicalize folds the single-iteration n0Loop away, so
  // `memref.load %sc[k/128, 0]` lives directly in k0Loop; when N > 128 it lives
  // directly inside the first nested n0Loop.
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

  return FusedFP8CUDAMatch{k0Loop, lhsVal, qwVal, scVal, outVal, wRowAlloca};
}

struct AetherOutlineCUDAKernelsPass
    : public aether::backends::cuda::impl::AetherOutlineCUDAKernelsBase<AetherOutlineCUDAKernelsPass> {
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
      SmallVector<FusedFP8CUDAMatch> fp8Ops;
    };
    SmallVector<FuncWork> workList;
    bool anyFp32 = false, anyFp8 = false;

    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty())
        return;
      FuncWork w{funcOp, {}, {}};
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
      funcOp.walk([&](scf::ForOp loop) {
        if (auto m = matchFusedFP8Loop(loop))
          w.fp8Ops.push_back(*m);
      });
      if (!w.fp32Ops.empty() || !w.fp8Ops.empty()) {
        anyFp32 |= !w.fp32Ops.empty();
        anyFp8 |= !w.fp8Ops.empty();
        workList.push_back(std::move(w));
      }
    });

    if (!anyFp32 && !anyFp8)
      return;

    std::string s32 = fp32Symbol.empty() ? "aether_cuda_gemm_f32" : fp32Symbol.getValue();
    std::string s8 = fp8Symbol.empty() ? "aether_cuda_fp8_e4m3_gemm_b128" : fp8Symbol.getValue();

    if (anyFp32 && !mod.lookupSymbol<func::FuncOp>(s32)) {
      OpBuilder mb(mod.getBodyRegion());
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), s32, mb.getFunctionType({dynF32Ty, dynF32Ty, dynF32Ty}, {}));
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
    }
    if (anyFp8 && !mod.lookupSymbol<func::FuncOp>(s8)) {
      OpBuilder mb(mod.getBodyRegion());
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), s8, mb.getFunctionType({dynF32Ty, dynI8Ty, dynF32Ty, dynF32Ty}, {}));
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
    }

    auto castIf = [](IRRewriter &rw, Location loc, Value v, MemRefType tgt) -> Value {
      return (v.getType() == tgt) ? v : rw.create<memref::CastOp>(loc, tgt, v).getResult();
    };

    for (auto &w : workList) {
      IRRewriter rewriter(ctx);
      int64_t n32 = 0, n8 = 0;
      for (linalg::LinalgOp op : w.fp32Ops) {
        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);
        Value aC = castIf(rewriter, loc, op.getDpsInputs()[0], dynF32Ty);
        Value bC = castIf(rewriter, loc, op.getDpsInputs()[1], dynF32Ty);
        Value cC = castIf(rewriter, loc, op.getDpsInits()[0], dynF32Ty);
        rewriter.create<func::CallOp>(loc, s32, TypeRange{}, ValueRange{aC, bC, cC});
        rewriter.eraseOp(op);
        n32++;
      }
      for (auto &m : w.fp8Ops) {
        Location loc = m.k0Loop.getLoc();
        rewriter.setInsertionPoint(m.k0Loop);
        Value aC = castIf(rewriter, loc, m.lhs, dynF32Ty);
        Value qC = castIf(rewriter, loc, m.qw, dynI8Ty);
        Value sC = castIf(rewriter, loc, m.sc, dynF32Ty);
        Value cC = castIf(rewriter, loc, m.outBuf, dynF32Ty);
        rewriter.create<func::CallOp>(loc, s8, TypeRange{}, ValueRange{aC, qC, sC, cC});
        rewriter.eraseOp(m.k0Loop);
        if (m.deadWRow && m.deadWRow->use_empty())
          rewriter.eraseOp(m.deadWRow);
        n8++;
      }
      w.funcOp->setAttr("aether.outlined_cuda_calls", rewriter.getI64IntegerAttr(n32 + n8));
      w.funcOp->setAttr("aether.outlined_cuda_fp32_calls", rewriter.getI64IntegerAttr(n32));
      w.funcOp->setAttr("aether.outlined_cuda_fp8_calls", rewriter.getI64IntegerAttr(n8));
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
