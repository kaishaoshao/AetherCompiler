//===----------------------------------------------------------------------===//
// AetherOutlineMicrokernel: Commercial MLIR -> Handwritten RVV 1.0 UKernel Pass
//
// 核心机制（对齐 IREE UKernel / TVM Microkernel 商业部署路径）：
//   - 在 Bufferization + `--aether-static-memory-plan` 之后、`--convert-linalg-to-loops`
//     之前运行；
//   - 扫描函数内所有行主序连续（stride[-1] == 1）的 rank-2 FP32 `linalg.matmul` 与
//     `(M, K, N)` 收缩 `linalg.generic`（兼容顶层连续 memref 与 L1 分块 `memref.subview`）；
//   - 将其原地替换为 `memref.cast` + `func.call @aether_ukernel_gemm_f32`，并在模块顶层
//     声明带 `llvm.emit_c_interface` 属性的外部符号，由链接阶段的
//     `backends/riscv/runtime/rvv_microkernel.c` 提供手写 RVV 1.0 `Mr=4 x Nr=2*VL` 微核！
//===----------------------------------------------------------------------===//

#include "aether/Backends/RISCV/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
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

static bool isRowMajorF32Rank2(MemRefType mt) {
  if (!mt || mt.getRank() != 2 || !mt.getElementType().isF32())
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

struct AetherOutlineMicrokernelPass
    : public aether::backends::riscv::impl::AetherOutlineMicrokernelBase<AetherOutlineMicrokernelPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = mod.getContext();

    // 统一的动态行主序 2D Strided MemRef 类型：memref<?x?xf32, strided<[?, 1], offset: ?>>
    auto dynLayout = StridedLayoutAttr::get(ctx, ShapedType::kDynamic, {ShapedType::kDynamic, 1});
    auto dynMatTy = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, Float32Type::get(ctx), dynLayout);

    SmallVector<std::pair<func::FuncOp, SmallVector<linalg::LinalgOp>>> workByFunc;
    bool anyOutlined = false;

    mod.walk([&](func::FuncOp funcOp) {
      if (funcOp.isExternal() || funcOp.getBody().empty())
        return;
      SmallVector<linalg::LinalgOp> candidates;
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
        if (!isRowMajorF32Rank2(aTy) || !isRowMajorF32Rank2(bTy) || !isRowMajorF32Rank2(cTy))
          return;
        if (minElems > 0 && aTy.hasStaticShape() && bTy.hasStaticShape()) {
          int64_t vol = aTy.getDimSize(0) * aTy.getDimSize(1) * bTy.getDimSize(1);
          if (vol < minElems)
            return;
        }
        candidates.push_back(op);
      });
      if (!candidates.empty()) {
        anyOutlined = true;
        workByFunc.push_back({funcOp, std::move(candidates)});
      }
    });

    if (!anyOutlined)
      return;

    // 在 ModuleOp 顶层声明外部 UKernel 符号（带 llvm.emit_c_interface 自动衔接 C ABI）
    std::string sym = symbolName.empty() ? "aether_ukernel_gemm_f32" : symbolName.getValue();
    if (!mod.lookupSymbol<func::FuncOp>(sym)) {
      OpBuilder mb(mod.getBodyRegion());
      auto fnTy = mb.getFunctionType({dynMatTy, dynMatTy, dynMatTy}, {});
      auto decl = mb.create<func::FuncOp>(mod.getLoc(), sym, fnTy);
      decl.setPrivate();
      decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
    }

    for (auto &[funcOp, ops] : workByFunc) {
      IRRewriter rewriter(ctx);
      int64_t count = 0;
      for (linalg::LinalgOp op : ops) {
        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);
        Value aVal = op.getDpsInputs()[0];
        Value bVal = op.getDpsInputs()[1];
        Value cVal = op.getDpsInits()[0];
        Value aCast = (aVal.getType() == dynMatTy) ? aVal : rewriter.create<memref::CastOp>(loc, dynMatTy, aVal).getResult();
        Value bCast = (bVal.getType() == dynMatTy) ? bVal : rewriter.create<memref::CastOp>(loc, dynMatTy, bVal).getResult();
        Value cCast = (cVal.getType() == dynMatTy) ? cVal : rewriter.create<memref::CastOp>(loc, dynMatTy, cVal).getResult();
        rewriter.create<func::CallOp>(loc, sym, TypeRange{}, ValueRange{aCast, bCast, cCast});
        rewriter.eraseOp(op);
        count++;
      }
      funcOp->setAttr("aether.outlined_ukernel_calls", rewriter.getI64IntegerAttr(count));
      funcOp->setAttr("aether.outlined_ukernel_symbol", rewriter.getStringAttr(sym));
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
