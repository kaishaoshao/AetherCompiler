#ifndef AETHER_CONVERSION_PASSES_TD
#define AETHER_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertAetherToLinalg : Pass<"aether-to-linalg", "mlir::ModuleOp"> {
  let summary = "Reference midend lowering: Layer 1 `aether` contract -> MLIR standard `func + tensor + memref + linalg + scf`";
  let description = [{
    Strictly isolated reference lowering template demonstrating how a future
    NPU/RISC-V midend/backend consumes the Layer 1 `aether` dialect / `.aetherbc`
    contract and lowers it into standard MLIR `func`, `tensor`, `memref`, `linalg`,
    `scf`, `arith`, `math`, and `bufferization` dialects with zero `aether` ops
    remaining. Supports mutable `!aether.buffer` KV pools (`paged_kv_write`,
    `paged_attention`, `buffer.slice_store`), structured control flow
    (`aether.cond` -> `scf.if`, `aether.while` -> `scf.while`), 3D MoE
    `grouped_matmul`, UE8M0 quantization, and full Transformer LLM ops.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::math::MathDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherLinalgFuse : Pass<"aether-linalg-fuse", "mlir::func::FuncOp"> {
  let summary = "Fuse single-use elementwise linalg.generic producer-consumer chains to eliminate intermediate buffers";
  let description = [{
    Applies MLIR-19 `linalg::populateElementwiseOpsFusionPatterns` with a
    single-use producer predicate (preventing redundant recomputation of
    expensive ops such as `math.exp`) plus dead operand/result cleanup.
    Eliminates intermediate `tensor.empty` allocations and DRAM round-trips
    before bufferization and RISC-V / NPU codegen.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherLinalgTile : Pass<"aether-linalg-tile", "mlir::func::FuncOp"> {
  let summary = "Tile Linalg Matmul/BatchMatmul into scf.for L1/SRAM blocks using MLIR TilingInterface";
  let description = [{
    Tiles `linalg.matmul` and `linalg.batch_matmul` operations into nested
    `scf.for` loops with `tensor.extract_slice` / `tensor.insert_slice` using
    MLIR's `scf::tileUsingSCF`. Designed both for RISC-V CPU L1 cache blocking
    and as the canonical tile-schedule anchor for future NPU SRAM/DMA lowering.
  }];
  let options = [
    ListOption<"tileSizes", "tile-sizes", "int64_t",
               "Tile sizes for (M, N, K) loops of linalg.matmul / linalg.batch_matmul (default: 16,16,16)">
  ];
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

#endif // AETHER_CONVERSION_PASSES_TD
