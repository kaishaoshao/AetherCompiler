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
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherLinalgTile : Pass<"aether-linalg-tile", "mlir::func::FuncOp"> {
  let summary = "Hardware-agnostic Linalg Matmul/BatchMatmul tiling driven by TargetProfile or explicit tile sizes";
  let description = [{
    Tiles `linalg.matmul` and `linalg.batch_matmul` operations into nested
    `scf.for` loops with `tensor.extract_slice` / `tensor.insert_slice` using
    MLIR's `scf::tileUsingSCF`. Tile sizes can be derived analytically from a
    hardware-agnostic `TargetProfile` (`target=rv64gcv-v256`,
    `target=generic-npu-sram256k`, etc.) or overridden via `tile-sizes=M,N,K`.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name (rv64gc | rv64gcv-v256 | generic-npu-sram256k | generic-npu-sram2m)">,
    ListOption<"tileSizes", "tile-sizes", "int64_t",
               "Explicit override tile sizes (M, N, K) for linalg.matmul / linalg.batch_matmul">
  ];
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherStaticMemoryPlan : Pass<"aether-static-memory-plan", "mlir::func::FuncOp"> {
  let summary = "Hardware-agnostic compile-time static workspace planner (liveness + greedy interval coloring -> memref.view)";
  let description = [{
    Performs exact static liveness analysis over bufferized `memref.alloc`
    operations, assigns non-overlapping aligned byte offsets via greedy
    largest-first interval graph coloring (USMP / SRAM workspace planning),
    rewrites all static `memref.alloc`/`memref.dealloc` into zero-overhead
    `memref.view` slices over a single flat `%workspace: memref<W x i8>`
    argument, and annotates `func.func` with `aether.workspace_*` telemetry
    and SRAM capacity fit diagnostics. Eliminates dynamic runtime heap
    allocation completely for both bare-metal RISC-V and future NPU SRAMs.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name used to resolve default alignment and SRAM capacity">,
    Option<"alignment", "alignment", "int64_t", /*default=*/"0",
           "Byte alignment for static workspace buffers (0 = use TargetProfile default or 64B)">,
    Option<"sramCapacity", "sram-capacity", "int64_t", /*default=*/"-1",
           "Optional SRAM capacity budget in bytes (-1 = use TargetProfile fastMem capacity, 0 = unbounded)">,
    Option<"strategy", "strategy", "std::string", /*default=*/"\"greedy_size\"",
           "Offset assignment strategy: greedy_size (interval reuse, default) or bump (no reuse baseline)">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

#endif // AETHER_CONVERSION_PASSES_TD
