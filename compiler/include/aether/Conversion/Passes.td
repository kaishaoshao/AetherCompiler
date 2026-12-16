#ifndef AETHER_CONVERSION_PASSES_TD
#define AETHER_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertAetherToLinalg : Pass<"aether-to-linalg", "mlir::ModuleOp"> {
  let summary = "Reference midend lowering: Layer 1 `aether` contract -> MLIR standard `func + tensor + memref + linalg + scf`";
  let description = [{
    Strictly isolated reference lowering template consuming the Layer 1 `aether`
    dialect / `.aetherbc` contract and lowering into standard MLIR dialects.
  }];
  let options = [
    Option<"fuseDequantMatmul", "fuse-dequant-matmul", "bool", /*default=*/"false",
           "Fuse quant.dequantize + matmul into zero-materialization online-dequant GEMM">
  ];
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
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherScheduleMinPeak : Pass<"aether-schedule-min-peak", "mlir::func::FuncOp"> {
  let summary = "Sethi-Ullman minimum-peak-memory DAG operator scheduler on tensor-level Linalg IR";
  let description = [{
    Reorders independent pure tensor operations inside a `func.func` entry block
    (while strictly preserving SSA def-use edges and memory-effect barriers) using
    a Sethi-Ullman subtree-peak + minimum net-memory-delta list scheduling policy.
    Reduces simultaneous live intermediate tensors across parallel branches (e.g.,
    Q/K/V or multi-branch MLP subtrees) before bufferization & static memory planning.
  }];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def AetherLinalgTile : Pass<"aether-linalg-tile", "mlir::func::FuncOp"> {
  let summary = "Hardware-agnostic Linalg Matmul/BatchMatmul tiling driven by TargetProfile, JSON spec, or explicit tile sizes";
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name (rv64gc | rv64gcv-v256 | generic-npu-sram256k | generic-npu-sram2m)">,
    Option<"targetJson", "target-json", "std::string", /*default=*/"\"\"",
           "Path to external JSON TargetProfile specification">,
    ListOption<"tileSizes", "tile-sizes", "int64_t",
               "Explicit override L1/SRAM tile sizes (M, N, K) for linalg.matmul / linalg.batch_matmul">,
    Option<"enableMicrokernel", "enable-microkernel", "bool", /*default=*/"false",
           "Apply Level-2 register-file microkernel tiling (Mr, Nr, Kr=1) for contiguous broadcast-FMA & RVV vectorization">,
    ListOption<"microTileSizes", "micro-tile-sizes", "int64_t",
               "Explicit override Level-2 register microkernel tile sizes (Mr, Nr, Kr)">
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
  let summary = "Hardware-agnostic static workspace planner (liveness + greedy coloring + optional dual-tier SRAM/DDR spill)";
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name used to resolve alignment and SRAM capacity">,
    Option<"targetJson", "target-json", "std::string", /*default=*/"\"\"",
           "Path to external JSON TargetProfile specification">,
    Option<"alignment", "alignment", "int64_t", /*default=*/"0",
           "Byte alignment for static workspace buffers (0 = use TargetProfile default or 64B)">,
    Option<"sramCapacity", "sram-capacity", "int64_t", /*default=*/"-1",
           "Optional SRAM capacity budget in bytes (-1 = use TargetProfile fastMem capacity, 0 = unbounded)">,
    Option<"enableTierSpill", "enable-tier-spill", "bool", /*default=*/"false",
           "When workspace exceeds sramCapacity, split buffers into %sram_workspace + %ddr_workspace">,
    Option<"strategy", "strategy", "std::string", /*default=*/"\"greedy_size\"",
           "Offset assignment strategy: greedy_size (interval reuse, default) or bump (no reuse baseline)">,
    Option<"symUpperBounds", "sym-upper-bounds", "std::string", /*default=*/"\"\"",
           "Optional comma-separated symbolic dim upper bounds (e.g. seq_len=64,batch=4) overriding L0 aether.assume">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect"
  ];
}


def AetherDMAStaging : Pass<"aether-dma-staging", "mlir::func::FuncOp"> {
  let summary = "Hardware-agnostic on-chip DMA tile staging & Ping-Pong double-buffer cost analysis";
  let description = [{
    Inspects tiled `linalg.matmul` / `linalg.batch_matmul` inside `scf.for` loops,
    computes exact per-tile and total DMA traffic, arithmetic intensity, and
    Ping-Pong double-buffer DMA hiding ratio against `TargetProfile`, and
    optionally materializes contiguous on-chip local staging copies
    (`memref.alloc` + `memref.copy`) as the canonical anchor for NPU async DMA.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name">,
    Option<"targetJson", "target-json", "std::string", /*default=*/"\"\"",
           "Path to external JSON TargetProfile specification">,
    Option<"materializeCopies", "materialize-copies", "bool", /*default=*/"true",
           "Insert explicit contiguous local tile staging memref.alloc + memref.copy around tiled matmuls">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}


def AetherEmitNPUCmdStream : Pass<"aether-emit-npu-cmdstream", "mlir::func::FuncOp"> {
  let summary = "Hardware-agnostic NPU Command Stream codegen skeleton (DMA_LOAD_2D / GEMM_TILE / VPU_OP / DMA_STORE_2D + Sync Events)";
  let description = [{
    Lowers bufferized, tiled, and memory-planned MLIR functions into a canonical,
    hardware-agnostic NPU Command Stream (JSON + MLIR summary attributes) targeting
    independent asynchronous hardware engines (`DMA`, `CUBE`, `VPU`) derived from
    `TargetProfile`. Emits explicit Ping-Pong double-buffered SRAM slot assignments
    (`slot = 0/1`) and producer-consumer event synchronization (`wait_events`,
    `signal_event`, `SYNC_BARRIER`) for cycle-accurate co-design simulation and
    Chrome Tracing / Perfetto visualization.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "TargetProfile preset name (default: generic-npu-sram256k)">,
    Option<"targetJson", "target-json", "std::string", /*default=*/"\"\"",
           "Path to external JSON TargetProfile specification">,
    Option<"outputJson", "output-json", "std::string", /*default=*/"\"\"",
           "Optional filesystem path to write the emitted NPU Command Stream JSON">,
    Option<"enablePingPong", "enable-pingpong", "bool", /*default=*/"true",
           "Enable 2-slot Ping-Pong SRAM double buffering (async DMA prefetch overlapped with CUBE compute)">,
    Option<"maxUnrolledTiles", "max-unrolled-tiles", "int64_t", /*default=*/"4096",
           "Maximum per-contraction tiles unrolled verbatim before folding with repeat_count">,
    Option<"numCores", "num-cores", "int64_t", /*default=*/"1",
           "Number of NPU cores in the cluster (1=single-core, 2/4/8=multi-core TP/EP sharded cluster)">,
    Option<"nocBandwidthGBs", "noc-bw-gbs", "double", /*default=*/"256.0",
           "On-chip NoC bisection link bandwidth in GB/s for collective communication">,
    Option<"nocLatencyCycles", "noc-latency-cycles", "int64_t", /*default=*/"40",
           "Per-hop on-chip NoC collective startup latency in cycles">,
    Option<"nocTopology", "noc-topology", "std::string", /*default=*/"\"ring\"",
           "NoC collective topology: ring or tree">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}


def AetherOutlineMicrokernel : Pass<"aether-outline-rvv-microkernel", "mlir::ModuleOp"> {
  let summary = "Outline bufferized FP32 linalg.matmul / contraction ops into external handwritten RVV 1.0 UKernel calls";
  let description = [{
    Commercial UKernel outlining pass (analogous to IREE UKernel / TVM TensorIR microkernel):
    matches bufferized rank-2 row-major FP32 `linalg.matmul` and 2D contraction
    `linalg.generic` ops (both untiled identity memrefs and L1-tiled strided subviews),
    casts operands to canonical strided rank-2 memrefs, and lowers them into
    `func.call @aether_ukernel_gemm_f32` backed by handwritten RVV 1.0 intrinsics
    (`midend-riscv/runtime/rvv_microkernel.c`) via MLIR's `llvm.emit_c_interface` ABI.
  }];
  let options = [
    Option<"symbolName", "symbol", "std::string", /*default=*/"\"aether_ukernel_gemm_f32\"",
           "External UKernel C-interface function symbol name">,
    Option<"minElems", "min-elems", "int64_t", /*default=*/"0",
           "Optional minimum M*N*K static volume to outline (0 = outline all eligible rank-2 FP32 matmuls)">
  ];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

#endif // AETHER_CONVERSION_PASSES_TD
