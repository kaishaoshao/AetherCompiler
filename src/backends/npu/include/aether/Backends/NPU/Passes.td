#ifndef AETHER_BACKENDS_NPU_PASSES_TD
#define AETHER_BACKENDS_NPU_PASSES_TD

include "mlir/Pass/PassBase.td"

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

#endif // AETHER_BACKENDS_NPU_PASSES_TD
