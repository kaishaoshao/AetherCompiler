//===----------------------------------------------------------------------===//
// AetherCompiler Pluggable CUDA Backend — Pure MLIR Compiler Driver Runtime
//
// Strictly contains ONLY what compiler-compiled `.so` and standalone ELF
// binaries need (ZERO legacy Route G/G+ handwritten LLM benchmark harness!).
// Modularized under `src/backends/cuda/runtime/`:
//   1. cuda_driver_core.c.inc         — libcuda dlopen, PTX loader, pools, Graphs
//   2. cuda_mlir_ops.c.inc            — MLIR C-interface GPU ops & memrefCopy
//   3. cuda_mlir_fused_fp8_ops.c.inc  — Horizontal FP8 QKV/MLP, 3D Norm, Embed, RoPE
//
// Legacy Route G/G+ microbenchmark & handwritten LLM harness lives separately
// in `benchmarks/cuda/aether_cuda_llm_bench_rt.c`.
//===----------------------------------------------------------------------===//

#include "cuda_driver_core.c.inc"
#include "cuda_mlir_ops.c.inc"
#include "cuda_mlir_fused_fp8_ops.c.inc"
#include "cuda_auto_codegen_rt.c.inc"
