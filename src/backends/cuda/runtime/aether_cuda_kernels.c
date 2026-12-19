//===----------------------------------------------------------------------===//
// AetherCompiler Pluggable CUDA Backend — 49-Kernel NVPTX64 PTX 8.5 Aggregator
//
// Zero-`nvcc` standalone NVPTX64 C kernel suite compiled directly by LLVM-19
// `clang-19 --target=nvptx64-nvidia-cuda -march=sm_89 -O3 -S`.
// Modularized by compute domain under `src/backends/cuda/runtime/kernels/`:
//   1. ptx_common.h            — PTX 8.5 inline asm primitives & type helpers
//   2. gemm_mma.c.inc          — TF32/BF16/FP8 MMA, Split-K & FP32 GEMM (9)
//   3. gemv_fp8.c.inc          — 128B warp-coalesced FP8/BF16/FP32 GEMV (5)
//   4. attention_kv.c.inc      — FlashAttention & FP32/BF16 Paged KV (9)
//   5. elementwise_norm.c.inc  — RMSNorm, SwiGLU, RoPE, Embed, Cast (13)
//===----------------------------------------------------------------------===//

#include "kernels/ptx_common.h"
#include "kernels/gemm_mma.c.inc"
#include "kernels/gemm_bf16_mma.c.inc"
#include "kernels/gemm_fp8_mma_v2.c.inc"
#include "kernels/gemv_fp8.c.inc"
#include "kernels/attention_kv.c.inc"
#include "kernels/elementwise_norm.c.inc"
#include "kernels/moe_grouped.c.inc"
