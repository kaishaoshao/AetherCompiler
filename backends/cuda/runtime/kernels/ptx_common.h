// AetherCompiler NVPTX64 Common PTX 8.5 Intrinsics & Helpers (Auto-Modularized Route I)
#pragma once

//===----------------------------------------------------------------------===//
// AetherCompiler NVIDIA GPU Device Kernels v2 (LLVM-19 NVPTX64 -> PTX 8.5)
//
// 零 CUDA Toolkit / 零 `nvcc`！由 LLVM-19 直接离线编译为 PTX 8.5，
// 由目标机器 NVIDIA Driver (`libcuda.so.1`) 实时 JIT 为原生 Blackwell `sm_120` SASS：
//   1. `aether_ptx_gemm_tf32_mma`     : 原生 NVIDIA Tensor Core `mma.sync.aligned.m16n8k8` (TF32)
//   2. `aether_ptx_gemm_f32`          : 4x4 寄存器分块 64x64 CTA 高算术强度 IEEE-754 FP32 GEMM
//   3. `aether_ptx_fp8_e4m3_gemm_b128`: 4x4 寄存器分块零物化 FP8 E4M3FN Block-128 GEMM
//   4. `aether_ptx_rmsnorm_f32`       : Warp-Shuffle (`shfl.sync.bfly.b32`) GPU RMSNorm
//   5. `aether_ptx_silu_f32` / `aether_ptx_swiglu_f32`: GPU 融合激活与 SwiGLU
//   6. `aether_ptx_softmax_f32`       : Warp-Shuffle 2-Pass GPU Softmax
//   7. `aether_ptx_flash_attention_f32`: 共享内存 Online-Softmax GPU FlashAttention (Br=32, Bc=32)
//===----------------------------------------------------------------------===//

typedef long long i64;
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;
typedef float f32x2 __attribute__((ext_vector_type(2)));

static inline float ptx_ex2_f32(float x) {
  float r;
  __asm__("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static inline float ptx_exp_f32(float x) {
  // Clamp to avoid NaN/Inf in ex2.approx
  if (x < -88.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  return ptx_ex2_f32(x * 1.4426950408889634f);
}

static inline float ptx_rsqrt_f32(float x) {
  float y;
  __asm__("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  // 1 Newton-Raphson refinement step -> full IEEE-754 FP32 accuracy!
  return y * (1.5f - 0.5f * x * y * y);
}

static inline u32 ptx_f32_to_tf32_bits(float x) {
  u32 r;
  __asm__("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

static inline float ptx_shfl_bfly_f32(float val, int offset) {
  float res;
  __asm__ volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
          : "=f"(res) : "f"(val), "r"(offset));
  return res;
}

static inline float ptx_warp_reduce_sum(float v) {
  v += ptx_shfl_bfly_f32(v, 16);
  v += ptx_shfl_bfly_f32(v, 8);
  v += ptx_shfl_bfly_f32(v, 4);
  v += ptx_shfl_bfly_f32(v, 2);
  v += ptx_shfl_bfly_f32(v, 1);
  return v;
}

static inline float ptx_warp_reduce_max(float v) {
  float o;
  o = ptx_shfl_bfly_f32(v, 16); v = (o > v) ? o : v;
  o = ptx_shfl_bfly_f32(v, 8);  v = (o > v) ? o : v;
  o = ptx_shfl_bfly_f32(v, 4);  v = (o > v) ? o : v;
  o = ptx_shfl_bfly_f32(v, 2);  v = (o > v) ? o : v;
  o = ptx_shfl_bfly_f32(v, 1);  v = (o > v) ? o : v;
  return v;
}

// ============================================================================
// Kernel 2: 4x4 Register-Blocked Zero-Materialization FP8 E4M3FN Block-128 GEMM
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (16, 16, 1) -> 256 threads
// ============================================================================
static inline float ptx_decode_fp8_e4m3(u8 raw) {
  u32 u = (u32)raw;
  u32 sign = (u & 0x80u) << 24;
  u32 exp4 = (u >> 3) & 0x0Fu;
  u32 man3 = u & 0x07u;
  union { u32 u; float f; } out;
  if (exp4 == 0u) {
    out.f = (float)man3 * 0.001953125f;
    out.u |= sign;
  } else {
    out.u = sign | ((exp4 + 120u) << 23) | (man3 << 20);
  }
  return out.f;
}


// ============================================================================
// Route G (CUDA v4) Helpers: BF16 / FP8 E4M3FN / UE8M0 / 128-bit Vector Loads
// ============================================================================
typedef unsigned short u16;
typedef struct __attribute__((aligned(16))) { u32 x, y, z, w; } u32x4;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } f32x4;

static __inline__ __attribute__((always_inline)) void
ptx_fp8x4_to_f32x4(u32 w4, float *o0, float *o1, float *o2, float *o3) {
  float f0, f1, f2, f3;
  __asm__(
    "{ .reg .b16 b0, b1, s0, s1, s2, s3;\n\t"
    "  .reg .b32 h0, h1;\n\t"
    "  mov.b32 {b0, b1}, %4;\n\t"
    "  cvt.rn.f16x2.e4m3x2 h0, b0;\n\t"
    "  cvt.rn.f16x2.e4m3x2 h1, b1;\n\t"
    "  mov.b32 {s0, s1}, h0;\n\t"
    "  mov.b32 {s2, s3}, h1;\n\t"
    "  cvt.f32.f16 %0, s0;\n\t"
    "  cvt.f32.f16 %1, s1;\n\t"
    "  cvt.f32.f16 %2, s2;\n\t"
    "  cvt.f32.f16 %3, s3; }"
    : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
    : "r"(w4));
  *o0 = f0; *o1 = f1; *o2 = f2; *o3 = f3;
}

static __inline__ __attribute__((always_inline)) float
ptx_fp8x4_dot_f32x4(u32 w4, f32x4 a4) {
  float f0, f1, f2, f3;
  ptx_fp8x4_to_f32x4(w4, &f0, &f1, &f2, &f3);
  return a4.x * f0 + a4.y * f1 + a4.z * f2 + a4.w * f3;
}


static inline u16 ptx_f32_to_bf16(float x) {
  u16 r;
  __asm__("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

static inline float ptx_bf16_to_f32(u16 h) {
  u32 bits = ((u32)h) << 16;
  float f;
  __asm__("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
  return f;
}

static inline float ptx_ue8m0_to_f32(u8 e) {
  // IEEE/OCP MX UE8M0: pure power-of-two exponent 2^(e - 127), encoded directly into FP32 exp bits!
  u32 bits = ((u32)e) << 23;
  float f;
  __asm__("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
  return f;
}

static inline float ptx_fp8_e4m3_to_f32(u8 q) {
  u32 sign = ((u32)q >> 7) & 1u;
  u32 exp = ((u32)q >> 3) & 0xFu;
  u32 mant = (u32)q & 0x7u;
  u32 bits;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign << 31;
    } else {
      // Subnormal: mant * 2^-9
      float v = (float)mant * 0.001953125f;
      return sign ? -v : v;
    }
  } else {
    bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
  }
  float f;
  __asm__("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
  return f;
}

static inline u8 ptx_f32_to_fp8_e4m3_rn(float x) {
  // Fast hardware PTX 8.4+ FP8 E4M3FN conversion (sm_89 / sm_90 / sm_120)
  u16 packed;
  __asm__("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
  return (u8)(packed & 0xFFu);
}

static inline unsigned long long ptx_smem_addr(const void __attribute__((address_space(3))) *p) {
  return (unsigned long long)p;
}

// ============================================================================
// Kernel 32: Deterministic Split-K Reduction + Optional QKV/SwiGLU Epilogue
//            mode==0: C[M, N] = sum_{s=0..sk-1} Partial[s, M, N]

// ============================================================================
// Kernel 36: MLIR Ragged NeoX Half-Split RoPE (`aether.ragged_neox_rope`)
//            X, Y: [num_tokens, num_heads, head_dim] row-major FP32
//            positions: [num_tokens] i32 (`is_i64==0`) or i64 (`is_i64==1`)
//            Grid: (num_tokens, num_heads, 1), Block: (head_dim / 2, 1, 1)
// ============================================================================
static __inline__ __attribute__((always_inline)) float ptx_sin_f32(float x) {
  float r;
  __asm__("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __inline__ __attribute__((always_inline)) float ptx_cos_f32(float x) {
  float r;
  __asm__("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

static __inline__ __attribute__((always_inline)) float ptx_lg2_f32(float x) {
  float r;
  __asm__("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

typedef struct __attribute__((aligned(8))) { u32 x, y; } u32x2;

static __inline__ __attribute__((always_inline)) u32
ptx_f32x4_to_fp8x4(f32x4 v) {
  u16 lo, hi;
  __asm__("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
  __asm__("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
  return (u32)lo | (((u32)hi) << 16);
}

static __inline__ __attribute__((always_inline)) f32x4
ptx_bf16x4_to_f32x4(u32x2 b4) {
  f32x4 out;
  u32 u0 = (b4.x & 0xFFFFu) << 16;
  u32 u1 = (b4.x & 0xFFFF0000u);
  u32 u2 = (b4.y & 0xFFFFu) << 16;
  u32 u3 = (b4.y & 0xFFFF0000u);
  __asm__("mov.b32 %0, %1;" : "=f"(out.x) : "r"(u0));
  __asm__("mov.b32 %0, %1;" : "=f"(out.y) : "r"(u1));
  __asm__("mov.b32 %0, %1;" : "=f"(out.z) : "r"(u2));
  __asm__("mov.b32 %0, %1;" : "=f"(out.w) : "r"(u3));
  return out;
}

static __inline__ __attribute__((always_inline)) u16
ptx_f32x2_to_fp8x2(float a, float b) {
  u16 r;
  __asm__("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
