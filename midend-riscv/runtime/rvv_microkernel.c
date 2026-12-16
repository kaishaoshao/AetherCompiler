//===----------------------------------------------------------------------===//
// AetherCompiler Handwritten RVV 1.0 Microkernels (`rvv_microkernel.c`)
//
// 教程级商业手写 RISC-V Vector 1.0（RVV 1.0）微核：
//   1. `aether_rvv_gemm_f32_mr4`:
//      Mr=4 x Nr=2*VL (LMUL=m2, 16 个 FP32 通道 @ VLEN=256) 寄存器驻留微核。
//      将 4 行累加器 c0..c3 锁在 8 个向量寄存器中贯穿整个 K 归约循环（零 C 写回），
//      每次从 L1 仅加载 1 条 B[k, n..n+vl] 向量，通过 4 条 `vfmacc.vf` 广播复用到
//      4 行 A[m+0..3, k] —— 将 B 的访存带宽复用率提升 4x，且采用 VLA `vsetvli`
//      自动适配 VLEN=128/256/512/1024 无需重编译！
//   2. `aether_rvv_fp8_e4m3_gemv_block128`:
//      零中间物化在线 FP8 E4M3FN（128x128 块量化）RVV 1.0 向量解码 + FMA 微核：
//      单条 `vle8.v` 一次读入 2*VL 个 FP8 字节，在向量寄存器内并行完成常规数+次正规数
//      无分支位级解码（零标量循环、零 [K,N] FP32 内存分配），直接送入 `vfmacc.vf`！
//===----------------------------------------------------------------------===//

#include <stddef.h>
#include <stdint.h>

#if defined(__riscv_vector)
#include <riscv_vector.h>

/// Handwritten RVV 1.0 Register-Blocked GEMM Microkernel:
///   C[M, N] = A[M, K] * B[K, N]  (row-major, FP32, VLA LMUL=m2)
void aether_rvv_gemm_f32_mr4(const float *__restrict__ A,
                             const float *__restrict__ B,
                             float *__restrict__ C,
                             int64_t M, int64_t N, int64_t K) {
  int64_t m = 0;
  // 主微核：每次并行计算 4 行 (m..m+3) x vl 列 (Nr = 2 * VLEN/32)
  for (; m + 4 <= M; m += 4) {
    for (int64_t n = 0; n < N; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));

      // 4 个 LMUL=m2 累加器常驻 8 个 RVV 物理寄存器，整个 K 循环内零访存 C！
      vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      vfloat32m2_t c1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      vfloat32m2_t c2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      vfloat32m2_t c3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

      const float *a0 = A + (m + 0) * K;
      const float *a1 = A + (m + 1) * K;
      const float *a2 = A + (m + 2) * K;
      const float *a3 = A + (m + 3) * K;
      const float *bp = B + n;

      for (int64_t k = 0; k < K; ++k) {
        // 仅加载 1 次连续 stride-1 向量 B[k, n..n+vl)，复用 4 次 FMA！
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);
        c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], vb, vl);
        c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], vb, vl);
        c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], vb, vl);
        bp += N;
      }

      // K 循环结束后一次性写回 C[m+0..3, n..n+vl)
      __riscv_vse32_v_f32m2(C + (m + 0) * N + n, c0, vl);
      __riscv_vse32_v_f32m2(C + (m + 1) * N + n, c1, vl);
      __riscv_vse32_v_f32m2(C + (m + 2) * N + n, c2, vl);
      __riscv_vse32_v_f32m2(C + (m + 3) * N + n, c3, vl);
      n += (int64_t)vl;
    }
  }

  // 尾部行清理（M % 4 != 0，依然全向量化，零标量降级）
  for (; m < M; ++m) {
    for (int64_t n = 0; n < N; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));
      vfloat32m2_t c0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      const float *a0 = A + m * K;
      const float *bp = B + n;
      for (int64_t k = 0; k < K; ++k) {
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);
        bp += N;
      }
      __riscv_vse32_v_f32m2(C + m * N + n, c0, vl);
      n += (int64_t)vl;
    }
  }
}

/// Vectorized branchless bit-exact FP8 E4M3FN -> FP32 decode in RVV 1.0 registers:
///   Decodes `vl` bytes simultaneously (both normal and subnormal values, zero LUT!).
static inline vfloat32m2_t rvv_decode_fp8_e4m3_f32m2(vuint8mf2_t raw8, size_t vl) {
  vuint32m2_t u = __riscv_vzext_vf4_u32m2(raw8, vl);
  vuint32m2_t sign = __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(u, 0x80u, vl), 24, vl);
  vuint32m2_t exp4 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 3, vl), 0x0Fu, vl);
  vuint32m2_t man3 = __riscv_vand_vx_u32m2(u, 0x07u, vl);

  // Normal path: f32_bits = sign | ((exp4 + 120) << 23) | (man3 << 20)
  vuint32m2_t norm_exp = __riscv_vsll_vx_u32m2(__riscv_vadd_vx_u32m2(exp4, 120u, vl), 23, vl);
  vuint32m2_t norm_man = __riscv_vsll_vx_u32m2(man3, 20, vl);
  vuint32m2_t norm_bits = __riscv_vor_vv_u32m2(sign, __riscv_vor_vv_u32m2(norm_exp, norm_man, vl), vl);
  vfloat32m2_t norm_f = __riscv_vreinterpret_v_u32m2_f32m2(norm_bits);

  // Subnormal path (exp4 == 0): (-1)^sign * man3 * 2^-9
  vfloat32m2_t man_f = __riscv_vfcvt_f_xu_v_f32m2(man3, vl);
  vfloat32m2_t sub_abs = __riscv_vfmul_vf_f32m2(man_f, 0.001953125f /* 2^-9 */, vl);
  vuint32m2_t sub_bits = __riscv_vor_vv_u32m2(sign, __riscv_vreinterpret_v_f32m2_u32m2(sub_abs), vl);
  vfloat32m2_t sub_f = __riscv_vreinterpret_v_u32m2_f32m2(sub_bits);

  vbool16_t is_sub = __riscv_vmseq_vx_u32m2_b16(exp4, 0u, vl);
  return __riscv_vmerge_vvm_f32m2(norm_f, sub_f, is_sub, vl);
}

/// Handwritten RVV 1.0 Zero-Materialization Fused FP8 E4M3FN Block-128 GEMV:
///   y[N] = x[K] * dequant(QW[K, N], scales[K/128, N/128])
void aether_rvv_fp8_e4m3_gemv_block128(const float *__restrict__ x,
                                       const uint8_t *__restrict__ qw,
                                       const float *__restrict__ scales,
                                       float *__restrict__ y,
                                       int64_t K, int64_t N) {
  int64_t n_blocks = (N + 127) / 128;
  for (int64_t n0 = 0; n0 < N; n0 += 128) {
    int64_t n_end = (n0 + 128 < N) ? (n0 + 128) : N;
    int64_t nb = n0 / 128;
    for (int64_t n = n0; n < n_end; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(n_end - n));
      vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      for (int64_t k0 = 0; k0 < K; k0 += 128) {
        int64_t k_end = (k0 + 128 < K) ? (k0 + 128) : K;
        float sc = scales[(k0 / 128) * n_blocks + nb];
        for (int64_t k = k0; k < k_end; ++k) {
          float xs = x[k] * sc;
          vuint8mf2_t raw8 = __riscv_vle8_v_u8mf2(qw + k * N + n, vl);
          vfloat32m2_t wf = rvv_decode_fp8_e4m3_f32m2(raw8, vl);
          acc = __riscv_vfmacc_vf_f32m2(acc, xs, wf, vl);
        }
      }
      __riscv_vse32_v_f32m2(y + n, acc, vl);
      n += (int64_t)vl;
    }
  }
}
#endif // __riscv_vector


//===----------------------------------------------------------------------===//
// MLIR UKernel Outlining Bridge (`--aether-outline-rvv-microkernel`)
//
// 兼容任意行主序 stride（含顶层连续 memref 与 L1 分块 `memref.subview`），
// 执行标准 MLIR `linalg.matmul` 语义 `C += A * B`：
//   - 当目标为 `-march=rv64gcv` 时自动调度手写 RVV 1.0 `Mr=4 x Nr=2*VL` 微核；
//   - 当目标为 `-march=rv64gc` 时自动回退至 `Mr=4 x Nr=4` 标量寄存器分块微核。
//===----------------------------------------------------------------------===//

typedef struct {
  float *allocated;
  float *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} AetherMemRef2DF32;

#if defined(__riscv_vector)
void aether_rvv_gemm_f32_mr4_strided_acc(const float *__restrict__ A, int64_t lda,
                                         const float *__restrict__ B, int64_t ldb,
                                         float *__restrict__ C, int64_t ldc,
                                         int64_t M, int64_t N, int64_t K) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) {
    for (int64_t n = 0; n < N; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));
      vfloat32m2_t c0 = __riscv_vle32_v_f32m2(C + (m + 0) * ldc + n, vl);
      vfloat32m2_t c1 = __riscv_vle32_v_f32m2(C + (m + 1) * ldc + n, vl);
      vfloat32m2_t c2 = __riscv_vle32_v_f32m2(C + (m + 2) * ldc + n, vl);
      vfloat32m2_t c3 = __riscv_vle32_v_f32m2(C + (m + 3) * ldc + n, vl);

      const float *a0 = A + (m + 0) * lda;
      const float *a1 = A + (m + 1) * lda;
      const float *a2 = A + (m + 2) * lda;
      const float *a3 = A + (m + 3) * lda;
      const float *bp = B + n;

      for (int64_t k = 0; k < K; ++k) {
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);
        c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], vb, vl);
        c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], vb, vl);
        c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], vb, vl);
        bp += ldb;
      }

      __riscv_vse32_v_f32m2(C + (m + 0) * ldc + n, c0, vl);
      __riscv_vse32_v_f32m2(C + (m + 1) * ldc + n, c1, vl);
      __riscv_vse32_v_f32m2(C + (m + 2) * ldc + n, c2, vl);
      __riscv_vse32_v_f32m2(C + (m + 3) * ldc + n, c3, vl);
      n += (int64_t)vl;
    }
  }
  for (; m < M; ++m) {
    for (int64_t n = 0; n < N; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));
      vfloat32m2_t c0 = __riscv_vle32_v_f32m2(C + m * ldc + n, vl);
      const float *a0 = A + m * lda;
      const float *bp = B + n;
      for (int64_t k = 0; k < K; ++k) {
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);
        bp += ldb;
      }
      __riscv_vse32_v_f32m2(C + m * ldc + n, c0, vl);
      n += (int64_t)vl;
    }
  }
}
#else
static void aether_rv64gc_gemm_f32_mr4x4_strided_acc(const float *__restrict__ A, int64_t lda,
                                                     const float *__restrict__ B, int64_t ldb,
                                                     float *__restrict__ C, int64_t ldc,
                                                     int64_t M, int64_t N, int64_t K) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) {
    const float *a0 = A + (m + 0) * lda;
    const float *a1 = A + (m + 1) * lda;
    const float *a2 = A + (m + 2) * lda;
    const float *a3 = A + (m + 3) * lda;
    int64_t n = 0;
    for (; n + 4 <= N; n += 4) {
      float c00 = C[(m+0)*ldc+n+0], c01 = C[(m+0)*ldc+n+1], c02 = C[(m+0)*ldc+n+2], c03 = C[(m+0)*ldc+n+3];
      float c10 = C[(m+1)*ldc+n+0], c11 = C[(m+1)*ldc+n+1], c12 = C[(m+1)*ldc+n+2], c13 = C[(m+1)*ldc+n+3];
      float c20 = C[(m+2)*ldc+n+0], c21 = C[(m+2)*ldc+n+1], c22 = C[(m+2)*ldc+n+2], c23 = C[(m+2)*ldc+n+3];
      float c30 = C[(m+3)*ldc+n+0], c31 = C[(m+3)*ldc+n+1], c32 = C[(m+3)*ldc+n+2], c33 = C[(m+3)*ldc+n+3];
      const float *bp = B + n;
      for (int64_t k = 0; k < K; ++k) {
        float b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
        float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
        c00 += x0*b0; c01 += x0*b1; c02 += x0*b2; c03 += x0*b3;
        c10 += x1*b0; c11 += x1*b1; c12 += x1*b2; c13 += x1*b3;
        c20 += x2*b0; c21 += x2*b1; c22 += x2*b2; c23 += x2*b3;
        c30 += x3*b0; c31 += x3*b1; c32 += x3*b2; c33 += x3*b3;
        bp += ldb;
      }
      C[(m+0)*ldc+n+0] = c00; C[(m+0)*ldc+n+1] = c01; C[(m+0)*ldc+n+2] = c02; C[(m+0)*ldc+n+3] = c03;
      C[(m+1)*ldc+n+0] = c10; C[(m+1)*ldc+n+1] = c11; C[(m+1)*ldc+n+2] = c12; C[(m+1)*ldc+n+3] = c13;
      C[(m+2)*ldc+n+0] = c20; C[(m+2)*ldc+n+1] = c21; C[(m+2)*ldc+n+2] = c22; C[(m+2)*ldc+n+3] = c23;
      C[(m+3)*ldc+n+0] = c30; C[(m+3)*ldc+n+1] = c31; C[(m+3)*ldc+n+2] = c32; C[(m+3)*ldc+n+3] = c33;
    }
    for (; n < N; ++n) {
      for (int64_t dm = 0; dm < 4; ++dm) {
        float acc = C[(m + dm) * ldc + n];
        const float *ap = A + (m + dm) * lda;
        for (int64_t k = 0; k < K; ++k) acc += ap[k] * B[k * ldb + n];
        C[(m + dm) * ldc + n] = acc;
      }
    }
  }
  for (; m < M; ++m) {
    const float *ap = A + m * lda;
    for (int64_t n = 0; n < N; ++n) {
      float acc = C[m * ldc + n];
      for (int64_t k = 0; k < K; ++k) acc += ap[k] * B[k * ldb + n];
      C[m * ldc + n] = acc;
    }
  }
}
#endif

void _mlir_ciface_aether_ukernel_gemm_f32(const AetherMemRef2DF32 *A,
                                          const AetherMemRef2DF32 *B,
                                          const AetherMemRef2DF32 *C) {
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = B->sizes[1];
  int64_t lda = A->strides[0], ldb = B->strides[0], ldc = C->strides[0];
#if defined(__riscv_vector)
  aether_rvv_gemm_f32_mr4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#else
  aether_rv64gc_gemm_f32_mr4x4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#endif
}
