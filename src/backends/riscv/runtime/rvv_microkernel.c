//===----------------------------------------------------------------------===//
// AetherCompiler Handwritten RVV 1.0 Microkernels + Persistent `clone()` Pool
//
// 教程级商业手写 RISC-V Vector 1.0（RVV 1.0）微核库（零 glibc / 零 libpthread）：
//   1. FP32 寄存器分块微核（`Mr=4 x Nr=2*VL`, `LMUL=m2`）：
//      4 行累加器锁在 8 个 RVV 向量寄存器贯穿整个 K 循环，单次 `vle32.v` 配合
//      4× `vfmacc.vf` 广播复用，VLA `vsetvli` 自动适配 VLEN=128/256/512/1024。
//   2. FP8 E4M3FN Block-128 零物化微核（`aether_rvv_fp8_e4m3_gemm_b128`）：
//      单条 `vle8.v` 读取 FP8 字节，在向量寄存器内完成正常数+次正规数无分支位级解码
//      并直接 `vfmacc.vf` 累加：M==1 走零开销解码 GEMV，M>=4 走 4 行广播复用（FP8 解码
//      次数减少 4x！）。
//   3. 裸机常驻 `clone()` 多核线程池（`AETHER_RV_THREADS=1|2|4`）：
//      首次多核调用时按需拉起最多 3 个 `CLONE_THREAD` 工作线程，之后每次 GEMM/GEMV
//      通过原子 epoch 零 syscall 唤醒并按 M 行或 128 列块切分并行执行！
//===----------------------------------------------------------------------===//

#include <stddef.h>
#include <stdint.h>

// Weak default so standalone unit tests linking rvv_microkernel.c without
// riscv_freestanding_rt.c default cleanly to 1 thread.
__attribute__((weak)) int aether_rv_get_num_threads(void) { return 1; }

#if defined(__riscv_vector)
#include <riscv_vector.h>

/// Handwritten RVV 1.0 Register-Blocked GEMM Microkernel:
///   C[M, N] = A[M, K] * B[K, N]  (row-major, FP32, VLA LMUL=m2)
void aether_rvv_gemm_f32_mr4(const float *__restrict__ A,
                             const float *__restrict__ B,
                             float *__restrict__ C,
                             int64_t M, int64_t N, int64_t K) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) {
    for (int64_t n = 0; n < N; ) {
      size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));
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
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);
        c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);
        c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], vb, vl);
        c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], vb, vl);
        c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], vb, vl);
        bp += N;
      }

      __riscv_vse32_v_f32m2(C + (m + 0) * N + n, c0, vl);
      __riscv_vse32_v_f32m2(C + (m + 1) * N + n, c1, vl);
      __riscv_vse32_v_f32m2(C + (m + 2) * N + n, c2, vl);
      __riscv_vse32_v_f32m2(C + (m + 3) * N + n, c3, vl);
      n += (int64_t)vl;
    }
  }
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
  vfloat32m2_t norm_f = __riscv_vreinterpret_v_u32m2_f32m2(
      __riscv_vor_vv_u32m2(sign, __riscv_vor_vv_u32m2(norm_exp, norm_man, vl), vl));

  // Subnormal path (exp4 == 0): (-1)^s * man3 * 2^-9
  vfloat32m2_t sub_mag = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(man3, vl), 0.001953125f, vl);
  vuint32m2_t sub_bits = __riscv_vor_vv_u32m2(sign, __riscv_vreinterpret_v_f32m2_u32m2(sub_mag), vl);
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
// Persistent Freestanding RISC-V Linux `clone()` Multi-Core Thread Pool (1..4T)
// Zero glibc / zero libpthread / zero per-GEMM clone() overhead!
//===----------------------------------------------------------------------===//
#if defined(__riscv)

#define AETHER_MAX_UK_THREADS 4

typedef void (*AetherUKSliceFn)(int tid, int nthreads, void *ctx);

typedef struct {
  AetherUKSliceFn fn;
  void *ctx;
  int nthreads;
  volatile uint64_t epoch;
  volatile uint64_t worker_done[AETHER_MAX_UK_THREADS];
  int spawned_workers;
} AetherUKPool;

static AetherUKPool g_uk_pool;
static uint8_t g_uk_stacks[AETHER_MAX_UK_THREADS - 1][32768] __attribute__((aligned(16)));
static int g_uk_worker_ids[AETHER_MAX_UK_THREADS - 1] = {1, 2, 3};

static inline void uk_sched_yield(void) {
  register long r7 __asm__("a7") = 124; // SYS_sched_yield
  register long r0 __asm__("a0") = 0;
  __asm__ volatile("ecall" : "+r"(r0) : "r"(r7) : "memory");
}

static void uk_pool_worker_loop(void *varg) {
  int tid = *(int *)varg;
  uint64_t seen = 0;
  for (;;) {
    uint64_t ep = __atomic_load_n(&g_uk_pool.epoch, __ATOMIC_ACQUIRE);
    if (ep == seen) {
      for (int spin = 0; spin < 1024; ++spin) {
        ep = __atomic_load_n(&g_uk_pool.epoch, __ATOMIC_ACQUIRE);
        if (ep != seen) break;
        __asm__ volatile("" ::: "memory");
      }
      if (ep == seen) {
        uk_sched_yield();
        continue;
      }
    }
    seen = ep;
    int nt = g_uk_pool.nthreads;
    if (tid < nt && g_uk_pool.fn) {
      g_uk_pool.fn(tid, nt, g_uk_pool.ctx);
    }
    __atomic_store_n(&g_uk_pool.worker_done[tid], seen, __ATOMIC_RELEASE);
  }
}

__attribute__((naked))
static long uk_rv_clone_call(long flags, void *child_sp, void (*fn)(void *), void *arg) {
  __asm__ volatile(
      "addi a1, a1, -16\n"
      "sd a2, 0(a1)\n"
      "sd a3, 8(a1)\n"
      "li a2, 0\n"
      "li a3, 0\n"
      "li a4, 0\n"
      "li a7, 220\n"
      "ecall\n"
      "bnez a0, 1f\n"
      "ld t0, 0(sp)\n"
      "ld a0, 8(sp)\n"
      "addi sp, sp, 16\n"
      "jr t0\n"
      "1:\n"
      "ret\n"
  );
}

static void uk_pool_ensure_workers(int want_workers) {
  if (want_workers > AETHER_MAX_UK_THREADS - 1) want_workers = AETHER_MAX_UK_THREADS - 1;
  while (g_uk_pool.spawned_workers < want_workers) {
    int idx = g_uk_pool.spawned_workers; // 0 -> tid 1, 1 -> tid 2, 2 -> tid 3
    int tid = idx + 1;
    g_uk_pool.worker_done[tid] = g_uk_pool.epoch;
    void *top = (void *)(((uintptr_t)(g_uk_stacks[idx] + sizeof(g_uk_stacks[idx]))) & ~(uintptr_t)15u);
    // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM
    uk_rv_clone_call(0x00050f00L, top, uk_pool_worker_loop, &g_uk_worker_ids[idx]);
    g_uk_pool.spawned_workers++;
  }
}

static void uk_pool_run(int nthreads, AetherUKSliceFn fn, void *ctx) {
  if (nthreads <= 1) {
    fn(0, 1, ctx);
    return;
  }
  if (nthreads > AETHER_MAX_UK_THREADS) nthreads = AETHER_MAX_UK_THREADS;
  uk_pool_ensure_workers(nthreads - 1);

  g_uk_pool.fn = fn;
  g_uk_pool.ctx = ctx;
  g_uk_pool.nthreads = nthreads;
  uint64_t next_ep = g_uk_pool.epoch + 1;
  __atomic_store_n(&g_uk_pool.epoch, next_ep, __ATOMIC_RELEASE);

  // Main thread executes slice 0
  fn(0, nthreads, ctx);

  // Wait for active worker slices 1..nthreads-1
  for (int t = 1; t < nthreads; ++t) {
    int spins = 0;
    while (__atomic_load_n(&g_uk_pool.worker_done[t], __ATOMIC_ACQUIRE) < next_ep) {
      if (++spins > 1024) {
        uk_sched_yield();
        spins = 0;
      } else {
        __asm__ volatile("" ::: "memory");
      }
    }
  }
}

#else
static void uk_pool_run(int nthreads, void (*fn)(int, int, void *), void *ctx) {
  (void)nthreads;
  fn(0, 1, ctx);
}
#endif

//===----------------------------------------------------------------------===//
// MLIR UKernel Outlining Bridges (`--aether-outline-rvv-microkernel`)
//===----------------------------------------------------------------------===//

typedef struct {
  float *allocated;
  float *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} AetherMemRef2DF32;

typedef struct {
  int8_t *allocated;
  int8_t *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} AetherMemRef2DI8;

// --- 1. FP32 Strided Accumulating Microkernel (`C += A * B`) ---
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

typedef struct {
  const float *A;
  const float *B;
  float *C;
  int64_t lda, ldb, ldc;
  int64_t M, N, K;
  int split_n;
} Fp32GemmJob;

static void fp32_gemm_slice(int tid, int nt, void *vctx) {
  const Fp32GemmJob *j = (const Fp32GemmJob *)vctx;
  if (!j->split_n) {
    int64_t m_blocks = (j->M + 3) / 4;
    int64_t b0 = (m_blocks * tid) / nt;
    int64_t b1 = (m_blocks * (tid + 1)) / nt;
    int64_t m0 = b0 * 4;
    int64_t m1 = b1 * 4;
    if (m1 > j->M) m1 = j->M;
    if (m0 >= m1) return;
#if defined(__riscv_vector)
    aether_rvv_gemm_f32_mr4_strided_acc(
        j->A + m0 * j->lda, j->lda, j->B, j->ldb, j->C + m0 * j->ldc, j->ldc, m1 - m0, j->N, j->K);
#else
    aether_rv64gc_gemm_f32_mr4x4_strided_acc(
        j->A + m0 * j->lda, j->lda, j->B, j->ldb, j->C + m0 * j->ldc, j->ldc, m1 - m0, j->N, j->K);
#endif
  } else {
    int64_t n_blocks = (j->N + 15) / 16;
    int64_t b0 = (n_blocks * tid) / nt;
    int64_t b1 = (n_blocks * (tid + 1)) / nt;
    int64_t n0 = b0 * 16;
    int64_t n1 = b1 * 16;
    if (n1 > j->N) n1 = j->N;
    if (n0 >= n1) return;
#if defined(__riscv_vector)
    aether_rvv_gemm_f32_mr4_strided_acc(
        j->A, j->lda, j->B + n0, j->ldb, j->C + n0, j->ldc, j->M, n1 - n0, j->K);
#else
    aether_rv64gc_gemm_f32_mr4x4_strided_acc(
        j->A, j->lda, j->B + n0, j->ldb, j->C + n0, j->ldc, j->M, n1 - n0, j->K);
#endif
  }
}

void _mlir_ciface_aether_ukernel_gemm_f32(const AetherMemRef2DF32 *A,
                                          const AetherMemRef2DF32 *B,
                                          const AetherMemRef2DF32 *C) {
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = B->sizes[1];
  int64_t lda = A->strides[0], ldb = B->strides[0], ldc = C->strides[0];
  int nt = aether_rv_get_num_threads();
  int64_t vol = M * N * K;

  if (nt > 1 && vol >= 1048576) {
    if (M >= 4 * nt) {
      Fp32GemmJob job = {a_ptr, b_ptr, c_ptr, lda, ldb, ldc, M, N, K, /*split_n=*/0};
      uk_pool_run(nt, fp32_gemm_slice, &job);
      return;
    }
    if (N >= 64 * nt) {
      Fp32GemmJob job = {a_ptr, b_ptr, c_ptr, lda, ldb, ldc, M, N, K, /*split_n=*/1};
      uk_pool_run(nt, fp32_gemm_slice, &job);
      return;
    }
  }
#if defined(__riscv_vector)
  aether_rvv_gemm_f32_mr4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#else
  aether_rv64gc_gemm_f32_mr4x4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#endif
}

// --- 2. FP8 E4M3FN Block-128 Zero-Materialization Strided Microkernel (`C += A * deq(QW, Sc)`) ---
static inline float scalar_decode_fp8_e4m3(uint8_t b) {
  uint32_t u = (uint32_t)b;
  uint32_t sign = (u & 0x80u) << 24;
  uint32_t exp4 = (u >> 3) & 0x0Fu;
  uint32_t man3 = u & 0x07u;
  union { uint32_t u; float f; } out;
  if (exp4 == 0u) {
    float mag = (float)man3 * 0.001953125f;
    out.f = mag;
    out.u |= sign;
  } else {
    out.u = sign | ((exp4 + 120u) << 23) | (man3 << 20);
  }
  return out.f;
}

static void fp8_e4m3_gemm_b128_strided_range(const float *__restrict__ A, int64_t lda,
                                             const uint8_t *__restrict__ QW, int64_t ldq,
                                             const float *__restrict__ Sc, int64_t ldsc,
                                             float *__restrict__ C, int64_t ldc,
                                             int64_t m_begin, int64_t m_end,
                                             int64_t n_begin, int64_t n_end,
                                             int64_t K) {
  // n_begin must be a multiple of 128 so each block maps cleanly to Sc[kb, nb]
#if defined(__riscv_vector)
  // Fast path for autoregressive decode GEMV (M_slice == 1): zero loop overhead!
  if (m_end - m_begin == 1) {
    const float *a0 = A + m_begin * lda;
    float *c0p = C + m_begin * ldc;
    for (int64_t n0 = n_begin; n0 < n_end; n0 += 128) {
      int64_t n_blk_end = (n0 + 128 < n_end) ? (n0 + 128) : n_end;
      int64_t nb = n0 / 128;
      for (int64_t n = n0; n < n_blk_end; ) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(n_blk_end - n));
        vfloat32m2_t acc = __riscv_vle32_v_f32m2(c0p + n, vl);
        for (int64_t k0 = 0; k0 < K; k0 += 128) {
          int64_t k_blk_end = (k0 + 128 < K) ? (k0 + 128) : K;
          float sc = Sc[(k0 / 128) * ldsc + nb];
          const uint8_t *qp = QW + k0 * ldq + n;
          for (int64_t k = k0; k < k_blk_end; ++k) {
            float xs = a0[k] * sc;
            vuint8mf2_t raw8 = __riscv_vle8_v_u8mf2(qp, vl);
            vfloat32m2_t wf = rvv_decode_fp8_e4m3_f32m2(raw8, vl);
            acc = __riscv_vfmacc_vf_f32m2(acc, xs, wf, vl);
            qp += ldq;
          }
        }
        __riscv_vse32_v_f32m2(c0p + n, acc, vl);
        n += (int64_t)vl;
      }
    }
    return;
  }

  // Prefill / Batched GEMM (Mr=4 x Nr=2*VL): decode each FP8 vector ONCE, reuse 4x across rows!
  int64_t m = m_begin;
  for (; m + 4 <= m_end; m += 4) {
    const float *a0 = A + (m + 0) * lda;
    const float *a1 = A + (m + 1) * lda;
    const float *a2 = A + (m + 2) * lda;
    const float *a3 = A + (m + 3) * lda;
    for (int64_t n0 = n_begin; n0 < n_end; n0 += 128) {
      int64_t n_blk_end = (n0 + 128 < n_end) ? (n0 + 128) : n_end;
      int64_t nb = n0 / 128;
      for (int64_t n = n0; n < n_blk_end; ) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(n_blk_end - n));
        vfloat32m2_t c0 = __riscv_vle32_v_f32m2(C + (m + 0) * ldc + n, vl);
        vfloat32m2_t c1 = __riscv_vle32_v_f32m2(C + (m + 1) * ldc + n, vl);
        vfloat32m2_t c2 = __riscv_vle32_v_f32m2(C + (m + 2) * ldc + n, vl);
        vfloat32m2_t c3 = __riscv_vle32_v_f32m2(C + (m + 3) * ldc + n, vl);
        for (int64_t k0 = 0; k0 < K; k0 += 128) {
          int64_t k_blk_end = (k0 + 128 < K) ? (k0 + 128) : K;
          float sc = Sc[(k0 / 128) * ldsc + nb];
          const uint8_t *qp = QW + k0 * ldq + n;
          for (int64_t k = k0; k < k_blk_end; ++k) {
            vuint8mf2_t raw8 = __riscv_vle8_v_u8mf2(qp, vl);
            vfloat32m2_t wf = rvv_decode_fp8_e4m3_f32m2(raw8, vl);
            c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k] * sc, wf, vl);
            c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k] * sc, wf, vl);
            c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k] * sc, wf, vl);
            c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k] * sc, wf, vl);
            qp += ldq;
          }
        }
        __riscv_vse32_v_f32m2(C + (m + 0) * ldc + n, c0, vl);
        __riscv_vse32_v_f32m2(C + (m + 1) * ldc + n, c1, vl);
        __riscv_vse32_v_f32m2(C + (m + 2) * ldc + n, c2, vl);
        __riscv_vse32_v_f32m2(C + (m + 3) * ldc + n, c3, vl);
        n += (int64_t)vl;
      }
    }
  }
  for (; m < m_end; ++m) {
    fp8_e4m3_gemm_b128_strided_range(A, lda, QW, ldq, Sc, ldsc, C, ldc, m, m + 1, n_begin, n_end, K);
  }
#else
  // RV64GC scalar fallback: 512B stack row decode shared across all rows in [m_begin, m_end)
  float wrow[128];
  for (int64_t k0 = 0; k0 < K; k0 += 128) {
    int64_t k_blk_end = (k0 + 128 < K) ? (k0 + 128) : K;
    int64_t kb = k0 / 128;
    for (int64_t n0 = n_begin; n0 < n_end; n0 += 128) {
      int64_t n_blk_end = (n0 + 128 < n_end) ? (n0 + 128) : n_end;
      int64_t nlen = n_blk_end - n0;
      float sc = Sc[kb * ldsc + (n0 / 128)];
      for (int64_t k = k0; k < k_blk_end; ++k) {
        const uint8_t *qp = QW + k * ldq + n0;
        for (int64_t j = 0; j < nlen; ++j)
          wrow[j] = scalar_decode_fp8_e4m3(qp[j]) * sc;
        for (int64_t m = m_begin; m < m_end; ++m) {
          float av = A[m * lda + k];
          float *cp = C + m * ldc + n0;
          for (int64_t j = 0; j < nlen; ++j)
            cp[j] += av * wrow[j];
        }
      }
    }
  }
#endif
}

typedef struct {
  const float *A;
  const uint8_t *QW;
  const float *Sc;
  float *C;
  int64_t lda, ldq, ldsc, ldc;
  int64_t M, N, K;
  int split_n;
} Fp8GemmJob;

static void fp8_gemm_slice(int tid, int nt, void *vctx) {
  const Fp8GemmJob *j = (const Fp8GemmJob *)vctx;
  if (!j->split_n) {
    int64_t m_blocks = (j->M + 3) / 4;
    int64_t m0 = ((m_blocks * tid) / nt) * 4;
    int64_t m1 = ((m_blocks * (tid + 1)) / nt) * 4;
    if (m1 > j->M) m1 = j->M;
    if (m0 >= m1) return;
    fp8_e4m3_gemm_b128_strided_range(
        j->A, j->lda, j->QW, j->ldq, j->Sc, j->ldsc, j->C, j->ldc, m0, m1, 0, j->N, j->K);
  } else {
    // Block-128 aligned N partitioning (zero false sharing, clean scale block ownership!)
    int64_t nb_total = (j->N + 127) / 128;
    int64_t nb0 = (nb_total * tid) / nt;
    int64_t nb1 = (nb_total * (tid + 1)) / nt;
    int64_t n0 = nb0 * 128;
    int64_t n1 = nb1 * 128;
    if (n1 > j->N) n1 = j->N;
    if (n0 >= n1) return;
    fp8_e4m3_gemm_b128_strided_range(
        j->A, j->lda, j->QW, j->ldq, j->Sc, j->ldsc, j->C, j->ldc, 0, j->M, n0, n1, j->K);
  }
}

void _mlir_ciface_aether_ukernel_fp8_e4m3_gemm_b128(const AetherMemRef2DF32 *A,
                                                    const AetherMemRef2DI8 *QW,
                                                    const AetherMemRef2DF32 *Sc,
                                                    const AetherMemRef2DF32 *C) {
  const float *a_ptr = A->aligned + A->offset;
  const uint8_t *qw_ptr = (const uint8_t *)(QW->aligned + QW->offset);
  const float *sc_ptr = Sc->aligned + Sc->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = QW->sizes[1];
  int64_t lda = A->strides[0], ldq = QW->strides[0], ldsc = Sc->strides[0], ldc = C->strides[0];
  int nt = aether_rv_get_num_threads();
  int64_t vol = M * N * K;

  if (nt > 1 && vol >= 1048576) {
    if (M >= 4 * nt) {
      Fp8GemmJob job = {a_ptr, qw_ptr, sc_ptr, c_ptr, lda, ldq, ldsc, ldc, M, N, K, /*split_n=*/0};
      uk_pool_run(nt, fp8_gemm_slice, &job);
      return;
    }
    if (N >= 128 * nt) {
      Fp8GemmJob job = {a_ptr, qw_ptr, sc_ptr, c_ptr, lda, ldq, ldsc, ldc, M, N, K, /*split_n=*/1};
      uk_pool_run(nt, fp8_gemm_slice, &job);
      return;
    }
  }
  fp8_e4m3_gemm_b128_strided_range(a_ptr, lda, qw_ptr, ldq, sc_ptr, ldsc, c_ptr, ldc, 0, M, 0, N, K);
}
