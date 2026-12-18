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
typedef unsigned int u32;
typedef unsigned char u8;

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
// Shared Memory Tiles (per-kernel static .shared allocations)
// ============================================================================
__attribute__((address_space(3))) static float g_mmaA[64][36]; // 64x32 + 4 pad (bank-conflict free)
__attribute__((address_space(3))) static float g_mmaB[32][68]; // 32x64 + 4 pad

/// Kernel 1A: Genuine NVIDIA Tensor Core TF32 GEMM (`mma.sync.aligned.m16n8k8`)
/// CTA computes 64x64 output using 4 warps (128 threads, 2x2 warp grid = 32x32/warp).
/// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1)
__attribute__((nvptx_kernel))
void aether_ptx_gemm_tf32_mma(const float *A, i64 lda,
                              const float *B, i64 ldb,
                              float *C, i64 ldc,
                              i64 M, i64 N, i64 K,
                              int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_m = (warp_id >> 1) * 32; // 0 or 32
  int warp_n = (warp_id & 1) * 32;  // 0 or 32
  int gid = lane >> 2;              // 0..7
  int t_in_g = lane & 3;            // 0..3

  i64 bm = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 bn = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;

  // Each warp owns 2 (M-tiles of 16) x 4 (N-tiles of 8) = 8 m16n8 accumulators (32 floats/thread)
  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 r0 = bm + warp_m + mi * 16 + gid;
      i64 r1 = r0 + 8;
      i64 c0 = bn + warp_n + ni * 8 + t_in_g * 2;
      i64 c1 = c0 + 1;
      if (beta_zero) {
        d[mi][ni][0] = 0.0f; d[mi][ni][1] = 0.0f;
        d[mi][ni][2] = 0.0f; d[mi][ni][3] = 0.0f;
      } else {
        d[mi][ni][0] = (r0 < M && c0 < N) ? C[r0 * ldc + c0] : 0.0f;
        d[mi][ni][1] = (r0 < M && c1 < N) ? C[r0 * ldc + c1] : 0.0f;
        d[mi][ni][2] = (r1 < M && c0 < N) ? C[r1 * ldc + c0] : 0.0f;
        d[mi][ni][3] = (r1 < M && c1 < N) ? C[r1 * ldc + c1] : 0.0f;
      }
    }
  }

  for (i64 k0 = 0; k0 < K; k0 += 32) {
    // Cooperative load 64x32 tile of A (128 threads x 16 floats = 2048 floats)
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 128) {
      int r = idx >> 5;
      int c = idx & 31;
      i64 gr = bm + r, gc = k0 + c;
      g_mmaA[r][c] = (gr < M && gc < K) ? A[gr * lda + gc] : 0.0f;
    }
    // Cooperative load 32x64 tile of B (128 threads x 16 floats = 2048 floats)
    #pragma unroll
    for (int idx = tid; idx < 32 * 64; idx += 128) {
      int r = idx >> 6;
      int c = idx & 63;
      i64 gr = k0 + r, gc = bn + c;
      g_mmaB[r][c] = (gr < K && gc < N) ? B[gr * ldb + gc] : 0.0f;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    // 4 K-slices of k=8 inside the 32-wide shared tile
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      u32 a_reg[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int sr0 = warp_m + mi * 16 + gid;
        int sr1 = sr0 + 8;
        a_reg[mi][0] = ptx_f32_to_tf32_bits(g_mmaA[sr0][ks + t_in_g]);
        a_reg[mi][1] = ptx_f32_to_tf32_bits(g_mmaA[sr1][ks + t_in_g]);
        a_reg[mi][2] = ptx_f32_to_tf32_bits(g_mmaA[sr0][ks + t_in_g + 4]);
        a_reg[mi][3] = ptx_f32_to_tf32_bits(g_mmaA[sr1][ks + t_in_g + 4]);
      }
      u32 b_reg[4][2];
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int sc = warp_n + ni * 8 + gid;
        b_reg[ni][0] = ptx_f32_to_tf32_bits(g_mmaB[ks + t_in_g][sc]);
        b_reg[ni][1] = ptx_f32_to_tf32_bits(g_mmaB[ks + t_in_g + 4][sc]);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
              : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]), "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
              : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]),
                "r"(b_reg[ni][0]), "r"(b_reg[ni][1]));
        }
      }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 r0 = bm + warp_m + mi * 16 + gid;
      i64 r1 = r0 + 8;
      i64 c0 = bn + warp_n + ni * 8 + t_in_g * 2;
      i64 c1 = c0 + 1;
      if (r0 < M && c0 < N) C[r0 * ldc + c0] = d[mi][ni][0];
      if (r0 < M && c1 < N) C[r0 * ldc + c1] = d[mi][ni][1];
      if (r1 < M && c0 < N) C[r1 * ldc + c0] = d[mi][ni][2];
      if (r1 < M && c1 < N) C[r1 * ldc + c1] = d[mi][ni][3];
    }
  }
}

// ============================================================================
// Kernel 1B: 4x4 Register-Blocked 64x64 CTA IEEE-754 Exact FP32 GEMM
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (16, 16, 1) -> 256 threads
// ============================================================================
__attribute__((address_space(3))) static float g_sA64[64][17];
__attribute__((address_space(3))) static float g_sB64[16][65];

__attribute__((nvptx_kernel))
void aether_ptx_gemm_f32(const float *A, i64 lda,
                         const float *B, i64 ldb,
                         float *C, i64 ldc,
                         i64 M, i64 N, i64 K,
                         int beta_zero) {
  int tx = __nvvm_read_ptx_sreg_tid_x(); // 0..15
  int ty = __nvvm_read_ptx_sreg_tid_y(); // 0..15
  int tid = ty * 16 + tx;                // 0..255
  i64 bm = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 bn = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;

  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    i64 r = bm + ty * 4 + i;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      i64 c = bn + tx * 4 + j;
      acc[i][j] = (!beta_zero && r < M && c < N) ? C[r * ldc + c] : 0.0f;
    }
  }

  for (i64 k0 = 0; k0 < K; k0 += 16) {
    // Load 64x16 A (1024 floats / 256 threads = 4 floats/thread)
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int idx = tid + p * 256;
      int r = idx >> 4;
      int c = idx & 15;
      i64 gr = bm + r, gc = k0 + c;
      g_sA64[r][c] = (gr < M && gc < K) ? A[gr * lda + gc] : 0.0f;
    }
    // Load 16x64 B (1024 floats / 256 threads = 4 floats/thread)
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int idx = tid + p * 256;
      int r = idx >> 6;
      int c = idx & 63;
      i64 gr = k0 + r, gc = bn + c;
      g_sB64[r][c] = (gr < K && gc < N) ? B[gr * ldb + gc] : 0.0f;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float ra[4], rb[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) ra[i] = g_sA64[ty * 4 + i][k];
      #pragma unroll
      for (int j = 0; j < 4; ++j) rb[j] = g_sB64[k][tx * 4 + j];
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] += ra[i] * rb[j];
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    i64 r = bm + ty * 4 + i;
    if (r < M) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        i64 c = bn + tx * 4 + j;
        if (c < N) C[r * ldc + c] = acc[i][j];
      }
    }
  }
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

__attribute__((address_space(3))) static float g_fp8A[64][17];
__attribute__((address_space(3))) static float g_fp8B[16][65];

__attribute__((nvptx_kernel))
void aether_ptx_fp8_e4m3_gemm_b128(const float *A, i64 lda,
                                   const u8 *QW, i64 ldq,
                                   const float *Sc, i64 ldsc,
                                   float *C, i64 ldc,
                                   i64 M, i64 N, i64 K) {
  int tx = __nvvm_read_ptx_sreg_tid_x();
  int ty = __nvvm_read_ptx_sreg_tid_y();
  int tid = ty * 16 + tx;
  i64 bm = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 bn = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;

  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    i64 r = bm + ty * 4 + i;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      i64 c = bn + tx * 4 + j;
      acc[i][j] = (r < M && c < N) ? C[r * ldc + c] : 0.0f;
    }
  }

  for (i64 k0 = 0; k0 < K; k0 += 16) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int idx = tid + p * 256;
      int r = idx >> 4;
      int c = idx & 15;
      i64 gr = bm + r, gc = k0 + c;
      g_fp8A[r][c] = (gr < M && gc < K) ? A[gr * lda + gc] : 0.0f;
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      int idx = tid + p * 256;
      int r = idx >> 6;
      int c = idx & 63;
      i64 gr = k0 + r, gc = bn + c;
      if (gr < K && gc < N) {
        float sc = Sc[(gr >> 7) * ldsc + (gc >> 7)];
        g_fp8B[r][c] = ptx_decode_fp8_e4m3(QW[gr * ldq + gc]) * sc;
      } else {
        g_fp8B[r][c] = 0.0f;
      }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float ra[4], rb[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) ra[i] = g_fp8A[ty * 4 + i][k];
      #pragma unroll
      for (int j = 0; j < 4; ++j) rb[j] = g_fp8B[k][tx * 4 + j];
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] += ra[i] * rb[j];
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    i64 r = bm + ty * 4 + i;
    if (r < M) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        i64 c = bn + tx * 4 + j;
        if (c < N) C[r * ldc + c] = acc[i][j];
      }
    }
  }
}

// ============================================================================
// Kernel 3: GPU Warp-Shuffle RMSNorm (1 CTA of 256 threads per row)
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((address_space(3))) static float g_rmsWarp[8];

__attribute__((nvptx_kernel))
void aether_ptx_rmsnorm_f32(const float *X, i64 ldx,
                            const float *W,
                            float *Y, i64 ldy,
                            i64 M, i64 D, float eps) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;

  const float *xr = X + row * ldx;
  float *yr = Y + row * ldy;

  float ssq = 0.0f;
  for (i64 d = tid; d < D; d += 256) {
    float v = xr[d];
    ssq += v * v;
  }
  ssq = ptx_warp_reduce_sum(ssq);
  if (lane == 0) g_rmsWarp[wid] = ssq;
  __asm__ volatile("bar.sync 0;" ::: "memory");

  float total = (tid < 8) ? g_rmsWarp[tid] : 0.0f;
  if (wid == 0) {
    total = ptx_warp_reduce_sum(total);
    if (lane == 0) g_rmsWarp[0] = ptx_rsqrt_f32(total / (float)D + eps);
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  float inv_rms = g_rmsWarp[0];
  for (i64 d = tid; d < D; d += 256) {
    yr[d] = xr[d] * inv_rms * W[d];
  }
}

// ============================================================================
// Kernel 4 & 5: GPU SiLU & Fused SwiGLU (`silu(gate) * up`)
// Grid: (ceil(total/256), 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_silu_f32(const float *X, float *Y, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + __nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    float x = X[idx];
    Y[idx] = x / (1.0f + ptx_exp_f32(-x));
  }
}

__attribute__((nvptx_kernel))
void aether_ptx_swiglu_f32(const float *G, const float *U, float *Y, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + __nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    float g = G[idx];
    Y[idx] = (g / (1.0f + ptx_exp_f32(-g))) * U[idx];
  }
}

// ============================================================================
// Kernel 6: GPU Warp-Shuffle Softmax (1 CTA of 256 threads per row)
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((address_space(3))) static float g_smWarp[8];

__attribute__((nvptx_kernel))
void aether_ptx_softmax_f32(const float *X, i64 ldx,
                            float *Y, i64 ldy,
                            i64 M, i64 D) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;

  const float *xr = X + row * ldx;
  float *yr = Y + row * ldy;

  float mx = -3.4028235e+38f;
  for (i64 d = tid; d < D; d += 256) {
    float v = xr[d];
    if (v > mx) mx = v;
  }
  mx = ptx_warp_reduce_max(mx);
  if (lane == 0) g_smWarp[wid] = mx;
  __asm__ volatile("bar.sync 0;" ::: "memory");
  float bmx = (tid < 8) ? g_smWarp[tid] : -3.4028235e+38f;
  if (wid == 0) {
    bmx = ptx_warp_reduce_max(bmx);
    if (lane == 0) g_smWarp[0] = bmx;
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");
  float row_max = g_smWarp[0];

  float sm = 0.0f;
  for (i64 d = tid; d < D; d += 256) {
    float e = ptx_exp_f32(xr[d] - row_max);
    yr[d] = e;
    sm += e;
  }
  sm = ptx_warp_reduce_sum(sm);
  if (lane == 0) g_smWarp[wid] = sm;
  __asm__ volatile("bar.sync 0;" ::: "memory");
  float bsm = (tid < 8) ? g_smWarp[tid] : 0.0f;
  if (wid == 0) {
    bsm = ptx_warp_reduce_sum(bsm);
    if (lane == 0) g_smWarp[0] = 1.0f / bsm;
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");
  float inv_sum = g_smWarp[0];

  for (i64 d = tid; d < D; d += 256) {
    yr[d] *= inv_sum;
  }
}

// ============================================================================
// Kernel 7: GPU On-Chip Shared-Memory Online-Softmax FlashAttention (Br=32, Bc=32)
// Inputs: Q[H, Sq, D], Kt[H, D, Sk], V[H, Sk, Dv], optional Mask[Sq, Sk]
// Output: O[H, Sq, Dv] — ZERO [H, Sq, Sk] HBM materialization!
// Grid: (ceil(Sq/32), H, 1), Block: (32, 1, 1) -> 1 warp (1 thread per query row)
// ============================================================================
__attribute__((address_space(3))) static float g_faS[32][33];

__attribute__((nvptx_kernel))
void aether_ptx_flash_attention_f32(const float *Q, i64 q_sh, i64 q_sr,
                                    const float *Kt, i64 kt_sh, i64 kt_sd,
                                    const float *V, i64 v_sh, i64 v_sr,
                                    const float *Mask, i64 m_sr, int has_mask,
                                    float *O, i64 o_sh, i64 o_sr,
                                    i64 H, i64 Sq, i64 Sk, i64 D, i64 Dv,
                                    float scale) {
  int i = __nvvm_read_ptx_sreg_tid_x(); // 0..31 (one query row per thread)
  i64 q0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32;
  i64 h = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  if (h >= H) return;
  i64 q_row = q0 + i;
  int valid_q = (q_row < Sq);

  const float *qh = Q + h * q_sh;
  const float *kth = Kt + h * kt_sh;
  const float *vh = V + h * v_sh;
  float *oh = O + h * o_sh;

  // Initialize output row in global/L2 memory
  if (valid_q) {
    for (i64 d = 0; d < Dv; ++d) oh[q_row * o_sr + d] = 0.0f;
  }
  float m_i = -1.0e30f;
  float l_i = 0.0f;

  for (i64 k0 = 0; k0 < Sk; k0 += 32) {
    int bc_len = (int)((k0 + 32 <= Sk) ? 32 : (Sk - k0));
    float tile_max = -1.0e30f;

    // Phase 1: Compute scaled + masked QK^T tile [i, 0..bc_len) in on-chip .shared g_faS
    if (valid_q) {
      for (int j = 0; j < bc_len; ++j) {
        i64 k_col = k0 + j;
        float dot = 0.0f;
        for (i64 d = 0; d < D; ++d) {
          dot += qh[q_row * q_sr + d] * kth[d * kt_sd + k_col];
        }
        float sc = dot * scale;
        if (has_mask) sc += Mask[q_row * m_sr + k_col];
        g_faS[i][j] = sc;
        if (sc > tile_max) tile_max = sc;
      }

      // Phase 2: Online-Softmax Dao et al. recurrence + streaming P*V accumulation
      float m_new = (m_i > tile_max) ? m_i : tile_max;
      float alpha = ptx_exp_f32(m_i - m_new);
      float p_sum = 0.0f;
      for (int j = 0; j < bc_len; ++j) {
        float p = ptx_exp_f32(g_faS[i][j] - m_new);
        g_faS[i][j] = p;
        p_sum += p;
      }
      for (i64 d = 0; d < Dv; ++d) {
        float acc = oh[q_row * o_sr + d] * alpha;
        for (int j = 0; j < bc_len; ++j) {
          acc += g_faS[i][j] * vh[(k0 + j) * v_sr + d];
        }
        oh[q_row * o_sr + d] = acc;
      }
      l_i = l_i * alpha + p_sum;
      m_i = m_new;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  // Phase 3: Final normalization O[q_row, :] /= l_i
  if (valid_q) {
    float inv_l = 1.0f / l_i;
    for (i64 d = 0; d < Dv; ++d) {
      oh[q_row * o_sr + d] *= inv_l;
    }
  }
}


// ============================================================================
// Kernel 8 & 9: 2D Elementwise Residual Add & Mul (keeps full Transformer
// blocks 100% GPU-resident with zero CPU fallback gaps!)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_add_f32(const float *A, const float *B, float *Y, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    Y[idx] = A[idx] + B[idx];
  }
}

__attribute__((nvptx_kernel))
void aether_ptx_mul_f32(const float *A, const float *B, float *Y, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    Y[idx] = A[idx] * B[idx];
  }
}

// ============================================================================
// Kernel 10: Single-Launch Ragged Continuous Batching GPU PagedAttention
//
// Grid:  (total_q_tokens, num_q_heads, 1)
// Block: (32, 1, 1)  -- 1 warp per (ragged_query_token, query_head)
//
// Supports in ONE single GPU kernel launch:
//   - Mixed Prefill (variable-length chunks) + Decode (1 token) in one batch
//   - GQA (num_q_heads >= num_kv_heads)
//   - Paged KV block table indirection [num_seqs, max_blocks_per_seq]
//   - InferGen O(w) Sliding Window (window_tokens > 0) + evicted block (-1) skip
//   - Online-Softmax (Dao et al.) in registers with warp-shuffle reductions
// ============================================================================
__attribute__((address_space(3))) static float g_fdM[8];
__attribute__((address_space(3))) static float g_fdL[8];
__attribute__((address_space(3))) static float g_fdO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_ragged_paged_attention_f32(
    const float *Q,             // [total_q_tokens, num_q_heads, D]
    const float *K_slab,        // [num_blocks, num_kv_heads, block_size, D]
    const float *V_slab,        // [num_blocks, num_kv_heads, block_size, D]
    const int *block_tables,    // [num_seqs, max_blocks_per_seq]
    const int *seq_ids,         // [total_q_tokens]
    const int *q_positions,     // [total_q_tokens]
    float *O,                   // [total_q_tokens, num_q_heads, D]
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    int window_tokens,
    float scale) {
  // FlashDecoding 8-Warp Split-KV: Block = (32, 8, 1) = 256 threads per (q_idx, qh)
  int q_idx = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x(); // 0..31 along head_dim
  int wy = __nvvm_read_ptx_sreg_tid_y();   // 0..7 split-KV warp index

  int seq_id = seq_ids[q_idx];
  int q_pos = q_positions[q_idx];
  int group = num_q_heads / num_kv_heads;
  int kvh = qh / group;

  int start_pos = 0;
  if (window_tokens > 0 && q_pos >= window_tokens) {
    start_pos = q_pos - window_tokens + 1;
  }

  i64 q_base = ((i64)q_idx * (i64)num_q_heads + (i64)qh) * (i64)head_dim;
  const float *q_ptr = Q + q_base;
  float *o_ptr = O + q_base;

  // Support head_dim up to 256 in registers (8 floats/lane)
  float q_reg[8];
  float o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  i64 block_floats = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  const int *bt = block_tables + (i64)seq_id * (i64)max_blocks_per_seq;

  // Phase 1: 8 warps scan KV tokens in parallel (strided by 8)
  for (int t = start_pos + wy; t <= q_pos; t += 8) {
    int lb = t / block_size;
    int off = t - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    i64 kv_base = (i64)pb * block_floats +
                  ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
    const float *k_tok = K_slab + kv_base;
    const float *v_tok = V_slab + kv_base;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        part += q_reg[k] * k_tok[d];
      }
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        o_reg[k] = o_reg[k] * alpha + p * v_tok[d];
      }
    }
  }

  if (lane == 0) {
    g_fdM[wy] = m_i;
    g_fdL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) {
      g_fdO[wy][d] = o_reg[k];
    }
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  // Phase 2: Warp 0 merges all 8 partial online-softmax states exactly!
  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdL[w] > 0.0f && g_fdM[w] > m_global) m_global = g_fdM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          acc += g_fdO[w][d] * w_sc[w];
        }
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}

// ============================================================================
// Kernel 11: Coalesced (32 x 4) Decode GEMV (`M <= 4`)
//
// Grid:  ((N + 31) / 32, 1, 1)  -- saturates all 188 SMs on Blackwell!
// Block: (32, 4, 1)             -- tx=0..31 coalesced along N (128B HBM loads),
//                                  ty=0..3 split-K parallel reduction in shared mem.
// Zero atomics, 100% deterministic, zero spills!
// ============================================================================
__attribute__((address_space(3))) static float g_gemvRed[4][4][32];

__attribute__((nvptx_kernel))
void aether_ptx_gemv_f32(const float *A, i64 lda,
                         const float *B, i64 ldb,
                         float *C, i64 ldc,
                         i64 M, i64 N, i64 K, int beta_zero) {
  int tx = __nvvm_read_ptx_sreg_tid_x(); // 0..31 along N
  int ty = __nvvm_read_ptx_sreg_tid_y(); // 0..3 along K
  i64 col = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32 + (i64)tx;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if (col < N) {
    for (i64 k = (i64)ty; k < K; k += 4) {
      float b = B[k * ldb + col];
      acc0 += A[0 * lda + k] * b;
      if (M > 1) acc1 += A[1 * lda + k] * b;
      if (M > 2) acc2 += A[2 * lda + k] * b;
      if (M > 3) acc3 += A[3 * lda + k] * b;
    }
  }
  g_gemvRed[0][ty][tx] = acc0;
  if (M > 1) g_gemvRed[1][ty][tx] = acc1;
  if (M > 2) g_gemvRed[2][ty][tx] = acc2;
  if (M > 3) g_gemvRed[3][ty][tx] = acc3;
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (ty == 0 && col < N) {
    float s0 = g_gemvRed[0][0][tx] + g_gemvRed[0][1][tx] + g_gemvRed[0][2][tx] + g_gemvRed[0][3][tx];
    C[0 * ldc + col] = beta_zero ? s0 : (C[0 * ldc + col] + s0);
    if (M > 1) {
      float s1 = g_gemvRed[1][0][tx] + g_gemvRed[1][1][tx] + g_gemvRed[1][2][tx] + g_gemvRed[1][3][tx];
      C[1 * ldc + col] = beta_zero ? s1 : (C[1 * ldc + col] + s1);
    }
    if (M > 2) {
      float s2 = g_gemvRed[2][0][tx] + g_gemvRed[2][1][tx] + g_gemvRed[2][2][tx] + g_gemvRed[2][3][tx];
      C[2 * ldc + col] = beta_zero ? s2 : (C[2 * ldc + col] + s2);
    }
    if (M > 3) {
      float s3 = g_gemvRed[3][0][tx] + g_gemvRed[3][1][tx] + g_gemvRed[3][2][tx] + g_gemvRed[3][3][tx];
      C[3 * ldc + col] = beta_zero ? s3 : (C[3 * ldc + col] + s3);
    }
  }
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
// Kernel 12: Coalesced F32 -> BF16 & F32 -> FP8 E4M3FN Conversion Kernels
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_f32_to_bf16(const float *X, u16 *Y, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    Y[idx] = ptx_f32_to_bf16(X[idx]);
  }
}

__attribute__((nvptx_kernel))
void aether_ptx_f32_to_fp8_e4m3(const float *X, u8 *Y, float inv_scale, i64 total) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  if (idx < total) {
    Y[idx] = ptx_f32_to_fp8_e4m3_rn(X[idx] * inv_scale);
  }
}

// ============================================================================
// Kernel 13: 128x128 CTA BF16 Tensor Core GEMM (`mma.sync.aligned.m16n8k16`)
//            with 2-Stage Software-Pipelined `cp.async.cg.shared.global`!
//
// Computes C[M, N] = A[M, K] @ W[N, K]^T   (A, W both row-major BF16 u16; C FP32)
// Grid:  ((N + 127) / 128, (M + 127) / 128, 1)
// Block: (256, 1, 1) -- 8 warps arranged as 2 warp-rows x 4 warp-cols;
//                       each warp computes a 64x32 tile (4x4 of 16x8 MMA tiles).
// Shared Mem: 2 stages x (128x36 + 128x36) u16 = 36,864 B (0 bank conflicts!)
// ============================================================================
__attribute__((address_space(3))) static u16 g_bf16A[2][128][40];
__attribute__((address_space(3))) static u16 g_bf16B[2][128][40];

__attribute__((nvptx_kernel))
void aether_ptx_gemm_bf16_mma(const u16 *A, i64 lda,
                              const u16 *W_nk, i64 ldw,
                              float *C, i64 ldc,
                              i64 M, i64 N, i64 K, int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 2;   // 0..1 -> 64 rows each (2 x 64 = 128)
  int wn = warp_id & 3;    // 0..3 -> 32 cols each (4 x 32 = 128)
  int g = lane >> 2;       // 0..7
  int t2 = (lane & 3) * 2; // 0, 2, 4, 6

  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 128;
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 128;

  // 4x4 MMA tiles per warp -> 64 FP32 accumulators in registers
  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  // 256 threads load 128x32 BF16 = 8192 bytes = 512 chunks of 16B (2 chunks/thread!)
  int load_r0 = tid >> 2;           // 0..63
  int load_r1 = load_r0 + 64;       // 64..127
  int load_c = (tid & 3) * 8;       // 0, 8, 16, 24 (8 BF16 = 16 bytes)

  int num_tiles = (int)((K + 31) / 32);
  int use_cp_async = ((K & 7) == 0 && (lda & 7) == 0 && (ldw & 7) == 0);

  // Helper lambda-style macro to load stage `st` for tile `kt`
  #define LOAD_BF16_STAGE(ST, KT) do { \
    i64 kbase = (i64)(KT) * 32; \
    i64 ga0 = row0 + load_r0, ga1 = row0 + load_r1; \
    i64 gw0 = col0 + load_r0, gw1 = col0 + load_r1; \
    if (use_cp_async && kbase + load_c + 8 <= K) { \
      if (ga0 < M) { \
        unsigned long long sa0 = ptx_smem_addr(&g_bf16A[ST][load_r0][load_c]); \
        const void *pa0 = (const void *)(A + ga0 * lda + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sa0), "l"(pa0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16A[ST][load_r0][load_c]) = (u32x4){0,0,0,0}; \
      } \
      if (ga1 < M) { \
        unsigned long long sa1 = ptx_smem_addr(&g_bf16A[ST][load_r1][load_c]); \
        const void *pa1 = (const void *)(A + ga1 * lda + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sa1), "l"(pa1) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16A[ST][load_r1][load_c]) = (u32x4){0,0,0,0}; \
      } \
      if (gw0 < N) { \
        unsigned long long sb0 = ptx_smem_addr(&g_bf16B[ST][load_r0][load_c]); \
        const void *pb0 = (const void *)(W_nk + gw0 * ldw + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sb0), "l"(pb0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16B[ST][load_r0][load_c]) = (u32x4){0,0,0,0}; \
      } \
      if (gw1 < N) { \
        unsigned long long sb1 = ptx_smem_addr(&g_bf16B[ST][load_r1][load_c]); \
        const void *pb1 = (const void *)(W_nk + gw1 * ldw + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sb1), "l"(pb1) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16B[ST][load_r1][load_c]) = (u32x4){0,0,0,0}; \
      } \
    } else { \
      for (int e = 0; e < 8; ++e) { \
        i64 kk = kbase + load_c + e; \
        g_bf16A[ST][load_r0][load_c + e] = (ga0 < M && kk < K) ? A[ga0 * lda + kk] : (u16)0; \
        g_bf16A[ST][load_r1][load_c + e] = (ga1 < M && kk < K) ? A[ga1 * lda + kk] : (u16)0; \
        g_bf16B[ST][load_r0][load_c + e] = (gw0 < N && kk < K) ? W_nk[gw0 * ldw + kk] : (u16)0; \
        g_bf16B[ST][load_r1][load_c + e] = (gw1 < N && kk < K) ? W_nk[gw1 * ldw + kk] : (u16)0; \
      } \
    } \
  } while (0)

  // Prologue: kick off stage 0
  if (num_tiles > 0) {
    LOAD_BF16_STAGE(0, 0);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt & 1;
    int nxt = cur ^ 1;
    // Kick off next tile asynchronously before waiting for cur!
    if (kt + 1 < num_tiles) {
      LOAD_BF16_STAGE(nxt, kt + 1);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    // 2 k-steps of 16 -> 32 unrolled `mma.sync.aligned.m16n8k16` instructions!
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 16;
      u32 a0[4], a1[4], a2[4], a3[4];
      u32 b0[4], b1[4];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r = wm * 64 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A[cur][r][koff + t2]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A[cur][r + 8][koff + t2]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A[cur][r][koff + t2 + 8]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A[cur][r + 8][koff + t2 + 8]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = wn * 32 + ni * 8 + g;
        b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16B[cur][c][koff + t2]);
        b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16B[cur][c][koff + t2 + 8]);
      }
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
              "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
              "r"(b0[ni]), "r"(b1[ni]));
        }
      }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_BF16_STAGE

  // Store 4x4 MMA results to C[M, N]
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    i64 r0 = row0 + wm * 64 + mi * 16 + g;
    i64 r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 c0 = col0 + wn * 32 + ni * 8 + t2;
      i64 c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N) C[r0 * ldc + c0] = beta_zero ? acc[mi][ni][0] : (C[r0 * ldc + c0] + acc[mi][ni][0]);
        if (c1 < N) C[r0 * ldc + c1] = beta_zero ? acc[mi][ni][1] : (C[r0 * ldc + c1] + acc[mi][ni][1]);
      }
      if (r1 < M) {
        if (c0 < N) C[r1 * ldc + c0] = beta_zero ? acc[mi][ni][2] : (C[r1 * ldc + c0] + acc[mi][ni][2]);
        if (c1 < N) C[r1 * ldc + c1] = beta_zero ? acc[mi][ni][3] : (C[r1 * ldc + c1] + acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Kernel 14: 128x64 CTA Native FP8 E4M3FN Tensor Core GEMM
//            (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
//            with Block-128 / UE8M0 Native Scaling (DeepSeek-V4 & Qwen3-FP8!)
//
// Computes C[M, N] = (A_fp8[M, K] * scale_A) @ (W_nk_fp8[N, K] * S_w[N/128, K/128])^T
// Grid:  ((N + 63) / 64, (M + 127) / 128, 1)
// Block: (256, 1, 1) -- 8 warps arranged as 4 warp-rows x 2 warp-cols;
//                       each warp computes 32x32 (2x4 of 16x8 MMA tiles).
// Every K_BLOCK=128 (2 x 64) shares ONE scale S_w[n/128, k/128], applied ONCE!
// ============================================================================
__attribute__((address_space(3))) static u8 g_fp8tA[2][128][80]; // 2 x 128x80 = 20,480 B (16B aligned)
__attribute__((address_space(3))) static u8 g_fp8tB[2][64][80];  // 2 x 64x80  = 10,240 B (16B aligned)

__attribute__((nvptx_kernel))
void aether_ptx_gemm_fp8_e4m3_mma(const u8 *A_fp8, i64 lda, float scale_A,
                                  const u8 *W_nk_fp8, i64 ldw,
                                  const void *S_w, i64 lds, int is_ue8m0,
                                  float *C, i64 ldc,
                                  i64 M, i64 N, i64 K, int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 1;   // 0..3 -> 32 rows each (4 x 32 = 128)
  int wn = warp_id & 1;    // 0..1 -> 32 cols each (2 x 32 = 64)
  int g = lane >> 2;       // 0..7
  int t4 = (lane & 3) * 4; // 0, 4, 8, 12

  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 128;
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;
  i64 nb = col0 >> 7;      // Entire 64-col CTA lies inside ONE N/128 scale block!

  float acc[2][4][4];
  float blk_acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
      blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
    }

  int ra0 = tid >> 2;        // 0..63
  int ra1 = ra0 + 64;        // 64..127
  int ca = (tid & 3) * 16;   // 0, 16, 32, 48
  int rb = tid >> 2;         // 0..63
  int cb = (tid & 3) * 16;   // 0, 16, 32, 48

  int num_tiles = (int)((K + 63) / 64);
  int use_cp_async = ((K & 15) == 0 && (lda & 15) == 0 && (ldw & 15) == 0);

  #define LOAD_FP8_STAGE(ST, KT) do { \
    i64 kbase = (i64)(KT) * 64; \
    i64 ga0 = row0 + ra0, ga1 = row0 + ra1, gw = col0 + rb; \
    if (use_cp_async && kbase + ca + 16 <= K) { \
      if (ga0 < M) { \
        unsigned long long sa0 = ptx_smem_addr(&g_fp8tA[ST][ra0][ca]); \
        const void *pa0 = (const void *)(A_fp8 + ga0 * lda + kbase + ca); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sa0), "l"(pa0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_fp8tA[ST][ra0][ca]) = (u32x4){0,0,0,0}; \
      } \
      if (ga1 < M) { \
        unsigned long long sa1 = ptx_smem_addr(&g_fp8tA[ST][ra1][ca]); \
        const void *pa1 = (const void *)(A_fp8 + ga1 * lda + kbase + ca); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sa1), "l"(pa1) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_fp8tA[ST][ra1][ca]) = (u32x4){0,0,0,0}; \
      } \
      if (gw < N) { \
        unsigned long long sb0 = ptx_smem_addr(&g_fp8tB[ST][rb][cb]); \
        const void *pb0 = (const void *)(W_nk_fp8 + gw * ldw + kbase + cb); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sb0), "l"(pb0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_fp8tB[ST][rb][cb]) = (u32x4){0,0,0,0}; \
      } \
    } else { \
      for (int e = 0; e < 16; ++e) { \
        i64 kk = kbase + ca + e; \
        g_fp8tA[ST][ra0][ca + e] = (ga0 < M && kk < K) ? A_fp8[ga0 * lda + kk] : (u8)0; \
        g_fp8tA[ST][ra1][ca + e] = (ga1 < M && kk < K) ? A_fp8[ga1 * lda + kk] : (u8)0; \
        g_fp8tB[ST][rb][cb + e]  = (gw < N && kk < K)  ? W_nk_fp8[gw * ldw + kk] : (u8)0; \
      } \
    } \
  } while (0)

  if (num_tiles > 0) {
    LOAD_FP8_STAGE(0, 0);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt & 1;
    int nxt = cur ^ 1;
    if (kt + 1 < num_tiles) {
      LOAD_FP8_STAGE(nxt, kt + 1);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 32;
      u32 a0[2], a1[2], a2[2], a3[2];
      u32 b0[4], b1[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tA[cur][r][koff + t4]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tA[cur][r + 8][koff + t4]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tA[cur][r][koff + t4 + 16]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tA[cur][r + 8][koff + t4 + 16]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = wn * 32 + ni * 8 + g;
        b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tB[cur][c][koff + t4]);
        b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8tB[cur][c][koff + t4 + 16]);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(blk_acc[mi][ni][0]), "+f"(blk_acc[mi][ni][1]),
              "+f"(blk_acc[mi][ni][2]), "+f"(blk_acc[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
              "r"(b0[ni]), "r"(b1[ni]));
        }
      }
    }

    // Every 2 tiles (= 128 K-elements) flush Block-128 scale into `acc`!
    if ((kt & 1) == 1 || kt == num_tiles - 1) {
      i64 kb = (i64)(kt >> 1);
      float sw = is_ue8m0
          ? ptx_ue8m0_to_f32(((const u8 *)S_w)[nb * lds + kb])
          : ((const float *)S_w)[nb * lds + kb];
      float combined_scale = scale_A * sw;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc[mi][ni][0] += blk_acc[mi][ni][0] * combined_scale;
          acc[mi][ni][1] += blk_acc[mi][ni][1] * combined_scale;
          acc[mi][ni][2] += blk_acc[mi][ni][2] * combined_scale;
          acc[mi][ni][3] += blk_acc[mi][ni][3] * combined_scale;
          blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
          blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
        }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_FP8_STAGE

  int t2 = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 r0 = row0 + wm * 32 + mi * 16 + g;
    i64 r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 c0 = col0 + wn * 32 + ni * 8 + t2;
      i64 c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N) C[r0 * ldc + c0] = beta_zero ? acc[mi][ni][0] : (C[r0 * ldc + c0] + acc[mi][ni][0]);
        if (c1 < N) C[r0 * ldc + c1] = beta_zero ? acc[mi][ni][1] : (C[r0 * ldc + c1] + acc[mi][ni][1]);
      }
      if (r1 < M) {
        if (c0 < N) C[r1 * ldc + c0] = beta_zero ? acc[mi][ni][2] : (C[r1 * ldc + c0] + acc[mi][ni][2]);
        if (c1 < N) C[r1 * ldc + c1] = beta_zero ? acc[mi][ni][3] : (C[r1 * ldc + c1] + acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Kernel 15: Vectorized 128-bit `uint4` HBM3e-Saturating BF16 Decode GEMV (M <= 8)
//
// Weight layout: W_nk[N, K] row-major BF16 (direct HuggingFace safetensors layout!)
// Grid:  ((N + 3) / 4, 1, 1) -- 4 output rows per CTA (1 warp per row)
// Block: (32, 4, 1)          -- 32 lanes x 16 bytes (`uint4` = 8 BF16) = 512B/warp!
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemv_f32_bf16(const float *A, i64 lda,
                              const u16 *W_nk, i64 ldw,
                              float *C, i64 ldc,
                              i64 M, i64 N, i64 K, int beta_zero) {
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  i64 row_n = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 4 + (i64)wy;
  if (row_n >= N) return;

  const u16 *w_row = W_nk + row_n * ldw;
  i64 k_vec_end = (K & ~(i64)7);
  if (M == 1) {
    float acc0 = 0.0f;
    for (i64 k = (i64)lane * 8; k < k_vec_end; k += 256) {
      u32x4 wv = *(const u32x4 *)(w_row + k);
      const float *a = A + k;
      acc0 += a[0] * ptx_bf16_to_f32((u16)(wv.x & 0xFFFFu))
            + a[1] * ptx_bf16_to_f32((u16)(wv.x >> 16))
            + a[2] * ptx_bf16_to_f32((u16)(wv.y & 0xFFFFu))
            + a[3] * ptx_bf16_to_f32((u16)(wv.y >> 16))
            + a[4] * ptx_bf16_to_f32((u16)(wv.z & 0xFFFFu))
            + a[5] * ptx_bf16_to_f32((u16)(wv.z >> 16))
            + a[6] * ptx_bf16_to_f32((u16)(wv.w & 0xFFFFu))
            + a[7] * ptx_bf16_to_f32((u16)(wv.w >> 16));
    }
    for (i64 k = k_vec_end + (i64)lane; k < K; k += 32) {
      acc0 += A[k] * ptx_bf16_to_f32(w_row[k]);
    }
    float s = ptx_warp_reduce_sum(acc0);
    if (lane == 0) C[row_n] = beta_zero ? s : (C[row_n] + s);
    return;
  }

  float acc[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
  for (i64 k = (i64)lane * 8; k < k_vec_end; k += 256) {
    u32x4 wv = *(const u32x4 *)(w_row + k);
    float w0 = ptx_bf16_to_f32((u16)(wv.x & 0xFFFFu));
    float w1 = ptx_bf16_to_f32((u16)(wv.x >> 16));
    float w2 = ptx_bf16_to_f32((u16)(wv.y & 0xFFFFu));
    float w3 = ptx_bf16_to_f32((u16)(wv.y >> 16));
    float w4 = ptx_bf16_to_f32((u16)(wv.z & 0xFFFFu));
    float w5 = ptx_bf16_to_f32((u16)(wv.z >> 16));
    float w6 = ptx_bf16_to_f32((u16)(wv.w & 0xFFFFu));
    float w7 = ptx_bf16_to_f32((u16)(wv.w >> 16));

    for (i64 m = 0; m < M; ++m) {
      const float *a = A + m * lda + k;
      acc[m] += a[0] * w0 + a[1] * w1 + a[2] * w2 + a[3] * w3
              + a[4] * w4 + a[5] * w5 + a[6] * w6 + a[7] * w7;
    }
  }
  for (i64 k = k_vec_end + (i64)lane; k < K; k += 32) {
    float w = ptx_bf16_to_f32(w_row[k]);
    for (i64 m = 0; m < M; ++m) acc[m] += A[m * lda + k] * w;
  }

  for (i64 m = 0; m < M; ++m) {
    float s = ptx_warp_reduce_sum(acc[m]);
    if (lane == 0) {
      C[m * ldc + row_n] = beta_zero ? s : (C[m * ldc + row_n] + s);
    }
  }
}

// ============================================================================
// Kernel 16: Vectorized 128-bit `uint4` HBM3e-Saturating FP8 Block-128 / UE8M0
//            Decode GEMV (M <= 8) -- Direct DeepSeek-V4 & Qwen3-FP8 Format!
//
// Each thread loads 16 FP8 weights (`uint4` = 16 bytes) -> 512B/warp coalesced!
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemv_f32_fp8_b128(const float *A, i64 lda,
                                  const u8 *W_nk, i64 ldw,
                                  const void *S_w, i64 lds, int is_ue8m0,
                                  float *C, i64 ldc,
                                  i64 M, i64 N, i64 K, int beta_zero) {
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  int bdy = __nvvm_read_ptx_sreg_ntid_y();
  i64 row_n = (i64)__nvvm_read_ptx_sreg_ctaid_x() * (i64)bdy + (i64)wy;
  if (row_n >= N) return;

  const u8 *w_row = W_nk + row_n * ldw;
  i64 nb = row_n >> 7;
  i64 k_blk_end = (K & ~(i64)127);

  for (i64 m = 0; m < M; ++m) {
    const float *a_row = A + m * lda;
    float acc = 0.0f;
    for (i64 kb_off = 0; kb_off < k_blk_end; kb_off += 128) {
      i64 kb = kb_off >> 7;
      float sc = is_ue8m0
          ? ptx_ue8m0_to_f32(((const u8 *)S_w)[nb * lds + kb])
          : ((const float *)S_w)[nb * lds + kb];
      i64 k = kb_off + (i64)lane * 4;
      u32 w4 = *(const u32 *)(w_row + k);
      f32x4 a4 = *(const f32x4 *)(a_row + k);
      acc += ptx_fp8x4_dot_f32x4(w4, a4) * sc;
    }
    for (i64 k = k_blk_end + (i64)lane; k < K; k += 32) {
      float sc = is_ue8m0
          ? ptx_ue8m0_to_f32(((const u8 *)S_w)[nb * lds + (k >> 7)])
          : ((const float *)S_w)[nb * lds + (k >> 7)];
      acc += a_row[k] * ptx_fp8_e4m3_to_f32(w_row[k]) * sc;
    }
    float s = ptx_warp_reduce_sum(acc);
    if (lane == 0) C[m * ldc + row_n] = beta_zero ? s : (C[m * ldc + row_n] + s);
  }
}

// ============================================================================
// Kernel 17: GPU NeoX Rotary Position Embedding (`aether_ptx_rope_f32`)
//
// Applies RoPE in-place on ragged Q[total_q, num_q_heads, D] and
// K[total_q, num_kv_heads, D] using precomputed cos/sin tables [max_pos, D/2].
// Grid:  (total_q, num_q_heads + num_kv_heads, 1)
// Block: (D/2, 1, 1)  (up to 256 threads for head_dim up to 512!)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_rope_f32(float *Q, float *K,
                         const float *cos_tab, const float *sin_tab,
                         const int *q_positions,
                         int num_q_heads, int num_kv_heads, int head_dim) {
  int qi = __nvvm_read_ptx_sreg_ctaid_x();
  int hid = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int half = head_dim >> 1;
  if (tid >= half) return;

  int pos = q_positions[qi];
  float c = cos_tab[(i64)pos * (i64)half + (i64)tid];
  float s = sin_tab[(i64)pos * (i64)half + (i64)tid];

  float *vec;
  if (hid < num_q_heads) {
    vec = Q + ((i64)qi * (i64)num_q_heads + (i64)hid) * (i64)head_dim;
  } else {
    int kvh = hid - num_q_heads;
    vec = K + ((i64)qi * (i64)num_kv_heads + (i64)kvh) * (i64)head_dim;
  }
  float x0 = vec[tid];
  float x1 = vec[tid + half];
  vec[tid] = x0 * c - x1 * s;
  vec[tid + half] = x1 * c + x0 * s;
}

// ============================================================================
// Kernel 18: GPU Direct Paged KV-Cache Append (`aether_ptx_kv_append_f32`)
//
// Scatters ragged newly-projected K/V tokens directly into GPU-resident
// Paged KV Pool `K_slab` / `V_slab` [num_blocks, num_kv_heads, block_size, D]
// with ZERO host transfer!
// Grid:  (total_q, num_kv_heads, 1)
// Block: (head_dim, 1, 1)  (or stride loop if head_dim > 256)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_kv_append_f32(const float *K_new, const float *V_new,
                              float *K_slab, float *V_slab,
                              const int *block_tables,
                              const int *seq_ids,
                              const int *q_positions,
                              int num_kv_heads, int block_size,
                              int head_dim, int max_blocks_per_seq) {
  int qi = __nvvm_read_ptx_sreg_ctaid_x();
  int kvh = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int ntid = __nvvm_read_ptx_sreg_ntid_x();

  int sid = seq_ids[qi];
  int pos = q_positions[qi];
  int lb = pos / block_size;
  int off = pos - lb * block_size;
  int pb = block_tables[(i64)sid * (i64)max_blocks_per_seq + (i64)lb];
  if (pb < 0) return;

  i64 block_floats = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  i64 dst_base = (i64)pb * block_floats +
                 ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
  i64 src_base = ((i64)qi * (i64)num_kv_heads + (i64)kvh) * (i64)head_dim;

  for (int d = tid; d < head_dim; d += ntid) {
    K_slab[dst_base + d] = K_new[src_base + d];
    V_slab[dst_base + d] = V_new[src_base + d];
  }
}


// ============================================================================
// Route G+ Kernel 20: 64x128 CTA BF16 Tensor Core GEMM (`M <= 64` zero-pad!)
//   Block: 256 threads = 8 warps (2 warp-rows x 4 warp-cols, each warp 32x32)
//   Shared Mem: 2 x (64x40 + 128x40) u16 = 30,720 B (16B aligned, 0 spills!)
// ============================================================================
__attribute__((address_space(3))) static u16 g_bf16A64[2][64][40];
__attribute__((address_space(3))) static u16 g_bf16B64[2][128][40];

__attribute__((nvptx_kernel))
void aether_ptx_gemm_bf16_mma_m64(const u16 *A, i64 lda,
                                  const u16 *W_nk, i64 ldw,
                                  float *C, i64 ldc,
                                  i64 M, i64 N, i64 K, int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 2;   // 0..1 -> 32 rows each (2 x 32 = 64)
  int wn = warp_id & 3;    // 0..3 -> 32 cols each (4 x 32 = 128)
  int g = lane >> 2;       // 0..7
  int t2 = (lane & 3) * 2; // 0, 2, 4, 6

  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 128;

  // 2x4 MMA tiles per warp -> only 32 FP32 accumulators (higher SM occupancy!)
  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  int load_r0 = tid >> 2;     // 0..63
  int load_r1 = load_r0 + 64; // 64..127 (for W_nk only)
  int load_c = (tid & 3) * 8; // 0, 8, 16, 24

  int num_tiles = (int)((K + 31) / 32);
  int use_cp_async = ((K & 7) == 0 && (lda & 7) == 0 && (ldw & 7) == 0);

  #define LOAD_BF16_M64(ST, KT) do { \
    i64 kbase = (i64)(KT) * 32; \
    i64 ga0 = row0 + load_r0; \
    i64 gw0 = col0 + load_r0, gw1 = col0 + load_r1; \
    if (use_cp_async && kbase + load_c + 8 <= K) { \
      if (ga0 < M) { \
        unsigned long long sa0 = ptx_smem_addr(&g_bf16A64[ST][load_r0][load_c]); \
        const void *pa0 = (const void *)(A + ga0 * lda + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sa0), "l"(pa0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16A64[ST][load_r0][load_c]) = (u32x4){0,0,0,0}; \
      } \
      if (gw0 < N) { \
        unsigned long long sb0 = ptx_smem_addr(&g_bf16B64[ST][load_r0][load_c]); \
        const void *pb0 = (const void *)(W_nk + gw0 * ldw + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sb0), "l"(pb0) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16B64[ST][load_r0][load_c]) = (u32x4){0,0,0,0}; \
      } \
      if (gw1 < N) { \
        unsigned long long sb1 = ptx_smem_addr(&g_bf16B64[ST][load_r1][load_c]); \
        const void *pb1 = (const void *)(W_nk + gw1 * ldw + kbase + load_c); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sb1), "l"(pb1) : "memory"); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_bf16B64[ST][load_r1][load_c]) = (u32x4){0,0,0,0}; \
      } \
    } else { \
      for (int e = 0; e < 8; ++e) { \
        i64 kk = kbase + load_c + e; \
        g_bf16A64[ST][load_r0][load_c + e] = (ga0 < M && kk < K) ? A[ga0 * lda + kk] : (u16)0; \
        g_bf16B64[ST][load_r0][load_c + e] = (gw0 < N && kk < K) ? W_nk[gw0 * ldw + kk] : (u16)0; \
        g_bf16B64[ST][load_r1][load_c + e] = (gw1 < N && kk < K) ? W_nk[gw1 * ldw + kk] : (u16)0; \
      } \
    } \
  } while (0)

  if (num_tiles > 0) {
    LOAD_BF16_M64(0, 0);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt & 1, nxt = cur ^ 1;
    if (kt + 1 < num_tiles) {
      LOAD_BF16_M64(nxt, kt + 1);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 16;
      u32 a0[2], a1[2], a2[2], a3[2];
      u32 b0[4], b1[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A64[cur][r][koff + t2]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A64[cur][r + 8][koff + t2]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A64[cur][r][koff + t2 + 8]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16A64[cur][r + 8][koff + t2 + 8]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = wn * 32 + ni * 8 + g;
        b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16B64[cur][c][koff + t2]);
        b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_bf16B64[cur][c][koff + t2 + 8]);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]),
              "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
              "r"(b0[ni]), "r"(b1[ni]));
        }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_BF16_M64

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 r0 = row0 + wm * 32 + mi * 16 + g;
    i64 r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 c0 = col0 + wn * 32 + ni * 8 + t2;
      i64 c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N) C[r0 * ldc + c0] = beta_zero ? acc[mi][ni][0] : (C[r0 * ldc + c0] + acc[mi][ni][0]);
        if (c1 < N) C[r0 * ldc + c1] = beta_zero ? acc[mi][ni][1] : (C[r0 * ldc + c1] + acc[mi][ni][1]);
      }
      if (r1 < M) {
        if (c0 < N) C[r1 * ldc + c0] = beta_zero ? acc[mi][ni][2] : (C[r1 * ldc + c0] + acc[mi][ni][2]);
        if (c1 < N) C[r1 * ldc + c1] = beta_zero ? acc[mi][ni][3] : (C[r1 * ldc + c1] + acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Route G+ Kernel 21: 64x64 CTA FP8 E4M3FN Tensor Core GEMM (`M <= 64`!)
//   Block: 128 threads = 4 warps (2 warp-rows x 2 warp-cols, each warp 32x32)
//   Shared Mem: 2 x (64x80 + 64x80) u8 = 20,480 B (high SM occupancy!)
// ============================================================================
__attribute__((address_space(3))) static u8 g_fp8A64[2][64][80];
__attribute__((address_space(3))) static u8 g_fp8B64[2][64][80];

__attribute__((nvptx_kernel))
void aether_ptx_gemm_fp8_e4m3_mma_m64(const u8 *A_fp8, i64 lda, float scale_A,
                                      const u8 *W_nk_fp8, i64 ldw,
                                      const void *S_w, i64 lds, int is_ue8m0,
                                      float *C, i64 ldc,
                                      i64 M, i64 N, i64 K, int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 1;   // 0..1 -> 32 rows each (2 x 32 = 64)
  int wn = warp_id & 1;    // 0..1 -> 32 cols each (2 x 32 = 64)
  int g = lane >> 2;
  int t4 = (lane & 3) * 4;

  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;
  i64 nb = col0 >> 7;

  float acc[2][4][4];
  float blk_acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
      blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
    }

  // 128 threads load 64x64 (4096 B = 256 x 16B -> 2 chunks/thread!)
  int r0 = tid >> 2;        // 0..31
  int r1 = r0 + 32;         // 32..63
  int c16 = (tid & 3) * 16; // 0, 16, 32, 48

  int num_tiles = (int)((K + 63) / 64);
  int use_cp_async = ((K & 15) == 0 && (lda & 15) == 0 && (ldw & 15) == 0);

  #define LOAD_FP8_M64(ST, KT) do { \
    i64 kbase = (i64)(KT) * 64; \
    i64 ga0 = row0 + r0, ga1 = row0 + r1; \
    i64 gw0 = col0 + r0, gw1 = col0 + r1; \
    if (use_cp_async && kbase + c16 + 16 <= K) { \
      if (ga0 < M) { \
        unsigned long long s0 = ptx_smem_addr(&g_fp8A64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s0), "l"((const void *)(A_fp8 + ga0 * lda + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8A64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (ga1 < M) { \
        unsigned long long s1 = ptx_smem_addr(&g_fp8A64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s1), "l"((const void *)(A_fp8 + ga1 * lda + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8A64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
      if (gw0 < N) { \
        unsigned long long b0 = ptx_smem_addr(&g_fp8B64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b0), "l"((const void *)(W_nk_fp8 + gw0 * ldw + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8B64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (gw1 < N) { \
        unsigned long long b1 = ptx_smem_addr(&g_fp8B64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b1), "l"((const void *)(W_nk_fp8 + gw1 * ldw + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8B64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
    } else { \
      for (int e = 0; e < 16; ++e) { \
        i64 kk = kbase + c16 + e; \
        g_fp8A64[ST][r0][c16 + e] = (ga0 < M && kk < K) ? A_fp8[ga0 * lda + kk] : (u8)0; \
        g_fp8A64[ST][r1][c16 + e] = (ga1 < M && kk < K) ? A_fp8[ga1 * lda + kk] : (u8)0; \
        g_fp8B64[ST][r0][c16 + e] = (gw0 < N && kk < K) ? W_nk_fp8[gw0 * ldw + kk] : (u8)0; \
        g_fp8B64[ST][r1][c16 + e] = (gw1 < N && kk < K) ? W_nk_fp8[gw1 * ldw + kk] : (u8)0; \
      } \
    } \
  } while (0)

  if (num_tiles > 0) {
    LOAD_FP8_M64(0, 0);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt & 1, nxt = cur ^ 1;
    if (kt + 1 < num_tiles) {
      LOAD_FP8_M64(nxt, kt + 1);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 32;
      u32 a0[2], a1[2], a2[2], a3[2];
      u32 b0[4], b1[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r][koff + t4]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r + 8][koff + t4]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r][koff + t4 + 16]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r + 8][koff + t4 + 16]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = wn * 32 + ni * 8 + g;
        b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8B64[cur][c][koff + t4]);
        b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8B64[cur][c][koff + t4 + 16]);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(blk_acc[mi][ni][0]), "+f"(blk_acc[mi][ni][1]),
              "+f"(blk_acc[mi][ni][2]), "+f"(blk_acc[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
              "r"(b0[ni]), "r"(b1[ni]));
        }
    }

    if ((kt & 1) == 1 || kt == num_tiles - 1) {
      i64 kb = (i64)(kt >> 1);
      float sw = is_ue8m0
          ? ptx_ue8m0_to_f32(((const u8 *)S_w)[nb * lds + kb])
          : ((const float *)S_w)[nb * lds + kb];
      float cs = scale_A * sw;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc[mi][ni][0] += blk_acc[mi][ni][0] * cs;
          acc[mi][ni][1] += blk_acc[mi][ni][1] * cs;
          acc[mi][ni][2] += blk_acc[mi][ni][2] * cs;
          acc[mi][ni][3] += blk_acc[mi][ni][3] * cs;
          blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
          blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
        }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_FP8_M64

  int t2 = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 rr0 = row0 + wm * 32 + mi * 16 + g;
    i64 rr1 = rr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 cc0 = col0 + wn * 32 + ni * 8 + t2;
      i64 cc1 = cc0 + 1;
      if (rr0 < M) {
        if (cc0 < N) C[rr0 * ldc + cc0] = beta_zero ? acc[mi][ni][0] : (C[rr0 * ldc + cc0] + acc[mi][ni][0]);
        if (cc1 < N) C[rr0 * ldc + cc1] = beta_zero ? acc[mi][ni][1] : (C[rr0 * ldc + cc1] + acc[mi][ni][1]);
      }
      if (rr1 < M) {
        if (cc0 < N) C[rr1 * ldc + cc0] = beta_zero ? acc[mi][ni][2] : (C[rr1 * ldc + cc0] + acc[mi][ni][2]);
        if (cc1 < N) C[rr1 * ldc + cc1] = beta_zero ? acc[mi][ni][3] : (C[rr1 * ldc + cc1] + acc[mi][ni][3]);
      }
    }
  }
}

// ============================================================================
// Route G+ Kernel 22 & 23: Fused RMSNorm -> BF16/FP8 & Fused Add+RMSNorm -> BF16/FP8
//   out_mode: 0 = f32, 1 = bf16, 2 = fp8_e4m3 (eliminates ALL cast kernels!)
// ============================================================================
__attribute__((address_space(3))) static float g_rmsGPlus[8];

__attribute__((nvptx_kernel))
void aether_ptx_add_rmsnorm_fused(float *X, const float *Resid, const float *W,
                                  float *Out_f32, void *Out_low,
                                  i64 M, i64 D, float eps, int do_add, int out_mode) {
  int row = __nvvm_read_ptx_sreg_ctaid_x();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  if ((i64)row >= M) return;

  float *xrow = X + (i64)row * D;
  const float *rrow = Resid ? (Resid + (i64)row * D) : (const float *)0;

  float sumsq = 0.0f;
  for (i64 d = (i64)tid; d < D; d += 256) {
    float v = do_add ? (xrow[d] + rrow[d]) : xrow[d];
    if (do_add) xrow[d] = v;
    sumsq += v * v;
  }
  sumsq = ptx_warp_reduce_sum(sumsq);
  if ((tid & 31) == 0) g_rmsGPlus[tid >> 5] = sumsq;
  __asm__ volatile("bar.sync 0;" ::: "memory");

  float total = 0.0f;
  if (tid < 32) {
    float v = (tid < 8) ? g_rmsGPlus[tid] : 0.0f;
    v = ptx_warp_reduce_sum(v);
    if (tid == 0) g_rmsGPlus[0] = ptx_rsqrt_f32(v / (float)D + eps);
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");
  total = g_rmsGPlus[0];

  if (out_mode == 0) {
    float *yrow = Out_f32 + (i64)row * D;
    for (i64 d = (i64)tid; d < D; d += 256) yrow[d] = xrow[d] * total * W[d];
  } else if (out_mode == 1) {
    u16 *yrow = (u16 *)Out_low + (i64)row * D;
    for (i64 d = (i64)tid; d < D; d += 256) yrow[d] = ptx_f32_to_bf16(xrow[d] * total * W[d]);
  } else {
    u8 *yrow = (u8 *)Out_low + (i64)row * D;
    for (i64 d = (i64)tid; d < D; d += 256) yrow[d] = ptx_f32_to_fp8_e4m3_rn(xrow[d] * total * W[d]);
  }
}

// ============================================================================
// Route G+ Kernel 24: Fused SwiGLU-Concat -> direct F32 / BF16 / FP8 output
//   Reads [M, 2*I] concatenated output of 1 fused Gate+Up GEMM (row m: Gate[0..I-1], Up[I..2*I-1])
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_swiglu_concat_fused(const float *GateUp, float *Out_f32, void *Out_low,
                                    i64 M, i64 I, int out_mode) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  i64 total = M * I;
  if (idx >= total) return;
  i64 row = idx / I;
  i64 col = idx - row * I;
  const float *base = GateUp + row * (2 * I);
  float g = base[col];
  float u = base[I + col];
  float y = (g / (1.0f + ptx_exp_f32(-g))) * u;
  if (out_mode == 0) {
    Out_f32[idx] = y;
  } else if (out_mode == 1) {
    ((u16 *)Out_low)[idx] = ptx_f32_to_bf16(y);
  } else {
    ((u8 *)Out_low)[idx] = ptx_f32_to_fp8_e4m3_rn(y);
  }
}

// ============================================================================
// Route G+ Kernel 25: Fused QKV-Slice NeoX RoPE + Native BF16 Paged KV Append!
//   Reads concatenated QKV[total_q, q_dim + 2*kv_dim] (output of 1 fused QKV GEMM!),
//   applies RoPE to Q (writes Q_out[total_q, q_dim]), applies RoPE to K & casts K,V
//   directly into BF16 Paged KV Pool `K_slab_bf16` / `V_slab_bf16` in ONE kernel!
//   Grid:  (total_q, num_q_heads + num_kv_heads, 1)
//   Block: (head_dim / 2, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_rope_and_kv_append_bf16(
    const float *QKV_concat,
    float *Q_out,
    u16 *K_slab_bf16,
    u16 *V_slab_bf16,
    const float *cos_tab,
    const float *sin_tab,
    const int *block_tables,
    const int *seq_ids,
    const int *q_positions,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq) {
  int qi = __nvvm_read_ptx_sreg_ctaid_x();
  int hid = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int half = head_dim >> 1;
  if (tid >= half) return;

  int pos = q_positions[qi];
  float c = cos_tab[(i64)pos * (i64)half + (i64)tid];
  float s = sin_tab[(i64)pos * (i64)half + (i64)tid];

  i64 q_dim = (i64)num_q_heads * (i64)head_dim;
  i64 kv_dim = (i64)num_kv_heads * (i64)head_dim;
  i64 qkv_stride = q_dim + 2 * kv_dim;
  const float *row = QKV_concat + (i64)qi * qkv_stride;

  if (hid < num_q_heads) {
    const float *qsrc = row + (i64)hid * (i64)head_dim;
    float *qdst = Q_out + ((i64)qi * (i64)num_q_heads + (i64)hid) * (i64)head_dim;
    float x0 = qsrc[tid], x1 = qsrc[tid + half];
    qdst[tid] = x0 * c - x1 * s;
    qdst[tid + half] = x1 * c + x0 * s;
  } else {
    int kvh = hid - num_q_heads;
    int sid = seq_ids[qi];
    int lb = pos / block_size;
    int off = pos - lb * block_size;
    int pb = block_tables[(i64)sid * (i64)max_blocks_per_seq + (i64)lb];
    if (pb < 0) return;

    const float *ksrc = row + q_dim + (i64)kvh * (i64)head_dim;
    const float *vsrc = row + q_dim + kv_dim + (i64)kvh * (i64)head_dim;
    i64 block_elems = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
    i64 dst_base = (i64)pb * block_elems +
                   ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;

    float k0 = ksrc[tid], k1 = ksrc[tid + half];
    K_slab_bf16[dst_base + tid] = ptx_f32_to_bf16(k0 * c - k1 * s);
    K_slab_bf16[dst_base + tid + half] = ptx_f32_to_bf16(k1 * c + k0 * s);
    V_slab_bf16[dst_base + tid] = ptx_f32_to_bf16(vsrc[tid]);
    V_slab_bf16[dst_base + tid + half] = ptx_f32_to_bf16(vsrc[tid + half]);
  }
}

// ============================================================================
// Route G+ Kernel 26: 8-Warp FlashDecoding Ragged PagedAttention on NATIVE BF16 KV!
//   - Cuts KV Cache VRAM & HBM3e bandwidth by 2x vs FP32 KV!
//   - Directly writes F32 (out_mode=0), BF16 (out_mode=1), or FP8 (out_mode=2)
//     so O-Proj Tensor Core MMA needs ZERO cast kernel!
// ============================================================================
__attribute__((address_space(3))) static float g_fdBfM[8];
__attribute__((address_space(3))) static float g_fdBfL[8];
__attribute__((address_space(3))) static float g_fdBfO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_ragged_paged_attention_bf16(
    const float *Q,
    const u16 *K_slab_bf16,
    const u16 *V_slab_bf16,
    const int *block_tables,
    const int *seq_ids,
    const int *q_positions,
    float *O_f32,
    void *O_low,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    int window_tokens,
    float scale,
    int out_mode) {
  int q_idx = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();

  int seq_id = seq_ids[q_idx];
  int q_pos = q_positions[q_idx];
  int group = num_q_heads / num_kv_heads;
  int kvh = qh / group;
  int start_pos = (window_tokens > 0 && q_pos >= window_tokens) ? (q_pos - window_tokens + 1) : 0;

  i64 q_base = ((i64)q_idx * (i64)num_q_heads + (i64)qh) * (i64)head_dim;
  const float *q_ptr = Q + q_base;

  float q_reg[8], o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  i64 block_elems = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  const int *bt = block_tables + (i64)seq_id * (i64)max_blocks_per_seq;

  for (int t = start_pos + wy; t <= q_pos; t += 8) {
    int lb = t / block_size;
    int off = t - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    i64 kv_base = (i64)pb * block_elems +
                  ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
    const u16 *k_tok = K_slab_bf16 + kv_base;
    const u16 *v_tok = V_slab_bf16 + kv_base;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) part += q_reg[k] * ptx_bf16_to_f32(k_tok[d]);
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p * ptx_bf16_to_f32(v_tok[d]);
    }
  }

  if (lane == 0) {
    g_fdBfM[wy] = m_i;
    g_fdBfL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdBfO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdBfL[w] > 0.0f && g_fdBfM[w] > m_global) m_global = g_fdBfM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdBfL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdBfM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdBfL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdBfO[w][d] * w_sc[w];
        float val = acc * inv_l;
        if (out_mode == 0) O_f32[q_base + d] = val;
        else if (out_mode == 1) ((u16 *)O_low)[q_base + d] = ptx_f32_to_bf16(val);
        else ((u8 *)O_low)[q_base + d] = ptx_f32_to_fp8_e4m3_rn(val);
      }
    }
  }
}


// ============================================================================
// Route H Kernel 27: MLIR `aether.paged_kv_write` Direct GPU Kernel
//   Layout matches Midend `LowerPagedKVWriteOp` exactly:
//     K, V:       [num_tokens, n_kv, head_dim]
//     K_c, V_c:   [num_blocks, block_size, n_kv, head_dim]
//     slot_map:   [num_tokens] (i32; <0 skipped!)
//   Grid:  (num_tokens, n_kv, 1)
//   Block: (min(head_dim, 256), 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_kv_write_f32(
    const float *K, i64 k_st, i64 k_sh,
    const float *V, i64 v_st, i64 v_sh,
    float *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    float *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *slot_mapping,
    int num_tokens, int n_kv, int block_size, int head_dim) {
  int t = __nvvm_read_ptx_sreg_ctaid_x();
  int h = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int ntid = __nvvm_read_ptx_sreg_ntid_x();
  if (t >= num_tokens || h >= n_kv) return;

  int slot = slot_mapping[t];
  if (slot < 0) return;
  int blk = slot / block_size;
  int off = slot - blk * block_size;

  i64 src_k = (i64)t * k_st + (i64)h * k_sh;
  i64 src_v = (i64)t * v_st + (i64)h * v_sh;
  i64 dst_k = (i64)blk * kc_sb + (i64)off * kc_so + (i64)h * kc_sh;
  i64 dst_v = (i64)blk * vc_sb + (i64)off * vc_so + (i64)h * vc_sh;

  for (int d = tid; d < head_dim; d += ntid) {
    K_cache[dst_k + d] = K[src_k + d];
    V_cache[dst_v + d] = V[src_v + d];
  }
}

// ============================================================================
// Route H Kernel 28: MLIR `aether.paged_attention` 8-Warp FlashDecoding GPU Kernel
//   Layout matches Midend `LowerPagedAttentionOp` exactly:
//     Q, Out:     [num_tokens, n_heads, head_dim]
//     K_c, V_c:   [num_blocks, block_size, n_kv, head_dim]
//     block_tbl:  [num_seqs, max_blocks] (i32)
//     ctx_lens:   [num_seqs] (i32)
//     cu_seqlens: [num_seqs + 1] (i32)
//   Grid:  (num_tokens, n_heads, 1)
//   Block: (32, 8, 1) -- 8-Warp FlashDecoding Split-KV + Online-Softmax Merge!
// ============================================================================
__attribute__((address_space(3))) static float g_fdMlirM[8];
__attribute__((address_space(3))) static float g_fdMlirL[8];
__attribute__((address_space(3))) static float g_fdMlirO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_attention_f32(
    const float *Q, i64 q_st, i64 q_sh,
    const float *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    const float *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *block_tables, i64 bt_sr,
    const int *context_lens,
    const int *cu_seqlens_q,
    float *Out, i64 o_st, i64 o_sh,
    int num_tokens, int num_seqs, int n_heads, int n_kv,
    int block_size, int head_dim, float scale, int is_causal) {
  int tok = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  if (tok >= num_tokens || qh >= n_heads) return;

  // Locate owning sequence `s` such that cu_seqlens_q[s] <= tok < cu_seqlens_q[s+1]
  int seq_id = 0;
  int q_start = 0, q_len = 1;
  for (int s = 0; s < num_seqs; ++s) {
    int st = cu_seqlens_q[s];
    int en = cu_seqlens_q[s + 1];
    if (tok >= st && tok < en) {
      seq_id = s;
      q_start = st;
      q_len = en - st;
      break;
    }
  }
  int qi = tok - q_start;
  int ctx_len = context_lens[seq_id];
  int max_k = ctx_len;
  if (is_causal) {
    int bound = (ctx_len - q_len) + qi + 1;
    if (bound < max_k) max_k = bound;
  }
  int kvh = qh / (n_heads / n_kv);

  const float *q_ptr = Q + (i64)tok * q_st + (i64)qh * q_sh;
  float *o_ptr = Out + (i64)tok * o_st + (i64)qh * o_sh;

  float q_reg[8], o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  const int *bt = block_tables + (i64)seq_id * bt_sr;

  for (int pos = wy; pos < max_k; pos += 8) {
    int lb = pos / block_size;
    int off = pos - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    const float *k_tok = K_cache + (i64)pb * kc_sb + (i64)off * kc_so + (i64)kvh * kc_sh;
    const float *v_tok = V_cache + (i64)pb * vc_sb + (i64)off * vc_so + (i64)kvh * vc_sh;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) part += q_reg[k] * k_tok[d];
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p * v_tok[d];
    }
  }

  if (lane == 0) {
    g_fdMlirM[wy] = m_i;
    g_fdMlirL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdMlirO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f && g_fdMlirM[w] > m_global) m_global = g_fdMlirM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdMlirM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdMlirL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdMlirO[w][d] * w_sc[w];
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}


// ============================================================================
// Kernel 29: Fused FP8 E4M3FN Block-128 Gate+Up+SwiGLU GEMV (`M <= 8`)
//            Reads A ONCE via float4, decodes BOTH W_gate & W_up via hardware
//            `cvt.rn.f16x2.e4m3x2`, fuses `silu(gate)*up` directly in warp!
//            Grid: ((inter + bdy - 1) / bdy, 1, 1), Block: (32, bdy, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemv_f32_fp8_b128_gate_up_swiglu(
    const float *A, i64 lda,
    const u8 *Wg_nk, const float *Sg_nk,
    const u8 *Wu_nk, const float *Su_nk,
    i64 ldw, i64 lds,
    float *Act, i64 ldc,
    i64 M, i64 N, i64 K) {
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  int bdy = __nvvm_read_ptx_sreg_ntid_y();
  i64 row_n = (i64)__nvvm_read_ptx_sreg_ctaid_x() * (i64)bdy + (i64)wy;
  if (row_n >= N) return;

  const u8 *wg_row = Wg_nk + row_n * ldw;
  const u8 *wu_row = Wu_nk + row_n * ldw;
  i64 nb = row_n >> 7;
  const float *sg_row = Sg_nk + nb * lds;
  const float *su_row = Su_nk + nb * lds;
  i64 k_blk_end = (K & ~(i64)127);

  for (i64 m = 0; m < M; ++m) {
    const float *a_row = A + m * lda;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (i64 kb_off = 0; kb_off < k_blk_end; kb_off += 128) {
      i64 kb = kb_off >> 7;
      float scg = sg_row[kb];
      float scu = su_row[kb];
      i64 k = kb_off + (i64)lane * 4;
      u32 wg4 = *(const u32 *)(wg_row + k);
      u32 wu4 = *(const u32 *)(wu_row + k);
      f32x4 a4 = *(const f32x4 *)(a_row + k);
      acc_g += ptx_fp8x4_dot_f32x4(wg4, a4) * scg;
      acc_u += ptx_fp8x4_dot_f32x4(wu4, a4) * scu;
    }
    float g = ptx_warp_reduce_sum(acc_g);
    float u = ptx_warp_reduce_sum(acc_u);
    if (lane == 0) {
      float sig = 1.0f / (1.0f + ptx_exp_f32(-g));
      Act[m * ldc + row_n] = (g * sig) * u;
    }
  }
}

// ============================================================================
// Kernel 30: Fused FP8 E4M3FN Block-128 Q+K+V GEMV (`M <= 8`)
//            1 launch computes Q [M, Nq], K [M, Nk], V [M, Nv] reading A ONCE!
//            Grid: ((Nq + Nk + Nv + bdy - 1) / bdy, 1, 1), Block: (32, bdy, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemv_f32_fp8_b128_qkv(
    const float *A, i64 lda,
    const u8 *Wq_nk, const float *Sq_nk,
    const u8 *Wk_nk, const float *Sk_nk,
    const u8 *Wv_nk, const float *Sv_nk,
    i64 ldw, i64 lds,
    float *Q, float *K_out, float *V_out,
    i64 M, i64 Nq, i64 Nk, i64 Nv, i64 K) {
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  int bdy = __nvvm_read_ptx_sreg_ntid_y();
  i64 g_row = (i64)__nvvm_read_ptx_sreg_ctaid_x() * (i64)bdy + (i64)wy;
  i64 tot_n = Nq + Nk + Nv;
  if (g_row >= tot_n) return;

  const u8 *w_row;
  const float *s_base;
  float *dst;
  i64 local_row, dst_ld;
  if (g_row < Nq) {
    local_row = g_row;
    w_row = Wq_nk + local_row * ldw;
    s_base = Sq_nk;
    dst = Q;
    dst_ld = Nq;
  } else if (g_row < Nq + Nk) {
    local_row = g_row - Nq;
    w_row = Wk_nk + local_row * ldw;
    s_base = Sk_nk;
    dst = K_out;
    dst_ld = Nk;
  } else {
    local_row = g_row - Nq - Nk;
    w_row = Wv_nk + local_row * ldw;
    s_base = Sv_nk;
    dst = V_out;
    dst_ld = Nv;
  }
  const float *s_row = s_base + (local_row >> 7) * lds;
  i64 k_blk_end = (K & ~(i64)127);

  for (i64 m = 0; m < M; ++m) {
    const float *a_row = A + m * lda;
    float acc = 0.0f;
    for (i64 kb_off = 0; kb_off < k_blk_end; kb_off += 128) {
      float sc = s_row[kb_off >> 7];
      i64 k = kb_off + (i64)lane * 4;
      u32 w4 = *(const u32 *)(w_row + k);
      f32x4 a4 = *(const f32x4 *)(a_row + k);
      acc += ptx_fp8x4_dot_f32x4(w4, a4) * sc;
    }
    float s = ptx_warp_reduce_sum(acc);
    if (lane == 0) dst[m * dst_ld + local_row] = s;
  }
}

// ============================================================================
// Kernel 31: Split-K 64x64 FP8 E4M3FN Tensor Core MMA (`mma.sync.aligned.m16n8k32`)
//            Saturates all 188 SMs on Blackwell when `(N/64)*(M/64) < 188`!
//            Each `ctaid.z` processes a 128-element-aligned slice of K tiles
//            and writes partial `[M, N]` into `Partial[ctaid.z * M * N]`.
//            Grid: ((N+63)/64, (M+63)/64, split_k), Block: (128, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemm_fp8_e4m3_mma_m64_splitk(
    const u8 *A_fp8, i64 lda, float scale_A,
    const u8 *W_nk_fp8, i64 ldw,
    const void *S_w, i64 lds, int is_ue8m0,
    float *Partial, i64 M, i64 N, i64 K, int split_k) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 1;
  int wn = warp_id & 1;
  int g = lane >> 2;
  int t4 = (lane & 3) * 4;

  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;
  int sk_id = __nvvm_read_ptx_sreg_ctaid_z();
  i64 nb = col0 >> 7;

  // Partition in units of 128-element K-blocks (= 2 tiles of 64) so block scales align cleanly!
  int num_kb = (int)((K + 127) / 128);
  int kb_per = (num_kb + split_k - 1) / split_k;
  int kb_start = sk_id * kb_per;
  int kb_end = kb_start + kb_per;
  if (kb_end > num_kb) kb_end = num_kb;

  int kt_start = kb_start * 2;
  int kt_end = kb_end * 2;
  int total_tiles = (int)((K + 63) / 64);
  if (kt_end > total_tiles) kt_end = total_tiles;

  float acc[2][4][4];
  float blk_acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
      blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
      blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
    }

  int r0 = tid >> 2;
  int r1 = r0 + 32;
  int c16 = (tid & 3) * 16;
  int use_cp_async = ((K & 15) == 0 && (lda & 15) == 0 && (ldw & 15) == 0);

  #define LOAD_FP8_SK(ST, KT) do { \
    i64 kbase = (i64)(KT) * 64; \
    i64 ga0 = row0 + r0, ga1 = row0 + r1; \
    i64 gw0 = col0 + r0, gw1 = col0 + r1; \
    if (use_cp_async && kbase + c16 + 16 <= K) { \
      if (ga0 < M) { \
        unsigned long long s0 = ptx_smem_addr(&g_fp8A64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s0), "l"((const void *)(A_fp8 + ga0 * lda + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8A64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (ga1 < M) { \
        unsigned long long s1 = ptx_smem_addr(&g_fp8A64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s1), "l"((const void *)(A_fp8 + ga1 * lda + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8A64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
      if (gw0 < N) { \
        unsigned long long b0 = ptx_smem_addr(&g_fp8B64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b0), "l"((const void *)(W_nk_fp8 + gw0 * ldw + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8B64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (gw1 < N) { \
        unsigned long long b1 = ptx_smem_addr(&g_fp8B64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b1), "l"((const void *)(W_nk_fp8 + gw1 * ldw + kbase + c16)) : "memory"); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_fp8B64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
    } else { \
      for (int e = 0; e < 16; ++e) { \
        i64 kk = kbase + c16 + e; \
        g_fp8A64[ST][r0][c16 + e] = (ga0 < M && kk < K) ? A_fp8[ga0 * lda + kk] : (u8)0; \
        g_fp8A64[ST][r1][c16 + e] = (ga1 < M && kk < K) ? A_fp8[ga1 * lda + kk] : (u8)0; \
        g_fp8B64[ST][r0][c16 + e] = (gw0 < N && kk < K) ? W_nk_fp8[gw0 * ldw + kk] : (u8)0; \
        g_fp8B64[ST][r1][c16 + e] = (gw1 < N && kk < K) ? W_nk_fp8[gw1 * ldw + kk] : (u8)0; \
      } \
    } \
  } while (0)

  if (kt_start < kt_end) {
    LOAD_FP8_SK(0, kt_start);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = kt_start; kt < kt_end; ++kt) {
    int cur = (kt - kt_start) & 1, nxt = cur ^ 1;
    if (kt + 1 < kt_end) {
      LOAD_FP8_SK(nxt, kt + 1);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp_async) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 32;
      u32 a0[2], a1[2], a2[2], a3[2];
      u32 b0[4], b1[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r][koff + t4]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r + 8][koff + t4]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r][koff + t4 + 16]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8A64[cur][r + 8][koff + t4 + 16]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = wn * 32 + ni * 8 + g;
        b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8B64[cur][c][koff + t4]);
        b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_fp8B64[cur][c][koff + t4 + 16]);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(blk_acc[mi][ni][0]), "+f"(blk_acc[mi][ni][1]),
              "+f"(blk_acc[mi][ni][2]), "+f"(blk_acc[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
              "r"(b0[ni]), "r"(b1[ni]));
        }
    }

    if ((kt & 1) == 1 || kt == kt_end - 1) {
      i64 kb = (i64)(kt >> 1);
      float sw = is_ue8m0
          ? ptx_ue8m0_to_f32(((const u8 *)S_w)[nb * lds + kb])
          : ((const float *)S_w)[nb * lds + kb];
      float cs = scale_A * sw;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc[mi][ni][0] += blk_acc[mi][ni][0] * cs;
          acc[mi][ni][1] += blk_acc[mi][ni][1] * cs;
          acc[mi][ni][2] += blk_acc[mi][ni][2] * cs;
          acc[mi][ni][3] += blk_acc[mi][ni][3] * cs;
          blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
          blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
        }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_FP8_SK

  float *dst = Partial + (i64)sk_id * M * N;
  int t2 = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 rr0 = row0 + wm * 32 + mi * 16 + g;
    i64 rr1 = rr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 cc0 = col0 + wn * 32 + ni * 8 + t2;
      if (rr0 < M && cc0 + 1 < N) {
        dst[rr0 * N + cc0]     = acc[mi][ni][0];
        dst[rr0 * N + cc0 + 1] = acc[mi][ni][1];
      }
      if (rr1 < M && cc0 + 1 < N) {
        dst[rr1 * N + cc0]     = acc[mi][ni][2];
        dst[rr1 * N + cc0 + 1] = acc[mi][ni][3];
      }
    }
  }
}

// ============================================================================
// Kernel 32: Deterministic Split-K Reduction + Optional QKV/SwiGLU Epilogue
//            mode==0: C[M, N] = sum_{s=0..sk-1} Partial[s, M, N]
//            mode==1: Split Q[M, Nq], K[M, Nk], V[M, Nv] (N = Nq + Nk + Nv)
//            mode==2: Act[M, N/2] = silu(Gate) * Up (N = 2 * inter)
//            Grid: ((total_out + 255) / 256, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_reduce_splitk_f32(
    const float *Partial, float *Out0, float *Out1, float *Out2,
    i64 M, i64 N, i64 N0, i64 N1, int split_k, int mode, int beta_zero) {
  i64 idx = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  i64 stride = M * N;
  if (mode == 2) {
    i64 inter = N >> 1;
    if (idx >= M * inter) return;
    i64 m = idx / inter;
    i64 j = idx - m * inter;
    float g = 0.0f, u = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      const float *p = Partial + (i64)s * stride + m * N;
      g += p[j];
      u += p[j + inter];
    }
    float sig = 1.0f / (1.0f + ptx_exp_f32(-g));
    Out0[idx] = (g * sig) * u;
    return;
  }
  if (idx >= stride) return;
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) sum += Partial[(i64)s * stride + idx];
  if (mode == 0) {
    Out0[idx] = beta_zero ? sum : (Out0[idx] + sum);
  } else {
    i64 m = idx / N;
    i64 c = idx - m * N;
    if (c < N0) Out0[m * N0 + c] = sum;
    else if (c < N0 + N1) Out1[m * N1 + (c - N0)] = sum;
    else Out2[m * (N - N0 - N1) + (c - N0 - N1)] = sum;
  }
}

// ============================================================================
// Kernel 33: Native BF16 MLIR 4D PagedKVWrite
//            Converts FP32 K/V [num_tokens, n_kv, hd] -> BF16 K/V cache
//            [num_blocks, block_size, n_kv, hd] (50% VRAM, 2x KV bandwidth!)
//            Grid: (num_tokens, n_kv, 1), Block: (min(hd, 256), 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_kv_write_bf16(
    const float *K, i64 k_st, i64 k_sh,
    const float *V, i64 v_st, i64 v_sh,
    u16 *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    u16 *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *slot_mapping,
    int num_tokens, int n_kv, int block_size, int head_dim) {
  int t = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int h = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int tid = (int)__nvvm_read_ptx_sreg_tid_x();
  if (t >= num_tokens || h >= n_kv) return;
  int slot = slot_mapping[t];
  if (slot < 0) return;
  int blk = slot / block_size;
  int off = slot - blk * block_size;
  const float *ks = K + (i64)t * k_st + (i64)h * k_sh;
  const float *vs = V + (i64)t * v_st + (i64)h * v_sh;
  u16 *kd = K_cache + (i64)blk * kc_sb + (i64)off * kc_so + (i64)h * kc_sh;
  u16 *vd = V_cache + (i64)blk * vc_sb + (i64)off * vc_so + (i64)h * vc_sh;
  for (int d = tid; d < head_dim; d += 256) {
    kd[d] = ptx_f32_to_bf16(ks[d]);
    vd[d] = ptx_f32_to_bf16(vs[d]);
  }
}

// ============================================================================
// Kernel 34: 8-Warp FlashDecoding Split-KV GQA PagedAttention over BF16 4D KV
//            Grid: (num_tokens, n_heads, 1), Block: (32, 8, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_attention_bf16(
    const float *Q, i64 q_st, i64 q_sh,
    const u16 *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    const u16 *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *block_tables, i64 bt_sr,
    const int *context_lens,
    const int *cu_seqlens_q,
    float *O, i64 o_st, i64 o_sh,
    int num_tokens, int num_seqs, int n_heads, int n_kv,
    int block_size, int head_dim, float scale, int is_causal) {
  int tok = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int h = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int lane = (int)__nvvm_read_ptx_sreg_tid_x();
  int wy = (int)__nvvm_read_ptx_sreg_tid_y();
  if (tok >= num_tokens || h >= n_heads) return;

  int seq = 0;
  for (int s = 0; s < num_seqs; ++s) {
    if (tok >= cu_seqlens_q[s] && tok < cu_seqlens_q[s + 1]) {
      seq = s;
      break;
    }
  }
  int q_start = cu_seqlens_q[seq];
  int q_end = cu_seqlens_q[seq + 1];
  int q_len = q_end - q_start;
  int qi = tok - q_start;
  int ctx_len = context_lens[seq];
  int max_k = is_causal ? (ctx_len - q_len + qi + 1) : ctx_len;
  if (max_k > ctx_len) max_k = ctx_len;
  if (max_k < 0) max_k = 0;

  int gqa_group = n_heads / n_kv;
  int kv_h = h / gqa_group;
  const float *q_ptr = Q + (i64)tok * q_st + (i64)h * q_sh;
  const int *bt = block_tables + (i64)seq * bt_sr;
  float *o_ptr = O + (i64)tok * o_st + (i64)h * o_sh;

  float q_reg[8];
  float o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  for (int pos = wy; pos < max_k; pos += 8) {
    int lb = pos / block_size;
    int bo = pos - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;
    const u16 *k_ptr = K_cache + (i64)pb * kc_sb + (i64)bo * kc_so + (i64)kv_h * kc_sh;
    const u16 *v_ptr = V_cache + (i64)pb * vc_sb + (i64)bo * vc_so + (i64)kv_h * vc_sh;
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) dot += q_reg[k] * ptx_bf16_to_f32(k_ptr[d]);
    }
    float score = ptx_warp_reduce_sum(dot) * scale;
    float m_new = (score > m_i) ? score : m_i;
    float alpha = (l_i > 0.0f) ? ptx_exp_f32(m_i - m_new) : 0.0f;
    float p_val = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p_val;
    m_i = m_new;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p_val * ptx_bf16_to_f32(v_ptr[d]);
    }
  }

  if (lane == 0) {
    g_fdMlirM[wy] = m_i;
    g_fdMlirL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdMlirO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f && g_fdMlirM[w] > m_global) m_global = g_fdMlirM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdMlirM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdMlirL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdMlirO[w][d] * w_sc[w];
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}


// ============================================================================
// Kernel 35: MLIR Embedding Lookup (`aether.embedding`)
//            Supports both i32 (`is_i64==0`) and i64 (`is_i64==1`) token IDs.
//            Grid: (num_tokens, (D + 255) / 256, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_embed_f32(
    const void *indices, const float *table, float *out,
    i64 num_tokens, i64 vocab_size, i64 D, int is_i64) {
  i64 t = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  i64 d = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 256 + (i64)__nvvm_read_ptx_sreg_tid_x();
  if (t >= num_tokens || d >= D) return;
  i64 tok = is_i64 ? ((const i64 *)indices)[t] : (i64)((const int *)indices)[t];
  if (tok < 0) tok = 0;
  if (tok >= vocab_size) tok = vocab_size - 1;
  out[t * D + d] = table[tok * D + d];
}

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

__attribute__((nvptx_kernel))
void aether_ptx_mlir_neox_rope_f32(
    const float *X, i64 x_st, i64 x_sh,
    const void *positions,
    float *Y, i64 y_st, i64 y_sh,
    i64 num_tokens, i64 num_heads, i64 head_dim,
    float rope_theta, int is_i64) {
  i64 t = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  i64 h = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  i64 i = (i64)__nvvm_read_ptx_sreg_tid_x();
  i64 half = head_dim >> 1;
  if (t >= num_tokens || h >= num_heads || i >= half) return;
  i64 pos = is_i64 ? ((const i64 *)positions)[t] : (i64)((const int *)positions)[t];
  float exp_arg = -((float)(2 * i) / (float)head_dim) * ptx_lg2_f32(rope_theta);
  float inv_freq = ptx_ex2_f32(exp_arg);
  float angle = (float)pos * inv_freq;
  float c = ptx_cos_f32(angle);
  float s = ptx_sin_f32(angle);
  const float *xs = X + t * x_st + h * x_sh;
  float *ys = Y + t * y_st + h * y_sh;
  float x0 = xs[i];
  float x1 = xs[i + half];
  ys[i]        = x0 * c - x1 * s;
  ys[i + half] = x1 * c + x0 * s;
}
