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
  int q_idx = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x();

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

  // Support head_dim up to 256 entirely in registers (8 regs/lane)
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

  for (int t = start_pos; t <= q_pos; ++t) {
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

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) {
      o_ptr[d] = o_reg[k] * inv_l;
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
