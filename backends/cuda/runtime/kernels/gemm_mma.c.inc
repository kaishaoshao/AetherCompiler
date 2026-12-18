// AetherCompiler NVPTX64 GEMM / Tensor Core MMA / Split-K Kernels (9 kernels)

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
