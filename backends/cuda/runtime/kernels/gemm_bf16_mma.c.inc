//===----------------------------------------------------------------------===//
// 3-Stage cp.async BF16 Tensor Core MMA Kernels (#20 LM-Head & #45 Fused Argmax)
//===----------------------------------------------------------------------===//

// ============================================================================
// Route G+ Kernel 20: 64x128 CTA BF16 Tensor Core GEMM (`M <= 64` zero-pad!)
//   Block: 256 threads = 8 warps (2 warp-rows x 4 warp-cols, each warp 32x32)
//   Shared Mem: 2 x (64x40 + 128x40) u16 = 30,720 B (16B aligned, 0 spills!)
// ============================================================================
__attribute__((address_space(3), aligned(16))) static u16 g_bf16A64[3][64][40];
__attribute__((address_space(3), aligned(16))) static u16 g_bf16B64[3][128][40];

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
  if (num_tiles > 1) {
    LOAD_BF16_M64(1, 1);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt % 3;
    if (use_cp_async) {
      if (kt + 1 < num_tiles) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
      else __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    if (kt + 2 < num_tiles) {
      int st_nxt = (kt + 2) % 3;
      LOAD_BF16_M64(st_nxt, kt + 2);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
    }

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
  }
  #undef LOAD_BF16_M64

  int vec_store = (beta_zero && (ldc & 1) == 0);
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 r0 = row0 + wm * 32 + mi * 16 + g;
    i64 r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 c0 = col0 + wn * 32 + ni * 8 + t2;
      i64 c1 = c0 + 1;
      if (vec_store && c1 < N) {
        if (r0 < M) *(f32x2 *)(C + r0 * ldc + c0) = (f32x2){acc[mi][ni][0], acc[mi][ni][1]};
        if (r1 < M) *(f32x2 *)(C + r1 * ldc + c0) = (f32x2){acc[mi][ni][2], acc[mi][ni][3]};
      } else {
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
}


// ============================================================================
// #45: Fused 3-Stage BF16 MMA LM-Head + In-Register Block Argmax
//   - Same 3-stage cp.async m16n8k16 BF16 Tensor Core GEMM (BM=64, BN=128, BK=32)
//   - Instead of writing M*N FP32 logits (38.9 MB) to HBM, reduces each block's
//     128 columns in-register + SMEM and writes ONLY M * gridDim.x (val, idx)
//     pairs (607 KB — 64x less HBM traffic!), eliminating the full logits pass!
// ============================================================================
__attribute__((address_space(3))) static float g_bf16AmV[64][4];
__attribute__((address_space(3))) static int g_bf16AmI[64][4];

__attribute__((nvptx_kernel))
void aether_ptx_gemm_bf16_mma_m64_argmax(const u16 *A, i64 lda,
                                         const u16 *W_nk, i64 ldw,
                                         float *BlkVal, int *BlkIdx,
                                         i64 M, i64 N, i64 K) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 2;
  int wn = warp_id & 3;
  int g = lane >> 2;
  int t2 = (lane & 3) * 2;

  i64 bx = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  i64 nblocks = (N + 127) / 128;
  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  i64 col0 = bx * 128;

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  int load_r0 = tid >> 2;
  int load_r1 = load_r0 + 64;
  int load_c = (tid & 3) * 8;
  int num_tiles = (int)((K + 31) / 32);
  int use_cp_async = ((K & 7) == 0 && (lda & 7) == 0 && (ldw & 7) == 0);

  #define LOAD_BF16_AM(ST, KT) do { \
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
    LOAD_BF16_AM(0, 0);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }
  if (num_tiles > 1) {
    LOAD_BF16_AM(1, 1);
    if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
  }

  for (int kt = 0; kt < num_tiles; ++kt) {
    int cur = kt % 3;
    if (use_cp_async) {
      if (kt + 1 < num_tiles) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
      else __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    if (kt + 2 < num_tiles) {
      int st_nxt = (kt + 2) % 3;
      LOAD_BF16_AM(st_nxt, kt + 2);
      if (use_cp_async) __asm__ volatile("cp.async.commit_group;" ::: "memory");
    }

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
  }
  #undef LOAD_BF16_AM

  // In-register + 4-lane warp-shuffle block argmax (zero logits HBM write!)
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int lr0 = wm * 32 + mi * 16 + g;
    int lr1 = lr0 + 8;
    float v0 = -3.40282347e+38f, v1 = -3.40282347e+38f;
    int i0 = 0x7fffffff, i1 = 0x7fffffff;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      i64 c0 = col0 + wn * 32 + ni * 8 + t2;
      i64 c1 = c0 + 1;
      if (c0 < N) {
        if (acc[mi][ni][0] > v0 || (acc[mi][ni][0] == v0 && (int)c0 < i0)) { v0 = acc[mi][ni][0]; i0 = (int)c0; }
        if (acc[mi][ni][2] > v1 || (acc[mi][ni][2] == v1 && (int)c0 < i1)) { v1 = acc[mi][ni][2]; i1 = (int)c0; }
      }
      if (c1 < N) {
        if (acc[mi][ni][1] > v0 || (acc[mi][ni][1] == v0 && (int)c1 < i0)) { v0 = acc[mi][ni][1]; i0 = (int)c1; }
        if (acc[mi][ni][3] > v1 || (acc[mi][ni][3] == v1 && (int)c1 < i1)) { v1 = acc[mi][ni][3]; i1 = (int)c1; }
      }
    }
    // Reduce across the 4 lanes (t2 = 0,2,4,6) sharing row g
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
      float ov0, ov1;
      int oi0, oi1;
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(ov0) : "f"(v0), "r"(off));
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi0) : "r"(i0), "r"(off));
      if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(ov1) : "f"(v1), "r"(off));
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi1) : "r"(i1), "r"(off));
      if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
    }
    if ((lane & 3) == 0) {
      g_bf16AmV[lr0][wn] = v0; g_bf16AmI[lr0][wn] = i0;
      g_bf16AmV[lr1][wn] = v1; g_bf16AmI[lr1][wn] = i1;
    }
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (tid < 64) {
    i64 gr = row0 + tid;
    if (gr < M) {
      float bv = g_bf16AmV[tid][0];
      int bi = g_bf16AmI[tid][0];
      #pragma unroll
      for (int w = 1; w < 4; ++w) {
        float v = g_bf16AmV[tid][w];
        int idx = g_bf16AmI[tid][w];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
      }
      BlkVal[gr * nblocks + bx] = bv;
      BlkIdx[gr * nblocks + bx] = bi;
    }
  }
}
