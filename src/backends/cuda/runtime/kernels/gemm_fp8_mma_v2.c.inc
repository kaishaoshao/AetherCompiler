// AetherCompiler NVPTX64 Pure cp.async FP8-Input Direct-Epilogue Tensor Core MMA Kernels
//   - Kernel 39: 64x64 FP8 MMA with direct Q/K/V split epilogue (split_k=1 -> 0 reduce_splitk!)
//   - Kernel 40: 64x32 Fused Gate+Up+SwiGLU FP8 MMA (1 CTA shares A_fp8 across Gate[32] & Up[32],
//                computes silu(Gate)*Up in registers -> 0 dSk HBM scratch, 0 reduce_splitk!)

__attribute__((address_space(3), aligned(16))) static u8 g_v2A64[2][64][80];
__attribute__((address_space(3), aligned(16))) static u8 g_v2Bg32[2][32][80];
__attribute__((address_space(3), aligned(16))) static u8 g_v2Bu32[2][32][80];

// ============================================================================
// Kernel 39: 64x64 Pure cp.async FP8 MMA (`m16n8k32`) with Direct Q/K/V Split
//            Grid: (ceil(Ntot/64), ceil(M/64), 1), Block: (128, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemm_fp8_mma_m64n32_f32in(
    const u8 *A_fp8, i64 lda,
    const u8 *W_nk_fp8, i64 ldw,
    const float *S_w, i64 lds,
    float *Out0, float *Out1, float *Out2,
    i64 M, i64 N, i64 N0, i64 N1, i64 K,
    int split_k, int mode, int beta_zero) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 1;      // 0..1 -> 32 rows each
  int wn = warp_id & 1;       // 0..1 -> 32 cols each
  int g = lane >> 2;          // 0..7
  int t4 = (lane & 3) * 4;    // 0, 4, 8, 12

  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 64;
  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  int sk_id = (int)__nvvm_read_ptx_sreg_ctaid_z();
  if (col0 >= N || row0 >= M) return;
  i64 nb = col0 >> 7;

  int num_k128 = (int)((K + 127) / 128);
  int num_ktiles = (int)((K + 63) / 64);
  int k128_per = (num_k128 + split_k - 1) / split_k;
  int kt_start = (sk_id * k128_per) * 2;
  int kt_end = ((sk_id + 1) * k128_per) * 2;
  if (kt_end > num_ktiles) kt_end = num_ktiles;
  if (kt_start >= kt_end) return;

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

  int r0 = tid >> 2;           // 0..31
  int r1 = r0 + 32;            // 32..63
  int c16 = (tid & 3) * 16;    // 0, 16, 32, 48
  int use_cp = ((K & 15) == 0 && (lda & 15) == 0 && (ldw & 15) == 0);

  #define LOAD_V2_64(ST, KT) do { \
    i64 kbase = (i64)(KT) * 64; \
    i64 ga0 = row0 + r0, ga1 = row0 + r1; \
    i64 gw0 = col0 + r0, gw1 = col0 + r1; \
    if (use_cp) { \
      if (ga0 < M && kbase + c16 + 15 < K) { \
        unsigned long long s0 = ptx_smem_addr(&g_v2A64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s0), "l"((const void *)(A_fp8 + ga0 * lda + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2A64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (ga1 < M && kbase + c16 + 15 < K) { \
        unsigned long long s1 = ptx_smem_addr(&g_v2A64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s1), "l"((const void *)(A_fp8 + ga1 * lda + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2A64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
      if (gw0 < N && kbase + c16 + 15 < K) { \
        unsigned long long b0 = ptx_smem_addr(&g_v2Bg32[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b0), "l"((const void *)(W_nk_fp8 + gw0 * ldw + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2Bg32[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (gw1 < N && kbase + c16 + 15 < K) { \
        unsigned long long b1 = ptx_smem_addr(&g_v2Bu32[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(b1), "l"((const void *)(W_nk_fp8 + gw1 * ldw + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2Bu32[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
    } else { \
      for (int e = 0; e < 16; ++e) { \
        i64 kk = kbase + c16 + e; \
        g_v2A64[ST][r0][c16 + e] = (ga0 < M && kk < K) ? A_fp8[ga0 * lda + kk] : (u8)0; \
        g_v2A64[ST][r1][c16 + e] = (ga1 < M && kk < K) ? A_fp8[ga1 * lda + kk] : (u8)0; \
        g_v2Bg32[ST][r0][c16 + e] = (gw0 < N && kk < K) ? W_nk_fp8[gw0 * ldw + kk] : (u8)0; \
        g_v2Bu32[ST][r0][c16 + e] = (gw1 < N && kk < K) ? W_nk_fp8[gw1 * ldw + kk] : (u8)0; \
      } \
    } \
  } while (0)

  LOAD_V2_64(0, kt_start);
  if (use_cp) __asm__ volatile("cp.async.commit_group;" ::: "memory");

  for (int kt = kt_start; kt < kt_end; ++kt) {
    int cur = (kt - kt_start) & 1;
    int nxt = cur ^ 1;
    if (kt + 1 < kt_end) {
      LOAD_V2_64(nxt, kt + 1);
      if (use_cp) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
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
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r][koff + t4]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r + 8][koff + t4]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r][koff + t4 + 16]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r + 8][koff + t4 + 16]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c = ni * 8 + g;
        if (wn == 0) {
          b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bg32[cur][c][koff + t4]);
          b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bg32[cur][c][koff + t4 + 16]);
        } else {
          b0[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bu32[cur][c][koff + t4]);
          b1[ni] = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bu32[cur][c][koff + t4 + 16]);
        }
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
      float sw = S_w[nb * lds + kb];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          acc[mi][ni][0] += blk_acc[mi][ni][0] * sw;
          acc[mi][ni][1] += blk_acc[mi][ni][1] * sw;
          acc[mi][ni][2] += blk_acc[mi][ni][2] * sw;
          acc[mi][ni][3] += blk_acc[mi][ni][3] * sw;
          blk_acc[mi][ni][0] = 0.0f; blk_acc[mi][ni][1] = 0.0f;
          blk_acc[mi][ni][2] = 0.0f; blk_acc[mi][ni][3] = 0.0f;
        }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_V2_64

  int t2 = (lane & 3) * 2;
  if (mode == 1 && split_k == 1) {
    float *target = Out0;
    i64 ld_t = N0, col_off = 0;
    if (col0 >= N0 + N1) { target = Out2; ld_t = N - N0 - N1; col_off = N0 + N1; }
    else if (col0 >= N0) { target = Out1; ld_t = N1; col_off = N0; }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      i64 rr0 = row0 + wm * 32 + mi * 16 + g;
      i64 rr1 = rr0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        i64 cc0 = (col0 - col_off) + wn * 32 + ni * 8 + t2;
        if (rr0 < M && cc0 + 1 < ld_t) {
          target[rr0 * ld_t + cc0]     = acc[mi][ni][0];
          target[rr0 * ld_t + cc0 + 1] = acc[mi][ni][1];
        }
        if (rr1 < M && cc0 + 1 < ld_t) {
          target[rr1 * ld_t + cc0]     = acc[mi][ni][2];
          target[rr1 * ld_t + cc0 + 1] = acc[mi][ni][3];
        }
      }
    }
  } else {
    float *dst = (split_k > 1) ? (Out0 + (i64)sk_id * M * N) : Out0;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      i64 rr0 = row0 + wm * 32 + mi * 16 + g;
      i64 rr1 = rr0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        i64 cc0 = col0 + wn * 32 + ni * 8 + t2;
        if (rr0 < M && cc0 + 1 < N) {
          if (split_k > 1 || beta_zero) {
            dst[rr0 * N + cc0]     = acc[mi][ni][0];
            dst[rr0 * N + cc0 + 1] = acc[mi][ni][1];
          } else {
            dst[rr0 * N + cc0]     += acc[mi][ni][0];
            dst[rr0 * N + cc0 + 1] += acc[mi][ni][1];
          }
        }
        if (rr1 < M && cc0 + 1 < N) {
          if (split_k > 1 || beta_zero) {
            dst[rr1 * N + cc0]     = acc[mi][ni][2];
            dst[rr1 * N + cc0 + 1] = acc[mi][ni][3];
          } else {
            dst[rr1 * N + cc0]     += acc[mi][ni][2];
            dst[rr1 * N + cc0 + 1] += acc[mi][ni][3];
          }
        }
      }
    }
  }
}

// ============================================================================
// Kernel 40: 64x32 Pure cp.async FP8-Input Fused Gate + Up + SwiGLU Tensor Core MMA
//   - Grid: (ceil(N/32), ceil(M/64), 1) -> 96 CTAs for Qwen3 N=3072, 0 reduce_splitk!
//   - Loads A_fp8[64,64] ONCE via cp.async, shares across Gate[32,64] & Up[32,64]
//   - Computes silu(Gate)*Up right in registers & writes Act[M, N] directly to HBM!
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_gemm_fp8_mma_m64n16_swiglu_f32in(
    const u8 *A_fp8, i64 lda,
    const u8 *Wg_nk, const float *Sg_nk,
    const u8 *Wu_nk, const float *Su_nk,
    i64 ldw, i64 lds,
    float *Act, u8 *Act_fp8, i64 ldc,
    i64 M, i64 N, i64 K) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int wm = warp_id >> 1;    // 0..1 -> 32 rows each
  int wn = warp_id & 1;     // 0..1 -> 16 cols each (32 cols total)
  int g = lane >> 2;        // 0..7
  int t4 = (lane & 3) * 4;  // 0, 4, 8, 12

  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32;
  i64 row0 = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 64;
  if (col0 >= N || row0 >= M) return;
  i64 nb = col0 >> 7;
  int num_ktiles = (int)((K + 63) / 64);

  float g_acc[2][2][4], g_blk[2][2][4];
  float u_acc[2][2][4], u_blk[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        g_acc[mi][ni][d] = 0.0f; g_blk[mi][ni][d] = 0.0f;
        u_acc[mi][ni][d] = 0.0f; u_blk[mi][ni][d] = 0.0f;
      }
    }

  int r0 = tid >> 2;             // 0..31
  int r1 = r0 + 32;              // 32..63
  int c16 = (tid & 3) * 16;      // 0, 16, 32, 48
  int use_cp = ((K & 15) == 0 && (lda & 15) == 0 && (ldw & 15) == 0);

  #define LOAD_V2_SW32(ST, KT) do { \
    i64 kbase = (i64)(KT) * 64; \
    i64 ga0 = row0 + r0, ga1 = row0 + r1; \
    i64 gw0 = col0 + r0; \
    if (use_cp) { \
      if (ga0 < M && kbase + c16 + 15 < K) { \
        unsigned long long s0 = ptx_smem_addr(&g_v2A64[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s0), "l"((const void *)(A_fp8 + ga0 * lda + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2A64[ST][r0][c16]) = (u32x4){0,0,0,0}; } \
      if (ga1 < M && kbase + c16 + 15 < K) { \
        unsigned long long s1 = ptx_smem_addr(&g_v2A64[ST][r1][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(s1), "l"((const void *)(A_fp8 + ga1 * lda + kbase + c16))); \
      } else { *(u32x4 __attribute__((address_space(3))) *)(&g_v2A64[ST][r1][c16]) = (u32x4){0,0,0,0}; } \
      if (gw0 < N && kbase + c16 + 15 < K) { \
        unsigned long long bg = ptx_smem_addr(&g_v2Bg32[ST][r0][c16]); \
        unsigned long long bu = ptx_smem_addr(&g_v2Bu32[ST][r0][c16]); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(bg), "l"((const void *)(Wg_nk + gw0 * ldw + kbase + c16))); \
        __asm__ volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(bu), "l"((const void *)(Wu_nk + gw0 * ldw + kbase + c16))); \
      } else { \
        *(u32x4 __attribute__((address_space(3))) *)(&g_v2Bg32[ST][r0][c16]) = (u32x4){0,0,0,0}; \
        *(u32x4 __attribute__((address_space(3))) *)(&g_v2Bu32[ST][r0][c16]) = (u32x4){0,0,0,0}; \
      } \
    } else { \
      for (int e = 0; e < 16; ++e) { \
        i64 kk = kbase + c16 + e; \
        g_v2A64[ST][r0][c16 + e] = (ga0 < M && kk < K) ? A_fp8[ga0 * lda + kk] : (u8)0; \
        g_v2A64[ST][r1][c16 + e] = (ga1 < M && kk < K) ? A_fp8[ga1 * lda + kk] : (u8)0; \
        g_v2Bg32[ST][r0][c16 + e] = (gw0 < N && kk < K) ? Wg_nk[gw0 * ldw + kk] : (u8)0; \
        g_v2Bu32[ST][r0][c16 + e] = (gw0 < N && kk < K) ? Wu_nk[gw0 * ldw + kk] : (u8)0; \
      } \
    } \
  } while (0)

  LOAD_V2_SW32(0, 0);
  if (use_cp) __asm__ volatile("cp.async.commit_group;" ::: "memory");

  for (int kt = 0; kt < num_ktiles; ++kt) {
    int cur = kt & 1;
    int nxt = cur ^ 1;
    if (kt + 1 < num_ktiles) {
      LOAD_V2_SW32(nxt, kt + 1);
      if (use_cp) __asm__ volatile("cp.async.commit_group;" ::: "memory");
      if (use_cp) __asm__ volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      if (use_cp) __asm__ volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int koff = ks * 32;
      u32 a0[2], a1[2], a2[2], a3[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + g;
        a0[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r][koff + t4]);
        a1[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r + 8][koff + t4]);
        a2[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r][koff + t4 + 16]);
        a3[mi] = *(const u32 __attribute__((address_space(3))) *)(&g_v2A64[cur][r + 8][koff + t4 + 16]);
      }
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        int c = wn * 16 + ni * 8 + g;
        u32 bg0 = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bg32[cur][c][koff + t4]);
        u32 bg1 = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bg32[cur][c][koff + t4 + 16]);
        u32 bu0 = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bu32[cur][c][koff + t4]);
        u32 bu1 = *(const u32 __attribute__((address_space(3))) *)(&g_v2Bu32[cur][c][koff + t4 + 16]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          __asm__ volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(g_blk[mi][ni][0]), "+f"(g_blk[mi][ni][1]), "+f"(g_blk[mi][ni][2]), "+f"(g_blk[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(bg0), "r"(bg1));
          __asm__ volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(u_blk[mi][ni][0]), "+f"(u_blk[mi][ni][1]), "+f"(u_blk[mi][ni][2]), "+f"(u_blk[mi][ni][3])
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(bu0), "r"(bu1));
        }
      }
    }

    if ((kt & 1) == 1 || kt == num_ktiles - 1) {
      i64 kb = (i64)(kt >> 1);
      float swg = Sg_nk[nb * lds + kb];
      float swu = Su_nk[nb * lds + kb];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
          #pragma unroll
          for (int d = 0; d < 4; ++d) {
            g_acc[mi][ni][d] += g_blk[mi][ni][d] * swg; g_blk[mi][ni][d] = 0.0f;
            u_acc[mi][ni][d] += u_blk[mi][ni][d] * swu; u_blk[mi][ni][d] = 0.0f;
          }
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }
  #undef LOAD_V2_SW32

  int t2 = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    i64 rr0 = row0 + wm * 32 + mi * 16 + g;
    i64 rr1 = rr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      i64 cc0 = col0 + wn * 16 + ni * 8 + t2;
      if (rr0 < M && cc0 + 1 < N) {
        float gv0 = g_acc[mi][ni][0], gv1 = g_acc[mi][ni][1];
        float o0 = (gv0 / (1.0f + ptx_exp_f32(-gv0))) * u_acc[mi][ni][0];
        float o1 = (gv1 / (1.0f + ptx_exp_f32(-gv1))) * u_acc[mi][ni][1];
        Act[rr0 * ldc + cc0]     = o0;
        Act[rr0 * ldc + cc0 + 1] = o1;
        if (Act_fp8) *(u16 *)(Act_fp8 + rr0 * ldc + cc0) = ptx_f32x2_to_fp8x2(o0, o1);
      }
      if (rr1 < M && cc0 + 1 < N) {
        float gv2 = g_acc[mi][ni][2], gv3 = g_acc[mi][ni][3];
        float o2 = (gv2 / (1.0f + ptx_exp_f32(-gv2))) * u_acc[mi][ni][2];
        float o3 = (gv3 / (1.0f + ptx_exp_f32(-gv3))) * u_acc[mi][ni][3];
        Act[rr1 * ldc + cc0]     = o2;
        Act[rr1 * ldc + cc0 + 1] = o3;
        if (Act_fp8) *(u16 *)(Act_fp8 + rr1 * ldc + cc0) = ptx_f32x2_to_fp8x2(o2, o3);
      }
    }
  }
}
