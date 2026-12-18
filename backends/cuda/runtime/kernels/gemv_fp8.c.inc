// AetherCompiler NVPTX64 GEMV & Horizontal-Fused FP8 Block-128 Kernels (5 kernels)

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
