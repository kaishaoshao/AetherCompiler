//===----------------------------------------------------------------------===//
// Sparse 3D MoE Grouped Matmul NVPTX64 Kernels (#47 & #48) — Zero `.local` Spill
//   Computes Y[s:t, N] = X[s:t, K] @ W[e, K, N] for e in 0..E-1 where
//   [s, t) = [offsets[e], offsets[e+1]). Empty experts (s >= t) exit in O(1)!
//===----------------------------------------------------------------------===//

// #47: General Row-Major FP32 Sparse 3D MoE Grouped GEMM
//   Grid: (ceil(N / 8), E, 1), Block: (32, 8, 1) — 1 warp per output col n
//   4-token register-strip weight reuse + O(1) empty-expert skip!
__attribute__((nvptx_kernel))
void aether_ptx_grouped_gemm_f32(
    const float *X, i64 ldx,
    const float *W_ekn, i64 w_se, i64 w_sk,
    const void *offsets, int is_i64,
    float *Y, i64 ldy,
    i64 E, i64 K, i64 N) {
  i64 e = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  int wy = (int)__nvvm_read_ptx_sreg_tid_y();
  int lane = (int)__nvvm_read_ptx_sreg_tid_x();
  i64 n = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 8 + wy;
  if (e >= E || n >= N) return;

  i64 s = is_i64 ? ((const i64 *)offsets)[e] : (i64)((const int *)offsets)[e];
  i64 t = is_i64 ? ((const i64 *)offsets)[e + 1] : (i64)((const int *)offsets)[e + 1];
  if (s >= t) return;

  const float *We = W_ekn + e * w_se + n;
  i64 m = s;
  for (; m + 3 < t; m += 4) {
    const float *x0 = X + (m + 0) * ldx;
    const float *x1 = X + (m + 1) * ldx;
    const float *x2 = X + (m + 2) * ldx;
    const float *x3 = X + (m + 3) * ldx;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (i64 k = lane; k < K; k += 32) {
      float w = We[k * w_sk];
      a0 += x0[k] * w;
      a1 += x1[k] * w;
      a2 += x2[k] * w;
      a3 += x3[k] * w;
    }
    a0 = ptx_warp_reduce_sum(a0);
    a1 = ptx_warp_reduce_sum(a1);
    a2 = ptx_warp_reduce_sum(a2);
    a3 = ptx_warp_reduce_sum(a3);
    if (lane == 0) {
      Y[(m + 0) * ldy + n] = a0;
      Y[(m + 1) * ldy + n] = a1;
      Y[(m + 2) * ldy + n] = a2;
      Y[(m + 3) * ldy + n] = a3;
    }
  }
  for (; m < t; ++m) {
    const float *xm = X + m * ldx;
    float acc = 0.0f;
    for (i64 k = lane; k < K; k += 32) {
      acc += xm[k] * We[k * w_sk];
    }
    acc = ptx_warp_reduce_sum(acc);
    if (lane == 0) Y[m * ldy + n] = acc;
  }
}

// #48: Coalesced 16B BF16 Sparse 3D MoE Grouped GEMV/GEMM (Packed [E, N, K])
//   Grid: (ceil(N / 8), E, 1), Block: (32, 8, 1) — 512B/warp coalesced reads!
//   2x bandwidth vs FP32, 4-token register-strip weight reuse, O(1) empty skip!
__attribute__((nvptx_kernel))
void aether_ptx_grouped_gemv_bf16_f32(
    const float *X, i64 ldx,
    const u16 *W_enk,
    const void *offsets, int is_i64,
    float *Y, i64 ldy,
    i64 E, i64 K, i64 N) {
  i64 e = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  int wy = (int)__nvvm_read_ptx_sreg_tid_y();
  int lane = (int)__nvvm_read_ptx_sreg_tid_x();
  i64 n = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 8 + wy;
  if (e >= E || n >= N) return;

  i64 s = is_i64 ? ((const i64 *)offsets)[e] : (i64)((const int *)offsets)[e];
  i64 t = is_i64 ? ((const i64 *)offsets)[e + 1] : (i64)((const int *)offsets)[e + 1];
  if (s >= t) return;

  const u16 *Wrow = W_enk + (e * N + n) * K;
  i64 m = s;
  for (; m + 3 < t; m += 4) {
    const float *x0 = X + (m + 0) * ldx;
    const float *x1 = X + (m + 1) * ldx;
    const float *x2 = X + (m + 2) * ldx;
    const float *x3 = X + (m + 3) * ldx;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (i64 k = (i64)lane * 8; k < K; k += 256) {
      u32x4 wraw = *(const u32x4 *)(Wrow + k);
      f32x4 wlo = ptx_bf16x4_to_f32x4((u32x2){wraw.x, wraw.y});
      f32x4 whi = ptx_bf16x4_to_f32x4((u32x2){wraw.z, wraw.w});

      f32x4 v0a = *(const f32x4 *)(x0 + k);
      f32x4 v0b = *(const f32x4 *)(x0 + k + 4);
      a0 += v0a.x * wlo.x + v0a.y * wlo.y + v0a.z * wlo.z + v0a.w * wlo.w
          + v0b.x * whi.x + v0b.y * whi.y + v0b.z * whi.z + v0b.w * whi.w;

      f32x4 v1a = *(const f32x4 *)(x1 + k);
      f32x4 v1b = *(const f32x4 *)(x1 + k + 4);
      a1 += v1a.x * wlo.x + v1a.y * wlo.y + v1a.z * wlo.z + v1a.w * wlo.w
          + v1b.x * whi.x + v1b.y * whi.y + v1b.z * whi.z + v1b.w * whi.w;

      f32x4 v2a = *(const f32x4 *)(x2 + k);
      f32x4 v2b = *(const f32x4 *)(x2 + k + 4);
      a2 += v2a.x * wlo.x + v2a.y * wlo.y + v2a.z * wlo.z + v2a.w * wlo.w
          + v2b.x * whi.x + v2b.y * whi.y + v2b.z * whi.z + v2b.w * whi.w;

      f32x4 v3a = *(const f32x4 *)(x3 + k);
      f32x4 v3b = *(const f32x4 *)(x3 + k + 4);
      a3 += v3a.x * wlo.x + v3a.y * wlo.y + v3a.z * wlo.z + v3a.w * wlo.w
          + v3b.x * whi.x + v3b.y * whi.y + v3b.z * whi.z + v3b.w * whi.w;
    }
    a0 = ptx_warp_reduce_sum(a0);
    a1 = ptx_warp_reduce_sum(a1);
    a2 = ptx_warp_reduce_sum(a2);
    a3 = ptx_warp_reduce_sum(a3);
    if (lane == 0) {
      Y[(m + 0) * ldy + n] = a0;
      Y[(m + 1) * ldy + n] = a1;
      Y[(m + 2) * ldy + n] = a2;
      Y[(m + 3) * ldy + n] = a3;
    }
  }
  for (; m < t; ++m) {
    const float *xm = X + m * ldx;
    float acc = 0.0f;
    for (i64 k = (i64)lane * 8; k < K; k += 256) {
      u32x4 wraw = *(const u32x4 *)(Wrow + k);
      f32x4 wlo = ptx_bf16x4_to_f32x4((u32x2){wraw.x, wraw.y});
      f32x4 whi = ptx_bf16x4_to_f32x4((u32x2){wraw.z, wraw.w});
      f32x4 va = *(const f32x4 *)(xm + k);
      f32x4 vb = *(const f32x4 *)(xm + k + 4);
      acc += va.x * wlo.x + va.y * wlo.y + va.z * wlo.z + va.w * wlo.w
           + vb.x * whi.x + vb.y * whi.y + vb.z * whi.z + vb.w * whi.w;
    }
    acc = ptx_warp_reduce_sum(acc);
    if (lane == 0) Y[m * ldy + n] = acc;
  }
}

// #49: Sparse 3D MoE Grouped FP8 E4M3 Tensor Core MMA (`m16n8k32`, Block-128)
//   Computes Y[s:t, N] = X_fp8[s:t, K] @ W_fp8[e, N, K]^T * S_w[e, N/128, K/128]
//   Grid: (ceil(N / 32), E, 1), Block: (128, 1, 1) — 4 warps, 16x32 tile per loop!
//   Tiny SMEM (1,728 B/CTA), O(1) empty-expert skip, ZERO `.local` register spill!
__attribute__((address_space(3), aligned(16))) static u8 g_moeA16[16][36];
__attribute__((address_space(3), aligned(16))) static u8 g_moeB32[32][36];

static inline __attribute__((always_inline)) u32 moe_load_u32_safe(
    const u8 *base, i64 row, i64 col, i64 ld, i64 rmax, i64 cmax) {
  if (row >= rmax || col >= cmax) return 0U;
  const u8 *ptr = base + row * ld + col;
  if (col + 3 < cmax && (((unsigned long long)ptr) & 3ULL) == 0ULL) {
    return *(const u32 *)ptr;
  }
  u32 v = (u32)ptr[0];
  if (col + 1 < cmax) v |= ((u32)ptr[1]) << 8;
  if (col + 2 < cmax) v |= ((u32)ptr[2]) << 16;
  if (col + 3 < cmax) v |= ((u32)ptr[3]) << 24;
  return v;
}

__attribute__((nvptx_kernel))
void aether_ptx_grouped_fp8_e4m3_mma_b128(
    const u8 *A_fp8, i64 lda, float scale_A,
    const u8 *W_enk_fp8,
    const float *S_w,
    const void *offsets, int is_i64,
    float *Y, i64 ldy,
    i64 E, i64 K, i64 N) {
  i64 e = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  i64 col0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32;
  if (e >= E || col0 >= N) return;

  i64 s = is_i64 ? ((const i64 *)offsets)[e] : (i64)((const int *)offsets)[e];
  i64 t = is_i64 ? ((const i64 *)offsets)[e + 1] : (i64)((const int *)offsets)[e + 1];
  if (s >= t) return;

  int tid = (int)__nvvm_read_ptx_sreg_tid_x();
  int wn = tid >> 5;            // 0..3 -> 8 cols each
  int lane = tid & 31;
  int g = lane >> 2;            // 0..7
  int t4 = (lane & 3) * 4;      // 0, 4, 8, 12
  int t2 = (lane & 3) * 2;      // 0, 2, 4, 6
  int lr = tid >> 3;            // 0..15
  int lc = (tid & 7) * 4;       // 0, 4, ..., 28

  i64 num_n128 = (N + 127) >> 7;
  i64 num_k128 = (K + 127) >> 7;
  i64 nb = col0 >> 7;
  const u8 *We = W_enk_fp8 + (e * N) * K;
  const float *Se = S_w + (e * num_n128 + nb) * num_k128;

  for (i64 row0 = s; row0 < t; row0 += 16) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (i64 kb = 0; kb < num_k128; ++kb) {
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
      i64 k_base = kb << 7;
      for (int ks = 0; ks < 4; ++ks) {
        i64 k0 = k_base + (i64)ks * 32;
        if (k0 >= K) break;
        *(u32 __attribute__((address_space(3))) *)(&g_moeA16[lr][lc]) =
            moe_load_u32_safe(A_fp8, row0 + lr, k0 + lc, lda, t, K);
        *(u32 __attribute__((address_space(3))) *)(&g_moeB32[lr][lc]) =
            moe_load_u32_safe(We, col0 + lr, k0 + lc, K, N, K);
        *(u32 __attribute__((address_space(3))) *)(&g_moeB32[lr + 16][lc]) =
            moe_load_u32_safe(We, col0 + lr + 16, k0 + lc, K, N, K);
        __asm__ volatile("bar.sync 0;" ::: "memory");

        u32 a0 = *(const u32 __attribute__((address_space(3))) *)(&g_moeA16[g][t4]);
        u32 a1 = *(const u32 __attribute__((address_space(3))) *)(&g_moeA16[g + 8][t4]);
        u32 a2 = *(const u32 __attribute__((address_space(3))) *)(&g_moeA16[g][t4 + 16]);
        u32 a3 = *(const u32 __attribute__((address_space(3))) *)(&g_moeA16[g + 8][t4 + 16]);
        u32 w0 = *(const u32 __attribute__((address_space(3))) *)(&g_moeB32[wn * 8 + g][t4]);
        u32 w1 = *(const u32 __attribute__((address_space(3))) *)(&g_moeB32[wn * 8 + g][t4 + 16]);

        __asm__ volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(b0), "+f"(b1), "+f"(b2), "+f"(b3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(w0), "r"(w1));
        __asm__ volatile("bar.sync 0;" ::: "memory");
      }
      float sw = Se[kb] * scale_A;
      acc0 += b0 * sw;
      acc1 += b1 * sw;
      acc2 += b2 * sw;
      acc3 += b3 * sw;
    }

    i64 rr0 = row0 + g;
    i64 rr1 = rr0 + 8;
    i64 cc0 = col0 + wn * 8 + t2;
    if (rr0 < t) {
      if (cc0 < N) Y[rr0 * ldy + cc0] = acc0;
      if (cc0 + 1 < N) Y[rr0 * ldy + cc0 + 1] = acc1;
    }
    if (rr1 < t) {
      if (cc0 < N) Y[rr1 * ldy + cc0] = acc2;
      if (cc0 + 1 < N) Y[rr1 * ldy + cc0 + 1] = acc3;
    }
  }
}
