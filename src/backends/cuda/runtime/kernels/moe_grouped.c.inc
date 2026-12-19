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
