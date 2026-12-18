// AetherCompiler NVPTX64 Norm, Activation, RoPE, Embed & Cast Kernels (13 kernels)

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

  if (D == 1024 && ((ldx & 3) == 0) && ((ldy & 3) == 0)) {
    // Single-pass register-cached f32x4 path: reads X only ONCE!
    f32x4 xv = *(const f32x4 *)(xr + tid * 4);
    float ssq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ssq = ptx_warp_reduce_sum(ssq);
    if (lane == 0) g_rmsWarp[wid] = ssq;
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float total = (tid < 8) ? g_rmsWarp[tid] : 0.0f;
    if (wid == 0) {
      total = ptx_warp_reduce_sum(total);
      if (lane == 0) g_rmsWarp[0] = ptx_rsqrt_f32(total * (1.0f / 1024.0f) + eps);
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float inv_rms = g_rmsWarp[0];
    f32x4 wv = *(const f32x4 *)(W + tid * 4);
    f32x4 yv = {xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w};
    *(f32x4 *)(yr + tid * 4) = yv;
    return;
  }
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

// ============================================================================
// #37: Route H++ GPU Top-1 Argmax (`X[M, V]` FP32 -> `Out[M]` I32)
// Grid: (M, 1, 1), Block: (256, 1, 1) — 8 warps/row, coalesced f32x4 loads.
// Eliminates copying [M, 151936] FP32 logits (38.9 MB at B=64) over PCIe!
// ============================================================================
static __attribute__((address_space(3))) float g_argmax_vals[8];
static __attribute__((address_space(3))) int g_argmax_idxs[8];

__attribute__((nvptx_kernel))
void aether_ptx_argmax_f32_i32(const float *X, i64 ldx, int *Out, i64 M, i64 V) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int warp = tid >> 5;
  int lane = tid & 31;

  const float *x_row = X + row * ldx;
  float best_v = -3.402823466e+38f;
  int best_i = 0;

  i64 v_vec = (V & ~(i64)3);
  for (i64 v = (i64)tid * 4; v < v_vec; v += 1024) {
    f32x4 x4 = *(const f32x4 *)(x_row + v);
    if (x4.x > best_v) { best_v = x4.x; best_i = (int)(v); }
    if (x4.y > best_v) { best_v = x4.y; best_i = (int)(v + 1); }
    if (x4.z > best_v) { best_v = x4.z; best_i = (int)(v + 2); }
    if (x4.w > best_v) { best_v = x4.w; best_i = (int)(v + 3); }
  }
  for (i64 v = v_vec + (i64)tid; v < V; v += 256) {
    float xv = x_row[v];
    if (xv > best_v) { best_v = xv; best_i = (int)v; }
  }

  // Warp-level butterfly argmax reduction (ties broken by smaller index!)
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = ptx_shfl_bfly_f32(best_v, off);
    int oi;
    __asm__ volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
                     : "=r"(oi) : "r"(best_i), "r"(off));
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    g_argmax_vals[warp] = best_v;
    g_argmax_idxs[warp] = best_i;
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (warp == 0) {
    float wv = (lane < 8) ? g_argmax_vals[lane] : -3.402823466e+38f;
    int wi = (lane < 8) ? g_argmax_idxs[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov = ptx_shfl_bfly_f32(wv, off);
      int oi;
      __asm__ volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
                       : "=r"(oi) : "r"(wi), "r"(off));
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) Out[row] = wi;
  }
}


// ============================================================================
// #41: 1-Warp Register-Cached f32x4 RMSNorm for D=128 (Q/K Head Norm)
// Grid: (ceil(M/8), 1, 1), Block: (256, 1, 1) — 8 independent rows/CTA,
// ZERO bar.sync, ZERO SMEM, single coalesced 512B load!
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_rmsnorm_d128_warp_f32(
    const float *X, i64 ldx, const float *W, float *Y, i64 ldy,
    i64 M, float eps) {
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 8 + wid;
  if (row >= M) return;
  f32x4 xv = *(const f32x4 *)(X + row * ldx + lane * 4);
  float ssq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  ssq = ptx_warp_reduce_sum(ssq);
  float inv_rms = ptx_rsqrt_f32(ssq * (1.0f / 128.0f) + eps);
  f32x4 wv = *(const f32x4 *)(W + lane * 4);
  f32x4 yv = {xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
              xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w};
  *(f32x4 *)(Y + row * ldy + lane * 4) = yv;
}


// ============================================================================
// #42: Out-of-place Fused Residual Add + RMSNorm + Optional FP8 E4M3 Output
//   Sum = A + B; Norm = RMSNorm(Sum, W, eps); if (Norm_fp8) Norm_fp8 = fp8(Norm)
//   - Eliminates cuMemcpyDtoDAsync(Sum, A) AND downstream f32_to_fp8_e4m3!
//   - Single-pass register-cached f32x4 path for D=1024 (reads A, B, W ONCE).
//   Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_add_rmsnorm_out_f32_fp8(
    const float *A, const float *B, const float *W,
    float *Sum, float *Norm, u8 *Norm_fp8,
    i64 M, i64 D, float eps) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;
  const float *ar = A + row * D;
  const float *br = B + row * D;
  float *sr = Sum + row * D;
  float *nr = Norm + row * D;
  u8 *fr = Norm_fp8 ? (Norm_fp8 + row * D) : (u8 *)0;

  if (D == 1024) {
    f32x4 av = *(const f32x4 *)(ar + tid * 4);
    f32x4 bv = *(const f32x4 *)(br + tid * 4);
    f32x4 sv = {av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w};
    *(f32x4 *)(sr + tid * 4) = sv;
    float ssq = sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
    ssq = ptx_warp_reduce_sum(ssq);
    if (lane == 0) g_rmsWarp[wid] = ssq;
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float total = (tid < 8) ? g_rmsWarp[tid] : 0.0f;
    if (wid == 0) {
      total = ptx_warp_reduce_sum(total);
      if (lane == 0) g_rmsWarp[0] = ptx_rsqrt_f32(total * (1.0f / 1024.0f) + eps);
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float inv_rms = g_rmsWarp[0];
    f32x4 wv = *(const f32x4 *)(W + tid * 4);
    f32x4 yv = {sv.x * inv_rms * wv.x, sv.y * inv_rms * wv.y,
                sv.z * inv_rms * wv.z, sv.w * inv_rms * wv.w};
    *(f32x4 *)(nr + tid * 4) = yv;
    if (fr) *(u32 *)(fr + tid * 4) = ptx_f32x4_to_fp8x4(yv);
    return;
  }

  float ssq = 0.0f;
  for (i64 d = tid; d < D; d += 256) {
    float s = ar[d] + br[d];
    sr[d] = s;
    ssq += s * s;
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
    float y = sr[d] * inv_rms * W[d];
    nr[d] = y;
    if (fr) fr[d] = ptx_f32_to_fp8_e4m3_rn(y);
  }
}


// ============================================================================
// #44: Fused Split-K Reduction + Residual Add + RMSNorm + Optional FP8 Output
//   - Collapses reduce_splitk(Partial[split_k, M, D]) + add_rmsnorm_out_f32_fp8
//     into ONE single zero-spill kernel, eliminating 56 kernel launches & 56
//     intermediate D-width global memory round-trips per 28L decode step!
//   - Single-pass register-cached f32x4 fast path for D=1024.
//   Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_reduce_splitk_add_rmsnorm_out_f32_fp8(
    const float *Partial, const float *Res, const float *W,
    float *Sum, float *Norm, u8 *Norm_fp8,
    i64 M, i64 D, int split_k, float eps) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;
  i64 stride = M * D;
  const float *rr = Res + row * D;
  float *sr = Sum + row * D;
  float *nr = Norm + row * D;
  u8 *fr = Norm_fp8 ? (Norm_fp8 + row * D) : (u8 *)0;

  if (D == 1024) {
    i64 base = row * 1024 + tid * 4;
    f32x4 acc = *(const f32x4 *)(rr + tid * 4);
    if (split_k == 8) {
      // Issue all 8 Split-K f32x4 loads in parallel (MLP=8) before reducing!
      const float *p0 = Partial + base;
      f32x4 v0 = *(const f32x4 *)(p0 + 0 * stride);
      f32x4 v1 = *(const f32x4 *)(p0 + 1 * stride);
      f32x4 v2 = *(const f32x4 *)(p0 + 2 * stride);
      f32x4 v3 = *(const f32x4 *)(p0 + 3 * stride);
      f32x4 v4 = *(const f32x4 *)(p0 + 4 * stride);
      f32x4 v5 = *(const f32x4 *)(p0 + 5 * stride);
      f32x4 v6 = *(const f32x4 *)(p0 + 6 * stride);
      f32x4 v7 = *(const f32x4 *)(p0 + 7 * stride);
      acc.x += (v0.x + v1.x) + (v2.x + v3.x) + (v4.x + v5.x) + (v6.x + v7.x);
      acc.y += (v0.y + v1.y) + (v2.y + v3.y) + (v4.y + v5.y) + (v6.y + v7.y);
      acc.z += (v0.z + v1.z) + (v2.z + v3.z) + (v4.z + v5.z) + (v6.z + v7.z);
      acc.w += (v0.w + v1.w) + (v2.w + v3.w) + (v4.w + v5.w) + (v6.w + v7.w);
    } else {
      for (int s = 0; s < split_k; ++s) {
        f32x4 pv = *(const f32x4 *)(Partial + (i64)s * stride + base);
        acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
      }
    }
    *(f32x4 *)(sr + tid * 4) = acc;
    float ssq = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    ssq = ptx_warp_reduce_sum(ssq);
    if (lane == 0) g_rmsWarp[wid] = ssq;
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float total = (tid < 8) ? g_rmsWarp[tid] : 0.0f;
    if (wid == 0) {
      total = ptx_warp_reduce_sum(total);
      if (lane == 0) g_rmsWarp[0] = ptx_rsqrt_f32(total * (1.0f / 1024.0f) + eps);
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
    float inv_rms = g_rmsWarp[0];
    f32x4 wv = *(const f32x4 *)(W + tid * 4);
    f32x4 yv = {acc.x * inv_rms * wv.x, acc.y * inv_rms * wv.y,
                acc.z * inv_rms * wv.z, acc.w * inv_rms * wv.w};
    *(f32x4 *)(nr + tid * 4) = yv;
    if (fr) *(u32 *)(fr + tid * 4) = ptx_f32x4_to_fp8x4(yv);
    return;
  }

  float ssq = 0.0f;
  for (i64 d = tid; d < D; d += 256) {
    float acc = rr[d];
    for (int s = 0; s < split_k; ++s) acc += Partial[(i64)s * stride + row * D + d];
    sr[d] = acc;
    ssq += acc * acc;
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
    float y = sr[d] * inv_rms * W[d];
    nr[d] = y;
    if (fr) fr[d] = ptx_f32_to_fp8_e4m3_rn(y);
  }
}


// ============================================================================
// #46: 2nd-Stage Block Argmax Reduction (reads tiny M * nblocks pairs in L2!)
//   Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
__attribute__((address_space(3))) static float g_amRedV[8];
__attribute__((address_space(3))) static int g_amRedI[8];

__attribute__((nvptx_kernel))
void aether_ptx_reduce_argmax_f32_i32(
    const float *BlkVal, const int *BlkIdx, int *Out, i64 M, i64 nblocks) {
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_x();
  if (row >= M) return;
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int wid = tid >> 5;
  int lane = tid & 31;
  const float *vr = BlkVal + row * nblocks;
  const int *ir = BlkIdx + row * nblocks;

  float bv = -3.40282347e+38f;
  int bi = 0;
  for (i64 b = tid; b < nblocks; b += 256) {
    float v = vr[b];
    int idx = ir[b];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov;
    int oi;
    __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(ov) : "f"(bv), "r"(off));
    __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(bi), "r"(off));
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { g_amRedV[wid] = bv; g_amRedI[wid] = bi; }
  __asm__ volatile("bar.sync 0;" ::: "memory");
  if (wid == 0) {
    float v = (lane < 8) ? g_amRedV[lane] : -3.40282347e+38f;
    int idx = (lane < 8) ? g_amRedI[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov;
      int oi;
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(ov) : "f"(v), "r"(off));
      __asm__("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=r"(oi) : "r"(idx), "r"(off));
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) Out[row] = idx;
  }
}
