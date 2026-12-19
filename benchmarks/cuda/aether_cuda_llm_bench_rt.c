//===----------------------------------------------------------------------===//
// AetherCompiler Relocated Legacy Route G/G+ Microbenchmark & LLM Harness
//
// Strictly separated from `src/backends/cuda/runtime/cuda_driver_rt.c` so that
// compiler-compiled `.so` / standalone ELF artifacts never link benchmark code.
// Compile with `-I<dir_with_aether_cuda_ptx.h>` when running legacy Route G
// microbenchmarks (`aether_cuda_bench_*`, `aether_cuda_llm_*`).
//===----------------------------------------------------------------------===//

#include "../../src/backends/cuda/runtime/cuda_driver_rt.c"

/*===----------------------------------------------------------------------===*/
/* Route G (CUDA v4): Native BF16/FP8 Tensor Core MMA, Vectorized HBM3e GEMV, */
/* and End-to-End L-Layer (28L-80L) Full-GPU LLM Engine + 1-Launch CUDA Graph */
/*===----------------------------------------------------------------------===*/

static double rt_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int32_t aether_cuda_bench_bf16_gemm(int64_t M, int64_t N, int64_t K,
                                    const uint16_t *A_bf16, const uint16_t *W_nk_bf16,
                                    float *C_f32, int32_t iters, double *out_avg_ms) {
  cuda_ensure_init();
  size_t szA = (size_t)(M * K) * sizeof(uint16_t);
  size_t szW = (size_t)(N * K) * sizeof(uint16_t);
  size_t szC = (size_t)(M * N) * sizeof(float);
  CUdeviceptr dA = 0, dW = 0, dC = 0;
  if (g_cuda.cuMemAlloc(&dA, szA) != 0 || g_cuda.cuMemAlloc(&dW, szW) != 0 || g_cuda.cuMemAlloc(&dC, szC) != 0)
    return -1;
  g_cuda.cuMemcpyHtoD(dA, A_bf16, szA);
  g_cuda.cuMemcpyHtoD(dW, W_nk_bf16, szW);

  int64_t lda = K, ldw = K, ldc = N;
  int beta_zero = 1;
  void *params[10] = {&dA, &lda, &dW, &ldw, &dC, &ldc, &M, &N, &K, &beta_zero};
  unsigned int gx = (unsigned int)((N + 127) / 128);
  unsigned int gy = (unsigned int)((M + 127) / 128);

  for (int w = 0; w < 5; ++w) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(bf16_mma)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);

  double t0 = rt_now_ms();
  for (int it = 0; it < iters; ++it) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(bf16_mma)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);

  if (C_f32) g_cuda.cuMemcpyDtoH(C_f32, dC, szC);
  g_cuda.cuMemFree(dA); g_cuda.cuMemFree(dW); g_cuda.cuMemFree(dC);
  return 0;
}

int32_t aether_cuda_bench_fp8_gemm(int64_t M, int64_t N, int64_t K,
                                   const uint8_t *A_fp8, float scale_A,
                                   const uint8_t *W_nk_fp8, const void *S_w, int32_t is_ue8m0,
                                   float *C_f32, int32_t iters, double *out_avg_ms) {
  cuda_ensure_init();
  int64_t nb = (N + 127) / 128, kb = (K + 127) / 128;
  size_t szA = (size_t)(M * K);
  size_t szW = (size_t)(N * K);
  size_t szS = (size_t)(nb * kb) * (is_ue8m0 ? 1u : sizeof(float));
  size_t szC = (size_t)(M * N) * sizeof(float);
  CUdeviceptr dA = 0, dW = 0, dS = 0, dC = 0;
  if (g_cuda.cuMemAlloc(&dA, szA) != 0 || g_cuda.cuMemAlloc(&dW, szW) != 0 ||
      g_cuda.cuMemAlloc(&dS, szS) != 0 || g_cuda.cuMemAlloc(&dC, szC) != 0)
    return -1;
  g_cuda.cuMemcpyHtoD(dA, A_fp8, szA);
  g_cuda.cuMemcpyHtoD(dW, W_nk_fp8, szW);
  g_cuda.cuMemcpyHtoD(dS, S_w, szS);

  int64_t lda = K, ldw = K, lds = kb, ldc = N;
  int p_ue = is_ue8m0, beta_zero = 1;
  void *params[14] = {&dA, &lda, &scale_A, &dW, &ldw, &dS, &lds, &p_ue, &dC, &ldc, &M, &N, &K, &beta_zero};
  unsigned int gx = (unsigned int)((N + 63) / 64);
  unsigned int gy = (unsigned int)((M + 127) / 128);

  for (int w = 0; w < 5; ++w) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fp8_mma)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);

  double t0 = rt_now_ms();
  for (int it = 0; it < iters; ++it) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fp8_mma)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);

  if (C_f32) g_cuda.cuMemcpyDtoH(C_f32, dC, szC);
  g_cuda.cuMemFree(dA); g_cuda.cuMemFree(dW); g_cuda.cuMemFree(dS); g_cuda.cuMemFree(dC);
  return 0;
}

int32_t aether_cuda_bench_bf16_gemv(int64_t M, int64_t N, int64_t K,
                                    const float *A_f32, const uint16_t *W_nk_bf16,
                                    float *C_f32, int32_t iters, double *out_avg_ms) {
  cuda_ensure_init();
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szW = (size_t)(N * K) * sizeof(uint16_t);
  size_t szC = (size_t)(M * N) * sizeof(float);
  CUdeviceptr dA = 0, dW = 0, dC = 0;
  if (g_cuda.cuMemAlloc(&dA, szA) != 0 || g_cuda.cuMemAlloc(&dW, szW) != 0 || g_cuda.cuMemAlloc(&dC, szC) != 0)
    return -1;
  g_cuda.cuMemcpyHtoD(dA, A_f32, szA);
  g_cuda.cuMemcpyHtoD(dW, W_nk_bf16, szW);

  int64_t lda = K, ldw = K, ldc = N;
  int beta_zero = 1;
  void *params[10] = {&dA, &lda, &dW, &ldw, &dC, &ldc, &M, &N, &K, &beta_zero};
  unsigned int gx = (unsigned int)((N + 3) / 4);

  for (int w = 0; w < 5; ++w) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_bf16, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(bf16_gemv)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);

  double t0 = rt_now_ms();
  for (int it = 0; it < iters; ++it) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_bf16, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(bf16_gemv)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);

  if (C_f32) g_cuda.cuMemcpyDtoH(C_f32, dC, szC);
  g_cuda.cuMemFree(dA); g_cuda.cuMemFree(dW); g_cuda.cuMemFree(dC);
  return 0;
}

int32_t aether_cuda_bench_fp8_gemv(int64_t M, int64_t N, int64_t K,
                                   const float *A_f32, const uint8_t *W_nk_fp8,
                                   const void *S_w, int32_t is_ue8m0,
                                   float *C_f32, int32_t iters, double *out_avg_ms) {
  cuda_ensure_init();
  int64_t nb = (N + 127) / 128, kb = (K + 127) / 128;
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szW = (size_t)(N * K);
  size_t szS = (size_t)(nb * kb) * (is_ue8m0 ? 1u : sizeof(float));
  size_t szC = (size_t)(M * N) * sizeof(float);
  CUdeviceptr dA = 0, dW = 0, dS = 0, dC = 0;
  if (g_cuda.cuMemAlloc(&dA, szA) != 0 || g_cuda.cuMemAlloc(&dW, szW) != 0 ||
      g_cuda.cuMemAlloc(&dS, szS) != 0 || g_cuda.cuMemAlloc(&dC, szC) != 0)
    return -1;
  g_cuda.cuMemcpyHtoD(dA, A_f32, szA);
  g_cuda.cuMemcpyHtoD(dW, W_nk_fp8, szW);
  g_cuda.cuMemcpyHtoD(dS, S_w, szS);

  int64_t lda = K, ldw = K, lds = kb, ldc = N;
  int p_ue = is_ue8m0, beta_zero = 1;
  void *params[13] = {&dA, &lda, &dW, &ldw, &dS, &lds, &p_ue, &dC, &ldc, &M, &N, &K, &beta_zero};
  unsigned int gx = (unsigned int)((N + 3) / 4);

  for (int w = 0; w < 5; ++w) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_fp8_b128, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fp8_gemv)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);

  double t0 = rt_now_ms();
  for (int it = 0; it < iters; ++it) {
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_fp8_b128, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fp8_gemv)", rc);
  }
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);

  if (C_f32) g_cuda.cuMemcpyDtoH(C_f32, dC, szC);
  g_cuda.cuMemFree(dA); g_cuda.cuMemFree(dW); g_cuda.cuMemFree(dS); g_cuda.cuMemFree(dC);
  return 0;
}

/* End-to-End Full-GPU Multi-Layer LLM Engine (28L-80L BF16 / FP8 + RoPE +
 * GPU Paged KV Append + Ragged PagedAttention + Single-Launch CUDA Graph!) */
typedef struct {
  int32_t num_layers;
  int32_t hidden_size;
  int32_t intermediate_size;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t max_batch;
  int32_t max_seq_len;
  int32_t block_size;
  int32_t window_tokens;  /* 0 = Full KV, >0 = InferGen O(w) Sliding Window */
  int32_t is_fp8;         /* 0 = BF16, 1 = FP8 E4M3FN Block-128 */
  int32_t is_ue8m0;       /* 0 = FP32 scales, 1 = UE8M0 scales */
  float rms_eps;
  float rope_theta;
} AetherCudaLLMConfig;

typedef struct {
  CUdeviceptr w_attn_norm;
  CUdeviceptr w_ffn_norm;
  /* Route G+: Horizontally Fused QKV [q_dim + 2*kv_dim, D] & Gate+Up [2*I, D]! */
  CUdeviceptr w_qkv, s_qkv;
  CUdeviceptr w_o, s_o;
  CUdeviceptr w_gate_up, s_gate_up;
  CUdeviceptr w_down, s_down;
  /* Route G+: Native BF16 Paged KV Slabs (2x smaller VRAM & 2x less KV bandwidth!) */
  CUdeviceptr kv_k_bf16;
  CUdeviceptr kv_v_bf16;
} AetherCudaLLMLayer;

typedef struct {
  AetherCudaLLMConfig cfg;
  AetherCudaLLMLayer *layers;
  int32_t blocks_per_seq;
  int32_t total_kv_blocks;
  size_t total_weight_bytes;
  size_t total_kv_bytes;

  CUdeviceptr d_x;          /* [B, D] f32 residual stream */
  CUdeviceptr d_h_f32;      /* [B, D] f32 norm output (for M <= 8 GEMV) */
  CUdeviceptr d_h_low;      /* [B, max(D, I, qd)] bf16/fp8 fused norm/act output (for M > 8 MMA!) */
  CUdeviceptr d_qkv;        /* [B, q_dim + 2*kv_dim] f32 concatenated QKV */
  CUdeviceptr d_q;          /* [B, q_dim] f32 rotated Q */
  CUdeviceptr d_attn_f32;   /* [B, q_dim] f32 attn out (for M <= 8 GEMV) */
  CUdeviceptr d_oproj;      /* [B, D] f32 */
  CUdeviceptr d_gate_up;    /* [B, 2*I] f32 concatenated Gate+Up */
  CUdeviceptr d_act_f32;    /* [B, I] f32 SwiGLU out (for M <= 8 GEMV) */
  CUdeviceptr d_down;       /* [B, D] f32 */
  CUdeviceptr d_cos;        /* [max_seq_len, hd/2] f32 */
  CUdeviceptr d_sin;        /* [max_seq_len, hd/2] f32 */
  CUdeviceptr d_bt;         /* [max_batch, blocks_per_seq] i32 */
  CUdeviceptr d_seq_ids;    /* [max_batch] i32 */
  CUdeviceptr d_q_pos;      /* [max_batch] i32 */

  CUgraphExec graph_exec;
  int32_t graph_batch;
} AetherCudaLLMEngine;

static CUdeviceptr alloc_and_fill_gpu(const void *host_src, size_t bytes, uint8_t fill_byte) {
  CUdeviceptr d = 0;
  if (bytes == 0) bytes = 64;
  CUresult rc = g_cuda.cuMemAlloc(&d, bytes);
  if (rc != 0) cuda_die("cuMemAlloc(llm_engine)", rc);
  if (host_src) {
    g_cuda.cuMemcpyHtoD(d, host_src, bytes);
  } else {
    size_t chunk = bytes < (16u << 20) ? bytes : (16u << 20);
    uint8_t *buf = (uint8_t *)malloc(chunk);
    memset(buf, fill_byte, chunk);
    size_t off = 0;
    while (off < bytes) {
      size_t n = (bytes - off) < chunk ? (bytes - off) : chunk;
      g_cuda.cuMemcpyHtoD(d + off, buf, n);
      off += n;
    }
    free(buf);
  }
  return d;
}

/* Route G+ Linear Dispatcher:
 *   - M <= 8:        Vectorized 128-bit `uint4` HBM3e GEMV (reads dA_f32)
 *   - 8 < M <= 64:   Zero-padding 64x128 BF16 MMA or 64x64 FP8 MMA (reads dA_low directly — 0 cast!)
 *   - M > 64:        128x128 BF16 MMA or 128x64 FP8 MMA (reads dA_low directly — 0 cast!) */
static void launch_llm_linear_gplus(AetherCudaLLMEngine *e, int64_t M, int64_t N, int64_t K,
                                    CUdeviceptr dA_f32, CUdeviceptr dA_low,
                                    CUdeviceptr dW, CUdeviceptr dS, CUdeviceptr dC_f32) {
  int64_t lda = K, ldw = K, ldc = N;
  int beta_zero = 1;
  if (!e->cfg.is_fp8) {
    if (M <= 8) {
      void *p[10] = {&dA_f32, &lda, &dW, &ldw, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 3) / 4);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_bf16, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_bf16_gemv", rc);
    } else if (M <= 64) {
      void *p[10] = {&dA_low, &lda, &dW, &ldw, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 127) / 128);
      unsigned int gy = (unsigned int)((M + 63) / 64);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma_m64, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_bf16_mma_m64", rc);
    } else {
      void *p[10] = {&dA_low, &lda, &dW, &ldw, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 127) / 128);
      unsigned int gy = (unsigned int)((M + 127) / 128);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_bf16_mma", rc);
    }
  } else {
    int64_t lds = (K + 127) / 128;
    int p_ue = e->cfg.is_ue8m0;
    float sc_a = 1.0f;
    if (M <= 8) {
      void *p[13] = {&dA_f32, &lda, &dW, &ldw, &dS, &lds, &p_ue, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 3) / 4);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_fp8_b128, gx, 1, 1, 32, 4, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_fp8_gemv", rc);
    } else if (M <= 64) {
      void *p[14] = {&dA_low, &lda, &sc_a, &dW, &ldw, &dS, &lds, &p_ue, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 63) / 64);
      unsigned int gy = (unsigned int)((M + 63) / 64);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma_m64, gx, gy, 1, 128, 1, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_fp8_mma_m64", rc);
    } else {
      void *p[14] = {&dA_low, &lda, &sc_a, &dW, &ldw, &dS, &lds, &p_ue, &dC_f32, &ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 63) / 64);
      unsigned int gy = (unsigned int)((M + 127) / 128);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma, gx, gy, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("llm_fp8_mma", rc);
    }
  }
}

/* Route G+ 8-Kernel-Per-Layer Fused Transformer Pipeline:
 *   1. Fused (Add +) Attn RMSNorm -> direct F32/BF16/FP8 (0 cast!)
 *   2. 1x Horizontally Fused QKV Projection (`m64` MMA or `uint4` GEMV)
 *   3. 1x Fused QKV-Slice NeoX RoPE + BF16 Paged KV Append
 *   4. 1x 8-Warp FlashDecoding Ragged PagedAttention on BF16 KV -> direct F32/BF16/FP8 (0 cast!)
 *   5. O Projection
 *   6. 1x Fused Residual-Add + FFN RMSNorm -> direct F32/BF16/FP8 (0 cast!)
 *   7. 1x Horizontally Fused Gate+Up Projection (`m64` MMA or `uint4` GEMV)
 *   8. 1x Fused SwiGLU-Concat -> direct F32/BF16/FP8 (0 cast!)
 *   9. Down Projection (residual add folded into next layer's step 1!) */
static void launch_all_llm_layers(AetherCudaLLMEngine *e, int32_t B) {
  int64_t M = (int64_t)B;
  int64_t D = (int64_t)e->cfg.hidden_size;
  int64_t I = (int64_t)e->cfg.intermediate_size;
  int64_t q_dim = (int64_t)e->cfg.num_q_heads * (int64_t)e->cfg.head_dim;
  int64_t kv_dim = (int64_t)e->cfg.num_kv_heads * (int64_t)e->cfg.head_dim;
  int64_t qkv_dim = q_dim + 2 * kv_dim;
  int64_t gu_dim = 2 * I;
  int64_t tot_d = M * D;
  int64_t tot_i = M * I;
  float eps = e->cfg.rms_eps;
  float attn_scale = 1.0f / sqrtf((float)e->cfg.head_dim);
  int p_nqh = e->cfg.num_q_heads, p_nkvh = e->cfg.num_kv_heads;
  int p_hd = e->cfg.head_dim, p_bs = e->cfg.block_size;
  int p_mb = e->blocks_per_seq, p_win = e->cfg.window_tokens;
  int out_mode = (B <= 8) ? 0 : (e->cfg.is_fp8 ? 2 : 1);
  int do_add_yes = 1, do_add_no = 0;
  CUdeviceptr null_ptr = 0;

  for (int l = 0; l < e->cfg.num_layers; ++l) {
    AetherCudaLLMLayer *ly = &e->layers[l];

    /* 1. Fused (Prev Down Residual Add +) Attn RMSNorm -> direct F32/BF16/FP8 */
    CUdeviceptr prev_res = (l == 0) ? null_ptr : e->d_down;
    int do_add1 = (l == 0) ? do_add_no : do_add_yes;
    void *p_rms1[10] = {&e->d_x, &prev_res, &ly->w_attn_norm, &e->d_h_f32, &e->d_h_low,
                        &M, &D, &eps, &do_add1, &out_mode};
    g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_fused, (unsigned int)B, 1, 1, 256, 1, 1, 0, g_cuda.stream, p_rms1, NULL);

    /* 2. 1x Horizontally Fused QKV Projection */
    launch_llm_linear_gplus(e, M, qkv_dim, D, e->d_h_f32, e->d_h_low, ly->w_qkv, ly->s_qkv, e->d_qkv);

    /* 3. 1x Fused QKV-Slice NeoX RoPE + BF16 Paged KV Append */
    void *p_rkv[14] = {&e->d_qkv, &e->d_q, &ly->kv_k_bf16, &ly->kv_v_bf16,
                       &e->d_cos, &e->d_sin, &e->d_bt, &e->d_seq_ids, &e->d_q_pos,
                       &p_nqh, &p_nkvh, &p_bs, &p_hd, &p_mb};
    unsigned int rope_t = (unsigned int)(p_hd / 2);
    if (rope_t > 256) rope_t = 256;
    g_cuda.cuLaunchKernel(g_cuda.fn_rope_kv_append_bf16, (unsigned int)B, (unsigned int)(p_nqh + p_nkvh), 1,
                          rope_t, 1, 1, 0, g_cuda.stream, p_rkv, NULL);

    /* 4. 1x 8-Warp FlashDecoding on Native BF16 KV -> direct F32/BF16/FP8 */
    void *p_pa[16] = {&e->d_q, &ly->kv_k_bf16, &ly->kv_v_bf16, &e->d_bt, &e->d_seq_ids, &e->d_q_pos,
                      &e->d_attn_f32, &e->d_h_low, &p_nqh, &p_nkvh, &p_bs, &p_hd, &p_mb,
                      &p_win, &attn_scale, &out_mode};
    g_cuda.cuLaunchKernel(g_cuda.fn_ragged_paged_attn_bf16, (unsigned int)B, (unsigned int)p_nqh, 1,
                          32, 8, 1, 0, g_cuda.stream, p_pa, NULL);

    /* 5. O Projection */
    launch_llm_linear_gplus(e, M, D, q_dim, e->d_attn_f32, e->d_h_low, ly->w_o, ly->s_o, e->d_oproj);

    /* 6. 1x Fused O-Proj Residual Add + FFN RMSNorm -> direct F32/BF16/FP8 */
    void *p_rms2[10] = {&e->d_x, &e->d_oproj, &ly->w_ffn_norm, &e->d_h_f32, &e->d_h_low,
                        &M, &D, &eps, &do_add_yes, &out_mode};
    g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_fused, (unsigned int)B, 1, 1, 256, 1, 1, 0, g_cuda.stream, p_rms2, NULL);

    /* 7. 1x Horizontally Fused Gate+Up Projection */
    launch_llm_linear_gplus(e, M, gu_dim, D, e->d_h_f32, e->d_h_low, ly->w_gate_up, ly->s_gate_up, e->d_gate_up);

    /* 8. 1x Fused SwiGLU-Concat -> direct F32/BF16/FP8 */
    void *p_swi[6] = {&e->d_gate_up, &e->d_act_f32, &e->d_h_low, &M, &I, &out_mode};
    g_cuda.cuLaunchKernel(g_cuda.fn_swiglu_concat_fused, (unsigned int)((tot_i + 255) / 256), 1, 1,
                          256, 1, 1, 0, g_cuda.stream, p_swi, NULL);

    /* 9. Down Projection (residual add folded into next layer's step 1!) */
    launch_llm_linear_gplus(e, M, D, I, e->d_act_f32, e->d_h_low, ly->w_down, ly->s_down, e->d_down);
  }
  /* Final layer residual add */
  void *p_add_end[4] = {&e->d_x, &e->d_down, &e->d_x, &tot_d};
  g_cuda.cuLaunchKernel(g_cuda.fn_add, (unsigned int)((tot_d + 255) / 256), 1, 1, 256, 1, 1, 0, g_cuda.stream, p_add_end, NULL);
}

void *aether_cuda_llm_create(const AetherCudaLLMConfig *cfg) {
  cuda_ensure_init();
  AetherCudaLLMEngine *e = (AetherCudaLLMEngine *)calloc(1, sizeof(AetherCudaLLMEngine));
  e->cfg = *cfg;
  e->layers = (AetherCudaLLMLayer *)calloc((size_t)cfg->num_layers, sizeof(AetherCudaLLMLayer));
  e->blocks_per_seq = (cfg->max_seq_len + cfg->block_size - 1) / cfg->block_size;
  int32_t eff_blks = cfg->window_tokens > 0
      ? ((cfg->window_tokens + cfg->block_size - 1) / cfg->block_size + 1)
      : e->blocks_per_seq;
  if (eff_blks > e->blocks_per_seq) eff_blks = e->blocks_per_seq;
  e->total_kv_blocks = cfg->max_batch * eff_blks + 4;

  size_t elem_b = cfg->is_fp8 ? 1u : 2u;
  size_t sc_b = cfg->is_ue8m0 ? 1u : sizeof(float);
  int64_t D = cfg->hidden_size, I = cfg->intermediate_size;
  int64_t qd = (int64_t)cfg->num_q_heads * cfg->head_dim;
  int64_t kvd = (int64_t)cfg->num_kv_heads * cfg->head_dim;
  int64_t qkvd = qd + 2 * kvd;
  int64_t gud = 2 * I;

  uint8_t wfill = cfg->is_fp8 ? 0x20u : 0x3bu;
  float norm_one[16384];
  for (int i = 0; i < D && i < 16384; ++i) norm_one[i] = 1.0f;

  /* Native BF16 KV Slabs: 2 bytes/elem (HALF the VRAM of FP32 KV!) */
  size_t kv_slab_bytes = (size_t)e->total_kv_blocks * (size_t)cfg->num_kv_heads *
                         (size_t)cfg->block_size * (size_t)cfg->head_dim * sizeof(uint16_t);

  for (int l = 0; l < cfg->num_layers; ++l) {
    AetherCudaLLMLayer *ly = &e->layers[l];
    ly->w_attn_norm = alloc_and_fill_gpu(norm_one, (size_t)D * sizeof(float), 0);
    ly->w_ffn_norm  = alloc_and_fill_gpu(norm_one, (size_t)D * sizeof(float), 0);
    ly->w_qkv       = alloc_and_fill_gpu(NULL, (size_t)(qkvd * D) * elem_b, wfill);
    ly->w_o         = alloc_and_fill_gpu(NULL, (size_t)(D * qd) * elem_b, wfill);
    ly->w_gate_up   = alloc_and_fill_gpu(NULL, (size_t)(gud * D) * elem_b, wfill);
    ly->w_down      = alloc_and_fill_gpu(NULL, (size_t)(D * I) * elem_b, wfill);
    e->total_weight_bytes += ((size_t)(qkvd * D + D * qd + gud * D + D * I) * elem_b) + 2u * (size_t)D * sizeof(float);

    if (cfg->is_fp8) {
      uint8_t sfill = cfg->is_ue8m0 ? 0x7au : 0x3cu;
      ly->s_qkv     = alloc_and_fill_gpu(NULL, (size_t)(((qkvd + 127) / 128) * ((D + 127) / 128)) * sc_b, sfill);
      ly->s_o       = alloc_and_fill_gpu(NULL, (size_t)(((D + 127) / 128) * ((qd + 127) / 128)) * sc_b, sfill);
      ly->s_gate_up = alloc_and_fill_gpu(NULL, (size_t)(((gud + 127) / 128) * ((D + 127) / 128)) * sc_b, sfill);
      ly->s_down    = alloc_and_fill_gpu(NULL, (size_t)(((D + 127) / 128) * ((I + 127) / 128)) * sc_b, sfill);
    }
    ly->kv_k_bf16 = alloc_and_fill_gpu(NULL, kv_slab_bytes, 0);
    ly->kv_v_bf16 = alloc_and_fill_gpu(NULL, kv_slab_bytes, 0);
    e->total_kv_bytes += 2u * kv_slab_bytes;
  }

  int64_t B = cfg->max_batch;
  int64_t maxDI = D > I ? D : I;
  if (qd > maxDI) maxDI = qd;
  e->d_x        = alloc_and_fill_gpu(NULL, (size_t)(B * D) * sizeof(float), 0);
  e->d_h_f32    = alloc_and_fill_gpu(NULL, (size_t)(B * D) * sizeof(float), 0);
  e->d_h_low    = alloc_and_fill_gpu(NULL, (size_t)(B * maxDI) * 2u, 0);
  e->d_qkv      = alloc_and_fill_gpu(NULL, (size_t)(B * qkvd) * sizeof(float), 0);
  e->d_q        = alloc_and_fill_gpu(NULL, (size_t)(B * qd) * sizeof(float), 0);
  e->d_attn_f32 = alloc_and_fill_gpu(NULL, (size_t)(B * qd) * sizeof(float), 0);
  e->d_oproj    = alloc_and_fill_gpu(NULL, (size_t)(B * D) * sizeof(float), 0);
  e->d_gate_up  = alloc_and_fill_gpu(NULL, (size_t)(B * gud) * sizeof(float), 0);
  e->d_act_f32  = alloc_and_fill_gpu(NULL, (size_t)(B * I) * sizeof(float), 0);
  e->d_down     = alloc_and_fill_gpu(NULL, (size_t)(B * D) * sizeof(float), 0);

  int half = cfg->head_dim / 2;
  float *h_cos = (float *)malloc((size_t)(cfg->max_seq_len * half) * sizeof(float));
  float *h_sin = (float *)malloc((size_t)(cfg->max_seq_len * half) * sizeof(float));
  double theta = cfg->rope_theta > 0.0f ? (double)cfg->rope_theta : 1000000.0;
  for (int pos = 0; pos < cfg->max_seq_len; ++pos) {
    for (int d = 0; d < half; ++d) {
      double inv_freq = 1.0 / pow(theta, (2.0 * (double)d) / (double)cfg->head_dim);
      double ang = (double)pos * inv_freq;
      h_cos[pos * half + d] = (float)cos(ang);
      h_sin[pos * half + d] = (float)sin(ang);
    }
  }
  e->d_cos = alloc_and_fill_gpu(h_cos, (size_t)(cfg->max_seq_len * half) * sizeof(float), 0);
  e->d_sin = alloc_and_fill_gpu(h_sin, (size_t)(cfg->max_seq_len * half) * sizeof(float), 0);
  free(h_cos); free(h_sin);

  int32_t *h_bt = (int32_t *)malloc((size_t)(cfg->max_batch * e->blocks_per_seq) * sizeof(int32_t));
  int32_t *h_seq = (int32_t *)malloc((size_t)cfg->max_batch * sizeof(int32_t));
  int32_t *h_pos = (int32_t *)malloc((size_t)cfg->max_batch * sizeof(int32_t));
  int next_pb = 0;
  for (int s = 0; s < cfg->max_batch; ++s) {
    h_seq[s] = s;
    h_pos[s] = cfg->max_seq_len - 1;
    int start_b = cfg->window_tokens > 0 ? ((cfg->max_seq_len - cfg->window_tokens) / cfg->block_size) : 0;
    if (start_b < 0) start_b = 0;
    for (int b = 0; b < e->blocks_per_seq; ++b) {
      if (b < start_b) h_bt[s * e->blocks_per_seq + b] = -1;
      else h_bt[s * e->blocks_per_seq + b] = (next_pb++) % e->total_kv_blocks;
    }
  }
  e->d_bt      = alloc_and_fill_gpu(h_bt, (size_t)(cfg->max_batch * e->blocks_per_seq) * sizeof(int32_t), 0);
  e->d_seq_ids = alloc_and_fill_gpu(h_seq, (size_t)cfg->max_batch * sizeof(int32_t), 0);
  e->d_q_pos   = alloc_and_fill_gpu(h_pos, (size_t)cfg->max_batch * sizeof(int32_t), 0);
  free(h_bt); free(h_seq); free(h_pos);
  return e;
}

int32_t aether_cuda_llm_load_layer_weights(void *handle, int32_t layer,
                                           const float *w_attn_norm, const float *w_ffn_norm,
                                           const void *w_q, const void *s_q,
                                           const void *w_k, const void *s_k,
                                           const void *w_v, const void *s_v,
                                           const void *w_o, const void *s_o,
                                           const void *w_gate, const void *s_gate,
                                           const void *w_up, const void *s_up,
                                           const void *w_down, const void *s_down) {
  AetherCudaLLMEngine *e = (AetherCudaLLMEngine *)handle;
  if (!e || layer < 0 || layer >= e->cfg.num_layers) return -1;
  AetherCudaLLMLayer *ly = &e->layers[layer];
  size_t elem_b = e->cfg.is_fp8 ? 1u : 2u;
  int64_t D = e->cfg.hidden_size, I = e->cfg.intermediate_size;
  int64_t qd = (int64_t)e->cfg.num_q_heads * e->cfg.head_dim;
  int64_t kvd = (int64_t)e->cfg.num_kv_heads * e->cfg.head_dim;
  (void)s_q; (void)s_k; (void)s_v; (void)s_o; (void)s_gate; (void)s_up; (void)s_down;

  if (w_attn_norm) g_cuda.cuMemcpyHtoD(ly->w_attn_norm, w_attn_norm, (size_t)D * sizeof(float));
  if (w_ffn_norm)  g_cuda.cuMemcpyHtoD(ly->w_ffn_norm,  w_ffn_norm,  (size_t)D * sizeof(float));
  if (w_q) g_cuda.cuMemcpyHtoD(ly->w_qkv, w_q, (size_t)(qd * D) * elem_b);
  if (w_k) g_cuda.cuMemcpyHtoD(ly->w_qkv + (size_t)(qd * D) * elem_b, w_k, (size_t)(kvd * D) * elem_b);
  if (w_v) g_cuda.cuMemcpyHtoD(ly->w_qkv + (size_t)((qd + kvd) * D) * elem_b, w_v, (size_t)(kvd * D) * elem_b);
  if (w_o) g_cuda.cuMemcpyHtoD(ly->w_o, w_o, (size_t)(D * qd) * elem_b);
  if (w_gate) g_cuda.cuMemcpyHtoD(ly->w_gate_up, w_gate, (size_t)(I * D) * elem_b);
  if (w_up)   g_cuda.cuMemcpyHtoD(ly->w_gate_up + (size_t)(I * D) * elem_b, w_up, (size_t)(I * D) * elem_b);
  if (w_down) g_cuda.cuMemcpyHtoD(ly->w_down, w_down, (size_t)(D * I) * elem_b);
  return 0;
}

int32_t aether_cuda_llm_bench_decode(void *handle, int32_t batch, int32_t use_cuda_graph,
                                     int32_t iters, const float *x_in, float *x_out,
                                     double *out_avg_ms, double *out_weight_gb, double *out_kv_gb) {
  AetherCudaLLMEngine *e = (AetherCudaLLMEngine *)handle;
  if (!e || batch <= 0 || batch > e->cfg.max_batch) return -1;
  size_t xbytes = (size_t)batch * (size_t)e->cfg.hidden_size * sizeof(float);

  if (x_in) g_cuda.cuMemcpyHtoDAsync(e->d_x, x_in, xbytes, g_cuda.stream);
  g_cuda.cuStreamSynchronize(g_cuda.stream);

  if (use_cuda_graph && g_cuda.has_graph_api) {
    if (!e->graph_exec || e->graph_batch != batch) {
      if (e->graph_exec) { g_cuda.cuGraphExecDestroy(e->graph_exec); e->graph_exec = NULL; }
      launch_all_llm_layers(e, batch);
      g_cuda.cuStreamSynchronize(g_cuda.stream);

      CUgraph graph = NULL;
      CUresult rc = g_cuda.cuStreamBeginCapture(g_cuda.stream, 2);
      if (rc != 0) cuda_die("llm_begin_capture", rc);
      launch_all_llm_layers(e, batch);
      rc = g_cuda.cuStreamEndCapture(g_cuda.stream, &graph);
      if (rc != 0 || !graph) cuda_die("llm_end_capture", rc);
      if (g_cuda.cuGraphInstantiateWithFlags)
        rc = g_cuda.cuGraphInstantiateWithFlags(&e->graph_exec, graph, 0ULL);
      else
        rc = g_cuda.cuGraphInstantiateV2(&e->graph_exec, graph, NULL, NULL, 0);
      g_cuda.cuGraphDestroy(graph);
      if (rc != 0) cuda_die("llm_graph_instantiate", rc);
      e->graph_batch = batch;
    }
    for (int w = 0; w < 2; ++w) g_cuda.cuGraphLaunch(e->graph_exec, g_cuda.stream);
    g_cuda.cuStreamSynchronize(g_cuda.stream);

    if (x_in) g_cuda.cuMemcpyHtoDAsync(e->d_x, x_in, xbytes, g_cuda.stream);
    double t0 = rt_now_ms();
    for (int it = 0; it < iters; ++it) {
      CUresult rc = g_cuda.cuGraphLaunch(e->graph_exec, g_cuda.stream);
      if (rc != 0) cuda_die("llm_graph_launch", rc);
    }
    g_cuda.cuStreamSynchronize(g_cuda.stream);
    if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);
  } else {
    for (int w = 0; w < 2; ++w) launch_all_llm_layers(e, batch);
    g_cuda.cuStreamSynchronize(g_cuda.stream);

    if (x_in) g_cuda.cuMemcpyHtoDAsync(e->d_x, x_in, xbytes, g_cuda.stream);
    double t0 = rt_now_ms();
    for (int it = 0; it < iters; ++it) {
      launch_all_llm_layers(e, batch);
    }
    g_cuda.cuStreamSynchronize(g_cuda.stream);
    if (out_avg_ms) *out_avg_ms = (rt_now_ms() - t0) / (double)(iters > 0 ? iters : 1);
  }

  if (x_out) g_cuda.cuMemcpyDtoH(x_out, e->d_x, xbytes);
  if (out_weight_gb) *out_weight_gb = (double)e->total_weight_bytes / (1024.0 * 1024.0 * 1024.0);
  if (out_kv_gb) *out_kv_gb = (double)e->total_kv_bytes / (1024.0 * 1024.0 * 1024.0);
  return 0;
}

void aether_cuda_llm_destroy(void *handle) {
  AetherCudaLLMEngine *e = (AetherCudaLLMEngine *)handle;
  if (!e) return;
  if (e->graph_exec) g_cuda.cuGraphExecDestroy(e->graph_exec);
  for (int l = 0; l < e->cfg.num_layers; ++l) {
    AetherCudaLLMLayer *ly = &e->layers[l];
    if (ly->w_attn_norm) g_cuda.cuMemFree(ly->w_attn_norm);
    if (ly->w_ffn_norm)  g_cuda.cuMemFree(ly->w_ffn_norm);
    if (ly->w_qkv)       g_cuda.cuMemFree(ly->w_qkv);       if (ly->s_qkv)     g_cuda.cuMemFree(ly->s_qkv);
    if (ly->w_o)         g_cuda.cuMemFree(ly->w_o);         if (ly->s_o)       g_cuda.cuMemFree(ly->s_o);
    if (ly->w_gate_up)   g_cuda.cuMemFree(ly->w_gate_up);   if (ly->s_gate_up) g_cuda.cuMemFree(ly->s_gate_up);
    if (ly->w_down)      g_cuda.cuMemFree(ly->w_down);      if (ly->s_down)    g_cuda.cuMemFree(ly->s_down);
    if (ly->kv_k_bf16)   g_cuda.cuMemFree(ly->kv_k_bf16);
    if (ly->kv_v_bf16)   g_cuda.cuMemFree(ly->kv_v_bf16);
  }
  free(e->layers);
  CUdeviceptr ptrs[] = {e->d_x, e->d_h_f32, e->d_h_low, e->d_qkv, e->d_q, e->d_attn_f32,
                        e->d_oproj, e->d_gate_up, e->d_act_f32, e->d_down,
                        e->d_cos, e->d_sin, e->d_bt, e->d_seq_ids, e->d_q_pos};
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); ++i) {
    if (ptrs[i]) g_cuda.cuMemFree(ptrs[i]);
  }
  free(e);
}


