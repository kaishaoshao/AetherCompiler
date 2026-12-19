typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[1]; int64_t strides[1]; } MR1DF32;
typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } MR2DF32;
typedef struct { int8_t *alloc; int8_t *aligned; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } MR2DI8;
typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[3]; int64_t strides[3]; } MR3DF32;
typedef struct { int32_t *alloc; int32_t *aligned; int64_t offset; int64_t sizes[1]; int64_t strides[1]; } MR1DI32;
typedef struct { int64_t *alloc; int64_t *aligned; int64_t offset; int64_t sizes[1]; int64_t strides[1]; } MR1DI64;
typedef struct { int32_t *alloc; int32_t *aligned; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } MR2DI32;
typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[4]; int64_t strides[4]; } MR4DF32;

static void pack_2d_f32(float *dst, const float *src, int64_t R, int64_t C, int64_t ld) {
  for (int64_t r = 0; r < R; ++r) memcpy(dst + r * C, src + r * ld, (size_t)C * sizeof(float));
}
static void unpack_2d_f32(float *dst, const float *src, int64_t R, int64_t C, int64_t ld) {
  for (int64_t r = 0; r < R; ++r) memcpy(dst + r * ld, src + r * C, (size_t)C * sizeof(float));
}

/*===----------------------------------------------------------------------===*/
/* MLIR C-Interface GPU Operators (Step-Resident Async + Standalone Fallback) */
/*===----------------------------------------------------------------------===*/


typedef struct {
  const float *host_w;
  int64_t K, N;
  CUdeviceptr dW_bf16_nk;
} AetherBF16PackedEntry;
static AetherBF16PackedEntry g_bf16_packed[64];
static int g_bf16_packed_next = 0;

static inline uint16_t host_f32_to_bf16_rn(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return (uint16_t)((u + rounding_bias) >> 16);
}

static CUdeviceptr get_or_pack_bf16_nk(const float *B_kn, int64_t K, int64_t N) {
  for (int i = 0; i < 64; ++i) {
    if (g_bf16_packed[i].host_w == B_kn && g_bf16_packed[i].K == K &&
        g_bf16_packed[i].N == N && g_bf16_packed[i].dW_bf16_nk) {
      return g_bf16_packed[i].dW_bf16_nk;
    }
  }
  size_t szW = (size_t)N * (size_t)K * sizeof(uint16_t);
  uint16_t *w_nk = (uint16_t *)malloc(szW);
  if (!w_nk) cuda_die("malloc(bf16_pack)", -1);
  for (int64_t k = 0; k < K; ++k) {
    const float *src_row = B_kn + k * N;
    for (int64_t n = 0; n < N; ++n) {
      w_nk[n * K + k] = host_f32_to_bf16_rn(src_row[n]);
    }
  }
  CUdeviceptr dW = 0;
  CUresult rc = g_cuda.cuMemAlloc(&dW, szW);
  if (rc != 0) cuda_die("cuMemAlloc(bf16_nk)", rc);
  g_cuda.cuMemcpyHtoD(dW, w_nk, szW);
  g_cuda.stats.htod_ops++;
  g_cuda.stats.htod_bytes += szW;
  free(w_nk);
  int slot = g_bf16_packed_next++ % 64;
  if (g_bf16_packed[slot].dW_bf16_nk) g_cuda.cuMemFree(g_bf16_packed[slot].dW_bf16_nk);
  g_bf16_packed[slot].host_w = B_kn;
  g_bf16_packed[slot].K = K;
  g_bf16_packed[slot].N = N;
  g_bf16_packed[slot].dW_bf16_nk = dW;
  return dW;
}

static void launch_gemm_f32_impl(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *C, int beta_zero) {
  cuda_ensure_init();
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = B->sizes[1];
  int64_t lda = A->strides[0], ldb = B->strides[0], ldc = C->strides[0];
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szB = (size_t)(K * N) * sizeof(float);
  size_t szC = (size_t)(M * N) * sizeof(float);

  unsigned int gx = (unsigned int)((N + 63) / 64);
  unsigned int gy = (unsigned int)((M + 63) / 64);
  int64_t p_lda = K, p_ldb = N, p_ldc = N;

  if (g_cuda.step_active && lda == K && ldb == N && ldc == N) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, szA, 0, 0);
    CUdeviceptr dC = resident_resolve_output(c_ptr, szC, !beta_zero);
    /* Route H++: Automatic BF16 weight compression + Tensor Core MMA / coalesced BF16 GEMV
     * for large vocab projections (`lm_head`, N >= 16384): 2x smaller HBM footprint (311 vs 622 MB)
     * and 227 TFLOPS Blackwell BF16 MMA at B=64! */
    if (g_cuda.use_lmhead_bf16 && N >= 16384 && (K % 32 == 0) && (N % 64 == 0)) {
      CUdeviceptr dW_bf16 = get_or_pack_bf16_nk(b_ptr, K, N);
      int64_t ldw = K;
      CUresult rc;
      if (M <= 8) {
        void *vp[10] = {&dA, &p_lda, &dW_bf16, &ldw, &dC, &p_ldc, &M, &N, &K, &beta_zero};
        unsigned int vgx = (unsigned int)((N + 7) / 8);
        rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_bf16, vgx, 1, 1, 32, 8, 1, 0, g_cuda.stream, vp, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(lmhead_bf16_gemv)", rc);
        g_cuda.stats.launch_count++;
        return;
      } else {
        size_t szA_bf16 = (size_t)(M * K) * sizeof(uint16_t);
        CUdeviceptr dA_bf16 = cuda_ensure_buf(1, szA_bf16);
        int64_t total_a = M * K;
        void *cp[3] = {&dA, &dA_bf16, &total_a};
        unsigned int cgx = (unsigned int)((total_a + 255) / 256);
        rc = g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_bf16, cgx, 1, 1, 256, 1, 1, 0, g_cuda.stream, cp, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(lmhead_f32_to_bf16)", rc);
        void *mp[10] = {&dA_bf16, &p_lda, &dW_bf16, &ldw, &dC, &p_ldc, &M, &N, &K, &beta_zero};
        unsigned int mgx = (unsigned int)((N + 127) / 128);
        unsigned int mgy = (unsigned int)((M + 63) / 64);
        rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma_m64, mgx, mgy, 1, 256, 1, 1, 0, g_cuda.stream, mp, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(lmhead_bf16_mma_m64)", rc);
        g_cuda.stats.launch_count += 2;
        return;
      }
    }
    CUdeviceptr dB = resident_resolve_input(b_ptr, szB, 1, 1);
    void *params[10] = {&dA, &p_lda, &dB, &p_ldb, &dC, &p_ldc, &M, &N, &K, &beta_zero};
    CUresult rc;
    if (M <= 4) {
      unsigned int vgx = (unsigned int)((N + 31) / 32);
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32, vgx, 1, 1, 32, 4, 1, 0, g_cuda.stream, params, NULL);
    } else if (g_cuda.use_mma) {
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_tf32_mma, gx, gy, 1, 128, 1, 1, 0, g_cuda.stream, params, NULL);
    } else {
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, params, NULL);
    }
    if (rc != 0) cuda_die("cuLaunchKernel(gemm_resident)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dA = cuda_ensure_buf(0, szA);
  CUdeviceptr dC = cuda_ensure_buf(2, szC);
  float *tmpA = NULL, *tmpB = NULL, *tmpC = NULL;
  const float *srcA = a_ptr, *srcB = b_ptr;
  if (lda != K) { tmpA = (float *)malloc(szA); pack_2d_f32(tmpA, a_ptr, M, K, lda); srcA = tmpA; }
  if (ldb != N) { tmpB = (float *)malloc(szB); pack_2d_f32(tmpB, b_ptr, K, N, ldb); srcB = tmpB; }

  g_cuda.cuMemcpyHtoD(dA, srcA, szA);
  g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += szA;
  CUdeviceptr dB = (tmpB == NULL)
      ? cuda_get_cached_weight(srcB, szB, 1)
      : (g_cuda.cuMemcpyHtoD(cuda_ensure_buf(1, szB), srcB, szB), g_cuda.stats.htod_ops++, g_cuda.stats.htod_bytes += szB, g_cuda.bufs[1]);

  if (!beta_zero) {
    const float *srcC = c_ptr;
    if (ldc != N) { tmpC = (float *)malloc(szC); pack_2d_f32(tmpC, c_ptr, M, N, ldc); srcC = tmpC; }
    g_cuda.cuMemcpyHtoD(dC, srcC, szC);
    g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += szC;
  } else if (ldc != N) {
    tmpC = (float *)malloc(szC);
  }

  void *params[10] = {&dA, &p_lda, &dB, &p_ldb, &dC, &p_ldc, &M, &N, &K, &beta_zero};
  CUresult rc;
  if (M <= 4) {
    unsigned int vgx = (unsigned int)((N + 31) / 32);
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32, vgx, 1, 1, 32, 4, 1, 0, NULL, params, NULL);
  } else if (g_cuda.use_mma) {
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_tf32_mma, gx, gy, 1, 128, 1, 1, 0, NULL, params, NULL);
  } else {
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, NULL, params, NULL);
  }
  if (rc != 0) cuda_die("cuLaunchKernel(gemm)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;

  if (ldc == N) {
    g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
  } else {
    g_cuda.cuMemcpyDtoH(tmpC, dC, szC);
    unpack_2d_f32(c_ptr, tmpC, M, N, ldc);
  }
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += szC;
  free(tmpA); free(tmpB); free(tmpC);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_gemm_f32(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *C) {
  launch_gemm_f32_impl(A, B, C, 0);
}

void _mlir_ciface_aether_cuda_gemm_f32_zero(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *C) {
  launch_gemm_f32_impl(A, B, C, 1);
}


/* Cache transposed [N, K] u8 & [Nb, Kb] f32 views for MLIR FP8 weights so compiled
 * `.aetherbc` FP8 graphs automatically use our 918 GB/s uint4 GEMV & 172.5 TFLOPS FP8 MMA! */
typedef struct {
  const void *q_host;
  const void *s_host;
  int64_t K, N;
  CUdeviceptr dW_nk;
  CUdeviceptr dS_nk;
} AetherFP8PackedEntry;
static AetherFP8PackedEntry g_fp8_packed[1024];
static int g_fp8_packed_next = 0;

static void get_or_pack_fp8_nk(const uint8_t *q_kn, const float *s_kbn, int64_t K, int64_t N,
                               int64_t Kb, int64_t Nb, CUdeviceptr *out_w, CUdeviceptr *out_s) {
  for (int i = 0; i < 1024; ++i) {
    if (g_fp8_packed[i].q_host == q_kn && g_fp8_packed[i].s_host == s_kbn &&
        g_fp8_packed[i].K == K && g_fp8_packed[i].N == N && g_fp8_packed[i].dW_nk != 0) {
      *out_w = g_fp8_packed[i].dW_nk;
      *out_s = g_fp8_packed[i].dS_nk;
      g_cuda.stats.wcache_hits++;
      return;
    }
  }
  g_cuda.stats.wcache_misses++;
  if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
  uint8_t *w_nk = (uint8_t *)malloc((size_t)(N * K));
  float *s_nk = (float *)malloc((size_t)(Nb * Kb) * sizeof(float));
  for (int64_t k = 0; k < K; ++k)
    for (int64_t n = 0; n < N; ++n)
      w_nk[n * K + k] = q_kn[k * N + n];
  for (int64_t kb = 0; kb < Kb; ++kb)
    for (int64_t nb = 0; nb < Nb; ++nb)
      s_nk[nb * Kb + kb] = s_kbn[kb * Nb + nb];
  int slot = g_fp8_packed_next;
  g_fp8_packed_next = (g_fp8_packed_next + 1) % 256;
  if (g_fp8_packed[slot].dW_nk) g_cuda.cuMemFree(g_fp8_packed[slot].dW_nk);
  if (g_fp8_packed[slot].dS_nk) g_cuda.cuMemFree(g_fp8_packed[slot].dS_nk);
  g_cuda.cuMemAlloc(&g_fp8_packed[slot].dW_nk, (size_t)(N * K));
  g_cuda.cuMemAlloc(&g_fp8_packed[slot].dS_nk, (size_t)(Nb * Kb) * sizeof(float));
  g_cuda.cuMemcpyHtoD(g_fp8_packed[slot].dW_nk, w_nk, (size_t)(N * K));
  g_cuda.cuMemcpyHtoD(g_fp8_packed[slot].dS_nk, s_nk, (size_t)(Nb * Kb) * sizeof(float));
  free(w_nk); free(s_nk);
  g_fp8_packed[slot].q_host = q_kn;
  g_fp8_packed[slot].s_host = s_kbn;
  g_fp8_packed[slot].K = K;
  g_fp8_packed[slot].N = N;
  *out_w = g_fp8_packed[slot].dW_nk;
  *out_s = g_fp8_packed[slot].dS_nk;
}

static void launch_fp8_b128_impl(const MR2DF32 *A, const MR2DI8 *QW,
                                 const MR2DF32 *Sc, const MR2DF32 *C, int beta_zero) {
  cuda_ensure_init();
  const float *a_ptr = A->aligned + A->offset;
  const uint8_t *q_ptr = (const uint8_t *)(QW->aligned + QW->offset);
  const float *s_ptr = Sc->aligned + Sc->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = QW->sizes[1];
  int64_t Kb = Sc->sizes[0], Nb = Sc->sizes[1];
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szQ = (size_t)(K * N);
  size_t szS = (size_t)(Kb * Nb) * sizeof(float);
  size_t szC = (size_t)(M * N) * sizeof(float);
  int64_t lda = A->strides[0], ldq = QW->strides[0], ldsc = Sc->strides[0], ldc = C->strides[0];

  /* Fast hardware path: M <= 8 uint4 FP8 GEMV OR M > 8 FP8 Tensor Core MMA (`AETHER_CUDA_MMA=1`)! */
  int use_fast_nk = (lda == K && ldq == N && ldsc == Nb && ldc == N && (K % 128 == 0) && (N % 128 == 0) &&
                     (M <= 8 || g_cuda.use_mma));
  if (use_fast_nk && g_cuda.step_active) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, szA, 0, 0);
    CUdeviceptr dWnk = 0, dSnk = 0;
    get_or_pack_fp8_nk(q_ptr, s_ptr, K, N, Kb, Nb, &dWnk, &dSnk);
    CUdeviceptr dC = resident_resolve_output(c_ptr, szC, !beta_zero);
    int64_t p_lda = K, p_ldw = K, p_lds = Kb, p_ldc = N;
    int p_ue = 0;
    if (M <= 8) {
      void *p[13] = {&dA, &p_lda, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dC, &p_ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 7) / 8);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_fp8_b128, gx, 1, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(mlir_fp8_gemv)", rc);
    } else if (M <= 64 && (N % 64 == 0)) {
      /* Vectorized 4x f32->fp8 + Pure cp.async 64x64 FP8 Tensor Core MMA (with high-occ Split-K!) */
      CUdeviceptr dAq = cuda_get_or_quant_fp8_act(dA, M * K);
      unsigned int gx64 = (unsigned int)((N + 63) / 64), gy64 = (unsigned int)((M + 63) / 64);
      int split_k = 1;
      if (g_cuda.use_splitk && gx64 * gy64 < 160 && K >= 1024) {
        int num_k128 = (int)(K / 128);
        if (gx64 * gy64 <= 32 && num_k128 >= 24 && (num_k128 % 8) == 0) split_k = 8;
        else if (gx64 * gy64 <= 32 && num_k128 >= 16) split_k = 8;
        else if (gx64 * gy64 <= 32 && num_k128 >= 8) split_k = 4;
        else if (num_k128 >= 8) split_k = 2;
      }
      CUdeviceptr dNull = 0;
      int64_t n0 = N, n1 = 0;
      int mode = 0;
      if (split_k > 1) {
        size_t need_sk = (size_t)split_k * (size_t)M * (size_t)N * sizeof(float);
        if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
        CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
        void *ps[17] = {&dAq, &p_lda, &dWnk, &p_ldw, &dSnk, &p_lds,
                        &dSk, &dNull, &dNull, &M, &N, &n0, &n1, &K, &split_k, &mode, &beta_zero};
        CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64n32_f32in, gx64, gy64, (unsigned int)split_k,
                                            128, 1, 1, 0, g_cuda.stream, ps, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(fp8_mma_64_sk)", rc);
        void *pr[11] = {&dSk, &dC, &dNull, &dNull, &M, &N, &n0, &n1, &split_k, &mode, &beta_zero};
        unsigned int rgx = (((M * N) & 3) == 0) ? (unsigned int)(((M * N) / 4 + 255) / 256)
                                                : (unsigned int)((M * N + 255) / 256);
        rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_splitk, rgx, 1, 1,
                                   256, 1, 1, 0, g_cuda.stream, pr, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(reduce_splitk)", rc);
      } else {
        void *ps[17] = {&dAq, &p_lda, &dWnk, &p_ldw, &dSnk, &p_lds,
                        &dC, &dNull, &dNull, &M, &N, &n0, &n1, &K, &split_k, &mode, &beta_zero};
        CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64n32_f32in, gx64, gy64, 1,
                                            128, 1, 1, 0, g_cuda.stream, ps, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(fp8_mma_64)", rc);
      }
    } else {
      if (g_cuda.d_fp8_act_scratch_cap < (size_t)(M * K) && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dAq = cuda_ensure_raw(&g_cuda.d_fp8_act_scratch, &g_cuda.d_fp8_act_scratch_cap, (size_t)(M * K));
      int64_t tot = M * K;
      float inv_sc = 1.0f, sc_a = 1.0f;
      void *pc[4] = {&dA, &dAq, &inv_sc, &tot};
      g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_fp8_e4m3, (unsigned int)((tot + 255) / 256), 1, 1, 256, 1, 1, 0, g_cuda.stream, pc, NULL);
      unsigned int gx64 = (unsigned int)((N + 63) / 64);
      unsigned int gy128 = (unsigned int)((M + 127) / 128);
      void *p[14] = {&dAq, &p_lda, &sc_a, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dC, &p_ldc, &M, &N, &K, &beta_zero};
      g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma, gx64, gy128, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
    }
    g_cuda.stats.launch_count++;
    return;
  }

  unsigned int gx = (unsigned int)((N + 63) / 64);
  unsigned int gy = (unsigned int)((M + 63) / 64);
  if (g_cuda.step_active) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, szA, 0, 0);
    CUdeviceptr dQ = resident_resolve_input(q_ptr, szQ, 1, 1);
    CUdeviceptr dS = resident_resolve_input(s_ptr, szS, 1, 2);
    CUdeviceptr dC = resident_resolve_output(c_ptr, szC, !beta_zero);
    if (beta_zero) {
      /* Clear dC safely before legacy scalar kernel accumulates into C */
      float *z = (float *)calloc(1, szC);
      g_cuda.cuMemcpyHtoDAsync(dC, z, szC, g_cuda.stream);
      if (!g_cuda.step_capturing) g_cuda.cuStreamSynchronize(g_cuda.stream);
      free(z);
    }
    void *params[11] = {&dA, &lda, &dQ, &ldq, &dS, &ldsc, &dC, &ldc, &M, &N, &K};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_fp8_b128, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fp8_b128_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dA = cuda_ensure_buf(0, szA);
  CUdeviceptr dQ = cuda_get_cached_weight(q_ptr, szQ, 1);
  CUdeviceptr dS = cuda_get_cached_weight(s_ptr, szS, 2);
  CUdeviceptr dC = cuda_ensure_buf(3, szC);
  g_cuda.cuMemcpyHtoD(dA, a_ptr, szA);
  if (beta_zero) {
    memset(c_ptr, 0, szC);
  }
  g_cuda.cuMemcpyHtoD(dC, c_ptr, szC);
  g_cuda.stats.htod_ops += 2; g_cuda.stats.htod_bytes += szA + szC;
  void *params[11] = {&dA, &lda, &dQ, &ldq, &dS, &ldsc, &dC, &ldc, &M, &N, &K};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_fp8_b128, gx, gy, 1, 16, 16, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(fp8_b128)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;
  g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += szC;
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_fp8_e4m3_gemm_b128(const MR2DF32 *A, const MR2DI8 *QW,
                                                 const MR2DF32 *Sc, const MR2DF32 *C) {
  launch_fp8_b128_impl(A, QW, Sc, C, 0);
}

void _mlir_ciface_aether_cuda_fp8_e4m3_gemm_b128_zero(const MR2DF32 *A, const MR2DI8 *QW,
                                                      const MR2DF32 *Sc, const MR2DF32 *C) {
  launch_fp8_b128_impl(A, QW, Sc, C, 1);
}

void _mlir_ciface_aether_cuda_rmsnorm_f32(const MR2DF32 *X, const MR1DF32 *W,
                                          const MR2DF32 *Y, float eps) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  const float *w_ptr = W->aligned + W->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = X->sizes[0], D = X->sizes[1];
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  size_t szX = (size_t)(M * D) * sizeof(float);
  size_t szW = (size_t)D * sizeof(float);
  int64_t p_ldx = D, p_ldy = D;

  if (g_cuda.step_active && ldx == D && ldy == D) {
    CUdeviceptr dX = resident_resolve_input(x_ptr, szX, 0, 0);
    CUdeviceptr dW = resident_resolve_input(w_ptr, szW, 1, 1);
    CUdeviceptr dY = resident_resolve_output(y_ptr, szX, 0);
    CUresult rc;
    if (D == 128 && (p_ldx % 4 == 0) && (p_ldy % 4 == 0)) {
      void *p128[7] = {&dX, &p_ldx, &dW, &dY, &p_ldy, &M, &eps};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_rmsnorm_d128_warp, (unsigned int)((M + 7) / 8), 1, 1, 256, 1, 1, 0, g_cuda.stream, p128, NULL);
    } else {
      void *params[8] = {&dX, &p_ldx, &dW, &dY, &p_ldy, &M, &D, &eps};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_rmsnorm, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    }
    if (rc != 0) cuda_die("cuLaunchKernel(rmsnorm_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != D) { tmpX = (float *)malloc(szX); pack_2d_f32(tmpX, x_ptr, M, D, ldx); srcX = tmpX; }
  if (ldy != D) { tmpY = (float *)malloc(szX); }
  CUdeviceptr dX = cuda_ensure_buf(0, szX);
  CUdeviceptr dW = cuda_get_cached_weight(w_ptr, szW, 1);
  CUdeviceptr dY = cuda_ensure_buf(2, szX);
  g_cuda.cuMemcpyHtoD(dX, srcX, szX);
  g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += szX;

  void *params[8] = {&dX, &p_ldx, &dW, &dY, &p_ldy, &M, &D, &eps};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_rmsnorm, (unsigned int)M, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(rmsnorm)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;

  if (ldy == D) g_cuda.cuMemcpyDtoH(y_ptr, dY, szX);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, szX); unpack_2d_f32(y_ptr, tmpY, M, D, ldy); }
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += szX;
  free(tmpX); free(tmpY);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_silu_f32(const MR2DF32 *X, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = X->sizes[0], N = X->sizes[1], total = M * N;
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)total * sizeof(float);
  unsigned int gx = (unsigned int)((total + 255) / 256);

  if (g_cuda.step_active && ldx == N && ldy == N) {
    CUdeviceptr dX = resident_resolve_input(x_ptr, sz, 0, 0);
    CUdeviceptr dY = resident_resolve_output(y_ptr, sz, 0);
    void *params[3] = {&dX, &dY, &total};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_silu, gx, 1, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(silu_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != N) { tmpX = (float *)malloc(sz); pack_2d_f32(tmpX, x_ptr, M, N, ldx); srcX = tmpX; }
  if (ldy != N) { tmpY = (float *)malloc(sz); }
  CUdeviceptr dX = cuda_ensure_buf(0, sz), dY = cuda_ensure_buf(1, sz);
  g_cuda.cuMemcpyHtoD(dX, srcX, sz);
  g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += sz;
  void *params[3] = {&dX, &dY, &total};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_silu, gx, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(silu)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;
  if (ldy == N) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, N, ldy); }
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += sz;
  free(tmpX); free(tmpY);
  g_cuda.stats.launch_count++;
}

static void launch_binary_2d_impl(CUfunction fn, const char *name,
                                  const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = A->sizes[0], N = A->sizes[1], total = M * N;
  int64_t lda = A->strides[0], ldb = B->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)total * sizeof(float);
  unsigned int gx = (unsigned int)((total + 255) / 256);

  if (g_cuda.step_active && lda == N && ldb == N && ldy == N) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, sz, 0, 0);
    CUdeviceptr dB = resident_resolve_input(b_ptr, sz, 0, 1);
    CUdeviceptr dY = resident_resolve_output(y_ptr, sz, 0);
    void *params[4] = {&dA, &dB, &dY, &total};
    CUresult rc = g_cuda.cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die(name, rc);
    g_cuda.stats.launch_count++;
    return;
  }

  float *tmpA = NULL, *tmpB = NULL, *tmpY = NULL;
  const float *srcA = a_ptr, *srcB = b_ptr;
  if (lda != N) { tmpA = (float *)malloc(sz); pack_2d_f32(tmpA, a_ptr, M, N, lda); srcA = tmpA; }
  if (ldb != N) { tmpB = (float *)malloc(sz); pack_2d_f32(tmpB, b_ptr, M, N, ldb); srcB = tmpB; }
  if (ldy != N) { tmpY = (float *)malloc(sz); }

  CUdeviceptr dA = cuda_ensure_buf(0, sz), dB = cuda_ensure_buf(1, sz), dY = cuda_ensure_buf(2, sz);
  g_cuda.cuMemcpyHtoD(dA, srcA, sz);
  g_cuda.cuMemcpyHtoD(dB, srcB, sz);
  g_cuda.stats.htod_ops += 2; g_cuda.stats.htod_bytes += 2 * sz;
  void *params[4] = {&dA, &dB, &dY, &total};
  CUresult rc = g_cuda.cuLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die(name, rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;

  if (ldy == N) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, N, ldy); }
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += sz;
  free(tmpA); free(tmpB); free(tmpY);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_swiglu_f32(const MR2DF32 *G, const MR2DF32 *U, const MR2DF32 *Y) {
  cuda_ensure_init();
  launch_binary_2d_impl(g_cuda.fn_swiglu, "cuLaunchKernel(swiglu)", G, U, Y);
}

void _mlir_ciface_aether_cuda_add_f32(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *Y) {
  cuda_ensure_init();
  launch_binary_2d_impl(g_cuda.fn_add, "cuLaunchKernel(add)", A, B, Y);
}


void _mlir_ciface_aether_cuda_copy_f32(const MR2DF32 *S, const MR2DF32 *D) {
  cuda_ensure_init();
  const float *s_ptr = S->aligned + S->offset;
  float *d_ptr = D->aligned + D->offset;
  int64_t M = S->sizes[0], N = S->sizes[1];
  int64_t lds = S->strides[0], ldd = D->strides[0];
  size_t sz = (size_t)(M * N) * sizeof(float);
  if (g_cuda.step_active && lds == N && ldd == N) {
    CUdeviceptr dSrc = resident_resolve_input(s_ptr, sz, 0, 0);
    CUdeviceptr dDst = resident_resolve_output(d_ptr, sz, 0);
    if (dDst != dSrc) {
      CUresult rc = g_cuda.cuMemcpyDtoDAsync(dDst, dSrc, sz, g_cuda.stream);
      if (rc != 0) cuda_die("cuMemcpyDtoDAsync(copy)", rc);
    }
    return;
  }
  if (lds == N && ldd == N) {
    memcpy(d_ptr, s_ptr, sz);
  } else {
    for (int64_t r = 0; r < M; ++r)
      memcpy(d_ptr + r * ldd, s_ptr + r * lds, (size_t)N * sizeof(float));
  }
}

void _mlir_ciface_aether_cuda_mul_f32(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *Y) {
  cuda_ensure_init();
  launch_binary_2d_impl(g_cuda.fn_mul, "cuLaunchKernel(mul)", A, B, Y);
}


void _mlir_ciface_aether_cuda_fused_gate_up_swiglu_f32(const MR2DF32 *H, const MR2DF32 *W_gate,
                                                       const MR2DF32 *W_up, const MR2DF32 *Act) {
  cuda_ensure_init();
  int64_t M = H->sizes[0], K = H->sizes[1], I = W_gate->sizes[1];
  size_t szH = (size_t)(M * K) * sizeof(float);
  size_t szW = (size_t)(K * I) * sizeof(float);
  size_t szI = (size_t)(M * I) * sizeof(float);
  int64_t p_lda = K, p_ldb = I, p_ldc = I;
  int beta_zero = 1;
  int64_t total = M * I;
  unsigned int gx = (unsigned int)((I + 63) / 64);
  unsigned int gy = (unsigned int)((M + 63) / 64);
  unsigned int swgx = (unsigned int)((total + 255) / 256);

  if (g_cuda.step_active && H->strides[0] == K && W_gate->strides[0] == I &&
      W_up->strides[0] == I && Act->strides[0] == I) {
    CUdeviceptr dH = resident_resolve_input(H->aligned + H->offset, szH, 0, 0);
    CUdeviceptr dWg = resident_resolve_input(W_gate->aligned + W_gate->offset, szW, 1, 1);
    CUdeviceptr dWu = resident_resolve_input(W_up->aligned + W_up->offset, szW, 1, 2);
    CUdeviceptr dG = alloc_act_slot(szI);
    CUdeviceptr dU = alloc_act_slot(szI);
    CUdeviceptr dA = resident_resolve_output(Act->aligned + Act->offset, szI, 0);
    void *p1[10] = {&dH, &p_lda, &dWg, &p_ldb, &dG, &p_ldc, &M, &I, &K, &beta_zero};
    void *p2[10] = {&dH, &p_lda, &dWu, &p_ldb, &dU, &p_ldc, &M, &I, &K, &beta_zero};
    void *ps[4]  = {&dG, &dU, &dA, &total};
    if (M <= 4) {
      unsigned int vgx = (unsigned int)((I + 31) / 32);
      g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32, vgx, 1, 1, 32, 4, 1, 0, g_cuda.stream, p1, NULL);
      g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32, vgx, 1, 1, 32, 4, 1, 0, g_cuda.stream, p2, NULL);
    } else if (g_cuda.use_mma) {
      g_cuda.cuLaunchKernel(g_cuda.fn_gemm_tf32_mma, gx, gy, 1, 128, 1, 1, 0, g_cuda.stream, p1, NULL);
      g_cuda.cuLaunchKernel(g_cuda.fn_gemm_tf32_mma, gx, gy, 1, 128, 1, 1, 0, g_cuda.stream, p2, NULL);
    } else {
      g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, p1, NULL);
      g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, p2, NULL);
    }
    g_cuda.cuLaunchKernel(g_cuda.fn_swiglu, swgx, 1, 1, 256, 1, 1, 0, g_cuda.stream, ps, NULL);
    g_cuda.stats.launch_count += 3;
    return;
  }
  /* Standalone fallback */
  CUdeviceptr dH = cuda_ensure_buf(0, szH);
  CUdeviceptr dWg = cuda_get_cached_weight(W_gate->aligned + W_gate->offset, szW, 1);
  CUdeviceptr dWu = cuda_get_cached_weight(W_up->aligned + W_up->offset, szW, 2);
  CUdeviceptr dG = cuda_ensure_buf(3, szI);
  CUdeviceptr dU = cuda_ensure_buf(4, szI);
  CUdeviceptr dA = cuda_ensure_buf(5, szI);
  g_cuda.cuMemcpyHtoD(dH, H->aligned + H->offset, szH);
  void *p1[10] = {&dH, &p_lda, &dWg, &p_ldb, &dG, &p_ldc, &M, &I, &K, &beta_zero};
  void *p2[10] = {&dH, &p_lda, &dWu, &p_ldb, &dU, &p_ldc, &M, &I, &K, &beta_zero};
  void *ps[4]  = {&dG, &dU, &dA, &total};
  g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, p1, NULL);
  g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, g_cuda.stream, p2, NULL);
  g_cuda.cuLaunchKernel(g_cuda.fn_swiglu, swgx, 1, 1, 256, 1, 1, 0, g_cuda.stream, ps, NULL);
  g_cuda.cuMemcpyDtoHAsync(Act->aligned + Act->offset, dA, szI, g_cuda.stream);
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  g_cuda.stats.launch_count += 3;
}

void _mlir_ciface_aether_cuda_add_rmsnorm_f32(const MR2DF32 *A, const MR2DF32 *B,
                                              const MR1DF32 *W, const MR2DF32 *Sum,
                                              const MR2DF32 *Norm, float eps) {
  cuda_ensure_init();
  int64_t M = A->sizes[0], D = A->sizes[1];
  size_t sz = (size_t)(M * D) * sizeof(float);
  size_t szW = (size_t)D * sizeof(float);
  int do_add = 1, out_mode = 0;
  CUdeviceptr null_low = 0;
  if (g_cuda.step_active && A->strides[0] == D && B->strides[0] == D &&
      Sum->strides[0] == D && Norm->strides[0] == D) {
    CUdeviceptr dA = resident_resolve_input(A->aligned + A->offset, sz, 0, 0);
    CUdeviceptr dB = resident_resolve_input(B->aligned + B->offset, sz, 0, 1);
    CUdeviceptr dW = resident_resolve_input(W->aligned + W->offset, szW, 1, 2);
    CUdeviceptr dS = resident_resolve_output(Sum->aligned + Sum->offset, sz, 0);
    CUdeviceptr dN = resident_resolve_output(Norm->aligned + Norm->offset, sz, 0);
    CUdeviceptr dN_fp8 = (g_cuda.use_mma && M > 8 && M <= 64)
                             ? cuda_alloc_fp8_next((size_t)(M * D), dN, M * D)
                             : (CUdeviceptr)0;
    void *p[9] = {&dA, &dB, &dW, &dS, &dN, &dN_fp8, &M, &D, &eps};
    g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_out_f32_fp8, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
    g_cuda.stats.launch_count++;
    return;
  }
  CUdeviceptr dS = cuda_ensure_buf(0, sz), dB = cuda_ensure_buf(1, sz);
  CUdeviceptr dW = cuda_get_cached_weight(W->aligned + W->offset, szW, 2);
  CUdeviceptr dN = cuda_ensure_buf(3, sz);
  g_cuda.cuMemcpyHtoD(dS, A->aligned + A->offset, sz);
  g_cuda.cuMemcpyHtoD(dB, B->aligned + B->offset, sz);
  void *p[10] = {&dS, &dB, &dW, &dN, &null_low, &M, &D, &eps, &do_add, &out_mode};
  g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_fused, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
  g_cuda.cuMemcpyDtoHAsync(Sum->aligned + Sum->offset, dS, sz, g_cuda.stream);
  g_cuda.cuMemcpyDtoHAsync(Norm->aligned + Norm->offset, dN, sz, g_cuda.stream);
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_softmax_f32(const MR2DF32 *X, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = X->sizes[0], D = X->sizes[1];
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)(M * D) * sizeof(float);
  int64_t p_ldx = D, p_ldy = D;

  if (g_cuda.step_active && ldx == D && ldy == D) {
    CUdeviceptr dX = resident_resolve_input(x_ptr, sz, 0, 0);
    CUdeviceptr dY = resident_resolve_output(y_ptr, sz, 0);
    void *params[6] = {&dX, &p_ldx, &dY, &p_ldy, &M, &D};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_softmax, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(softmax_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != D) { tmpX = (float *)malloc(sz); pack_2d_f32(tmpX, x_ptr, M, D, ldx); srcX = tmpX; }
  if (ldy != D) { tmpY = (float *)malloc(sz); }
  CUdeviceptr dX = cuda_ensure_buf(0, sz), dY = cuda_ensure_buf(1, sz);
  g_cuda.cuMemcpyHtoD(dX, srcX, sz);
  g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += sz;
  void *params[6] = {&dX, &p_ldx, &dY, &p_ldy, &M, &D};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_softmax, (unsigned int)M, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(softmax)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;
  if (ldy == D) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, D, ldy); }
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += sz;
  free(tmpX); free(tmpY);
  g_cuda.stats.launch_count++;
}


void _mlir_ciface_aether_cuda_copy_3d_f32(const MR3DF32 *S, const MR3DF32 *D) {
  cuda_ensure_init();
  const float *s_ptr = S->aligned + S->offset;
  float *d_ptr = D->aligned + D->offset;
  size_t sz = (size_t)(S->sizes[0] * S->sizes[1] * S->sizes[2]) * sizeof(float);
  if (g_cuda.step_active) {
    CUdeviceptr dSrc = resident_resolve_input(s_ptr, sz, 0, 0);
    CUdeviceptr dDst = resident_resolve_output(d_ptr, sz, 0);
    if (dDst != dSrc) g_cuda.cuMemcpyDtoDAsync(dDst, dSrc, sz, g_cuda.stream);
    return;
  }
  memcpy(d_ptr, s_ptr, sz);
}

static void mark_step_input_mutated(const void *host_ptr, size_t bytes) {
  for (int i = 0; i < g_cuda.step_num_in; ++i) {
    if (g_cuda.step_in_ptrs[i] == host_ptr && g_cuda.step_in_bytes[i] == bytes) {
      g_cuda.step_in_mutated[i] = 1;
      g_cuda.kv_input_uploaded[i] = 1;
      g_cuda.kv_input_tag[i] = host_ptr;
      return;
    }
  }
}

void _mlir_ciface_aether_cuda_paged_kv_write_f32(const MR3DF32 *K, const MR3DF32 *V,
                                                 const MR4DF32 *K_cache, const MR4DF32 *V_cache,
                                                 const MR1DI32 *slot_map) {
  cuda_ensure_init();
  int num_tok = (int)K->sizes[0], n_kv = (int)K->sizes[1], hd = (int)K->sizes[2];
  int bs = (int)K_cache->sizes[1];
  size_t szKV = (size_t)(K->sizes[0] * K->sizes[1] * K->sizes[2]) * sizeof(float);
  size_t szC = (size_t)(K_cache->sizes[0] * K_cache->sizes[1] * K_cache->sizes[2] * K_cache->sizes[3]) * sizeof(float);
  size_t szS = (size_t)slot_map->sizes[0] * sizeof(int32_t);
  int64_t k_st = K->strides[0], k_sh = K->strides[1];
  int64_t v_st = V->strides[0], v_sh = V->strides[1];
  int64_t kc_sb = K_cache->strides[0], kc_so = K_cache->strides[1], kc_sh = K_cache->strides[2];
  int64_t vc_sb = V_cache->strides[0], vc_so = V_cache->strides[1], vc_sh = V_cache->strides[2];
  unsigned int bdim = (unsigned int)(hd < 256 ? hd : 256);

  if (g_cuda.step_active) {
    CUdeviceptr dK = resident_resolve_input(K->aligned + K->offset, szKV, 0, 0);
    CUdeviceptr dV = resident_resolve_input(V->aligned + V->offset, szKV, 0, 1);
    CUdeviceptr dKc = resident_resolve_input(K_cache->aligned + K_cache->offset, szC, 0, 2);
    CUdeviceptr dVc = resident_resolve_input(V_cache->aligned + V_cache->offset, szC, 0, 3);
    CUdeviceptr dSm = resident_resolve_input(slot_map->aligned + slot_map->offset, szS, 0, 4);
    mark_step_input_mutated(K_cache->aligned + K_cache->offset, szC);
    mark_step_input_mutated(V_cache->aligned + V_cache->offset, szC);
    put_host_map(K_cache->aligned + K_cache->offset, szC, dKc);
    put_host_map(V_cache->aligned + V_cache->offset, szC, dVc);
    void *p[19] = {&dK, &k_st, &k_sh, &dV, &v_st, &v_sh,
                   &dKc, &kc_sb, &kc_so, &kc_sh, &dVc, &vc_sb, &vc_so, &vc_sh,
                   &dSm, &num_tok, &n_kv, &bs, &hd};
    CUfunction fn_w = (g_cuda.keep_kv_resident && g_cuda.use_kv_bf16)
                          ? g_cuda.fn_mlir_paged_kv_write_bf16
                          : g_cuda.fn_mlir_paged_kv_write;
    CUresult rc = g_cuda.cuLaunchKernel(fn_w,
                                        (unsigned int)num_tok, (unsigned int)n_kv, 1,
                                        bdim, 1, 1, 0, g_cuda.stream, p, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(mlir_paged_kv_write)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dK = cuda_ensure_buf(0, szKV), dV = cuda_ensure_buf(1, szKV);
  CUdeviceptr dKc = cuda_ensure_buf(2, szC), dVc = cuda_ensure_buf(3, szC);
  CUdeviceptr dSm = cuda_ensure_buf(4, szS);
  g_cuda.cuMemcpyHtoD(dK, K->aligned + K->offset, szKV);
  g_cuda.cuMemcpyHtoD(dV, V->aligned + V->offset, szKV);
  g_cuda.cuMemcpyHtoD(dKc, K_cache->aligned + K_cache->offset, szC);
  g_cuda.cuMemcpyHtoD(dVc, V_cache->aligned + V_cache->offset, szC);
  g_cuda.cuMemcpyHtoD(dSm, slot_map->aligned + slot_map->offset, szS);
  void *p[19] = {&dK, &k_st, &k_sh, &dV, &v_st, &v_sh,
                 &dKc, &kc_sb, &kc_so, &kc_sh, &dVc, &vc_sb, &vc_so, &vc_sh,
                 &dSm, &num_tok, &n_kv, &bs, &hd};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_paged_kv_write,
                                      (unsigned int)num_tok, (unsigned int)n_kv, 1,
                                      bdim, 1, 1, 0, NULL, p, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(mlir_paged_kv_write)", rc);
  g_cuda.cuCtxSynchronize();
  g_cuda.cuMemcpyDtoH(K_cache->aligned + K_cache->offset, dKc, szC);
  g_cuda.cuMemcpyDtoH(V_cache->aligned + V_cache->offset, dVc, szC);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_paged_attention_f32(const MR3DF32 *Q, const MR4DF32 *K_cache,
                                                  const MR4DF32 *V_cache, const MR2DI32 *bt,
                                                  const MR1DI32 *ctx_lens, const MR1DI32 *cu_seq,
                                                  const MR3DF32 *O, float scale, int32_t is_causal) {
  cuda_ensure_init();
  int num_tok = (int)Q->sizes[0], n_heads = (int)Q->sizes[1], hd = (int)Q->sizes[2];
  int num_seqs = (int)ctx_lens->sizes[0];
  int bs = (int)K_cache->sizes[1], n_kv = (int)K_cache->sizes[2];
  size_t szQ = (size_t)(Q->sizes[0] * Q->sizes[1] * Q->sizes[2]) * sizeof(float);
  size_t szC = (size_t)(K_cache->sizes[0] * K_cache->sizes[1] * K_cache->sizes[2] * K_cache->sizes[3]) * sizeof(float);
  size_t szBT = (size_t)(bt->sizes[0] * bt->sizes[1]) * sizeof(int32_t);
  size_t szCL = (size_t)ctx_lens->sizes[0] * sizeof(int32_t);
  size_t szCU = (size_t)cu_seq->sizes[0] * sizeof(int32_t);
  int64_t q_st = Q->strides[0], q_sh = Q->strides[1];
  int64_t kc_sb = K_cache->strides[0], kc_so = K_cache->strides[1], kc_sh = K_cache->strides[2];
  int64_t vc_sb = V_cache->strides[0], vc_so = V_cache->strides[1], vc_sh = V_cache->strides[2];
  int64_t bt_sr = bt->strides[0];
  int64_t o_st = O->strides[0], o_sh = O->strides[1];

  if (g_cuda.step_active) {
    CUdeviceptr dQ = resident_resolve_input(Q->aligned + Q->offset, szQ, 0, 0);
    CUdeviceptr dKc = resident_resolve_input(K_cache->aligned + K_cache->offset, szC, 0, 1);
    CUdeviceptr dVc = resident_resolve_input(V_cache->aligned + V_cache->offset, szC, 0, 2);
    CUdeviceptr dBT = resident_resolve_input(bt->aligned + bt->offset, szBT, 0, 3);
    CUdeviceptr dCL = resident_resolve_input(ctx_lens->aligned + ctx_lens->offset, szCL, 0, 4);
    CUdeviceptr dCU = resident_resolve_input(cu_seq->aligned + cu_seq->offset, szCU, 0, 5);
    CUdeviceptr dO = resident_resolve_output(O->aligned + O->offset, szQ, 0);
    void *p[26] = {&dQ, &q_st, &q_sh, &dKc, &kc_sb, &kc_so, &kc_sh,
                   &dVc, &vc_sb, &vc_so, &vc_sh, &dBT, &bt_sr, &dCL, &dCU,
                   &dO, &o_st, &o_sh, &num_tok, &num_seqs, &n_heads, &n_kv,
                   &bs, &hd, &scale, &is_causal};
    CUresult rc;
    if (g_cuda.keep_kv_resident && g_cuda.use_kv_bf16 && hd == 128 && num_tok >= 4 &&
        n_kv > 0 && (n_heads % n_kv) == 0 && (n_heads / n_kv) <= 4) {
      int64_t o_elems = (int64_t)num_tok * (int64_t)n_heads * (int64_t)hd;
      CUdeviceptr dO_fp8 = (g_cuda.use_mma && num_tok > 8 && num_tok <= 64 && o_st == (int64_t)n_heads * hd && o_sh == hd)
                               ? cuda_alloc_fp8_next((size_t)o_elems, dO, o_elems)
                               : (CUdeviceptr)0;
      void *pg[26] = {&dQ, &q_st, &q_sh, &dKc, &kc_sb, &kc_so, &kc_sh,
                      &dVc, &vc_sb, &vc_so, &vc_sh, &dBT, &bt_sr, &dCL, &dCU,
                      &dO, &o_st, &o_sh, &dO_fp8, &num_tok, &num_seqs, &n_heads, &n_kv,
                      &bs, &scale, &is_causal};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_paged_attn_bf16_gqa128,
                                 (unsigned int)num_tok, (unsigned int)n_kv, 1,
                                 32, 4, 1, 0, g_cuda.stream, pg, NULL);
    } else {
      CUfunction fn_a = (g_cuda.keep_kv_resident && g_cuda.use_kv_bf16)
                            ? g_cuda.fn_mlir_paged_attn_bf16
                            : g_cuda.fn_mlir_paged_attn;
      rc = g_cuda.cuLaunchKernel(fn_a,
                                 (unsigned int)num_tok, (unsigned int)n_heads, 1,
                                 32, 8, 1, 0, g_cuda.stream, p, NULL);
    }
    if (rc != 0) cuda_die("cuLaunchKernel(mlir_paged_attn)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dQ = 0, dKc = 0, dVc = 0, dBT = 0, dCL = 0, dCU = 0, dO = 0;
  g_cuda.cuMemAlloc(&dQ, szQ); g_cuda.cuMemAlloc(&dKc, szC); g_cuda.cuMemAlloc(&dVc, szC);
  g_cuda.cuMemAlloc(&dBT, szBT); g_cuda.cuMemAlloc(&dCL, szCL); g_cuda.cuMemAlloc(&dCU, szCU);
  g_cuda.cuMemAlloc(&dO, szQ);
  g_cuda.cuMemcpyHtoD(dQ, Q->aligned + Q->offset, szQ);
  g_cuda.cuMemcpyHtoD(dKc, K_cache->aligned + K_cache->offset, szC);
  g_cuda.cuMemcpyHtoD(dVc, V_cache->aligned + V_cache->offset, szC);
  g_cuda.cuMemcpyHtoD(dBT, bt->aligned + bt->offset, szBT);
  g_cuda.cuMemcpyHtoD(dCL, ctx_lens->aligned + ctx_lens->offset, szCL);
  g_cuda.cuMemcpyHtoD(dCU, cu_seq->aligned + cu_seq->offset, szCU);
  void *p[26] = {&dQ, &q_st, &q_sh, &dKc, &kc_sb, &kc_so, &kc_sh,
                 &dVc, &vc_sb, &vc_so, &vc_sh, &dBT, &bt_sr, &dCL, &dCU,
                 &dO, &o_st, &o_sh, &num_tok, &num_seqs, &n_heads, &n_kv,
                 &bs, &hd, &scale, &is_causal};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_paged_attn,
                                      (unsigned int)num_tok, (unsigned int)n_heads, 1,
                                      32, 8, 1, 0, NULL, p, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(mlir_paged_attn)", rc);
  g_cuda.cuCtxSynchronize();
  g_cuda.cuMemcpyDtoH(O->aligned + O->offset, dO, szQ);
  g_cuda.cuMemFree(dQ); g_cuda.cuMemFree(dKc); g_cuda.cuMemFree(dVc);
  g_cuda.cuMemFree(dBT); g_cuda.cuMemFree(dCL); g_cuda.cuMemFree(dCU); g_cuda.cuMemFree(dO);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_flash_attention_f32(const MR3DF32 *Q, const MR3DF32 *Kt,
                                                  const MR3DF32 *V, const MR2DF32 *Mask,
                                                  const MR3DF32 *O, float scale, int32_t has_mask) {
  cuda_ensure_init();
  int64_t H = Q->sizes[0], Sq = Q->sizes[1], D = Q->sizes[2];
  int64_t Sk = Kt->sizes[2], Dv = V->sizes[2];
  size_t szQ = (size_t)(H * Sq * D) * sizeof(float);
  size_t szKt = (size_t)(H * D * Sk) * sizeof(float);
  size_t szV = (size_t)(H * Sk * Dv) * sizeof(float);
  size_t szO = (size_t)(H * Sq * Dv) * sizeof(float);
  size_t szM = has_mask ? (size_t)(Sq * Sk) * sizeof(float) : 64;
  int64_t q_sh = Q->strides[0], q_sr = Q->strides[1];
  int64_t kt_sh = Kt->strides[0], kt_sd = Kt->strides[1];
  int64_t v_sh = V->strides[0], v_sr = V->strides[1];
  int64_t m_sr = has_mask ? Mask->strides[0] : 0;
  int64_t o_sh = O->strides[0], o_sr = O->strides[1];
  unsigned int gx = (unsigned int)((Sq + 31) / 32);
  unsigned int gy = (unsigned int)H;

  if (g_cuda.step_active) {
    CUdeviceptr dQ = resident_resolve_input(Q->aligned + Q->offset, szQ, 0, 0);
    CUdeviceptr dKt = resident_resolve_input(Kt->aligned + Kt->offset, szKt, 0, 1);
    CUdeviceptr dV = resident_resolve_input(V->aligned + V->offset, szV, 0, 2);
    CUdeviceptr dM = has_mask ? resident_resolve_input(Mask->aligned + Mask->offset, szM, 0, 3)
                              : cuda_ensure_buf(3, 64);
    CUdeviceptr dO = resident_resolve_output(O->aligned + O->offset, szO, 0);
    void *params[21] = {
        &dQ, &q_sh, &q_sr, &dKt, &kt_sh, &kt_sd, &dV, &v_sh, &v_sr,
        &dM, &m_sr, &has_mask, &dO, &o_sh, &o_sr, &H, &Sq, &Sk, &D, &Dv, &scale};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_flash_attn, gx, gy, 1, 32, 1, 1, 0, g_cuda.stream, params, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(flash_attn_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dQ = cuda_ensure_buf(0, szQ);
  CUdeviceptr dKt = cuda_ensure_buf(1, szKt);
  CUdeviceptr dV = cuda_ensure_buf(2, szV);
  CUdeviceptr dM = cuda_ensure_buf(3, szM);
  CUdeviceptr dO = cuda_ensure_buf(4, szO);
  g_cuda.cuMemcpyHtoD(dQ, Q->aligned + Q->offset, szQ);
  g_cuda.cuMemcpyHtoD(dKt, Kt->aligned + Kt->offset, szKt);
  g_cuda.cuMemcpyHtoD(dV, V->aligned + V->offset, szV);
  g_cuda.stats.htod_ops += 3; g_cuda.stats.htod_bytes += szQ + szKt + szV;
  if (has_mask) {
    g_cuda.cuMemcpyHtoD(dM, Mask->aligned + Mask->offset, szM);
    g_cuda.stats.htod_ops++; g_cuda.stats.htod_bytes += szM;
  }

  void *params[21] = {
      &dQ, &q_sh, &q_sr, &dKt, &kt_sh, &kt_sd, &dV, &v_sh, &v_sr,
      &dM, &m_sr, &has_mask, &dO, &o_sh, &o_sr, &H, &Sq, &Sk, &D, &Dv, &scale};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_flash_attn, gx, gy, 1, 32, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(flash_attention)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);
  g_cuda.stats.sync_count++;
  g_cuda.cuMemcpyDtoH(O->aligned + O->offset, dO, szO);
  g_cuda.stats.dtoh_ops++; g_cuda.stats.dtoh_bytes += szO;
  g_cuda.stats.launch_count++;
}

/*===----------------------------------------------------------------------===*/
/* F2: GPU-Resident KV Pool + Single-Launch Ragged Continuous Batching        */
/*     PagedAttention (`aether_cuda_ragged_paged_attention_f32`)              */
/*===----------------------------------------------------------------------===*/

void aether_cuda_kv_pool_sync(const float *k_slab, const float *v_slab, size_t slab_bytes) {
  cuda_ensure_init();
  CUdeviceptr dK = cuda_ensure_raw(&g_cuda.d_kv_k, &g_cuda.d_kv_cap, slab_bytes);
  /* Reuse separate cap check via d_kv_v allocation */
  static size_t v_cap = 0;
  CUdeviceptr dV = cuda_ensure_raw(&g_cuda.d_kv_v, &v_cap, slab_bytes);
  g_cuda.cuMemcpyHtoDAsync(dK, k_slab, slab_bytes, g_cuda.stream);
  g_cuda.cuMemcpyHtoDAsync(dV, v_slab, slab_bytes, g_cuda.stream);
  g_cuda.cuStreamSynchronize(g_cuda.stream);
  g_cuda.kv_host_k_tag = k_slab;
  g_cuda.kv_host_v_tag = v_slab;
  g_cuda.kv_synced = 1;
  g_cuda.stats.htod_ops += 2;
  g_cuda.stats.htod_bytes += 2 * slab_bytes;
  g_cuda.stats.sync_count++;
}

int32_t aether_cuda_ragged_paged_attention_f32(
    const float *k_slab,
    const float *v_slab,
    size_t slab_bytes,
    int32_t kv_already_resident,
    int32_t total_q_tokens,
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t block_size,
    int32_t head_dim,
    int32_t max_blocks_per_seq,
    int32_t window_tokens,
    float scale,
    const float *q_ragged,
    const int32_t *seq_ids,
    const int32_t *q_positions,
    const int32_t *block_tables,
    float *out_ragged) {
  cuda_ensure_init();
  if (total_q_tokens <= 0 || num_seqs <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || head_dim > 256)
    return -1;

  if (!kv_already_resident || !g_cuda.kv_synced ||
      g_cuda.kv_host_k_tag != k_slab || g_cuda.kv_host_v_tag != v_slab) {
    aether_cuda_kv_pool_sync(k_slab, v_slab, slab_bytes);
  }

  size_t szQ = (size_t)total_q_tokens * (size_t)num_q_heads * (size_t)head_dim * sizeof(float);
  size_t szBT = (size_t)num_seqs * (size_t)max_blocks_per_seq * sizeof(int32_t);
  size_t szSeq = (size_t)total_q_tokens * sizeof(int32_t);

  CUdeviceptr dQ = cuda_ensure_raw(&g_cuda.d_rag_q, &g_cuda.d_rag_q_cap, szQ);
  CUdeviceptr dO = cuda_ensure_raw(&g_cuda.d_rag_o, &g_cuda.d_rag_o_cap, szQ);
  CUdeviceptr dBT = cuda_ensure_raw(&g_cuda.d_rag_bt, &g_cuda.d_rag_bt_cap, szBT);
  CUdeviceptr dSeq = cuda_ensure_raw(&g_cuda.d_rag_seq, &g_cuda.d_rag_seq_cap, szSeq);
  CUdeviceptr dPos = cuda_ensure_raw(&g_cuda.d_rag_pos, &g_cuda.d_rag_pos_cap, szSeq);

  g_cuda.cuMemcpyHtoDAsync(dQ, q_ragged, szQ, g_cuda.stream);
  g_cuda.cuMemcpyHtoDAsync(dBT, block_tables, szBT, g_cuda.stream);
  g_cuda.cuMemcpyHtoDAsync(dSeq, seq_ids, szSeq, g_cuda.stream);
  g_cuda.cuMemcpyHtoDAsync(dPos, q_positions, szSeq, g_cuda.stream);
  g_cuda.stats.htod_ops += 4;
  g_cuda.stats.htod_bytes += szQ + szBT + 2 * szSeq;

  int p_nqh = num_q_heads, p_nkvh = num_kv_heads, p_bs = block_size;
  int p_hd = head_dim, p_mb = max_blocks_per_seq, p_win = window_tokens;
  void *params[14] = {
      &dQ, &g_cuda.d_kv_k, &g_cuda.d_kv_v, &dBT, &dSeq, &dPos, &dO,
      &p_nqh, &p_nkvh, &p_bs, &p_hd, &p_mb, &p_win, &scale};
  CUresult rc = g_cuda.cuLaunchKernel(
      g_cuda.fn_ragged_paged_attn,
      (unsigned int)total_q_tokens, (unsigned int)num_q_heads, 1,
      32, 8, 1,
      0, g_cuda.stream, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(ragged_paged_attn)", rc);

  g_cuda.cuMemcpyDtoHAsync(out_ragged, dO, szQ, g_cuda.stream);
  if ((rc = g_cuda.cuStreamSynchronize(g_cuda.stream)) != 0)
    cuda_die("cuStreamSynchronize(ragged_paged_attn)", rc);
  g_cuda.stats.dtoh_ops++;
  g_cuda.stats.dtoh_bytes += szQ;
  g_cuda.stats.sync_count++;
  g_cuda.stats.launch_count++;
  g_cuda.stats.ragged_attn_launches++;
  return 0;
}

/*===----------------------------------------------------------------------===*/
/* GPU-Aware MLIR C Runner Utils `memrefCopy` (zero external MLIR .so!)       */
/*===----------------------------------------------------------------------===*/
typedef struct {
  int64_t rank;
  void *descriptor;
} AetherUnrankedMemRef;

static void aether_copy_strided_rec(int64_t dim, int64_t rank, int64_t elemSize,
                                    const int64_t *sizes, const int64_t *srcStrides,
                                    const int64_t *dstStrides, const uint8_t *src,
                                    uint8_t *dst) {
  if (dim == rank) {
    memcpy(dst, src, (size_t)elemSize);
    return;
  }
  int64_t n = sizes[dim];
  int64_t ss = srcStrides[dim] * elemSize;
  int64_t ds = dstStrides[dim] * elemSize;
  for (int64_t i = 0; i < n; ++i) {
    aether_copy_strided_rec(dim + 1, rank, elemSize, sizes, srcStrides, dstStrides,
                            src + i * ss, dst + i * ds);
  }
}

void memrefCopy(int64_t elemSize, AetherUnrankedMemRef *src, AetherUnrankedMemRef *dst) {
  int64_t rank = src->rank;
  int64_t *sDesc = (int64_t *)src->descriptor;
  int64_t *dDesc = (int64_t *)dst->descriptor;
  const uint8_t *sBase = (const uint8_t *)(uintptr_t)sDesc[1] + sDesc[2] * elemSize;
  uint8_t *dBase = (uint8_t *)(uintptr_t)dDesc[1] + dDesc[2] * elemSize;
  if (rank == 0) {
    memcpy(dBase, sBase, (size_t)elemSize);
    return;
  }
  const int64_t *sizes = &sDesc[3];
  const int64_t *sStrides = &sDesc[3 + rank];
  const int64_t *dStrides = &dDesc[3 + rank];

  /* If copying a contiguous GPU-resident activation during step execution,
   * perform an async GPU-to-GPU DtoD copy instead of touching host memory! */
  if (g_cuda.step_active) {
    int contig = 1;
    int64_t expect = 1;
    size_t total_elems = 1;
    for (int64_t d = rank - 1; d >= 0; --d) {
      if (sStrides[d] != expect || dStrides[d] != expect) { contig = 0; break; }
      expect *= sizes[d];
      total_elems *= (size_t)sizes[d];
    }
    if (contig) {
      size_t nbytes = total_elems * (size_t)elemSize;
      CUdeviceptr dSrc = 0;
      int found = find_host_map(sBase, nbytes, &dSrc);
      if (!found) {
        for (int i = 0; i < g_cuda.step_num_in; ++i) {
          if (g_cuda.step_in_ptrs[i] == sBase && g_cuda.step_in_bytes[i] == nbytes) {
            dSrc = g_cuda.d_step_in[i];
            found = 1;
            break;
          }
        }
      }
      if (found) {
        CUdeviceptr dDst = resident_resolve_output(dBase, nbytes, 0);
        g_cuda.cuMemcpyDtoDAsync(dDst, dSrc, nbytes, g_cuda.stream);
        return;
      }
    }
  }
  aether_copy_strided_rec(0, rank, elemSize, sizes, sStrides, dStrides, sBase, dBase);
}




/* ============================================================================
 * Sparse 3D MoE Grouped Matmul Runtime ABI (`aether.grouped_matmul`)
 *   Supports both resident BF16 (`AETHER_CUDA_MOE_BF16=1`, [E,N,K] coalesced)
 *   and general FP32 ([E,K,N]) with O(1) empty-expert skip on GPU!
 * ============================================================================ */
static CUdeviceptr get_or_pack_bf16_enk(const float *W_ekn, int64_t E, int64_t K, int64_t N) {
  int64_t EN = E * N;
  for (int i = 0; i < 64; ++i) {
    if (g_bf16_packed[i].host_w == W_ekn && g_bf16_packed[i].K == K &&
        g_bf16_packed[i].N == EN && g_bf16_packed[i].dW_bf16_nk) {
      return g_bf16_packed[i].dW_bf16_nk;
    }
  }
  size_t szW = (size_t)E * (size_t)N * (size_t)K * sizeof(uint16_t);
  uint16_t *w_enk = (uint16_t *)malloc(szW);
  if (!w_enk) cuda_die("malloc(bf16_enk_pack)", -1);
  for (int64_t e = 0; e < E; ++e) {
    const float *src_e = W_ekn + e * K * N;
    uint16_t *dst_e = w_enk + e * N * K;
    for (int64_t k = 0; k < K; ++k) {
      const float *sr = src_e + k * N;
      for (int64_t n = 0; n < N; ++n) {
        dst_e[n * K + k] = host_f32_to_bf16_rn(sr[n]);
      }
    }
  }
  CUdeviceptr dW = 0;
  CUresult rc = g_cuda.cuMemAlloc(&dW, szW);
  if (rc != 0) cuda_die("cuMemAlloc(bf16_enk)", rc);
  g_cuda.cuMemcpyHtoD(dW, w_enk, szW);
  g_cuda.stats.htod_ops++;
  g_cuda.stats.htod_bytes += szW;
  free(w_enk);
  int slot = g_bf16_packed_next++ % 64;
  if (g_bf16_packed[slot].dW_bf16_nk) g_cuda.cuMemFree(g_bf16_packed[slot].dW_bf16_nk);
  g_bf16_packed[slot].host_w = W_ekn;
  g_bf16_packed[slot].K = K;
  g_bf16_packed[slot].N = EN;
  g_bf16_packed[slot].dW_bf16_nk = dW;
  return dW;
}

static CUresult launch_grouped_fp8_e4m3_b128(
    CUdeviceptr dX, int64_t M, int64_t ldx,
    const float *w_ptr, int64_t E, int64_t K, int64_t N,
    CUdeviceptr dOff, int is_i64, CUdeviceptr dY, int64_t ldy);

static void launch_grouped_matmul_impl(
    const MR2DF32 *X, const MR3DF32 *W,
    const void *off_ptr, int64_t off_len, int is_i64,
    const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  const float *w_ptr = W->aligned + W->offset;
  float *y_ptr = Y->aligned + Y->offset;

  int64_t M = X->sizes[0], K = X->sizes[1];
  int64_t E = W->sizes[0], N = W->sizes[2];
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  int64_t w_se = W->strides[0], w_sk = W->strides[1];
  size_t szX = (size_t)(M * K) * sizeof(float);
  size_t szW = (size_t)E * (size_t)K * (size_t)N * sizeof(float);
  size_t szO = (size_t)off_len * (is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  size_t szY = (size_t)(M * N) * sizeof(float);

  const char *env_fp8 = getenv("AETHER_CUDA_MOE_FP8");
  int use_fp8 = (env_fp8 && env_fp8[0] == '1' && w_se == K * N && w_sk == N);
  const char *env_bf16 = getenv("AETHER_CUDA_MOE_BF16");
  int use_bf16 = (env_bf16 && env_bf16[0] == '1' && (K % 8 == 0) &&
                  ldx == K && ldy == N && w_se == K * N && w_sk == N);
  unsigned int gx = (unsigned int)((N + 7) / 8);
  unsigned int gy = (unsigned int)E;

  if (g_cuda.step_active) {
    CUdeviceptr dX = resident_resolve_input(x_ptr, szX, 0, 0);
    CUdeviceptr dOff = resident_resolve_input(off_ptr, szO, 0, 0);
    CUdeviceptr dY = resident_resolve_output(y_ptr, szY, 0);
    CUresult rc;
    if (use_fp8) {
      rc = launch_grouped_fp8_e4m3_b128(dX, M, ldx, w_ptr, E, K, N, dOff, is_i64, dY, ldy);
    } else if (use_bf16) {
      CUdeviceptr dW_bf16 = get_or_pack_bf16_enk(w_ptr, E, K, N);
      void *p[10] = {&dX, &ldx, &dW_bf16, &dOff, &is_i64, &dY, &ldy, &E, &K, &N};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_grouped_gemv_bf16_f32, gx, gy, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
    } else {
      CUdeviceptr dW = resident_resolve_input(w_ptr, szW, 1, 0);
      void *p[12] = {&dX, &ldx, &dW, &w_se, &w_sk, &dOff, &is_i64, &dY, &ldy, &E, &K, &N};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_grouped_gemm_f32, gx, gy, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
    }
    if (rc != 0) cuda_die("cuLaunchKernel(grouped_matmul_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  CUdeviceptr dX = 0, dOff = 0, dY = 0;
  g_cuda.cuMemAlloc(&dX, szX);
  g_cuda.cuMemAlloc(&dOff, szO);
  g_cuda.cuMemAlloc(&dY, szY);
  g_cuda.cuMemcpyHtoD(dX, x_ptr, szX);
  g_cuda.cuMemcpyHtoD(dOff, off_ptr, szO);
  CUresult rc;
  if (use_fp8) {
    rc = launch_grouped_fp8_e4m3_b128(dX, M, ldx, w_ptr, E, K, N, dOff, is_i64, dY, ldy);
  } else if (use_bf16) {
    CUdeviceptr dW_bf16 = get_or_pack_bf16_enk(w_ptr, E, K, N);
    void *p[10] = {&dX, &ldx, &dW_bf16, &dOff, &is_i64, &dY, &ldy, &E, &K, &N};
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_grouped_gemv_bf16_f32, gx, gy, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
  } else {
    CUdeviceptr dW = 0;
    g_cuda.cuMemAlloc(&dW, szW);
    g_cuda.cuMemcpyHtoD(dW, w_ptr, szW);
    void *p[12] = {&dX, &ldx, &dW, &w_se, &w_sk, &dOff, &is_i64, &dY, &ldy, &E, &K, &N};
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_grouped_gemm_f32, gx, gy, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
    g_cuda.cuCtxSynchronize();
    g_cuda.cuMemFree(dW);
  }
  if (rc != 0) cuda_die("cuLaunchKernel(grouped_matmul)", rc);
  g_cuda.cuCtxSynchronize();
  g_cuda.cuMemcpyDtoH(y_ptr, dY, szY);
  g_cuda.cuMemFree(dX); g_cuda.cuMemFree(dOff); g_cuda.cuMemFree(dY);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_grouped_matmul_i32_f32(
    const MR2DF32 *X, const MR3DF32 *W, const MR1DI32 *Off, const MR2DF32 *Y) {
  launch_grouped_matmul_impl(X, W, Off->aligned + Off->offset, Off->sizes[0], 0, Y);
}

void _mlir_ciface_aether_cuda_grouped_matmul_i64_f32(
    const MR2DF32 *X, const MR3DF32 *W, const MR1DI64 *Off, const MR2DF32 *Y) {
  launch_grouped_matmul_impl(X, W, Off->aligned + Off->offset, Off->sizes[0], 1, Y);
}
