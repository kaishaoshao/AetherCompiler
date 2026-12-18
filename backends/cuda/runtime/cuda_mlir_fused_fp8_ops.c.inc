/*===----------------------------------------------------------------------===*/
/* Route H+: Fused Horizontal FP8 (Gate+Up+SwiGLU & Q+K+V), 3D RMSNorm,       */
/*           MLIR Embedding & MLIR Ragged NeoX RoPE C-Interface Entrypoints   */
/*===----------------------------------------------------------------------===*/

typedef struct {
  const void *k0, *k1, *k2;
  int64_t K, Ntot;
  CUdeviceptr dW_nk;
  CUdeviceptr dS_nk;
} AetherFP8ConcatEntry;
static AetherFP8ConcatEntry g_fp8_concat[512];
static int g_fp8_concat_next = 0;

static void get_or_pack_fp8_concat2(const uint8_t *q0, const float *s0, int64_t N0,
                                    const uint8_t *q1, const float *s1, int64_t N1,
                                    int64_t K, CUdeviceptr *out_w, CUdeviceptr *out_s) {
  int64_t Ntot = N0 + N1;
  for (int i = 0; i < 512; ++i) {
    if (g_fp8_concat[i].k0 == q0 && g_fp8_concat[i].k1 == q1 && g_fp8_concat[i].k2 == NULL &&
        g_fp8_concat[i].K == K && g_fp8_concat[i].Ntot == Ntot && g_fp8_concat[i].dW_nk) {
      *out_w = g_fp8_concat[i].dW_nk;
      *out_s = g_fp8_concat[i].dS_nk;
      g_cuda.stats.wcache_hits++;
      return;
    }
  }
  if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
  int64_t Kb = K / 128, Nb0 = N0 / 128, Nb1 = N1 / 128, Nbt = Nb0 + Nb1;
  uint8_t *w_nk = (uint8_t *)malloc((size_t)(Ntot * K));
  float *s_nk = (float *)malloc((size_t)(Nbt * Kb) * sizeof(float));
  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N0; ++n) w_nk[n * K + k] = q0[k * N0 + n];
    for (int64_t n = 0; n < N1; ++n) w_nk[(N0 + n) * K + k] = q1[k * N1 + n];
  }
  for (int64_t kb = 0; kb < Kb; ++kb) {
    for (int64_t nb = 0; nb < Nb0; ++nb) s_nk[nb * Kb + kb] = s0[kb * Nb0 + nb];
    for (int64_t nb = 0; nb < Nb1; ++nb) s_nk[(Nb0 + nb) * Kb + kb] = s1[kb * Nb1 + nb];
  }
  CUdeviceptr dW = 0, dS = 0;
  g_cuda.cuMemAlloc(&dW, (size_t)(Ntot * K));
  g_cuda.cuMemAlloc(&dS, (size_t)(Nbt * Kb) * sizeof(float));
  g_cuda.cuMemcpyHtoD(dW, w_nk, (size_t)(Ntot * K));
  g_cuda.cuMemcpyHtoD(dS, s_nk, (size_t)(Nbt * Kb) * sizeof(float));
  free(w_nk); free(s_nk);
  int slot = g_fp8_concat_next;
  g_fp8_concat_next = (g_fp8_concat_next + 1) & 511;
  if (g_fp8_concat[slot].dW_nk) g_cuda.cuMemFree(g_fp8_concat[slot].dW_nk);
  if (g_fp8_concat[slot].dS_nk) g_cuda.cuMemFree(g_fp8_concat[slot].dS_nk);
  g_fp8_concat[slot] = (AetherFP8ConcatEntry){q0, q1, NULL, K, Ntot, dW, dS};
  *out_w = dW; *out_s = dS;
}

static void get_or_pack_fp8_concat3(const uint8_t *q0, const float *s0, int64_t N0,
                                    const uint8_t *q1, const float *s1, int64_t N1,
                                    const uint8_t *q2, const float *s2, int64_t N2,
                                    int64_t K, CUdeviceptr *out_w, CUdeviceptr *out_s) {
  int64_t Ntot = N0 + N1 + N2;
  for (int i = 0; i < 512; ++i) {
    if (g_fp8_concat[i].k0 == q0 && g_fp8_concat[i].k1 == q1 && g_fp8_concat[i].k2 == q2 &&
        g_fp8_concat[i].K == K && g_fp8_concat[i].Ntot == Ntot && g_fp8_concat[i].dW_nk) {
      *out_w = g_fp8_concat[i].dW_nk;
      *out_s = g_fp8_concat[i].dS_nk;
      g_cuda.stats.wcache_hits++;
      return;
    }
  }
  if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
  int64_t Kb = K / 128, Nb0 = N0 / 128, Nb1 = N1 / 128, Nb2 = N2 / 128, Nbt = Nb0 + Nb1 + Nb2;
  uint8_t *w_nk = (uint8_t *)malloc((size_t)(Ntot * K));
  float *s_nk = (float *)malloc((size_t)(Nbt * Kb) * sizeof(float));
  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N0; ++n) w_nk[n * K + k] = q0[k * N0 + n];
    for (int64_t n = 0; n < N1; ++n) w_nk[(N0 + n) * K + k] = q1[k * N1 + n];
    for (int64_t n = 0; n < N2; ++n) w_nk[(N0 + N1 + n) * K + k] = q2[k * N2 + n];
  }
  for (int64_t kb = 0; kb < Kb; ++kb) {
    for (int64_t nb = 0; nb < Nb0; ++nb) s_nk[nb * Kb + kb] = s0[kb * Nb0 + nb];
    for (int64_t nb = 0; nb < Nb1; ++nb) s_nk[(Nb0 + nb) * Kb + kb] = s1[kb * Nb1 + nb];
    for (int64_t nb = 0; nb < Nb2; ++nb) s_nk[(Nb0 + Nb1 + nb) * Kb + kb] = s2[kb * Nb2 + nb];
  }
  CUdeviceptr dW = 0, dS = 0;
  g_cuda.cuMemAlloc(&dW, (size_t)(Ntot * K));
  g_cuda.cuMemAlloc(&dS, (size_t)(Nbt * Kb) * sizeof(float));
  g_cuda.cuMemcpyHtoD(dW, w_nk, (size_t)(Ntot * K));
  g_cuda.cuMemcpyHtoD(dS, s_nk, (size_t)(Nbt * Kb) * sizeof(float));
  free(w_nk); free(s_nk);
  int slot = g_fp8_concat_next;
  g_fp8_concat_next = (g_fp8_concat_next + 1) & 511;
  if (g_fp8_concat[slot].dW_nk) g_cuda.cuMemFree(g_fp8_concat[slot].dW_nk);
  if (g_fp8_concat[slot].dS_nk) g_cuda.cuMemFree(g_fp8_concat[slot].dS_nk);
  g_fp8_concat[slot] = (AetherFP8ConcatEntry){q0, q1, q2, K, Ntot, dW, dS};
  *out_w = dW; *out_s = dS;
}

void _mlir_ciface_aether_cuda_fused_fp8_gate_up_swiglu(
    const MR2DF32 *H, const MR2DI8 *Wg, const MR2DF32 *Sg,
    const MR2DI8 *Wu, const MR2DF32 *Su, const MR2DF32 *Act) {
  cuda_ensure_init();
  const float *h_ptr = H->aligned + H->offset;
  const uint8_t *wg_ptr = (const uint8_t *)(Wg->aligned + Wg->offset);
  const float *sg_ptr = Sg->aligned + Sg->offset;
  const uint8_t *wu_ptr = (const uint8_t *)(Wu->aligned + Wu->offset);
  const float *su_ptr = Su->aligned + Su->offset;
  float *act_ptr = Act->aligned + Act->offset;
  int64_t M = H->sizes[0], K = H->sizes[1], N = Wg->sizes[1];
  int64_t Kb = Sg->sizes[0], Nb = Sg->sizes[1];
  size_t szH = (size_t)(M * K) * sizeof(float);
  size_t szAct = (size_t)(M * N) * sizeof(float);
  int64_t p_lda = K, p_ldw = K, p_lds = Kb, p_ldc = N;

  if (g_cuda.step_active && (K % 128 == 0) && (N % 128 == 0)) {
    CUdeviceptr dH = resident_resolve_input(h_ptr, szH, 0, 0);
    CUdeviceptr dAct = resident_resolve_output(act_ptr, szAct, 0);
    if (M <= 8) {
      CUdeviceptr dWg = 0, dSg = 0, dWu = 0, dSu = 0;
      get_or_pack_fp8_nk(wg_ptr, sg_ptr, K, N, Kb, Nb, &dWg, &dSg);
      get_or_pack_fp8_nk(wu_ptr, su_ptr, K, N, Kb, Nb, &dWu, &dSu);
      void *p[13] = {&dH, &p_lda, &dWg, &dSg, &dWu, &dSu, &p_ldw, &p_lds, &dAct, &p_ldc, &M, &N, &K};
      unsigned int gx = (unsigned int)((N + 7) / 8);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_fp8_gate_up_swiglu, gx, 1, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_gate_up_swiglu)", rc);
      g_cuda.stats.launch_count++;
      return;
    } else if (g_cuda.use_mma && M <= 64 && (N % 32 == 0)) {
      /* Vectorized 4x f32->fp8 + Pure cp.async 64x32 Fused Gate+Up+SwiGLU MMA (0 reduce_splitk!) */
      CUdeviceptr dWg = 0, dSg = 0, dWu = 0, dSu = 0;
      get_or_pack_fp8_nk(wg_ptr, sg_ptr, K, N, Kb, Nb, &dWg, &dSg);
      get_or_pack_fp8_nk(wu_ptr, su_ptr, K, N, Kb, Nb, &dWu, &dSu);
      CUdeviceptr dAq = cuda_get_or_quant_fp8_act(dH, M * K);
      CUdeviceptr dAct_fp8 = cuda_alloc_fp8_next((size_t)(M * N), dAct, M * N);
      void *ps[14] = {&dAq, &p_lda, &dWg, &dSg, &dWu, &dSu, &p_ldw, &p_lds, &dAct, &dAct_fp8, &p_ldc, &M, &N, &K};
      unsigned int gx32 = (unsigned int)((N + 31) / 32), gy64 = (unsigned int)((M + 63) / 64);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64n16_swiglu_f32in, gx32, gy64, 1,
                                          128, 1, 1, 0, g_cuda.stream, ps, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_mlp_mma_swiglu)", rc);
      g_cuda.stats.launch_count += 2;
      return;
    } else if (g_cuda.use_mma) {
      CUdeviceptr dW2 = 0, dS2 = 0;
      get_or_pack_fp8_concat2(wg_ptr, sg_ptr, N, wu_ptr, su_ptr, N, K, &dW2, &dS2);
      if (g_cuda.d_fp8_act_scratch_cap < (size_t)(M * K) && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dAq = cuda_ensure_raw(&g_cuda.d_fp8_act_scratch, &g_cuda.d_fp8_act_scratch_cap, (size_t)(M * K));
      int64_t tot = M * K;
      float inv_sc = 1.0f, sc_a = 1.0f;
      void *pc[4] = {&dH, &dAq, &inv_sc, &tot};
      g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_fp8_e4m3, (unsigned int)((tot + 255) / 256), 1, 1, 256, 1, 1, 0, g_cuda.stream, pc, NULL);
      int64_t N2 = 2 * N;
      unsigned int gx64 = (unsigned int)((N2 + 63) / 64), gy64 = (unsigned int)((M + 63) / 64);
      int split_k = 1;
      size_t need_sk = (size_t)M * (size_t)N2 * sizeof(float);
      if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
      int p_ue = 0;
      void *ps[13] = {&dAq, &p_lda, &sc_a, &dW2, &p_ldw, &dS2, &p_lds, &p_ue, &dSk, &M, &N2, &K, &split_k};
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64_splitk, gx64, gy64, 1,
                                          128, 1, 1, 0, g_cuda.stream, ps, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_mlp_mma)", rc);
      CUdeviceptr dNull = 0;
      int64_t n0 = N, n1 = N;
      int mode = 2, bz = 1;
      void *pr[11] = {&dSk, &dAct, &dNull, &dNull, &M, &N2, &n0, &n1, &split_k, &mode, &bz};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_splitk, (unsigned int)((M * N + 255) / 256), 1, 1,
                                 256, 1, 1, 0, g_cuda.stream, pr, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_mlp_swiglu_red)", rc);
      g_cuda.stats.launch_count += 3;
      return;
    }
  }
  /* Fallback (non-resident or non-128-aligned) */
  float *tmpG = (float *)calloc((size_t)(M * N), sizeof(float));
  float *tmpU = (float *)calloc((size_t)(M * N), sizeof(float));
  MR2DF32 mG = {tmpG, tmpG, 0, {M, N}, {N, 1}};
  MR2DF32 mU = {tmpU, tmpU, 0, {M, N}, {N, 1}};
  launch_fp8_b128_impl(H, Wg, Sg, &mG, 1);
  launch_fp8_b128_impl(H, Wu, Su, &mU, 1);
  _mlir_ciface_aether_cuda_swiglu_f32(&mG, &mU, Act);
  free(tmpG); free(tmpU);
}

void _mlir_ciface_aether_cuda_fused_fp8_qkv(
    const MR2DF32 *H,
    const MR2DI8 *Wq, const MR2DF32 *Sq,
    const MR2DI8 *Wk, const MR2DF32 *Sk,
    const MR2DI8 *Wv, const MR2DF32 *Sv,
    const MR2DF32 *Q, const MR2DF32 *K_out, const MR2DF32 *V_out) {
  cuda_ensure_init();
  const float *h_ptr = H->aligned + H->offset;
  const uint8_t *wq_ptr = (const uint8_t *)(Wq->aligned + Wq->offset);
  const float *sq_ptr = Sq->aligned + Sq->offset;
  const uint8_t *wk_ptr = (const uint8_t *)(Wk->aligned + Wk->offset);
  const float *sk_ptr = Sk->aligned + Sk->offset;
  const uint8_t *wv_ptr = (const uint8_t *)(Wv->aligned + Wv->offset);
  const float *sv_ptr = Sv->aligned + Sv->offset;
  float *q_ptr = Q->aligned + Q->offset;
  float *k_ptr = K_out->aligned + K_out->offset;
  float *v_ptr = V_out->aligned + V_out->offset;
  int64_t M = H->sizes[0], K = H->sizes[1];
  int64_t Nq = Wq->sizes[1], Nk = Wk->sizes[1], Nv = Wv->sizes[1];
  int64_t Kb = Sq->sizes[0];
  size_t szH = (size_t)(M * K) * sizeof(float);
  int64_t p_lda = K, p_ldw = K, p_lds = Kb;

  if (g_cuda.step_active && (K % 128 == 0) && (Nq % 128 == 0) && (Nk % 128 == 0) && (Nv % 128 == 0)) {
    CUdeviceptr dH = resident_resolve_input(h_ptr, szH, 0, 0);
    CUdeviceptr dQ = resident_resolve_output(q_ptr, (size_t)(M * Nq) * sizeof(float), 0);
    CUdeviceptr dK = resident_resolve_output(k_ptr, (size_t)(M * Nk) * sizeof(float), 0);
    CUdeviceptr dV = resident_resolve_output(v_ptr, (size_t)(M * Nv) * sizeof(float), 0);
    if (M <= 8) {
      CUdeviceptr dWq = 0, dSq = 0, dWk = 0, dSk = 0, dWv = 0, dSv = 0;
      get_or_pack_fp8_nk(wq_ptr, sq_ptr, K, Nq, Kb, Nq / 128, &dWq, &dSq);
      get_or_pack_fp8_nk(wk_ptr, sk_ptr, K, Nk, Kb, Nk / 128, &dWk, &dSk);
      get_or_pack_fp8_nk(wv_ptr, sv_ptr, K, Nv, Kb, Nv / 128, &dWv, &dSv);
      void *p[18] = {&dH, &p_lda, &dWq, &dSq, &dWk, &dSk, &dWv, &dSv,
                     &p_ldw, &p_lds, &dQ, &dK, &dV, &M, &Nq, &Nk, &Nv, &K};
      unsigned int gx = (unsigned int)((Nq + Nk + Nv + 7) / 8);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_fp8_qkv, gx, 1, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_qkv)", rc);
      g_cuda.stats.launch_count++;
      return;
    } else if (g_cuda.use_mma && M <= 64 && (Nq % 64 == 0) && (Nk % 64 == 0) && (Nv % 64 == 0)) {
      /* Vectorized 4x f32->fp8 + Pure cp.async 64x64 FP8 MMA with direct Q/K/V split epilogue (0 reduce_splitk!) */
      CUdeviceptr dW3 = 0, dS3 = 0;
      get_or_pack_fp8_concat3(wq_ptr, sq_ptr, Nq, wk_ptr, sk_ptr, Nk, wv_ptr, sv_ptr, Nv, K, &dW3, &dS3);
      CUdeviceptr dAq = cuda_get_or_quant_fp8_act(dH, M * K);
      int64_t Ntot = Nq + Nk + Nv;
      unsigned int gx64 = (unsigned int)((Ntot + 63) / 64), gy64 = (unsigned int)((M + 63) / 64);
      int split_k = 1, mode = 1, bz = 1;
      void *ps[17] = {&dAq, &p_lda, &dW3, &p_ldw, &dS3, &p_lds,
                      &dQ, &dK, &dV, &M, &Ntot, &Nq, &Nk, &K, &split_k, &mode, &bz};
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64n32_f32in, gx64, gy64, 1,
                                          128, 1, 1, 0, g_cuda.stream, ps, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_qkv_mma_v2)", rc);
      g_cuda.stats.launch_count += 2;
      return;
    } else if (g_cuda.use_mma) {
      CUdeviceptr dW3 = 0, dS3 = 0;
      get_or_pack_fp8_concat3(wq_ptr, sq_ptr, Nq, wk_ptr, sk_ptr, Nk, wv_ptr, sv_ptr, Nv, K, &dW3, &dS3);
      if (g_cuda.d_fp8_act_scratch_cap < (size_t)(M * K) && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dAq = cuda_ensure_raw(&g_cuda.d_fp8_act_scratch, &g_cuda.d_fp8_act_scratch_cap, (size_t)(M * K));
      int64_t tot = M * K;
      float inv_sc = 1.0f, sc_a = 1.0f;
      void *pc[4] = {&dH, &dAq, &inv_sc, &tot};
      g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_fp8_e4m3, (unsigned int)((tot + 255) / 256), 1, 1, 256, 1, 1, 0, g_cuda.stream, pc, NULL);
      int64_t Ntot = Nq + Nk + Nv;
      unsigned int gx64 = (unsigned int)((Ntot + 63) / 64), gy64 = (unsigned int)((M + 63) / 64);
      int split_k = 1;
      size_t need_sk = (size_t)M * (size_t)Ntot * sizeof(float);
      if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
      int p_ue = 0;
      void *ps[13] = {&dAq, &p_lda, &sc_a, &dW3, &p_ldw, &dS3, &p_lds, &p_ue, &dSk, &M, &Ntot, &K, &split_k};
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64_splitk, gx64, gy64, 1,
                                          128, 1, 1, 0, g_cuda.stream, ps, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_qkv_mma)", rc);
      int mode = 1, bz = 1;
      void *pr[11] = {&dSk, &dQ, &dK, &dV, &M, &Ntot, &Nq, &Nk, &split_k, &mode, &bz};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_splitk, (unsigned int)((M * Ntot + 255) / 256), 1, 1,
                                 256, 1, 1, 0, g_cuda.stream, pr, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_fp8_qkv_red)", rc);
      g_cuda.stats.launch_count += 3;
      return;
    }
  }
  launch_fp8_b128_impl(H, Wq, Sq, Q, 1);
  launch_fp8_b128_impl(H, Wk, Sk, K_out, 1);
  launch_fp8_b128_impl(H, Wv, Sv, V_out, 1);
}

void _mlir_ciface_aether_cuda_rmsnorm_3d_f32(const MR3DF32 *X, const MR1DF32 *W,
                                             const MR3DF32 *Y, float eps) {
  int64_t M = X->sizes[0] * X->sizes[1], D = X->sizes[2];
  MR2DF32 x2 = {X->alloc, X->aligned, X->offset, {M, D}, {D, 1}};
  MR2DF32 y2 = {Y->alloc, Y->aligned, Y->offset, {M, D}, {D, 1}};
  _mlir_ciface_aether_cuda_rmsnorm_f32(&x2, W, &y2, eps);
}

static void launch_embed_impl(const void *idx_host, int64_t num_tok, int is_i64,
                              const MR2DF32 *Table, const MR2DF32 *Out) {
  cuda_ensure_init();
  int64_t V = Table->sizes[0], D = Table->sizes[1];
  size_t szI = (size_t)num_tok * (is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  size_t szT = (size_t)(V * D) * sizeof(float);
  size_t szO = (size_t)(num_tok * D) * sizeof(float);
  unsigned int gy = (unsigned int)((D + 255) / 256);

  if (g_cuda.step_active) {
    CUdeviceptr dI = resident_resolve_input(idx_host, szI, 0, 0);
    CUdeviceptr dT = resident_resolve_input(Table->aligned + Table->offset, szT, 1, 1);
    CUdeviceptr dO = resident_resolve_output(Out->aligned + Out->offset, szO, 0);
    void *p[7] = {&dI, &dT, &dO, &num_tok, &V, &D, &is_i64};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_embed, (unsigned int)num_tok, gy, 1,
                                        256, 1, 1, 0, g_cuda.stream, p, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(mlir_embed_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }
  CUdeviceptr dI = cuda_ensure_buf(0, szI);
  CUdeviceptr dT = cuda_get_cached_weight(Table->aligned + Table->offset, szT, 1);
  CUdeviceptr dO = cuda_ensure_buf(2, szO);
  g_cuda.cuMemcpyHtoD(dI, idx_host, szI);
  void *p[7] = {&dI, &dT, &dO, &num_tok, &V, &D, &is_i64};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_embed, (unsigned int)num_tok, gy, 1,
                                      256, 1, 1, 0, NULL, p, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(mlir_embed)", rc);
  g_cuda.cuCtxSynchronize();
  g_cuda.cuMemcpyDtoH(Out->aligned + Out->offset, dO, szO);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_embed_i32_f32(const MR1DI32 *Idx, const MR2DF32 *Table, const MR2DF32 *Out) {
  launch_embed_impl(Idx->aligned + Idx->offset, Idx->sizes[0], 0, Table, Out);
}

void _mlir_ciface_aether_cuda_embed_i64_f32(const MR1DI64 *Idx, const MR2DF32 *Table, const MR2DF32 *Out) {
  launch_embed_impl(Idx->aligned + Idx->offset, Idx->sizes[0], 1, Table, Out);
}

static void launch_neox_rope_impl(const MR3DF32 *X, const void *pos_host, int64_t pos_len, int is_i64,
                                  const MR3DF32 *Y, float rope_theta) {
  cuda_ensure_init();
  int64_t num_tok = X->sizes[0], n_heads = X->sizes[1], hd = X->sizes[2];
  int64_t x_st = X->strides[0], x_sh = X->strides[1];
  int64_t y_st = Y->strides[0], y_sh = Y->strides[1];
  size_t szX = (size_t)(num_tok * n_heads * hd) * sizeof(float);
  size_t szP = (size_t)pos_len * (is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  unsigned int bdim = (unsigned int)(hd / 2);

  if (g_cuda.step_active) {
    CUdeviceptr dX = resident_resolve_input(X->aligned + X->offset, szX, 0, 0);
    CUdeviceptr dP = resident_resolve_input(pos_host, szP, 0, 1);
    CUdeviceptr dY = resident_resolve_output(Y->aligned + Y->offset, szX, 0);
    void *p[12] = {&dX, &x_st, &x_sh, &dP, &dY, &y_st, &y_sh,
                   &num_tok, &n_heads, &hd, &rope_theta, &is_i64};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_neox_rope, (unsigned int)num_tok, (unsigned int)n_heads, 1,
                                        bdim, 1, 1, 0, g_cuda.stream, p, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(mlir_neox_rope_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }
  CUdeviceptr dX = cuda_ensure_buf(0, szX);
  CUdeviceptr dP = cuda_ensure_buf(1, szP);
  CUdeviceptr dY = cuda_ensure_buf(2, szX);
  g_cuda.cuMemcpyHtoD(dX, X->aligned + X->offset, szX);
  g_cuda.cuMemcpyHtoD(dP, pos_host, szP);
  void *p[12] = {&dX, &x_st, &x_sh, &dP, &dY, &y_st, &y_sh,
                 &num_tok, &n_heads, &hd, &rope_theta, &is_i64};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_mlir_neox_rope, (unsigned int)num_tok, (unsigned int)n_heads, 1,
                                      bdim, 1, 1, 0, NULL, p, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(mlir_neox_rope)", rc);
  g_cuda.cuCtxSynchronize();
  g_cuda.cuMemcpyDtoH(Y->aligned + Y->offset, dY, szX);
  g_cuda.stats.launch_count++;
}

void _mlir_ciface_aether_cuda_neox_rope_i32_f32(const MR3DF32 *X, const MR1DI32 *Pos,
                                                const MR3DF32 *Y, float rope_theta) {
  launch_neox_rope_impl(X, Pos->aligned + Pos->offset, Pos->sizes[0], 0, Y, rope_theta);
}

void _mlir_ciface_aether_cuda_neox_rope_i64_f32(const MR3DF32 *X, const MR1DI64 *Pos,
                                                const MR3DF32 *Y, float rope_theta) {
  launch_neox_rope_impl(X, Pos->aligned + Pos->offset, Pos->sizes[0], 1, Y, rope_theta);
}

void _mlir_ciface_aether_cuda_argmax_f32_i32(const MR2DF32 *X, const MR1DI32 *Out) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  int32_t *o_ptr = Out->aligned + Out->offset;
  int64_t M = X->sizes[0], V = X->sizes[1], ldx = X->strides[0];
  size_t szX = (size_t)(M * V) * sizeof(float);
  size_t szO = (size_t)M * sizeof(int32_t);
  if (g_cuda.step_active && ldx == V) {
    CUdeviceptr dX = resident_resolve_input(x_ptr, szX, 0, 0);
    CUdeviceptr dO = resident_resolve_output(o_ptr, szO, 0);
    void *p[5] = {&dX, &ldx, &dO, &M, &V};
    CUresult rc = g_cuda.cuLaunchKernel(
        g_cuda.fn_argmax_f32_i32, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(argmax_f32_i32)", rc);
    g_cuda.stats.launch_count++;
    return;
  }
  for (int64_t m = 0; m < M; ++m) {
    const float *row = x_ptr + m * ldx;
    int32_t best = 0;
    float bv = row[0];
    for (int64_t v = 1; v < V; ++v) {
      if (row[v] > bv) { bv = row[v]; best = (int32_t)v; }
    }
    o_ptr[m] = best;
  }
}
