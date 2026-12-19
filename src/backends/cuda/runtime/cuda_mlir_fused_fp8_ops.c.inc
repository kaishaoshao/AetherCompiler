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


static void launch_fused_qk_norm_rope_kv_write(
    const MR3DF32 *Q_in, const MR1DF32 *Wq,
    const MR3DF32 *K_in, const MR1DF32 *Wk,
    const MR3DF32 *V_in,
    const void *pos_host, int64_t pos_len, int is_i64,
    const MR4DF32 *K_cache, const MR4DF32 *V_cache,
    const MR1DI32 *slot_map, const MR3DF32 *Q_out,
    float eps, float rope_theta) {
  cuda_ensure_init();
  int num_tok = (int)Q_in->sizes[0], n_q = (int)Q_in->sizes[1], hd = (int)Q_in->sizes[2];
  int n_kv = (int)K_in->sizes[1], bs = (int)K_cache->sizes[1];
  int64_t q_st = Q_in->strides[0], q_sh = Q_in->strides[1];
  int64_t k_st = K_in->strides[0], k_sh = K_in->strides[1];
  int64_t v_st = V_in->strides[0], v_sh = V_in->strides[1];
  int64_t qo_st = Q_out->strides[0], qo_sh = Q_out->strides[1];
  int64_t kc_sb = K_cache->strides[0], kc_so = K_cache->strides[1], kc_sh = K_cache->strides[2];
  int64_t vc_sb = V_cache->strides[0], vc_so = V_cache->strides[1], vc_sh = V_cache->strides[2];
  size_t szQ = (size_t)(Q_in->sizes[0] * Q_in->sizes[1] * Q_in->sizes[2]) * sizeof(float);
  size_t szK = (size_t)(K_in->sizes[0] * K_in->sizes[1] * K_in->sizes[2]) * sizeof(float);
  size_t szW = (size_t)hd * sizeof(float);
  size_t szP = (size_t)pos_len * (is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  size_t szS = (size_t)slot_map->sizes[0] * sizeof(int32_t);
  size_t szC = (size_t)(K_cache->sizes[0] * K_cache->sizes[1] * K_cache->sizes[2] * K_cache->sizes[3]) * sizeof(float);
  int kv_bf16 = (g_cuda.keep_kv_resident && g_cuda.use_kv_bf16) ? 1 : 0;
  unsigned int bdim = (unsigned int)(hd / 2);

  if (g_cuda.step_active) {
    CUdeviceptr dQi = resident_resolve_input(Q_in->aligned + Q_in->offset, szQ, 0, 0);
    CUdeviceptr dWq = resident_resolve_input(Wq->aligned + Wq->offset, szW, 1, 1);
    CUdeviceptr dKi = resident_resolve_input(K_in->aligned + K_in->offset, szK, 0, 2);
    CUdeviceptr dWk = resident_resolve_input(Wk->aligned + Wk->offset, szW, 1, 3);
    CUdeviceptr dVi = resident_resolve_input(V_in->aligned + V_in->offset, szK, 0, 4);
    CUdeviceptr dPos = resident_resolve_input(pos_host, szP, 0, 5);
    CUdeviceptr dKc = resident_resolve_input(K_cache->aligned + K_cache->offset, szC, 0, 6);
    CUdeviceptr dVc = resident_resolve_input(V_cache->aligned + V_cache->offset, szC, 0, 7);
    CUdeviceptr dSm = resident_resolve_input(slot_map->aligned + slot_map->offset, szS, 0, 8);
    CUdeviceptr dQo = resident_resolve_output(Q_out->aligned + Q_out->offset, szQ, 0);
    mark_step_input_mutated(K_cache->aligned + K_cache->offset, szC);
    mark_step_input_mutated(V_cache->aligned + V_cache->offset, szC);
    void *p[33] = {&dQi, &q_st, &q_sh, &dWq, &dKi, &k_st, &k_sh, &dWk,
                   &dVi, &v_st, &v_sh, &dPos, &is_i64,
                   &dKc, &kc_sb, &kc_so, &kc_sh, &dVc, &vc_sb, &vc_so, &vc_sh,
                   &dSm, &dQo, &qo_st, &qo_sh,
                   &num_tok, &n_q, &n_kv, &bs, &hd, &eps, &rope_theta, &kv_bf16};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_fused_qk_norm_rope_kv_write,
                                        (unsigned int)num_tok, (unsigned int)(n_q + n_kv), 1,
                                        bdim, 1, 1, 0, g_cuda.stream, p, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fused_qk_norm_rope_kv_write)", rc);
    g_cuda.stats.launch_count++;
    return;
  }
  /* Non-resident fallback */
  float *tmpQn = (float *)malloc(szQ);
  float *tmpKn = (float *)malloc(szK);
  float *tmpKr = (float *)malloc(szK);
  MR3DF32 mQn = {tmpQn, tmpQn, 0, {num_tok, n_q, hd}, {n_q * hd, hd, 1}};
  MR3DF32 mKn = {tmpKn, tmpKn, 0, {num_tok, n_kv, hd}, {n_kv * hd, hd, 1}};
  MR3DF32 mKr = {tmpKr, tmpKr, 0, {num_tok, n_kv, hd}, {n_kv * hd, hd, 1}};
  _mlir_ciface_aether_cuda_rmsnorm_3d_f32(Q_in, Wq, &mQn, eps);
  _mlir_ciface_aether_cuda_rmsnorm_3d_f32(K_in, Wk, &mKn, eps);
  launch_neox_rope_impl(&mQn, pos_host, pos_len, is_i64, Q_out, rope_theta);
  launch_neox_rope_impl(&mKn, pos_host, pos_len, is_i64, &mKr, rope_theta);
  _mlir_ciface_aether_cuda_paged_kv_write_f32(&mKr, V_in, K_cache, V_cache, slot_map);
  free(tmpQn); free(tmpKn); free(tmpKr);
}

void _mlir_ciface_aether_cuda_fused_qk_norm_rope_kv_write_i32(
    const MR3DF32 *Q_in, const MR1DF32 *Wq, const MR3DF32 *K_in, const MR1DF32 *Wk,
    const MR3DF32 *V_in, const MR1DI32 *Pos, const MR4DF32 *K_cache, const MR4DF32 *V_cache,
    const MR1DI32 *slot_map, const MR3DF32 *Q_out, float eps, float rope_theta) {
  launch_fused_qk_norm_rope_kv_write(Q_in, Wq, K_in, Wk, V_in, Pos->aligned + Pos->offset,
                                     Pos->sizes[0], 0, K_cache, V_cache, slot_map, Q_out, eps, rope_theta);
}

void _mlir_ciface_aether_cuda_fused_qk_norm_rope_kv_write_i64(
    const MR3DF32 *Q_in, const MR1DF32 *Wq, const MR3DF32 *K_in, const MR1DF32 *Wk,
    const MR3DF32 *V_in, const MR1DI64 *Pos, const MR4DF32 *K_cache, const MR4DF32 *V_cache,
    const MR1DI32 *slot_map, const MR3DF32 *Q_out, float eps, float rope_theta) {
  launch_fused_qk_norm_rope_kv_write(Q_in, Wq, K_in, Wk, V_in, Pos->aligned + Pos->offset,
                                     Pos->sizes[0], 1, K_cache, V_cache, slot_map, Q_out, eps, rope_theta);
}


/* ============================================================================
 * Wave 5: Fused FP8 Block-128 Matmul + Split-K Reduce + Residual Add + RMSNorm
 *   Eliminates 56 separate reduce_splitk launches and 56 intermediate D-width
 *   buffer round-trips across 28L decode steps (B=64)!
 * ============================================================================ */
void _mlir_ciface_aether_cuda_matmul_fp8_b128_add_rmsnorm_f32(
    const MR2DF32 *A, const MR2DI8 *QW, const MR2DF32 *Sc,
    const MR2DF32 *Res, const MR1DF32 *NormW,
    const MR2DF32 *SumOut, const MR2DF32 *NormOut, float eps) {
  cuda_ensure_init();
  const float *a_ptr = A->aligned + A->offset;
  const uint8_t *q_ptr = (const uint8_t *)(QW->aligned + QW->offset);
  const float *s_ptr = Sc->aligned + Sc->offset;
  const float *r_ptr = Res->aligned + Res->offset;
  const float *w_ptr = NormW->aligned + NormW->offset;
  float *sum_ptr = SumOut->aligned + SumOut->offset;
  float *norm_ptr = NormOut->aligned + NormOut->offset;

  int64_t M = A->sizes[0], K = A->sizes[1], N = QW->sizes[1];
  int64_t Kb = Sc->sizes[0], Nb = Sc->sizes[1];
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szN = (size_t)(M * N) * sizeof(float);
  size_t szW = (size_t)N * sizeof(float);

  int use_fast = (g_cuda.step_active &&
                  A->strides[0] == K && QW->strides[0] == N && Sc->strides[0] == Nb &&
                  Res->strides[0] == N && SumOut->strides[0] == N && NormOut->strides[0] == N &&
                  (K % 128 == 0) && (N % 128 == 0) && (M <= 8 || (g_cuda.use_mma && M <= 64)));
  if (use_fast) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, szA, 0, 0);
    CUdeviceptr dWnk = 0, dSnk = 0;
    get_or_pack_fp8_nk(q_ptr, s_ptr, K, N, Kb, Nb, &dWnk, &dSnk);
    CUdeviceptr dRes = resident_resolve_input(r_ptr, szN, 0, 0);
    CUdeviceptr dW = resident_resolve_input(w_ptr, szW, 1, 0);
    CUdeviceptr dSum = resident_resolve_output(sum_ptr, szN, 0);
    CUdeviceptr dNorm = resident_resolve_output(norm_ptr, szN, 0);
    int64_t p_lda = K, p_ldw = K, p_lds = Kb, p_ldc = N;
    int p_ue = 0, beta_zero = 1;

    if (M <= 8) {
      if (g_cuda.d_splitk_scratch_cap < szN && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dC = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, szN);
      void *p[13] = {&dA, &p_lda, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dC, &p_ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 7) / 8);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_fp8_b128, gx, 1, 1, 32, 8, 1, 0, g_cuda.stream, p, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_mm_add_rms_gemv)", rc);
      CUdeviceptr dNormFp8 = 0;
      void *pa[9] = {&dRes, &dC, &dW, &dSum, &dNorm, &dNormFp8, &M, &N, &eps};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_out_f32_fp8, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, pa, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(fused_mm_add_rms_ep)", rc);
      g_cuda.stats.launch_count += 2;
      return;
    }

    /* M > 8 && M <= 64: Pure cp.async FP8 MMA (Split-K) + Fused Reduce-Add-RMSNorm-FP8! */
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
    size_t need_sk = (size_t)split_k * szN;
    if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
    CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
    CUdeviceptr dNull = 0;
    int64_t n0 = N, n1 = 0;
    int mode = 0;
    void *ps[17] = {&dAq, &p_lda, &dWnk, &p_ldw, &dSnk, &p_lds,
                    &dSk, &dNull, &dNull, &M, &N, &n0, &n1, &K, &split_k, &mode, &beta_zero};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64n32_f32in, gx64, gy64, (unsigned int)split_k,
                                        128, 1, 1, 0, g_cuda.stream, ps, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fused_mm_add_rms_mma)", rc);
    CUdeviceptr dNormFp8 = cuda_alloc_fp8_next((size_t)(M * N), dNorm, M * N);
    void *pr[10] = {&dSk, &dRes, &dW, &dSum, &dNorm, &dNormFp8, &M, &N, &split_k, &eps};
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_splitk_add_rmsnorm_out_f32_fp8,
                               (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, pr, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(fused_reduce_add_rmsnorm)", rc);
    g_cuda.stats.launch_count += 2;
    return;
  }

  /* General fallback (non-resident or M > 64) */
  float *tmpC = (float *)calloc((size_t)(M * N), sizeof(float));
  MR2DF32 mC = {tmpC, tmpC, 0, {M, N}, {N, 1}};
  launch_fp8_b128_impl(A, QW, Sc, &mC, 1);
  _mlir_ciface_aether_cuda_add_rmsnorm_f32(Res, &mC, NormW, SumOut, NormOut, eps);
  free(tmpC);
}


/* ============================================================================
 * Wave 6: Fused LM-Head Matmul + Argmax (Zero 38.9 MB Logits Round-Trip!)
 *   - M > 4 && use_lmhead_bf16 && N >= 8192: runs 3-stage BF16 MMA + in-block
 *     argmax directly into tiny 607 KB block buffer, followed by 2 us L2 reduce!
 *   - M <= 4: runs BF16 GEMV into GPU scratch + argmax (zero regression on B=1!).
 * ============================================================================ */
void _mlir_ciface_aether_cuda_matmul_argmax_f32_i32(
    const MR2DF32 *A, const MR2DF32 *B, const MR1DI32 *Out) {
  cuda_ensure_init();
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  int32_t *o_ptr = Out->aligned + Out->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = B->sizes[1];
  int64_t lda = A->strides[0], ldb = B->strides[0];
  size_t szA = (size_t)(M * K) * sizeof(float);
  size_t szO = (size_t)M * sizeof(int32_t);

  if (g_cuda.step_active && g_cuda.use_lmhead_bf16 && N >= 8192 && lda == K && ldb == N) {
    CUdeviceptr dA = resident_resolve_input(a_ptr, szA, 0, 0);
    CUdeviceptr dOut = resident_resolve_output(o_ptr, szO, 0);
    CUdeviceptr dW_bf16 = get_or_pack_bf16_nk(b_ptr, K, N);
    int64_t p_lda = K, ldw = K;

    if (M > 4 && M <= 64) {
      size_t szA_bf16 = (size_t)(M * K) * sizeof(uint16_t);
      CUdeviceptr dA_bf16 = cuda_ensure_buf(1, szA_bf16);
      int64_t total_a = M * K;
      void *cp[3] = {&dA, &dA_bf16, &total_a};
      unsigned int cgx = (unsigned int)((total_a + 255) / 256);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_bf16, cgx, 1, 1, 256, 1, 1, 0, g_cuda.stream, cp, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(lmhead_am_f32_to_bf16)", rc);

      unsigned int mgx = (unsigned int)((N + 127) / 128);
      unsigned int mgy = (unsigned int)((M + 63) / 64);
      int64_t nblocks = (int64_t)mgx;
      size_t szVal = ((size_t)M * (size_t)nblocks * sizeof(float) + 255) & ~(size_t)255;
      size_t szIdx = (size_t)M * (size_t)nblocks * sizeof(int32_t);
      size_t need = szVal + szIdx;
      if (g_cuda.d_splitk_scratch_cap < need && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dScratch = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need);
      CUdeviceptr dBlkVal = dScratch;
      CUdeviceptr dBlkIdx = dScratch + szVal;

      void *mp[9] = {&dA_bf16, &p_lda, &dW_bf16, &ldw, &dBlkVal, &dBlkIdx, &M, &N, &K};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_bf16_mma_m64_argmax, mgx, mgy, 1, 256, 1, 1, 0, g_cuda.stream, mp, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(lmhead_bf16_mma_argmax)", rc);

      void *rp[5] = {&dBlkVal, &dBlkIdx, &dOut, &M, &nblocks};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_argmax_f32_i32, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, rp, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(lmhead_reduce_argmax)", rc);
      g_cuda.stats.launch_count += 3;
      return;
    } else if (M <= 4) {
      size_t szC = (size_t)(M * N) * sizeof(float);
      if (g_cuda.d_splitk_scratch_cap < szC && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dC = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, szC);
      int64_t p_ldc = N;
      int beta_zero = 1;
      void *bp[10] = {&dA, &p_lda, &dW_bf16, &ldw, &dC, &p_ldc, &M, &N, &K, &beta_zero};
      unsigned int gx = (unsigned int)((N + 7) / 8);
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemv_f32_bf16, gx, 1, 1, 32, 8, 1, 0, g_cuda.stream, bp, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(lmhead_am_bf16_gemv)", rc);
      void *ap[5] = {&dC, &p_ldc, &dOut, &M, &N};
      rc = g_cuda.cuLaunchKernel(g_cuda.fn_argmax_f32_i32, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, ap, NULL);
      if (rc != 0) cuda_die("cuLaunchKernel(lmhead_am_argmax)", rc);
      g_cuda.stats.launch_count += 2;
      return;
    }
  }

  /* General fallback (non-resident, small N, or M > 64) */
  float *tmpC = (float *)calloc((size_t)(M * N), sizeof(float));
  MR2DF32 mC = {tmpC, tmpC, 0, {M, N}, {N, 1}};
  launch_gemm_f32_impl(A, B, &mC, 1);
  _mlir_ciface_aether_cuda_argmax_f32_i32(&mC, Out);
  free(tmpC);
}

/* ============================================================================
 * Sparse 3D MoE FP8 E4M3 Block-128 Tensor Core Packer & Launcher (#49)
 * ============================================================================ */
static uint8_t host_f32_to_fp8_e4m3(float x) {
  if (x > 448.0f) x = 448.0f;
  if (x < -448.0f) x = -448.0f;
  uint32_t bits;
  memcpy(&bits, &x, 4);
  uint32_t sign = (bits >> 24) & 0x80U;
  int32_t exp = (int32_t)((bits >> 23) & 0xFFU) - 127 + 7;
  uint32_t mant = bits & 0x7FFFFFU;
  if (exp >= 15) return (uint8_t)(sign | 0x7EU);
  if (exp <= 0) {
    if (exp < -3) return (uint8_t)sign;
    uint32_t m = (mant | 0x800000U) >> (uint32_t)(1 - exp + 20);
    return (uint8_t)(sign | (m & 0x7U));
  }
  uint32_t qm = (mant + 0x80000U) >> 20;
  if (qm >= 8U) { qm = 0; exp++; }
  if (exp >= 15) return (uint8_t)(sign | 0x7EU);
  return (uint8_t)(sign | ((uint32_t)exp << 3) | (qm & 0x7U));
}

typedef struct {
  const float *host_ptr;
  int64_t E, K, N;
  CUdeviceptr dW_fp8;
  CUdeviceptr dS_w;
} Fp8MoePackEntry;

static Fp8MoePackEntry g_fp8_moe_packed[32];
static int g_fp8_moe_packed_count = 0;

static void get_or_pack_fp8_moe_b128(
    const float *w_ekn, int64_t E, int64_t K, int64_t N,
    CUdeviceptr *out_dW, CUdeviceptr *out_dS) {
  for (int i = 0; i < g_fp8_moe_packed_count; ++i) {
    if (g_fp8_moe_packed[i].host_ptr == w_ekn &&
        g_fp8_moe_packed[i].E == E && g_fp8_moe_packed[i].K == K &&
        g_fp8_moe_packed[i].N == N) {
      *out_dW = g_fp8_moe_packed[i].dW_fp8;
      *out_dS = g_fp8_moe_packed[i].dS_w;
      return;
    }
  }
  int64_t num_n128 = (N + 127) >> 7;
  int64_t num_k128 = (K + 127) >> 7;
  size_t w_elems = (size_t)E * (size_t)N * (size_t)K;
  size_t s_elems = (size_t)E * (size_t)num_n128 * (size_t)num_k128;
  uint8_t *hw = (uint8_t *)malloc(w_elems);
  float *hs = (float *)malloc(s_elems * sizeof(float));
  if (!hw || !hs) cuda_die("malloc(fp8_moe_pack)", -1);

  for (int64_t e = 0; e < E; ++e) {
    const float *we = w_ekn + e * K * N;
    uint8_t *qe = hw + e * N * K;
    float *se = hs + e * num_n128 * num_k128;
    for (int64_t nb = 0; nb < num_n128; ++nb) {
      int64_t n0 = nb * 128, n1 = (n0 + 128 < N) ? (n0 + 128) : N;
      for (int64_t kb = 0; kb < num_k128; ++kb) {
        int64_t k0 = kb * 128, k1 = (k0 + 128 < K) ? (k0 + 128) : K;
        float amax = 0.0f;
        for (int64_t k = k0; k < k1; ++k) {
          for (int64_t n = n0; n < n1; ++n) {
            float av = fabsf(we[k * N + n]);
            if (av > amax) amax = av;
          }
        }
        float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        float inv = 1.0f / sc;
        se[nb * num_k128 + kb] = sc;
        for (int64_t n = n0; n < n1; ++n) {
          for (int64_t k = k0; k < k1; ++k) {
            qe[n * K + k] = host_f32_to_fp8_e4m3(we[k * N + n] * inv);
          }
        }
      }
    }
  }
  CUdeviceptr dW = 0, dS = 0;
  g_cuda.cuMemAlloc(&dW, w_elems);
  g_cuda.cuMemAlloc(&dS, s_elems * sizeof(float));
  g_cuda.cuMemcpyHtoD(dW, hw, w_elems);
  g_cuda.cuMemcpyHtoD(dS, hs, s_elems * sizeof(float));
  free(hw);
  free(hs);
  int slot = g_fp8_moe_packed_count < 32 ? g_fp8_moe_packed_count++ : 31;
  g_fp8_moe_packed[slot] = (Fp8MoePackEntry){w_ekn, E, K, N, dW, dS};
  *out_dW = dW;
  *out_dS = dS;
}

static CUresult launch_grouped_fp8_e4m3_b128(
    CUdeviceptr dX, int64_t M, int64_t ldx,
    const float *w_ptr, int64_t E, int64_t K, int64_t N,
    CUdeviceptr dOff, int is_i64, CUdeviceptr dY, int64_t ldy) {
  CUdeviceptr dW_fp8 = 0, dS_w = 0;
  get_or_pack_fp8_moe_b128(w_ptr, E, K, N, &dW_fp8, &dS_w);
  CUdeviceptr dAq = cuda_get_or_quant_fp8_act(dX, M * K);
  float scale_A = 1.0f;
  unsigned int gx = (unsigned int)((N + 31) / 32);
  unsigned int gy = (unsigned int)E;
  void *p[12] = {&dAq, &ldx, &scale_A, &dW_fp8, &dS_w, &dOff, &is_i64, &dY, &ldy, &E, &K, &N};
  return g_cuda.cuLaunchKernel(g_cuda.fn_grouped_fp8_e4m3_mma_b128, gx, gy, 1, 128, 1, 1, 0, g_cuda.stream, p, NULL);
}
