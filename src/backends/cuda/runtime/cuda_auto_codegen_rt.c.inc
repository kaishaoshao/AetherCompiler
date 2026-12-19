/* ============================================================================
 * Generic Auto-Codegen GPU Kernel Dispatcher (`--aether-gpu-auto-codegen`)
 *   Launches ANY MLIR-generated `aether_auto_kernel_<kid>` PTX 8.5 kernel
 *   directly from the loaded CUmodule, sharing GPU-resident memory & Graphs!
 * ============================================================================ */
void _mlir_ciface_aether_cuda_launch_auto_kernel(
    int32_t kid, int64_t total_elems, int32_t n_in, int32_t n_out,
    int32_t rank, int32_t n_meta,
    const MR1DI64 *ptrs_mr, const MR1DI64 *meta_mr) {
    cuda_ensure_init();
  if (total_elems <= 0 || kid < 0 || kid >= 256) return;
  if (n_in + n_out > 16 || n_meta > 64) cuda_die("auto_kernel arity overflow", -1);

  CUfunction fn = g_cuda.auto_fns[kid];
  if (!fn) {
    char kname[64];
    snprintf(kname, sizeof(kname), "aether_auto_kernel_%d", kid);
    CUresult r = g_cuda.cuModuleGetFunction(&fn, g_cuda.mod, kname);
    if (r != 0 || !fn) cuda_die("cuModuleGetFunction(aether_auto_kernel)", r);
    g_cuda.auto_fns[kid] = fn;
  }

  const int64_t *ptrs = ptrs_mr->aligned + ptrs_mr->offset;
  const int64_t *meta = meta_mr->aligned + meta_mr->offset;
  int32_t n_bufs = n_in + n_out;
  int32_t n_scalars = n_meta - n_bufs;

  CUdeviceptr d_bufs[16];
  int64_t scalars[64];
  void *kparams[80];
  int p_idx = 0;

  if (g_cuda.step_active) {
    for (int32_t i = 0; i < n_in; ++i) {
      d_bufs[i] = resident_resolve_input((const void *)(uintptr_t)ptrs[i], (size_t)meta[i], 0, 0);
      kparams[p_idx++] = &d_bufs[i];
    }
    for (int32_t i = 0; i < n_out; ++i) {
      d_bufs[n_in + i] = resident_resolve_output((void *)(uintptr_t)ptrs[n_in + i], (size_t)meta[n_in + i], 0);
      kparams[p_idx++] = &d_bufs[n_in + i];
    }
    for (int32_t s = 0; s < n_scalars; ++s) {
      scalars[s] = meta[n_bufs + s];
      kparams[p_idx++] = &scalars[s];
    }
    int is_red = (rank & 0x100) != 0;
    unsigned int bdx = is_red ? 32U : 256U;
    unsigned int gx = is_red ? (unsigned int)total_elems : (unsigned int)((total_elems + 255) / 256);
    CUresult rc = g_cuda.cuLaunchKernel(fn, gx, 1, 1, bdx, 1, 1, 0, g_cuda.stream, kparams, NULL);
    if (rc != 0) cuda_die("cuLaunchKernel(auto_kernel_res)", rc);
    g_cuda.stats.launch_count++;
    return;
  }

  /* Standalone (non-resident) fallback: HtoD inputs -> launch -> DtoH outputs */
  for (int32_t i = 0; i < n_in; ++i) {
    d_bufs[i] = 0;
    size_t sz = (size_t)meta[i];
    g_cuda.cuMemAlloc(&d_bufs[i], sz > 0 ? sz : 4);
    if (sz > 0) g_cuda.cuMemcpyHtoD(d_bufs[i], (const void *)(uintptr_t)ptrs[i], sz);
    kparams[p_idx++] = &d_bufs[i];
  }
  for (int32_t i = 0; i < n_out; ++i) {
    d_bufs[n_in + i] = 0;
    size_t sz = (size_t)meta[n_in + i];
    g_cuda.cuMemAlloc(&d_bufs[n_in + i], sz > 0 ? sz : 4);
    kparams[p_idx++] = &d_bufs[n_in + i];
  }
  for (int32_t s = 0; s < n_scalars; ++s) {
    scalars[s] = meta[n_bufs + s];
    kparams[p_idx++] = &scalars[s];
  }
  int is_red = (rank & 0x100) != 0;
  unsigned int bdx = is_red ? 32U : 256U;
  unsigned int gx = is_red ? (unsigned int)total_elems : (unsigned int)((total_elems + 255) / 256);
  CUresult rc = g_cuda.cuLaunchKernel(fn, gx, 1, 1, bdx, 1, 1, 0, g_cuda.stream, kparams, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(auto_kernel)", rc);
  g_cuda.cuCtxSynchronize();
  for (int32_t i = 0; i < n_out; ++i) {
    size_t sz = (size_t)meta[n_in + i];
    if (sz > 0) g_cuda.cuMemcpyDtoH((void *)(uintptr_t)ptrs[n_in + i], d_bufs[n_in + i], sz);
  }
  for (int32_t i = 0; i < n_bufs; ++i) g_cuda.cuMemFree(d_bufs[i]);
  g_cuda.stats.launch_count++;
}
