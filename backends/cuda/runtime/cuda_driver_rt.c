//===----------------------------------------------------------------------===//
// AetherCompiler NVIDIA CUDA Driver Runtime v2 (`dlopen("libcuda.so.1")`)
//
// 零 `libcudart` 编译期依赖 + 零外部 MLIR `.so` 依赖（自带 `memrefCopy`）：
//   - 运行时加载嵌入式 LLVM-19 NVPTX64 PTX 8.5 -> 驱动原生 JIT 为 sm_120 SASS
//   - 内容指纹常驻 GPU 权重缓存（`AETHER_CUDA_WEIGHT_CACHE=1` 默认开启，稳态推理 0 权重 HtoD）
//   - 运行时 Tensor Core 开关（`AETHER_CUDA_MMA=1` 启用 `mma.sync.aligned.m16n8k8` TF32 Tensor Core）
//   - 全算子 GPU 化：GEMM / FP8-B128 / RMSNorm / SiLU / SwiGLU / Softmax / FlashAttention
//===----------------------------------------------------------------------===//

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aether_embedded_ptx.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, CUstream, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

#define AETHER_WCACHE_SLOTS 64

typedef struct {
  const void *host_ptr;
  size_t bytes;
  uint64_t fp_head;
  uint64_t fp_mid;
  uint64_t fp_tail;
  CUdeviceptr dptr;
} AetherWeightCacheEntry;

typedef struct {
  int initialized;
  int use_mma;
  int cache_weights;
  void *libcuda;
  CUdevice dev;
  CUcontext ctx;
  CUmodule mod;
  CUfunction fn_gemm_f32;
  CUfunction fn_gemm_tf32_mma;
  CUfunction fn_fp8_b128;
  CUfunction fn_rmsnorm;
  CUfunction fn_silu;
  CUfunction fn_swiglu;
  CUfunction fn_softmax;
  CUfunction fn_flash_attn;

  fn_cuInit cuInit;
  fn_cuDeviceGet cuDeviceGet;
  fn_cuDeviceGetName cuDeviceGetName;
  fn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
  fn_cuCtxSetCurrent cuCtxSetCurrent;
  fn_cuModuleLoadData cuModuleLoadData;
  fn_cuModuleGetFunction cuModuleGetFunction;
  fn_cuMemAlloc cuMemAlloc;
  fn_cuMemFree cuMemFree;
  fn_cuMemcpyHtoD cuMemcpyHtoD;
  fn_cuMemcpyDtoH cuMemcpyDtoH;
  fn_cuLaunchKernel cuLaunchKernel;
  fn_cuCtxSynchronize cuCtxSynchronize;

  CUdeviceptr bufs[6];
  size_t buf_caps[6];

  AetherWeightCacheEntry wcache[AETHER_WCACHE_SLOTS];
  int wcache_next;
  uint64_t wcache_hits;
  uint64_t wcache_misses;
  uint64_t launch_count;
} AetherCudaState;

static AetherCudaState g_cuda;

static void cuda_die(const char *where, CUresult rc) {
  fprintf(stderr, "[AetherCUDA] FATAL %s failed (CUresult=%d)\n", where, rc);
  abort();
}

static void *must_load_sym(void *h, const char *name) {
  void *p = dlsym(h, name);
  if (!p) {
    fprintf(stderr, "[AetherCUDA] FATAL missing symbol '%s' in libcuda.so.1\n", name);
    abort();
  }
  return p;
}

static CUfunction must_get_fn(const char *name) {
  CUfunction fn = NULL;
  CUresult rc = g_cuda.cuModuleGetFunction(&fn, g_cuda.mod, name);
  if (rc != 0) cuda_die(name, rc);
  return fn;
}

static void cuda_ensure_init(void) {
  if (g_cuda.initialized) {
    g_cuda.cuCtxSetCurrent(g_cuda.ctx);
    return;
  }
  g_cuda.libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!g_cuda.libcuda) g_cuda.libcuda = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
  if (!g_cuda.libcuda) {
    fprintf(stderr, "[AetherCUDA] FATAL cannot dlopen libcuda.so.1 (%s)\n", dlerror());
    abort();
  }
  g_cuda.cuInit = (fn_cuInit)must_load_sym(g_cuda.libcuda, "cuInit");
  g_cuda.cuDeviceGet = (fn_cuDeviceGet)must_load_sym(g_cuda.libcuda, "cuDeviceGet");
  g_cuda.cuDeviceGetName = (fn_cuDeviceGetName)must_load_sym(g_cuda.libcuda, "cuDeviceGetName");
  g_cuda.cuDevicePrimaryCtxRetain = (fn_cuDevicePrimaryCtxRetain)must_load_sym(g_cuda.libcuda, "cuDevicePrimaryCtxRetain");
  g_cuda.cuCtxSetCurrent = (fn_cuCtxSetCurrent)must_load_sym(g_cuda.libcuda, "cuCtxSetCurrent");
  g_cuda.cuModuleLoadData = (fn_cuModuleLoadData)must_load_sym(g_cuda.libcuda, "cuModuleLoadData");
  g_cuda.cuModuleGetFunction = (fn_cuModuleGetFunction)must_load_sym(g_cuda.libcuda, "cuModuleGetFunction");
  g_cuda.cuMemAlloc = (fn_cuMemAlloc)must_load_sym(g_cuda.libcuda, "cuMemAlloc_v2");
  g_cuda.cuMemFree = (fn_cuMemFree)must_load_sym(g_cuda.libcuda, "cuMemFree_v2");
  g_cuda.cuMemcpyHtoD = (fn_cuMemcpyHtoD)must_load_sym(g_cuda.libcuda, "cuMemcpyHtoD_v2");
  g_cuda.cuMemcpyDtoH = (fn_cuMemcpyDtoH)must_load_sym(g_cuda.libcuda, "cuMemcpyDtoH_v2");
  g_cuda.cuLaunchKernel = (fn_cuLaunchKernel)must_load_sym(g_cuda.libcuda, "cuLaunchKernel");
  g_cuda.cuCtxSynchronize = (fn_cuCtxSynchronize)must_load_sym(g_cuda.libcuda, "cuCtxSynchronize");

  CUresult rc;
  if ((rc = g_cuda.cuInit(0)) != 0) cuda_die("cuInit", rc);
  if ((rc = g_cuda.cuDeviceGet(&g_cuda.dev, 0)) != 0) cuda_die("cuDeviceGet", rc);
  if ((rc = g_cuda.cuDevicePrimaryCtxRetain(&g_cuda.ctx, g_cuda.dev)) != 0) cuda_die("cuDevicePrimaryCtxRetain", rc);
  if ((rc = g_cuda.cuCtxSetCurrent(g_cuda.ctx)) != 0) cuda_die("cuCtxSetCurrent", rc);
  if ((rc = g_cuda.cuModuleLoadData(&g_cuda.mod, g_aether_cuda_ptx)) != 0) cuda_die("cuModuleLoadData(PTX)", rc);

  g_cuda.fn_gemm_f32 = must_get_fn("aether_ptx_gemm_f32");
  g_cuda.fn_gemm_tf32_mma = must_get_fn("aether_ptx_gemm_tf32_mma");
  g_cuda.fn_fp8_b128 = must_get_fn("aether_ptx_fp8_e4m3_gemm_b128");
  g_cuda.fn_rmsnorm = must_get_fn("aether_ptx_rmsnorm_f32");
  g_cuda.fn_silu = must_get_fn("aether_ptx_silu_f32");
  g_cuda.fn_swiglu = must_get_fn("aether_ptx_swiglu_f32");
  g_cuda.fn_softmax = must_get_fn("aether_ptx_softmax_f32");
  g_cuda.fn_flash_attn = must_get_fn("aether_ptx_flash_attention_f32");

  const char *mma_env = getenv("AETHER_CUDA_MMA");
  g_cuda.use_mma = (mma_env && mma_env[0] == '1') ? 1 : 0;
  const char *wc_env = getenv("AETHER_CUDA_WEIGHT_CACHE");
  g_cuda.cache_weights = (wc_env && wc_env[0] == '0') ? 0 : 1;

  if (getenv("AETHER_CUDA_DEBUG")) {
    char name[128] = {0};
    g_cuda.cuDeviceGetName(name, sizeof(name), g_cuda.dev);
    fprintf(stderr, "[AetherCUDA v2] GPU: %s (PTX 8.5 JIT ready | MMA=%d | WeightCache=%d)\n",
            name, g_cuda.use_mma, g_cuda.cache_weights);
  }
  g_cuda.initialized = 1;
}

static CUdeviceptr cuda_ensure_buf(int slot, size_t bytes) {
  if (bytes == 0) bytes = 64;
  if (g_cuda.buf_caps[slot] < bytes) {
    if (g_cuda.bufs[slot]) g_cuda.cuMemFree(g_cuda.bufs[slot]);
    CUresult rc = g_cuda.cuMemAlloc(&g_cuda.bufs[slot], bytes);
    if (rc != 0) cuda_die("cuMemAlloc", rc);
    g_cuda.buf_caps[slot] = bytes;
  }
  return g_cuda.bufs[slot];
}

static void compute_fp(const void *ptr, size_t bytes, uint64_t *h, uint64_t *m, uint64_t *t) {
  const uint8_t *p = (const uint8_t *)ptr;
  *h = *m = *t = 0;
  if (bytes >= 8) {
    memcpy(h, p, 8);
    memcpy(m, p + (bytes / 2) - 4, 8);
    memcpy(t, p + bytes - 8, 8);
  } else if (bytes > 0) {
    memcpy(h, p, bytes);
  }
}

/// Persistent content-fingerprinted GPU weight buffer cache (zero steady-state HtoD!)
static CUdeviceptr cuda_get_cached_weight(const void *host_ptr, size_t bytes, int fallback_slot) {
  if (!g_cuda.cache_weights || bytes == 0) {
    CUdeviceptr d = cuda_ensure_buf(fallback_slot, bytes);
    if (bytes > 0) g_cuda.cuMemcpyHtoD(d, host_ptr, bytes);
    return d;
  }
  uint64_t fh, fm, ft;
  compute_fp(host_ptr, bytes, &fh, &fm, &ft);
  for (int i = 0; i < AETHER_WCACHE_SLOTS; ++i) {
    AetherWeightCacheEntry *e = &g_cuda.wcache[i];
    if (e->host_ptr == host_ptr && e->bytes == bytes &&
        e->fp_head == fh && e->fp_mid == fm && e->fp_tail == ft && e->dptr != 0) {
      g_cuda.wcache_hits++;
      return e->dptr;
    }
  }
  g_cuda.wcache_misses++;
  int slot = g_cuda.wcache_next;
  g_cuda.wcache_next = (g_cuda.wcache_next + 1) % AETHER_WCACHE_SLOTS;
  AetherWeightCacheEntry *e = &g_cuda.wcache[slot];
  if (e->dptr) g_cuda.cuMemFree(e->dptr);
  CUresult rc = g_cuda.cuMemAlloc(&e->dptr, bytes);
  if (rc != 0) cuda_die("cuMemAlloc(wcache)", rc);
  g_cuda.cuMemcpyHtoD(e->dptr, host_ptr, bytes);
  e->host_ptr = host_ptr;
  e->bytes = bytes;
  e->fp_head = fh;
  e->fp_mid = fm;
  e->fp_tail = ft;
  return e->dptr;
}

typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[1]; int64_t strides[1]; } MR1DF32;
typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } MR2DF32;
typedef struct { int8_t *alloc; int8_t *aligned; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } MR2DI8;
typedef struct { float *alloc; float *aligned; int64_t offset; int64_t sizes[3]; int64_t strides[3]; } MR3DF32;

static void pack_2d_f32(float *dst, const float *src, int64_t R, int64_t C, int64_t ld) {
  for (int64_t r = 0; r < R; ++r) memcpy(dst + r * C, src + r * ld, (size_t)C * sizeof(float));
}
static void unpack_2d_f32(float *dst, const float *src, int64_t R, int64_t C, int64_t ld) {
  for (int64_t r = 0; r < R; ++r) memcpy(dst + r * ld, src + r * C, (size_t)C * sizeof(float));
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
  CUdeviceptr dA = cuda_ensure_buf(0, szA);
  CUdeviceptr dC = cuda_ensure_buf(2, szC);

  float *tmpA = NULL, *tmpB = NULL, *tmpC = NULL;
  const float *srcA = a_ptr, *srcB = b_ptr;
  if (lda != K) { tmpA = (float *)malloc(szA); pack_2d_f32(tmpA, a_ptr, M, K, lda); srcA = tmpA; }
  if (ldb != N) { tmpB = (float *)malloc(szB); pack_2d_f32(tmpB, b_ptr, K, N, ldb); srcB = tmpB; }

  g_cuda.cuMemcpyHtoD(dA, srcA, szA);
  CUdeviceptr dB = (tmpB == NULL)
      ? cuda_get_cached_weight(srcB, szB, 1)
      : (g_cuda.cuMemcpyHtoD(cuda_ensure_buf(1, szB), srcB, szB), g_cuda.bufs[1]);

  if (!beta_zero) {
    const float *srcC = c_ptr;
    if (ldc != N) { tmpC = (float *)malloc(szC); pack_2d_f32(tmpC, c_ptr, M, N, ldc); srcC = tmpC; }
    g_cuda.cuMemcpyHtoD(dC, srcC, szC);
  } else if (ldc != N) {
    tmpC = (float *)malloc(szC);
  }

  int64_t p_lda = K, p_ldb = N, p_ldc = N;
  void *params[10] = {&dA, &p_lda, &dB, &p_ldb, &dC, &p_ldc, &M, &N, &K, &beta_zero};
  unsigned int gx = (unsigned int)((N + 63) / 64);
  unsigned int gy = (unsigned int)((M + 63) / 64);

  CUresult rc;
  if (g_cuda.use_mma) {
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_tf32_mma, gx, gy, 1, 128, 1, 1, 0, NULL, params, NULL);
  } else {
    rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 16, 16, 1, 0, NULL, params, NULL);
  }
  if (rc != 0) cuda_die("cuLaunchKernel(gemm)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldc == N) {
    g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
  } else {
    g_cuda.cuMemcpyDtoH(tmpC, dC, szC);
    unpack_2d_f32(c_ptr, tmpC, M, N, ldc);
  }
  free(tmpA); free(tmpB); free(tmpC);
  g_cuda.launch_count++;
}

void _mlir_ciface_aether_cuda_gemm_f32(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *C) {
  launch_gemm_f32_impl(A, B, C, 0);
}

void _mlir_ciface_aether_cuda_gemm_f32_zero(const MR2DF32 *A, const MR2DF32 *B, const MR2DF32 *C) {
  launch_gemm_f32_impl(A, B, C, 1);
}

void _mlir_ciface_aether_cuda_fp8_e4m3_gemm_b128(const MR2DF32 *A, const MR2DI8 *QW,
                                                 const MR2DF32 *Sc, const MR2DF32 *C) {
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

  CUdeviceptr dA = cuda_ensure_buf(0, szA);
  CUdeviceptr dQ = cuda_get_cached_weight(q_ptr, szQ, 1);
  CUdeviceptr dS = cuda_get_cached_weight(s_ptr, szS, 2);
  CUdeviceptr dC = cuda_ensure_buf(3, szC);

  g_cuda.cuMemcpyHtoD(dA, a_ptr, szA);
  g_cuda.cuMemcpyHtoD(dC, c_ptr, szC);

  int64_t lda = A->strides[0], ldq = QW->strides[0], ldsc = Sc->strides[0], ldc = C->strides[0];
  void *params[11] = {&dA, &lda, &dQ, &ldq, &dS, &ldsc, &dC, &ldc, &M, &N, &K};
  unsigned int gx = (unsigned int)((N + 63) / 64);
  unsigned int gy = (unsigned int)((M + 63) / 64);
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_fp8_b128, gx, gy, 1, 16, 16, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(fp8_b128)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
  g_cuda.launch_count++;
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

  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != D) { tmpX = (float *)malloc(szX); pack_2d_f32(tmpX, x_ptr, M, D, ldx); srcX = tmpX; }
  if (ldy != D) { tmpY = (float *)malloc(szX); }

  CUdeviceptr dX = cuda_ensure_buf(0, szX);
  CUdeviceptr dW = cuda_get_cached_weight(w_ptr, szW, 1);
  CUdeviceptr dY = cuda_ensure_buf(2, szX);
  g_cuda.cuMemcpyHtoD(dX, srcX, szX);

  int64_t p_ldx = D, p_ldy = D;
  void *params[8] = {&dX, &p_ldx, &dW, &dY, &p_ldy, &M, &D, &eps};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_rmsnorm, (unsigned int)M, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(rmsnorm)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldy == D) g_cuda.cuMemcpyDtoH(y_ptr, dY, szX);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, szX); unpack_2d_f32(y_ptr, tmpY, M, D, ldy); }
  free(tmpX); free(tmpY);
  g_cuda.launch_count++;
}

void _mlir_ciface_aether_cuda_silu_f32(const MR2DF32 *X, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = X->sizes[0], N = X->sizes[1], total = M * N;
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)total * sizeof(float);
  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != N) { tmpX = (float *)malloc(sz); pack_2d_f32(tmpX, x_ptr, M, N, ldx); srcX = tmpX; }
  if (ldy != N) { tmpY = (float *)malloc(sz); }

  CUdeviceptr dX = cuda_ensure_buf(0, sz), dY = cuda_ensure_buf(1, sz);
  g_cuda.cuMemcpyHtoD(dX, srcX, sz);
  void *params[3] = {&dX, &dY, &total};
  unsigned int gx = (unsigned int)((total + 255) / 256);
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_silu, gx, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(silu)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldy == N) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, N, ldy); }
  free(tmpX); free(tmpY);
  g_cuda.launch_count++;
}

void _mlir_ciface_aether_cuda_swiglu_f32(const MR2DF32 *G, const MR2DF32 *U, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *g_ptr = G->aligned + G->offset;
  const float *u_ptr = U->aligned + U->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = G->sizes[0], N = G->sizes[1], total = M * N;
  int64_t ldg = G->strides[0], ldu = U->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)total * sizeof(float);
  float *tmpG = NULL, *tmpU = NULL, *tmpY = NULL;
  const float *srcG = g_ptr, *srcU = u_ptr;
  if (ldg != N) { tmpG = (float *)malloc(sz); pack_2d_f32(tmpG, g_ptr, M, N, ldg); srcG = tmpG; }
  if (ldu != N) { tmpU = (float *)malloc(sz); pack_2d_f32(tmpU, u_ptr, M, N, ldu); srcU = tmpU; }
  if (ldy != N) { tmpY = (float *)malloc(sz); }

  CUdeviceptr dG = cuda_ensure_buf(0, sz), dU = cuda_ensure_buf(1, sz), dY = cuda_ensure_buf(2, sz);
  g_cuda.cuMemcpyHtoD(dG, srcG, sz);
  g_cuda.cuMemcpyHtoD(dU, srcU, sz);
  void *params[4] = {&dG, &dU, &dY, &total};
  unsigned int gx = (unsigned int)((total + 255) / 256);
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_swiglu, gx, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(swiglu)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldy == N) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, N, ldy); }
  free(tmpG); free(tmpU); free(tmpY);
  g_cuda.launch_count++;
}

void _mlir_ciface_aether_cuda_softmax_f32(const MR2DF32 *X, const MR2DF32 *Y) {
  cuda_ensure_init();
  const float *x_ptr = X->aligned + X->offset;
  float *y_ptr = Y->aligned + Y->offset;
  int64_t M = X->sizes[0], D = X->sizes[1];
  int64_t ldx = X->strides[0], ldy = Y->strides[0];
  size_t sz = (size_t)(M * D) * sizeof(float);
  float *tmpX = NULL, *tmpY = NULL;
  const float *srcX = x_ptr;
  if (ldx != D) { tmpX = (float *)malloc(sz); pack_2d_f32(tmpX, x_ptr, M, D, ldx); srcX = tmpX; }
  if (ldy != D) { tmpY = (float *)malloc(sz); }

  CUdeviceptr dX = cuda_ensure_buf(0, sz), dY = cuda_ensure_buf(1, sz);
  g_cuda.cuMemcpyHtoD(dX, srcX, sz);
  int64_t p_ldx = D, p_ldy = D;
  void *params[6] = {&dX, &p_ldx, &dY, &p_ldy, &M, &D};
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_softmax, (unsigned int)M, 1, 1, 256, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(softmax)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldy == D) g_cuda.cuMemcpyDtoH(y_ptr, dY, sz);
  else { g_cuda.cuMemcpyDtoH(tmpY, dY, sz); unpack_2d_f32(y_ptr, tmpY, M, D, ldy); }
  free(tmpX); free(tmpY);
  g_cuda.launch_count++;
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

  CUdeviceptr dQ = cuda_ensure_buf(0, szQ);
  CUdeviceptr dKt = cuda_ensure_buf(1, szKt);
  CUdeviceptr dV = cuda_ensure_buf(2, szV);
  CUdeviceptr dM = cuda_ensure_buf(3, szM);
  CUdeviceptr dO = cuda_ensure_buf(4, szO);

  g_cuda.cuMemcpyHtoD(dQ, Q->aligned + Q->offset, szQ);
  g_cuda.cuMemcpyHtoD(dKt, Kt->aligned + Kt->offset, szKt);
  g_cuda.cuMemcpyHtoD(dV, V->aligned + V->offset, szV);
  if (has_mask) g_cuda.cuMemcpyHtoD(dM, Mask->aligned + Mask->offset, szM);

  int64_t q_sh = Q->strides[0], q_sr = Q->strides[1];
  int64_t kt_sh = Kt->strides[0], kt_sd = Kt->strides[1];
  int64_t v_sh = V->strides[0], v_sr = V->strides[1];
  int64_t m_sr = has_mask ? Mask->strides[0] : 0;
  int64_t o_sh = O->strides[0], o_sr = O->strides[1];

  void *params[21] = {
      &dQ, &q_sh, &q_sr, &dKt, &kt_sh, &kt_sd, &dV, &v_sh, &v_sr,
      &dM, &m_sr, &has_mask, &dO, &o_sh, &o_sr, &H, &Sq, &Sk, &D, &Dv, &scale};
  unsigned int gx = (unsigned int)((Sq + 31) / 32);
  unsigned int gy = (unsigned int)H;
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_flash_attn, gx, gy, 1, 32, 1, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(flash_attention)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  g_cuda.cuMemcpyDtoH(O->aligned + O->offset, dO, szO);
  g_cuda.launch_count++;
}

/*===----------------------------------------------------------------------===*/
/* Self-contained MLIR C Runner Utils `memrefCopy` (zero external MLIR .so!) */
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
  aether_copy_strided_rec(0, rank, elemSize, sizes, sStrides, dStrides, sBase, dBase);
}
