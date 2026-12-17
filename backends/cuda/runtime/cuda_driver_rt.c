//===----------------------------------------------------------------------===//
// AetherCompiler Zero-Toolkit CUDA Driver Runtime (`cuda_driver_rt.c`)
//
// Dynamically loads `libcuda.so.1` via `dlopen()` (ZERO compile-time `cuda.h`
// or `libcudart` dependency!), JIT-loads the embedded LLVM-19 PTX 8.5 module
// onto any NVIDIA Ada / Hopper / Blackwell (RTX 5060 Ti / RTX PRO 6000 SM120)
// GPU, caches reusable VRAM device buffers, and serves MLIR C-ABI hooks:
//   - `_mlir_ciface_aether_cuda_gemm_f32`
//   - `_mlir_ciface_aether_cuda_fp8_e4m3_gemm_b128`
//===----------------------------------------------------------------------===//

#define _POSIX_C_SOURCE 200809L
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
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, void *, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

typedef struct {
  int initialized;
  int debug;
  void *libcuda;
  CUdevice dev;
  CUcontext ctx;
  CUmodule mod;
  CUfunction fn_gemm_f32;
  CUfunction fn_fp8_b128;
  char dev_name[128];

  fn_cuInit cuInit;
  fn_cuDeviceGet cuDeviceGet;
  fn_cuDeviceGetName cuDeviceGetName;
  fn_cuCtxCreate_v2 cuCtxCreate;
  fn_cuModuleLoadData cuModuleLoadData;
  fn_cuModuleGetFunction cuModuleGetFunction;
  fn_cuMemAlloc_v2 cuMemAlloc;
  fn_cuMemFree_v2 cuMemFree;
  fn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
  fn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
  fn_cuLaunchKernel cuLaunchKernel;
  fn_cuCtxSynchronize cuCtxSynchronize;

  /* Reusable VRAM scratch buffers (eliminates per-call cuMemAlloc churn!) */
  CUdeviceptr d_buf[4];
  size_t d_cap[4];
  uint64_t launch_count;
} AetherCudaState;

static AetherCudaState g_cuda;

static void cuda_die(const char *where, CUresult rc) {
  fprintf(stderr, "[AetherCUDA FATAL] %s failed with CUresult=%d\n", where, rc);
  abort();
}

static void cuda_ensure_init(void) {
  if (g_cuda.initialized) return;
  const char *dbg = getenv("AETHER_CUDA_DEBUG");
  g_cuda.debug = (dbg && dbg[0] == '1') ? 1 : 0;

  g_cuda.libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!g_cuda.libcuda) g_cuda.libcuda = dlopen("/usr/lib/x86_64-linux-gnu/libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!g_cuda.libcuda) {
    fprintf(stderr, "[AetherCUDA FATAL] Could not dlopen libcuda.so.1: %s\n", dlerror());
    abort();
  }

  #define LOAD_SYM(field, sym) do { \
    *(void **)(&g_cuda.field) = dlsym(g_cuda.libcuda, sym); \
    if (!g_cuda.field) { fprintf(stderr, "[AetherCUDA FATAL] Missing %s\n", sym); abort(); } \
  } while (0)

  LOAD_SYM(cuInit, "cuInit");
  LOAD_SYM(cuDeviceGet, "cuDeviceGet");
  LOAD_SYM(cuDeviceGetName, "cuDeviceGetName");
  LOAD_SYM(cuCtxCreate, "cuCtxCreate_v2");
  LOAD_SYM(cuModuleLoadData, "cuModuleLoadData");
  LOAD_SYM(cuModuleGetFunction, "cuModuleGetFunction");
  LOAD_SYM(cuMemAlloc, "cuMemAlloc_v2");
  LOAD_SYM(cuMemFree, "cuMemFree_v2");
  LOAD_SYM(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
  LOAD_SYM(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
  LOAD_SYM(cuLaunchKernel, "cuLaunchKernel");
  LOAD_SYM(cuCtxSynchronize, "cuCtxSynchronize");
  #undef LOAD_SYM

  CUresult rc;
  if ((rc = g_cuda.cuInit(0)) != 0) cuda_die("cuInit", rc);
  if ((rc = g_cuda.cuDeviceGet(&g_cuda.dev, 0)) != 0) cuda_die("cuDeviceGet", rc);
  g_cuda.cuDeviceGetName(g_cuda.dev_name, sizeof(g_cuda.dev_name), g_cuda.dev);
  if ((rc = g_cuda.cuCtxCreate(&g_cuda.ctx, 0, g_cuda.dev)) != 0) cuda_die("cuCtxCreate_v2", rc);
  if ((rc = g_cuda.cuModuleLoadData(&g_cuda.mod, g_aether_cuda_ptx)) != 0) cuda_die("cuModuleLoadData(PTX)", rc);
  if ((rc = g_cuda.cuModuleGetFunction(&g_cuda.fn_gemm_f32, g_cuda.mod, "aether_ptx_gemm_f32")) != 0)
    cuda_die("cuModuleGetFunction(gemm_f32)", rc);
  if ((rc = g_cuda.cuModuleGetFunction(&g_cuda.fn_fp8_b128, g_cuda.mod, "aether_ptx_fp8_e4m3_gemm_b128")) != 0)
    cuda_die("cuModuleGetFunction(fp8_b128)", rc);

  g_cuda.initialized = 1;
  if (g_cuda.debug) {
    fprintf(stderr, "[AetherCUDA] Initialized GPU: %s (LLVM-19 NVPTX64 PTX 8.5 JIT ready)\n", g_cuda.dev_name);
  }
}

static CUdeviceptr cuda_ensure_buf(int slot, size_t nbytes) {
  if (nbytes == 0) nbytes = 64;
  if (g_cuda.d_cap[slot] < nbytes) {
    if (g_cuda.d_buf[slot]) g_cuda.cuMemFree(g_cuda.d_buf[slot]);
    CUresult rc = g_cuda.cuMemAlloc(&g_cuda.d_buf[slot], nbytes);
    if (rc != 0) cuda_die("cuMemAlloc_v2", rc);
    g_cuda.d_cap[slot] = nbytes;
  }
  return g_cuda.d_buf[slot];
}

typedef struct {
  float *allocated;
  float *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} AetherCudaMR2DF32;

typedef struct {
  int8_t *allocated;
  int8_t *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} AetherCudaMR2DI8;

static void copy_2d_pack_f32(float *dst, const float *src, int64_t rows, int64_t cols, int64_t ld) {
  if (ld == cols) {
    memcpy(dst, src, (size_t)(rows * cols) * sizeof(float));
  } else {
    for (int64_t r = 0; r < rows; ++r) memcpy(dst + r * cols, src + r * ld, (size_t)cols * sizeof(float));
  }
}

static void copy_2d_unpack_f32(float *dst, const float *src, int64_t rows, int64_t cols, int64_t ld) {
  if (ld == cols) {
    memcpy(dst, src, (size_t)(rows * cols) * sizeof(float));
  } else {
    for (int64_t r = 0; r < rows; ++r) memcpy(dst + r * ld, src + r * cols, (size_t)cols * sizeof(float));
  }
}

void _mlir_ciface_aether_cuda_gemm_f32(const AetherCudaMR2DF32 *A,
                                       const AetherCudaMR2DF32 *B,
                                       const AetherCudaMR2DF32 *C) {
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
  CUdeviceptr dB = cuda_ensure_buf(1, szB);
  CUdeviceptr dC = cuda_ensure_buf(2, szC);

  float *tmpA = NULL, *tmpB = NULL, *tmpC = NULL;
  const float *srcA = a_ptr, *srcB = b_ptr, *srcC = c_ptr;
  if (lda != K) { tmpA = (float *)malloc(szA); copy_2d_pack_f32(tmpA, a_ptr, M, K, lda); srcA = tmpA; }
  if (ldb != N) { tmpB = (float *)malloc(szB); copy_2d_pack_f32(tmpB, b_ptr, K, N, ldb); srcB = tmpB; }
  if (ldc != N) { tmpC = (float *)malloc(szC); copy_2d_pack_f32(tmpC, c_ptr, M, N, ldc); srcC = tmpC; }

  g_cuda.cuMemcpyHtoD(dA, srcA, szA);
  g_cuda.cuMemcpyHtoD(dB, srcB, szB);
  g_cuda.cuMemcpyHtoD(dC, srcC, szC);

  int64_t p_lda = K, p_ldb = N, p_ldc = N;
  void *params[9] = {&dA, &p_lda, &dB, &p_ldb, &dC, &p_ldc, &M, &N, &K};
  unsigned int gx = (unsigned int)((N + 31) / 32);
  unsigned int gy = (unsigned int)((M + 31) / 32);
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_f32, gx, gy, 1, 32, 32, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(gemm_f32)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  if (ldc == N) {
    g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
  } else {
    g_cuda.cuMemcpyDtoH(tmpC, dC, szC);
    copy_2d_unpack_f32(c_ptr, tmpC, M, N, ldc);
  }
  free(tmpA); free(tmpB); free(tmpC);
  g_cuda.launch_count++;
}

void _mlir_ciface_aether_cuda_fp8_e4m3_gemm_b128(const AetherCudaMR2DF32 *A,
                                                 const AetherCudaMR2DI8 *QW,
                                                 const AetherCudaMR2DF32 *Sc,
                                                 const AetherCudaMR2DF32 *C) {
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
  CUdeviceptr dQ = cuda_ensure_buf(1, szQ);
  CUdeviceptr dS = cuda_ensure_buf(2, szS);
  CUdeviceptr dC = cuda_ensure_buf(3, szC);

  g_cuda.cuMemcpyHtoD(dA, a_ptr, szA);
  g_cuda.cuMemcpyHtoD(dQ, q_ptr, szQ);
  g_cuda.cuMemcpyHtoD(dS, s_ptr, szS);
  g_cuda.cuMemcpyHtoD(dC, c_ptr, szC);

  int64_t lda = A->strides[0], ldq = QW->strides[0], ldsc = Sc->strides[0], ldc = C->strides[0];
  void *params[11] = {&dA, &lda, &dQ, &ldq, &dS, &ldsc, &dC, &ldc, &M, &N, &K};
  unsigned int gx = (unsigned int)((N + 31) / 32);
  unsigned int gy = (unsigned int)((M + 31) / 32);
  CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_fp8_b128, gx, gy, 1, 32, 32, 1, 0, NULL, params, NULL);
  if (rc != 0) cuda_die("cuLaunchKernel(fp8_b128)", rc);
  if ((rc = g_cuda.cuCtxSynchronize()) != 0) cuda_die("cuCtxSynchronize", rc);

  g_cuda.cuMemcpyDtoH(c_ptr, dC, szC);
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
