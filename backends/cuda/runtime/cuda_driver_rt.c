//===----------------------------------------------------------------------===//
// AetherCompiler NVIDIA CUDA Driver Runtime v3 (`dlopen("libcuda.so.1")`)
//
// 零 `libcudart` 编译期依赖 + 零外部 MLIR `.so` 依赖（自带 GPU-aware `memrefCopy`）：
//   - 运行时加载嵌入式 LLVM-19 NVPTX64 PTX 8.5 -> 驱动原生 JIT 为 sm_120 SASS
//   - F1-A: 1024-Slot 内容指纹常驻 GPU 权重缓存（稳态 0 权重 HtoD，支持 28-80 层 LLM）
//   - F1-B: 512-Slot 显存驻留激活池 + 非阻塞异步 CUstream（整网 0 算子间 DtoH/HtoD！）
//   - F1-C: 原生 CUDA Graphs (`cuStreamBeginCapture` -> `cuGraphInstantiate` -> `cuGraphLaunch`)
//           一次捕获后对任意宿主机 in/out 指针零 CPU 逐算子发射重放！
//   - F2  : 常驻 GPU Paged KV Pool + 单次 Launch Ragged Continuous Batching PagedAttention
//           （同批混部变长 Prefill + Decode + GQA + InferGen O(w) 滑动窗口与驱逐块）
//===----------------------------------------------------------------------===//

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "aether_embedded_ptx.h"

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphExec;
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
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuStreamBeginCapture)(CUstream, int);
typedef CUresult (*fn_cuStreamEndCapture)(CUstream, CUgraph *);
typedef CUresult (*fn_cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, uint64_t);
typedef CUresult (*fn_cuGraphInstantiateV2)(CUgraphExec *, CUgraph, void *, char *, size_t);
typedef CUresult (*fn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (*fn_cuGraphExecDestroy)(CUgraphExec);
typedef CUresult (*fn_cuGraphDestroy)(CUgraph);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                      unsigned int, unsigned int, unsigned int,
                                      unsigned int, CUstream, void **, void **);
typedef CUresult (*fn_cuCtxSynchronize)(void);

#define AETHER_WCACHE_SLOTS 2048
#define AETHER_ACT_SLOTS 2048
#define AETHER_STEP_IO_MAX 128
#define AETHER_HOSTMAP_MAX 2048
#define AETHER_GRAPH_SLOTS 64

typedef struct {
  uint64_t sig;
  int warmed_up;
  int ready;
  int out_written[AETHER_STEP_IO_MAX];
  int in_mutated[AETHER_STEP_IO_MAX];
  CUgraphExec exec;
} AetherGraphCacheEntry;

typedef struct {
  const void *host_ptr;
  size_t bytes;
  uint64_t fp_head;
  uint64_t fp_mid;
  uint64_t fp_tail;
  CUdeviceptr dptr;
} AetherWeightCacheEntry;

typedef struct {
  CUdeviceptr dptr;
  size_t cap;
} AetherActSlot;

typedef struct {
  const void *host_ptr;
  size_t bytes;
  CUdeviceptr dptr;
} AetherHostActMap;

typedef struct {
  uint64_t launch_count;
  uint64_t graph_captures;
  uint64_t graph_replays;
  uint64_t wcache_hits;
  uint64_t wcache_misses;
  uint64_t resident_hits;
  uint64_t htod_ops;
  uint64_t dtoh_ops;
  uint64_t htod_bytes;
  uint64_t dtoh_bytes;
  uint64_t sync_count;
  uint64_t ragged_attn_launches;
} AetherCudaStats;

typedef struct {
  int initialized;
  int use_mma;
  int cache_weights;
  int enable_resident;
  int enable_graph;
  int has_graph_api;

  void *libcuda;
  CUdevice dev;
  CUcontext ctx;
  CUstream stream;
  CUmodule mod;

  CUfunction fn_gemm_f32;
  CUfunction fn_gemv_f32;
  CUfunction fn_gemm_tf32_mma;
  CUfunction fn_fp8_b128;
  CUfunction fn_rmsnorm;
  CUfunction fn_silu;
  CUfunction fn_swiglu;
  CUfunction fn_add;
  CUfunction fn_mul;
  CUfunction fn_softmax;
  CUfunction fn_flash_attn;
  CUfunction fn_ragged_paged_attn;
  CUfunction fn_f32_to_bf16;
  CUfunction fn_f32_to_fp8_e4m3;
  CUfunction fn_gemm_bf16_mma;
  CUfunction fn_gemm_fp8_e4m3_mma;
  CUfunction fn_gemv_f32_bf16;
  CUfunction fn_gemv_f32_fp8_b128;
  CUfunction fn_rope;
  CUfunction fn_kv_append;
  CUfunction fn_gemm_bf16_mma_m64;
  CUfunction fn_gemm_fp8_e4m3_mma_m64;
  CUfunction fn_add_rmsnorm_fused;
  CUfunction fn_swiglu_concat_fused;
  CUfunction fn_rope_kv_append_bf16;
  CUfunction fn_ragged_paged_attn_bf16;
  CUfunction fn_mlir_paged_kv_write;
  CUfunction fn_mlir_paged_attn;
  CUfunction fn_gemv_fp8_gate_up_swiglu;
  CUfunction fn_gemv_fp8_qkv;
  CUfunction fn_gemm_fp8_mma_m64_splitk;
  CUfunction fn_reduce_splitk;
  CUfunction fn_mlir_paged_kv_write_bf16;
  CUfunction fn_mlir_paged_attn_bf16;
  CUfunction fn_mlir_embed;
  CUfunction fn_mlir_neox_rope;
  int use_splitk;
  int use_kv_bf16;
  CUdeviceptr d_splitk_scratch;
  size_t d_splitk_scratch_cap;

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
  fn_cuMemcpyHtoDAsync cuMemcpyHtoDAsync;
  fn_cuMemcpyDtoHAsync cuMemcpyDtoHAsync;
  fn_cuMemcpyDtoDAsync cuMemcpyDtoDAsync;
  fn_cuStreamCreate cuStreamCreate;
  fn_cuStreamSynchronize cuStreamSynchronize;
  fn_cuStreamBeginCapture cuStreamBeginCapture;
  fn_cuStreamEndCapture cuStreamEndCapture;
  fn_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
  fn_cuGraphInstantiateV2 cuGraphInstantiateV2;
  fn_cuGraphLaunch cuGraphLaunch;
  fn_cuGraphExecDestroy cuGraphExecDestroy;
  fn_cuGraphDestroy cuGraphDestroy;
  fn_cuLaunchKernel cuLaunchKernel;
  fn_cuCtxSynchronize cuCtxSynchronize;

  /* Standalone scratch buffers (used when step_active == 0) */
  CUdeviceptr bufs[6];
  size_t buf_caps[6];

  /* F1-A: Persistent content-fingerprinted GPU weight cache */
  AetherWeightCacheEntry wcache[AETHER_WCACHE_SLOTS];
  int wcache_next;

  /* F1-B: Persistent Device-Resident Activation Pool + Step IO */
  AetherActSlot act_pool[AETHER_ACT_SLOTS];
  int act_pool_next;
  AetherHostActMap host_map[AETHER_HOSTMAP_MAX];
  int host_map_count;

  CUdeviceptr d_step_in[AETHER_STEP_IO_MAX];
  size_t d_step_in_cap[AETHER_STEP_IO_MAX];
  CUdeviceptr d_step_out[AETHER_STEP_IO_MAX];
  size_t d_step_out_cap[AETHER_STEP_IO_MAX];

  int step_active;
  int step_capturing;
  int step_abort_capture;
  int step_num_in;
  int step_num_out;
  const void *step_in_ptrs[AETHER_STEP_IO_MAX];
  size_t step_in_bytes[AETHER_STEP_IO_MAX];
  void *step_out_ptrs[AETHER_STEP_IO_MAX];
  size_t step_out_bytes[AETHER_STEP_IO_MAX];
  int step_out_written[AETHER_STEP_IO_MAX];
  int step_in_mutated[AETHER_STEP_IO_MAX];
  int keep_kv_resident;
  int kv_input_uploaded[AETHER_STEP_IO_MAX];
  const void *kv_input_tag[AETHER_STEP_IO_MAX];
  CUdeviceptr d_fp8_act_scratch;
  size_t d_fp8_act_scratch_cap;
  uint64_t step_sig;

  /* F1-C: 64-slot CUDA Graph Cache + Multi-Layer Chain Scope */
  AetherGraphCacheEntry gcache[AETHER_GRAPH_SLOTS];
  int gcache_next;
  int cur_gslot;
  int chain_active;

  /* F2: Persistent GPU KV Pool + Ragged PagedAttention scratch */
  CUdeviceptr d_kv_k;
  CUdeviceptr d_kv_v;
  size_t d_kv_cap;
  const void *kv_host_k_tag;
  const void *kv_host_v_tag;
  int kv_synced;
  CUdeviceptr d_rag_q;
  size_t d_rag_q_cap;
  CUdeviceptr d_rag_o;
  size_t d_rag_o_cap;
  CUdeviceptr d_rag_bt;
  size_t d_rag_bt_cap;
  CUdeviceptr d_rag_seq;
  size_t d_rag_seq_cap;
  CUdeviceptr d_rag_pos;
  size_t d_rag_pos_cap;

  AetherCudaStats stats;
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
  g_cuda.cuMemcpyHtoDAsync = (fn_cuMemcpyHtoDAsync)must_load_sym(g_cuda.libcuda, "cuMemcpyHtoDAsync_v2");
  g_cuda.cuMemcpyDtoHAsync = (fn_cuMemcpyDtoHAsync)must_load_sym(g_cuda.libcuda, "cuMemcpyDtoHAsync_v2");
  g_cuda.cuMemcpyDtoDAsync = (fn_cuMemcpyDtoDAsync)must_load_sym(g_cuda.libcuda, "cuMemcpyDtoDAsync_v2");
  g_cuda.cuStreamCreate = (fn_cuStreamCreate)must_load_sym(g_cuda.libcuda, "cuStreamCreate");
  g_cuda.cuStreamSynchronize = (fn_cuStreamSynchronize)must_load_sym(g_cuda.libcuda, "cuStreamSynchronize");
  g_cuda.cuLaunchKernel = (fn_cuLaunchKernel)must_load_sym(g_cuda.libcuda, "cuLaunchKernel");
  g_cuda.cuCtxSynchronize = (fn_cuCtxSynchronize)must_load_sym(g_cuda.libcuda, "cuCtxSynchronize");

  /* Optional CUDA Graph Driver API (available on CUDA 11/12/13+) */
  g_cuda.cuStreamBeginCapture = (fn_cuStreamBeginCapture)dlsym(g_cuda.libcuda, "cuStreamBeginCapture_v2");
  if (!g_cuda.cuStreamBeginCapture)
    g_cuda.cuStreamBeginCapture = (fn_cuStreamBeginCapture)dlsym(g_cuda.libcuda, "cuStreamBeginCapture");
  g_cuda.cuStreamEndCapture = (fn_cuStreamEndCapture)dlsym(g_cuda.libcuda, "cuStreamEndCapture");
  g_cuda.cuGraphInstantiateWithFlags = (fn_cuGraphInstantiateWithFlags)dlsym(g_cuda.libcuda, "cuGraphInstantiateWithFlags");
  g_cuda.cuGraphInstantiateV2 = (fn_cuGraphInstantiateV2)dlsym(g_cuda.libcuda, "cuGraphInstantiate_v2");
  g_cuda.cuGraphLaunch = (fn_cuGraphLaunch)dlsym(g_cuda.libcuda, "cuGraphLaunch");
  g_cuda.cuGraphExecDestroy = (fn_cuGraphExecDestroy)dlsym(g_cuda.libcuda, "cuGraphExecDestroy");
  g_cuda.cuGraphDestroy = (fn_cuGraphDestroy)dlsym(g_cuda.libcuda, "cuGraphDestroy");
  g_cuda.has_graph_api = (g_cuda.cuStreamBeginCapture && g_cuda.cuStreamEndCapture &&
                          (g_cuda.cuGraphInstantiateWithFlags || g_cuda.cuGraphInstantiateV2) &&
                          g_cuda.cuGraphLaunch && g_cuda.cuGraphExecDestroy && g_cuda.cuGraphDestroy) ? 1 : 0;

  CUresult rc;
  if ((rc = g_cuda.cuInit(0)) != 0) cuda_die("cuInit", rc);
  if ((rc = g_cuda.cuDeviceGet(&g_cuda.dev, 0)) != 0) cuda_die("cuDeviceGet", rc);
  if ((rc = g_cuda.cuDevicePrimaryCtxRetain(&g_cuda.ctx, g_cuda.dev)) != 0) cuda_die("cuDevicePrimaryCtxRetain", rc);
  if ((rc = g_cuda.cuCtxSetCurrent(g_cuda.ctx)) != 0) cuda_die("cuCtxSetCurrent", rc);
  /* CU_STREAM_NON_BLOCKING = 1 (required for clean CUDA Graph stream capture!) */
  if ((rc = g_cuda.cuStreamCreate(&g_cuda.stream, 1u)) != 0) cuda_die("cuStreamCreate", rc);
  if ((rc = g_cuda.cuModuleLoadData(&g_cuda.mod, g_aether_cuda_ptx)) != 0) cuda_die("cuModuleLoadData(PTX)", rc);

  g_cuda.fn_gemm_f32 = must_get_fn("aether_ptx_gemm_f32");
  g_cuda.fn_gemv_f32 = must_get_fn("aether_ptx_gemv_f32");
  g_cuda.fn_gemm_tf32_mma = must_get_fn("aether_ptx_gemm_tf32_mma");
  g_cuda.fn_fp8_b128 = must_get_fn("aether_ptx_fp8_e4m3_gemm_b128");
  g_cuda.fn_rmsnorm = must_get_fn("aether_ptx_rmsnorm_f32");
  g_cuda.fn_silu = must_get_fn("aether_ptx_silu_f32");
  g_cuda.fn_swiglu = must_get_fn("aether_ptx_swiglu_f32");
  g_cuda.fn_add = must_get_fn("aether_ptx_add_f32");
  g_cuda.fn_mul = must_get_fn("aether_ptx_mul_f32");
  g_cuda.fn_softmax = must_get_fn("aether_ptx_softmax_f32");
  g_cuda.fn_flash_attn = must_get_fn("aether_ptx_flash_attention_f32");
  g_cuda.fn_ragged_paged_attn = must_get_fn("aether_ptx_ragged_paged_attention_f32");
  g_cuda.fn_f32_to_bf16 = must_get_fn("aether_ptx_f32_to_bf16");
  g_cuda.fn_f32_to_fp8_e4m3 = must_get_fn("aether_ptx_f32_to_fp8_e4m3");
  g_cuda.fn_gemm_bf16_mma = must_get_fn("aether_ptx_gemm_bf16_mma");
  g_cuda.fn_gemm_fp8_e4m3_mma = must_get_fn("aether_ptx_gemm_fp8_e4m3_mma");
  g_cuda.fn_gemv_f32_bf16 = must_get_fn("aether_ptx_gemv_f32_bf16");
  g_cuda.fn_gemv_f32_fp8_b128 = must_get_fn("aether_ptx_gemv_f32_fp8_b128");
  g_cuda.fn_rope = must_get_fn("aether_ptx_rope_f32");
  g_cuda.fn_kv_append = must_get_fn("aether_ptx_kv_append_f32");
  g_cuda.fn_gemm_bf16_mma_m64 = must_get_fn("aether_ptx_gemm_bf16_mma_m64");
  g_cuda.fn_gemm_fp8_e4m3_mma_m64 = must_get_fn("aether_ptx_gemm_fp8_e4m3_mma_m64");
  g_cuda.fn_add_rmsnorm_fused = must_get_fn("aether_ptx_add_rmsnorm_fused");
  g_cuda.fn_swiglu_concat_fused = must_get_fn("aether_ptx_swiglu_concat_fused");
  g_cuda.fn_rope_kv_append_bf16 = must_get_fn("aether_ptx_rope_and_kv_append_bf16");
  g_cuda.fn_ragged_paged_attn_bf16 = must_get_fn("aether_ptx_ragged_paged_attention_bf16");
  g_cuda.fn_mlir_paged_kv_write = must_get_fn("aether_ptx_mlir_paged_kv_write_f32");
  g_cuda.fn_mlir_paged_attn = must_get_fn("aether_ptx_mlir_paged_attention_f32");
  g_cuda.fn_gemv_fp8_gate_up_swiglu = must_get_fn("aether_ptx_gemv_f32_fp8_b128_gate_up_swiglu");
  g_cuda.fn_gemv_fp8_qkv = must_get_fn("aether_ptx_gemv_f32_fp8_b128_qkv");
  g_cuda.fn_gemm_fp8_mma_m64_splitk = must_get_fn("aether_ptx_gemm_fp8_e4m3_mma_m64_splitk");
  g_cuda.fn_reduce_splitk = must_get_fn("aether_ptx_reduce_splitk_f32");
  g_cuda.fn_mlir_paged_kv_write_bf16 = must_get_fn("aether_ptx_mlir_paged_kv_write_bf16");
  g_cuda.fn_mlir_paged_attn_bf16 = must_get_fn("aether_ptx_mlir_paged_attention_bf16");
  g_cuda.fn_mlir_embed = must_get_fn("aether_ptx_mlir_embed_f32");
  g_cuda.fn_mlir_neox_rope = must_get_fn("aether_ptx_mlir_neox_rope_f32");
  const char *sk_env = getenv("AETHER_CUDA_SPLITK");
  g_cuda.use_splitk = (sk_env && sk_env[0] == '0') ? 0 : 1;
  const char *kvb_env = getenv("AETHER_CUDA_KV_BF16");
  g_cuda.use_kv_bf16 = (kvb_env && kvb_env[0] == '1') ? 1 : 0;
  const char *kv_env = getenv("AETHER_CUDA_KEEP_KV_RESIDENT");
  g_cuda.keep_kv_resident = (kv_env && kv_env[0] == '1') ? 1 : 0;

  const char *mma_env = getenv("AETHER_CUDA_MMA");
  g_cuda.use_mma = (mma_env && mma_env[0] == '1') ? 1 : 0;
  const char *wc_env = getenv("AETHER_CUDA_WEIGHT_CACHE");
  g_cuda.cache_weights = (wc_env && wc_env[0] == '0') ? 0 : 1;
  const char *res_env = getenv("AETHER_CUDA_RESIDENT");
  g_cuda.enable_resident = (res_env && res_env[0] == '0') ? 0 : 1;
  const char *gr_env = getenv("AETHER_CUDA_GRAPH");
  g_cuda.enable_graph = (gr_env && gr_env[0] == '0') ? 0 : (g_cuda.enable_resident && g_cuda.has_graph_api);

  if (getenv("AETHER_CUDA_DEBUG")) {
    char name[128] = {0};
    g_cuda.cuDeviceGetName(name, sizeof(name), g_cuda.dev);
    fprintf(stderr, "[AetherCUDA v3] GPU: %s (PTX 8.5 | MMA=%d | WCache=%d | Resident=%d | Graph=%d)\n",
            name, g_cuda.use_mma, g_cuda.cache_weights, g_cuda.enable_resident, g_cuda.enable_graph);
  }
  g_cuda.initialized = 1;
}

static CUdeviceptr cuda_ensure_raw(CUdeviceptr *slot, size_t *cap, size_t bytes) {
  if (bytes == 0) bytes = 64;
  if (*cap < bytes) {
    if (*slot) g_cuda.cuMemFree(*slot);
    CUresult rc = g_cuda.cuMemAlloc(slot, bytes);
    if (rc != 0) cuda_die("cuMemAlloc", rc);
    *cap = bytes;
  }
  return *slot;
}

static CUdeviceptr cuda_ensure_buf(int slot, size_t bytes) {
  return cuda_ensure_raw(&g_cuda.bufs[slot], &g_cuda.buf_caps[slot], bytes);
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

static CUdeviceptr cuda_get_cached_weight(const void *host_ptr, size_t bytes, int fallback_slot) {
  if (!g_cuda.cache_weights || bytes == 0) {
    CUdeviceptr d = cuda_ensure_buf(fallback_slot, bytes);
    if (bytes > 0) {
      g_cuda.cuMemcpyHtoDAsync(d, host_ptr, bytes, g_cuda.stream);
      g_cuda.stats.htod_ops++;
      g_cuda.stats.htod_bytes += bytes;
    }
    return d;
  }
  uint64_t fh, fm, ft;
  compute_fp(host_ptr, bytes, &fh, &fm, &ft);
  for (int i = 0; i < AETHER_WCACHE_SLOTS; ++i) {
    AetherWeightCacheEntry *e = &g_cuda.wcache[i];
    if (e->host_ptr == host_ptr && e->bytes == bytes &&
        e->fp_head == fh && e->fp_mid == fm && e->fp_tail == ft && e->dptr != 0) {
      g_cuda.stats.wcache_hits++;
      return e->dptr;
    }
  }
  g_cuda.stats.wcache_misses++;
  if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
  int slot = g_cuda.wcache_next;
  g_cuda.wcache_next = (g_cuda.wcache_next + 1) % AETHER_WCACHE_SLOTS;
  AetherWeightCacheEntry *e = &g_cuda.wcache[slot];
  if (e->dptr) g_cuda.cuMemFree(e->dptr);
  CUresult rc = g_cuda.cuMemAlloc(&e->dptr, bytes);
  if (rc != 0) cuda_die("cuMemAlloc(wcache)", rc);
  g_cuda.cuMemcpyHtoD(e->dptr, host_ptr, bytes);
  g_cuda.stats.htod_ops++;
  g_cuda.stats.htod_bytes += bytes;
  e->host_ptr = host_ptr;
  e->bytes = bytes;
  e->fp_head = fh;
  e->fp_mid = fm;
  e->fp_tail = ft;
  return e->dptr;
}

/*===----------------------------------------------------------------------===*/
/* F1: Device-Resident Activation Pool + Execution Step + CUDA Graph API      */
/*===----------------------------------------------------------------------===*/

static uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
  h ^= v;
  return h * 1099511628211ULL;
}

static int find_host_map(const void *host_ptr, size_t bytes, CUdeviceptr *out_dptr) {
  for (int i = g_cuda.host_map_count - 1; i >= 0; --i) {
    if (g_cuda.host_map[i].host_ptr == host_ptr && g_cuda.host_map[i].bytes == bytes) {
      *out_dptr = g_cuda.host_map[i].dptr;
      return 1;
    }
  }
  return 0;
}

static void put_host_map(const void *host_ptr, size_t bytes, CUdeviceptr dptr) {
  for (int i = 0; i < g_cuda.host_map_count; ++i) {
    if (g_cuda.host_map[i].host_ptr == host_ptr) {
      g_cuda.host_map[i].bytes = bytes;
      g_cuda.host_map[i].dptr = dptr;
      return;
    }
  }
  if (g_cuda.host_map_count < AETHER_HOSTMAP_MAX) {
    AetherHostActMap *e = &g_cuda.host_map[g_cuda.host_map_count++];
    e->host_ptr = host_ptr;
    e->bytes = bytes;
    e->dptr = dptr;
  }
}

static CUdeviceptr alloc_act_slot(size_t bytes) {
  if (g_cuda.act_pool_next >= AETHER_ACT_SLOTS) {
    fprintf(stderr, "[AetherCUDA] FATAL act_pool exhausted (>%d intermediates)\n", AETHER_ACT_SLOTS);
    abort();
  }
  AetherActSlot *s = &g_cuda.act_pool[g_cuda.act_pool_next++];
  if (s->cap < bytes) {
    if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
    cuda_ensure_raw(&s->dptr, &s->cap, bytes);
  }
  return s->dptr;
}

/* Resolve an activation input tensor when `step_active == 1`:
 *   1. Intermediate produced by an earlier GPU op in this step -> 0 HtoD!
 *   2. Graph input already uploaded in `begin_step` -> 0 HtoD!
 *   3. Otherwise (weight / constant) -> weight cache or HtoDAsync. */
static CUdeviceptr resident_resolve_input(const void *host_ptr, size_t bytes, int is_weight_hint, int fallback_slot) {
  CUdeviceptr d = 0;
  if (find_host_map(host_ptr, bytes, &d)) {
    g_cuda.stats.resident_hits++;
    return d;
  }
  for (int i = 0; i < g_cuda.step_num_in; ++i) {
    if (g_cuda.step_in_ptrs[i] == host_ptr && g_cuda.step_in_bytes[i] == bytes) {
      g_cuda.stats.resident_hits++;
      return g_cuda.d_step_in[i];
    }
  }
  if (is_weight_hint) {
    return cuda_get_cached_weight(host_ptr, bytes, fallback_slot);
  }
  d = alloc_act_slot(bytes);
  g_cuda.cuMemcpyHtoDAsync(d, host_ptr, bytes, g_cuda.stream);
  g_cuda.stats.htod_ops++;
  g_cuda.stats.htod_bytes += bytes;
  put_host_map(host_ptr, bytes, d);
  return d;
}

/* Resolve an output tensor when `step_active == 1`:
 *   - If `host_ptr` is one of the declared graph outputs -> bind directly to `d_step_out[j]`.
 *   - Else -> bind to sequential `act_pool` slot (zero `cuMemAlloc` during Call 2 capture!). */
static CUdeviceptr resident_resolve_output(void *host_ptr, size_t bytes, int init_from_host) {
  for (int j = 0; j < g_cuda.step_num_out; ++j) {
    if (g_cuda.step_out_ptrs[j] == host_ptr && g_cuda.step_out_bytes[j] == bytes) {
      CUdeviceptr d = g_cuda.d_step_out[j];
      if (init_from_host && !g_cuda.step_out_written[j]) {
        g_cuda.cuMemcpyHtoDAsync(d, host_ptr, bytes, g_cuda.stream);
        g_cuda.stats.htod_ops++;
        g_cuda.stats.htod_bytes += bytes;
      }
      g_cuda.step_out_written[j] = 1;
      put_host_map(host_ptr, bytes, d);
      return d;
    }
  }
  CUdeviceptr d = 0;
  if (init_from_host && find_host_map(host_ptr, bytes, &d)) {
    g_cuda.stats.resident_hits++;
    return d;
  }
  d = alloc_act_slot(bytes);
  if (init_from_host) {
    g_cuda.cuMemcpyHtoDAsync(d, host_ptr, bytes, g_cuda.stream);
    g_cuda.stats.htod_ops++;
    g_cuda.stats.htod_bytes += bytes;
  }
  put_host_map(host_ptr, bytes, d);
  return d;
}

void aether_cuda_reset_stats(void) {
  memset(&g_cuda.stats, 0, sizeof(g_cuda.stats));
}

void aether_cuda_get_stats(AetherCudaStats *out_stats) {
  if (!out_stats) return;
  *out_stats = g_cuda.stats;
}

void aether_cuda_invalidate_graph(void) {
  for (int i = 0; i < AETHER_GRAPH_SLOTS; ++i) {
    if (g_cuda.gcache[i].exec) {
      g_cuda.cuGraphExecDestroy(g_cuda.gcache[i].exec);
      g_cuda.gcache[i].exec = NULL;
    }
    g_cuda.gcache[i].sig = 0;
    g_cuda.gcache[i].warmed_up = 0;
    g_cuda.gcache[i].ready = 0;
  }
  g_cuda.gcache_next = 0;
  g_cuda.cur_gslot = -1;
}

static int gcache_find_or_alloc(uint64_t sig) {
  for (int i = 0; i < AETHER_GRAPH_SLOTS; ++i) {
    if (g_cuda.gcache[i].sig == sig && (g_cuda.gcache[i].warmed_up || g_cuda.gcache[i].ready))
      return i;
  }
  int slot = g_cuda.gcache_next;
  g_cuda.gcache_next = (g_cuda.gcache_next + 1) % AETHER_GRAPH_SLOTS;
  AetherGraphCacheEntry *e = &g_cuda.gcache[slot];
  if (e->exec) {
    g_cuda.cuGraphExecDestroy(e->exec);
    e->exec = NULL;
  }
  memset(e, 0, sizeof(*e));
  e->sig = sig;
  return slot;
}

static void begin_scope_common(const void *const *in_ptrs, const size_t *in_bytes, int32_t num_in,
                               void *const *out_ptrs, const size_t *out_bytes, int32_t num_out,
                               uint64_t sig) {
  g_cuda.cur_gslot = gcache_find_or_alloc(sig);
  g_cuda.step_active = 1;
  g_cuda.step_capturing = 0;
  g_cuda.step_abort_capture = 0;
  g_cuda.step_sig = sig;
  g_cuda.step_num_in = num_in;
  g_cuda.step_num_out = num_out;
  g_cuda.act_pool_next = 0;
  g_cuda.host_map_count = 0;

  for (int i = 0; i < num_in; ++i) {
    g_cuda.step_in_ptrs[i] = in_ptrs[i];
    g_cuda.step_in_bytes[i] = in_bytes[i];
    g_cuda.step_in_mutated[i] = 0;
    CUdeviceptr d = cuda_ensure_raw(&g_cuda.d_step_in[i], &g_cuda.d_step_in_cap[i], in_bytes[i]);
    /* Skip re-uploading in-place GPU-resident KV caches when KEEP_KV_RESIDENT=1! */
    int skip_upload = (g_cuda.keep_kv_resident && g_cuda.kv_input_uploaded[i] &&
                       g_cuda.kv_input_tag[i] == in_ptrs[i]);
    if (in_bytes[i] > 0 && !skip_upload) {
      g_cuda.cuMemcpyHtoDAsync(d, in_ptrs[i], in_bytes[i], g_cuda.stream);
      g_cuda.stats.htod_ops++;
      g_cuda.stats.htod_bytes += in_bytes[i];
    }
  }
  for (int j = 0; j < num_out; ++j) {
    g_cuda.step_out_ptrs[j] = out_ptrs[j];
    g_cuda.step_out_bytes[j] = out_bytes[j];
    g_cuda.step_out_written[j] = 0;
    cuda_ensure_raw(&g_cuda.d_step_out[j], &g_cuda.d_step_out_cap[j], out_bytes[j]);
  }
}

static int32_t try_replay_scope_common(void) {
  if (!g_cuda.step_active || g_cuda.cur_gslot < 0) return 0;
  AetherGraphCacheEntry *ge = &g_cuda.gcache[g_cuda.cur_gslot];

  /* Steady-state Call 3+: replay captured CUDA Graph with 1 cuGraphLaunch! */
  if (g_cuda.enable_graph && ge->ready && ge->exec) {
    CUresult rc = g_cuda.cuGraphLaunch(ge->exec, g_cuda.stream);
    if (rc != 0) cuda_die("cuGraphLaunch(replay)", rc);
    for (int j = 0; j < g_cuda.step_num_out; ++j) {
      if (ge->out_written[j] && g_cuda.step_out_bytes[j] > 0) {
        g_cuda.cuMemcpyDtoHAsync(g_cuda.step_out_ptrs[j], g_cuda.d_step_out[j],
                                 g_cuda.step_out_bytes[j], g_cuda.stream);
        g_cuda.stats.dtoh_ops++;
        g_cuda.stats.dtoh_bytes += g_cuda.step_out_bytes[j];
      }
    }
    if (!g_cuda.keep_kv_resident) {
      for (int i = 0; i < g_cuda.step_num_in; ++i) {
        if (ge->in_mutated[i] && g_cuda.step_in_bytes[i] > 0) {
          g_cuda.cuMemcpyDtoHAsync((void *)g_cuda.step_in_ptrs[i], g_cuda.d_step_in[i],
                                   g_cuda.step_in_bytes[i], g_cuda.stream);
          g_cuda.stats.dtoh_ops++;
          g_cuda.stats.dtoh_bytes += g_cuda.step_in_bytes[i];
        }
      }
    }
    if ((rc = g_cuda.cuStreamSynchronize(g_cuda.stream)) != 0)
      cuda_die("cuStreamSynchronize(replay)", rc);
    g_cuda.stats.sync_count++;
    g_cuda.stats.graph_replays++;
    g_cuda.step_active = 0;
    g_cuda.chain_active = 0;
    return 1;
  }

  /* Call 2: Start CUDA Graph stream capture (all HBM slots already warmed up on Call 1!) */
  if (g_cuda.enable_graph && ge->warmed_up && !ge->ready) {
    CUresult rc = g_cuda.cuStreamBeginCapture(g_cuda.stream, 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */);
    if (rc == 0) {
      g_cuda.step_capturing = 1;
    }
  }
  return 0;
}

static void end_scope_common(void) {
  if (!g_cuda.step_active || g_cuda.cur_gslot < 0) return;
  AetherGraphCacheEntry *ge = &g_cuda.gcache[g_cuda.cur_gslot];

  CUresult rc;
  if (g_cuda.step_capturing) {
    CUgraph graph = NULL;
    rc = g_cuda.cuStreamEndCapture(g_cuda.stream, &graph);
    g_cuda.step_capturing = 0;
    if (rc == 0 && graph != NULL && !g_cuda.step_abort_capture) {
      CUgraphExec exec = NULL;
      if (g_cuda.cuGraphInstantiateWithFlags) {
        rc = g_cuda.cuGraphInstantiateWithFlags(&exec, graph, 0ULL);
      } else {
        rc = g_cuda.cuGraphInstantiateV2(&exec, graph, NULL, NULL, 0);
      }
      g_cuda.cuGraphDestroy(graph);
      if (rc == 0 && exec != NULL) {
        if (ge->exec) g_cuda.cuGraphExecDestroy(ge->exec);
        ge->exec = exec;
        ge->ready = 1;
        for (int j = 0; j < g_cuda.step_num_out; ++j)
          ge->out_written[j] = g_cuda.step_out_written[j];
        for (int i = 0; i < g_cuda.step_num_in; ++i)
          ge->in_mutated[i] = g_cuda.step_in_mutated[i];
        g_cuda.stats.graph_captures++;
        if ((rc = g_cuda.cuGraphLaunch(ge->exec, g_cuda.stream)) != 0)
          cuda_die("cuGraphLaunch(first)", rc);
      }
    } else if (graph) {
      g_cuda.cuGraphDestroy(graph);
    }
  } else {
    ge->warmed_up = 1;
  }

  for (int j = 0; j < g_cuda.step_num_out; ++j) {
    if (g_cuda.step_out_written[j] && g_cuda.step_out_bytes[j] > 0) {
      g_cuda.cuMemcpyDtoHAsync(g_cuda.step_out_ptrs[j], g_cuda.d_step_out[j],
                               g_cuda.step_out_bytes[j], g_cuda.stream);
      g_cuda.stats.dtoh_ops++;
      g_cuda.stats.dtoh_bytes += g_cuda.step_out_bytes[j];
    }
  }
  if (!g_cuda.keep_kv_resident) {
    for (int i = 0; i < g_cuda.step_num_in; ++i) {
      if (g_cuda.step_in_mutated[i] && g_cuda.step_in_bytes[i] > 0) {
        g_cuda.cuMemcpyDtoHAsync((void *)g_cuda.step_in_ptrs[i], g_cuda.d_step_in[i],
                                 g_cuda.step_in_bytes[i], g_cuda.stream);
        g_cuda.stats.dtoh_ops++;
        g_cuda.stats.dtoh_bytes += g_cuda.step_in_bytes[i];
      }
    }
  }
  if ((rc = g_cuda.cuStreamSynchronize(g_cuda.stream)) != 0)
    cuda_die("cuStreamSynchronize(end_step)", rc);
  g_cuda.stats.sync_count++;
  g_cuda.step_active = 0;
}

void aether_cuda_begin_step(const void *const *in_ptrs, const size_t *in_bytes, int32_t num_in,
                            void *const *out_ptrs, const size_t *out_bytes, int32_t num_out,
                            const void *const *w_ptrs, const size_t *w_bytes, int32_t num_weights) {
  cuda_ensure_init();
  if (g_cuda.chain_active) return; /* Nested inside an outer multi-layer chain scope! */
  if (!g_cuda.enable_resident || num_in > AETHER_STEP_IO_MAX || num_out > AETHER_STEP_IO_MAX) {
    g_cuda.step_active = 0;
    return;
  }
  uint64_t sig = 14695981039346656037ULL;
  sig = fnv1a_mix(sig, (uint64_t)num_in);
  sig = fnv1a_mix(sig, (uint64_t)num_out);
  sig = fnv1a_mix(sig, (uint64_t)num_weights);
  sig = fnv1a_mix(sig, (uint64_t)g_cuda.use_mma);
  for (int i = 0; i < num_in; ++i) sig = fnv1a_mix(sig, (uint64_t)in_bytes[i]);
  for (int j = 0; j < num_out; ++j) sig = fnv1a_mix(sig, (uint64_t)out_bytes[j]);
  for (int w = 0; w < num_weights; ++w) {
    sig = fnv1a_mix(sig, (uint64_t)(uintptr_t)w_ptrs[w]);
    sig = fnv1a_mix(sig, (uint64_t)w_bytes[w]);
  }
  begin_scope_common(in_ptrs, in_bytes, num_in, out_ptrs, out_bytes, num_out, sig);
}

int32_t aether_cuda_try_replay_graph(void) {
  if (g_cuda.chain_active) return 0; /* Outer chain owns graph capture/replay */
  return try_replay_scope_common();
}

void aether_cuda_end_step(void) {
  if (g_cuda.chain_active) return; /* Outer chain owns final DtoH + sync */
  end_scope_common();
}

/* Multi-layer chain scope: captures N consecutive Transformer layers (e.g. 28L)
 * into ONE single CUgraphExec with zero inter-layer PCIe sync! */
void aether_cuda_begin_chain(const void *const *in_ptrs, const size_t *in_bytes, int32_t num_in,
                             void *const *out_ptrs, const size_t *out_bytes, int32_t num_out,
                             uint64_t chain_sig) {
  cuda_ensure_init();
  if (!g_cuda.enable_resident || num_in > AETHER_STEP_IO_MAX || num_out > AETHER_STEP_IO_MAX) {
    g_cuda.chain_active = 0;
    g_cuda.step_active = 0;
    return;
  }
  uint64_t sig = fnv1a_mix(chain_sig ^ 0xA374E2C4A1ULL, (uint64_t)g_cuda.use_mma);
  for (int i = 0; i < num_in; ++i) sig = fnv1a_mix(sig, (uint64_t)in_bytes[i]);
  for (int j = 0; j < num_out; ++j) sig = fnv1a_mix(sig, (uint64_t)out_bytes[j]);
  g_cuda.chain_active = 1;
  begin_scope_common(in_ptrs, in_bytes, num_in, out_ptrs, out_bytes, num_out, sig);
}

int32_t aether_cuda_try_replay_chain(void) {
  if (!g_cuda.chain_active) return 0;
  return try_replay_scope_common();
}

void aether_cuda_end_chain(void) {
  if (!g_cuda.chain_active) return;
  end_scope_common();
  g_cuda.chain_active = 0;
}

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
    CUdeviceptr dB = resident_resolve_input(b_ptr, szB, 1, 1);
    CUdeviceptr dC = resident_resolve_output(c_ptr, szC, !beta_zero);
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
    } else {
      if (g_cuda.d_fp8_act_scratch_cap < (size_t)(M * K) && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dAq = cuda_ensure_raw(&g_cuda.d_fp8_act_scratch, &g_cuda.d_fp8_act_scratch_cap, (size_t)(M * K));
      int64_t tot = M * K;
      float inv_sc = 1.0f, sc_a = 1.0f;
      void *pc[4] = {&dA, &dAq, &inv_sc, &tot};
      g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_fp8_e4m3, (unsigned int)((tot + 255) / 256), 1, 1, 256, 1, 1, 0, g_cuda.stream, pc, NULL);
      unsigned int gx64 = (unsigned int)((N + 63) / 64), gy64 = (unsigned int)((M + 63) / 64);
      int split_k = 1;
      if (g_cuda.use_splitk && M <= 64 && gx64 * gy64 < 160 && K >= 2048) {
        split_k = (K >= 8192) ? 4 : 2;
      }
      if (split_k > 1) {
        size_t need_sk = (size_t)split_k * (size_t)M * (size_t)N * sizeof(float);
        if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
        CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
        void *ps[13] = {&dAq, &p_lda, &sc_a, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dSk, &M, &N, &K, &split_k};
        CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64_splitk, gx64, gy64, (unsigned int)split_k,
                                            128, 1, 1, 0, g_cuda.stream, ps, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(fp8_mma_splitk)", rc);
        CUdeviceptr dNull = 0;
        int64_t n0 = N, n1 = 0;
        int mode = 0;
        void *pr[11] = {&dSk, &dC, &dNull, &dNull, &M, &N, &n0, &n1, &split_k, &mode, &beta_zero};
        rc = g_cuda.cuLaunchKernel(g_cuda.fn_reduce_splitk, (unsigned int)((M * N + 255) / 256), 1, 1,
                                   256, 1, 1, 0, g_cuda.stream, pr, NULL);
        if (rc != 0) cuda_die("cuLaunchKernel(reduce_splitk)", rc);
      } else if (M <= 64) {
        void *p[14] = {&dAq, &p_lda, &sc_a, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dC, &p_ldc, &M, &N, &K, &beta_zero};
        g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma_m64, gx64, gy64, 1, 128, 1, 1, 0, g_cuda.stream, p, NULL);
      } else {
        void *p[14] = {&dAq, &p_lda, &sc_a, &dWnk, &p_ldw, &dSnk, &p_lds, &p_ue, &dC, &p_ldc, &M, &N, &K, &beta_zero};
        unsigned int gy128 = (unsigned int)((M + 127) / 128);
        g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_e4m3_mma, gx64, gy128, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
      }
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
    void *params[8] = {&dX, &p_ldx, &dW, &dY, &p_ldy, &M, &D, &eps};
    CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_rmsnorm, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, params, NULL);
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
    if (dS != dA) g_cuda.cuMemcpyDtoDAsync(dS, dA, sz, g_cuda.stream);
    void *p[10] = {&dS, &dB, &dW, &dN, &null_low, &M, &D, &eps, &do_add, &out_mode};
    g_cuda.cuLaunchKernel(g_cuda.fn_add_rmsnorm_fused, (unsigned int)M, 1, 1, 256, 1, 1, 0, g_cuda.stream, p, NULL);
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
    CUfunction fn_a = (g_cuda.keep_kv_resident && g_cuda.use_kv_bf16)
                          ? g_cuda.fn_mlir_paged_attn_bf16
                          : g_cuda.fn_mlir_paged_attn;
    CUresult rc = g_cuda.cuLaunchKernel(fn_a,
                                        (unsigned int)num_tok, (unsigned int)n_heads, 1,
                                        32, 8, 1, 0, g_cuda.stream, p, NULL);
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
      int split_k = (g_cuda.use_splitk && M <= 64 && gx64 * gy64 < 160 && K >= 2048) ? 2 : 1;
      size_t need_sk = (size_t)split_k * (size_t)M * (size_t)N2 * sizeof(float);
      if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
      int p_ue = 0;
      void *ps[13] = {&dAq, &p_lda, &sc_a, &dW2, &p_ldw, &dS2, &p_lds, &p_ue, &dSk, &M, &N2, &K, &split_k};
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64_splitk, gx64, gy64, (unsigned int)split_k,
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
      int split_k = (g_cuda.use_splitk && M <= 64 && gx64 * gy64 < 160 && K >= 2048) ? 2 : 1;
      size_t need_sk = (size_t)split_k * (size_t)M * (size_t)Ntot * sizeof(float);
      if (g_cuda.d_splitk_scratch_cap < need_sk && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
      CUdeviceptr dSk = cuda_ensure_raw(&g_cuda.d_splitk_scratch, &g_cuda.d_splitk_scratch_cap, need_sk);
      int p_ue = 0;
      void *ps[13] = {&dAq, &p_lda, &sc_a, &dW3, &p_ldw, &dS3, &p_lds, &p_ue, &dSk, &M, &Ntot, &K, &split_k};
      CUresult rc = g_cuda.cuLaunchKernel(g_cuda.fn_gemm_fp8_mma_m64_splitk, gx64, gy64, (unsigned int)split_k,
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
