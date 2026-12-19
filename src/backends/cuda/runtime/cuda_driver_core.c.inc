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
typedef void *CUevent;
typedef CUresult (*fn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuEventSynchronize)(CUevent);
typedef CUresult (*fn_cuEventElapsedTime)(float *, CUevent, CUevent);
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
  CUfunction fn_argmax_f32_i32;
  CUfunction fn_mlir_paged_attn_bf16_gqa128;
  CUfunction fn_gemm_fp8_mma_m64n32_f32in;
  CUfunction fn_gemm_fp8_mma_m64n16_swiglu_f32in;
  CUfunction fn_rmsnorm_d128_warp;
  CUfunction fn_add_rmsnorm_out_f32_fp8;
  CUfunction fn_fused_qk_norm_rope_kv_write;
  CUfunction fn_reduce_splitk_add_rmsnorm_out_f32_fp8;
  CUfunction fn_gemm_bf16_mma_m64_argmax;
  CUfunction fn_reduce_argmax_f32_i32;
  CUfunction fn_grouped_gemm_f32;
  CUfunction fn_grouped_gemv_bf16_f32;
  CUfunction fn_grouped_fp8_e4m3_mma_b128;
  CUfunction auto_fns[256];
  CUdeviceptr d_fp8_buf[2];
  size_t d_fp8_buf_cap[2];
  int fp8_buf_cur;
  CUdeviceptr fp8_cache_src;
  int64_t fp8_cache_elems;
  int use_splitk;
  int use_kv_bf16;
  int use_lmhead_bf16;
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

  fn_cuLaunchKernel real_cuLaunchKernel;
  fn_cuEventCreate cuEventCreate;
  fn_cuEventRecord cuEventRecord;
  fn_cuEventSynchronize cuEventSynchronize;
  fn_cuEventElapsedTime cuEventElapsedTime;
  CUevent prof_ev0, prof_ev1;
  int enable_profile;
  struct { CUfunction fn; const char *name; int calls; double total_ms; } prof_fns[64];
  int prof_nfn;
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

static CUresult aether_profile_launch_hook(
    CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem, CUstream stream, void **params, void **extra) {
  if (!g_cuda.enable_profile || g_cuda.step_capturing) {
    return g_cuda.real_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra);
  }
  g_cuda.cuEventRecord(g_cuda.prof_ev0, stream);
  CUresult rc = g_cuda.real_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra);
  g_cuda.cuEventRecord(g_cuda.prof_ev1, stream);
  g_cuda.cuEventSynchronize(g_cuda.prof_ev1);
  float ms = 0.0f;
  g_cuda.cuEventElapsedTime(&ms, g_cuda.prof_ev0, g_cuda.prof_ev1);
  for (int i = 0; i < g_cuda.prof_nfn; ++i) {
    if (g_cuda.prof_fns[i].fn == f) {
      g_cuda.prof_fns[i].calls++;
      g_cuda.prof_fns[i].total_ms += (double)ms;
      break;
    }
  }
  return rc;
}

static void aether_profile_dump_and_reset(void) {
  if (!g_cuda.enable_profile) return;
  double tot = 0.0;
  for (int i = 0; i < g_cuda.prof_nfn; ++i) tot += g_cuda.prof_fns[i].total_ms;
  if (tot <= 0.0) return;
  fprintf(stderr, "\n[AetherCUDA PROFILE] Total GPU kernel time = %.4f ms\n", tot);
  int order[64];
  for (int i = 0; i < g_cuda.prof_nfn; ++i) order[i] = i;
  for (int i = 0; i < g_cuda.prof_nfn; ++i) {
    for (int j = i + 1; j < g_cuda.prof_nfn; ++j) {
      if (g_cuda.prof_fns[order[j]].total_ms > g_cuda.prof_fns[order[i]].total_ms) {
        int t = order[i]; order[i] = order[j]; order[j] = t;
      }
    }
  }
  for (int k = 0; k < g_cuda.prof_nfn; ++k) {
    int i = order[k];
    if (g_cuda.prof_fns[i].calls == 0) continue;
    fprintf(stderr, "  %-42s calls=%4d  total=%7.4f ms (%5.1f%%)  avg=%6.2f us\n",
            g_cuda.prof_fns[i].name, g_cuda.prof_fns[i].calls, g_cuda.prof_fns[i].total_ms,
            100.0 * g_cuda.prof_fns[i].total_ms / tot,
            1000.0 * g_cuda.prof_fns[i].total_ms / g_cuda.prof_fns[i].calls);
    g_cuda.prof_fns[i].calls = 0;
    g_cuda.prof_fns[i].total_ms = 0.0;
  }
}

static CUfunction must_get_fn(const char *name) {
  CUfunction fn = NULL;
  CUresult rc = g_cuda.cuModuleGetFunction(&fn, g_cuda.mod, name);
  if (rc != 0) cuda_die(name, rc);
  if (g_cuda.prof_nfn < 64) {
    g_cuda.prof_fns[g_cuda.prof_nfn].fn = fn;
    g_cuda.prof_fns[g_cuda.prof_nfn].name = name;
    g_cuda.prof_fns[g_cuda.prof_nfn].calls = 0;
    g_cuda.prof_fns[g_cuda.prof_nfn].total_ms = 0.0;
    g_cuda.prof_nfn++;
  }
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
  g_cuda.fn_argmax_f32_i32 = must_get_fn("aether_ptx_argmax_f32_i32");
  g_cuda.fn_mlir_paged_attn_bf16_gqa128 = must_get_fn("aether_ptx_mlir_paged_attention_bf16_gqa128");
  g_cuda.fn_gemm_fp8_mma_m64n32_f32in = must_get_fn("aether_ptx_gemm_fp8_mma_m64n32_f32in");
  g_cuda.fn_gemm_fp8_mma_m64n16_swiglu_f32in = must_get_fn("aether_ptx_gemm_fp8_mma_m64n16_swiglu_f32in");
  g_cuda.fn_rmsnorm_d128_warp = must_get_fn("aether_ptx_rmsnorm_d128_warp_f32");
  g_cuda.fn_add_rmsnorm_out_f32_fp8 = must_get_fn("aether_ptx_add_rmsnorm_out_f32_fp8");
  g_cuda.fn_fused_qk_norm_rope_kv_write = must_get_fn("aether_ptx_fused_qk_norm_rope_kv_write");
  g_cuda.fn_reduce_splitk_add_rmsnorm_out_f32_fp8 = must_get_fn("aether_ptx_reduce_splitk_add_rmsnorm_out_f32_fp8");
  g_cuda.fn_gemm_bf16_mma_m64_argmax = must_get_fn("aether_ptx_gemm_bf16_mma_m64_argmax");
  g_cuda.fn_reduce_argmax_f32_i32 = must_get_fn("aether_ptx_reduce_argmax_f32_i32");
  g_cuda.fn_grouped_gemm_f32 = must_get_fn("aether_ptx_grouped_gemm_f32");
  g_cuda.fn_grouped_gemv_bf16_f32 = must_get_fn("aether_ptx_grouped_gemv_bf16_f32");
  g_cuda.fn_grouped_fp8_e4m3_mma_b128 = must_get_fn("aether_ptx_grouped_fp8_e4m3_mma_b128");
  const char *sk_env = getenv("AETHER_CUDA_SPLITK");
  g_cuda.use_splitk = (sk_env && sk_env[0] == '0') ? 0 : 1;
  const char *kvb_env = getenv("AETHER_CUDA_KV_BF16");
  g_cuda.use_kv_bf16 = (kvb_env && kvb_env[0] == '1') ? 1 : 0;
  const char *kv_env = getenv("AETHER_CUDA_KEEP_KV_RESIDENT");
  g_cuda.keep_kv_resident = (kv_env && kv_env[0] == '1') ? 1 : 0;

  const char *mma_env = getenv("AETHER_CUDA_MMA");
  g_cuda.use_mma = (mma_env && mma_env[0] == '1') ? 1 : 0;
  const char *lmbf_env = getenv("AETHER_CUDA_LMHEAD_BF16");
  g_cuda.use_lmhead_bf16 = lmbf_env ? (lmbf_env[0] == '1' ? 1 : 0) : g_cuda.use_mma;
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
  const char *prof_env = getenv("AETHER_CUDA_PROFILE");
  if (prof_env && prof_env[0] == '1') {
    g_cuda.cuEventCreate = (fn_cuEventCreate)dlsym(g_cuda.libcuda, "cuEventCreate");
    g_cuda.cuEventRecord = (fn_cuEventRecord)dlsym(g_cuda.libcuda, "cuEventRecord");
    g_cuda.cuEventSynchronize = (fn_cuEventSynchronize)dlsym(g_cuda.libcuda, "cuEventSynchronize");
    g_cuda.cuEventElapsedTime = (fn_cuEventElapsedTime)dlsym(g_cuda.libcuda, "cuEventElapsedTime");
    if (g_cuda.cuEventCreate && g_cuda.cuEventRecord && g_cuda.cuEventSynchronize && g_cuda.cuEventElapsedTime) {
      g_cuda.cuEventCreate(&g_cuda.prof_ev0, 0);
      g_cuda.cuEventCreate(&g_cuda.prof_ev1, 0);
      g_cuda.real_cuLaunchKernel = g_cuda.cuLaunchKernel;
      g_cuda.cuLaunchKernel = aether_profile_launch_hook;
      g_cuda.enable_profile = 1;
      g_cuda.enable_graph = 0;
    }
  }
  g_cuda.initialized = 1;
}

static void invalidate_other_graphs(int keep_slot) {
  for (int i = 0; i < AETHER_GRAPH_SLOTS; ++i) {
    if (i == keep_slot) continue;
    if (g_cuda.gcache[i].exec) {
      g_cuda.cuGraphExecDestroy(g_cuda.gcache[i].exec);
      g_cuda.gcache[i].exec = NULL;
    }
    g_cuda.gcache[i].ready = 0;
  }
}

static CUdeviceptr cuda_ensure_raw(CUdeviceptr *slot, size_t *cap, size_t bytes) {
  if (bytes == 0) bytes = 64;
  if (*cap < bytes) {
    int grew_existing = (*slot != 0);
    if (*slot) g_cuda.cuMemFree(*slot);
    CUresult rc = g_cuda.cuMemAlloc(slot, bytes);
    if (rc != 0) cuda_die("cuMemAlloc", rc);
    *cap = bytes;
    if (grew_existing) {
      invalidate_other_graphs(g_cuda.cur_gslot);
      if (g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
    }
  }
  return *slot;
}

static CUdeviceptr cuda_alloc_fp8_next(size_t bytes, CUdeviceptr src_f32, int64_t elems) {
  int slot = g_cuda.fp8_buf_cur ^ 1;
  if (g_cuda.d_fp8_buf_cap[slot] < bytes && g_cuda.step_capturing) g_cuda.step_abort_capture = 1;
  CUdeviceptr d = cuda_ensure_raw(&g_cuda.d_fp8_buf[slot], &g_cuda.d_fp8_buf_cap[slot], bytes);
  g_cuda.fp8_buf_cur = slot;
  g_cuda.fp8_cache_src = src_f32;
  g_cuda.fp8_cache_elems = elems;
  return d;
}

static CUdeviceptr cuda_get_or_quant_fp8_act(CUdeviceptr dA, int64_t elems) {
  if (g_cuda.fp8_cache_src == dA && g_cuda.fp8_cache_elems == elems &&
      g_cuda.d_fp8_buf[g_cuda.fp8_buf_cur] != 0) {
    return g_cuda.d_fp8_buf[g_cuda.fp8_buf_cur];
  }
  CUdeviceptr dAq = cuda_alloc_fp8_next((size_t)elems, dA, elems);
  float inv_sc = 1.0f;
  void *pc[4] = {&dA, &dAq, &inv_sc, &elems};
  unsigned int qgx = ((elems & 3) == 0) ? (unsigned int)((elems / 4 + 255) / 256)
                                        : (unsigned int)((elems + 255) / 256);
  g_cuda.cuLaunchKernel(g_cuda.fn_f32_to_fp8_e4m3, qgx, 1, 1, 256, 1, 1, 0, g_cuda.stream, pc, NULL);
  return dAq;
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
  g_cuda.fp8_cache_src = 0;
  g_cuda.fp8_cache_elems = 0;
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
  aether_profile_dump_and_reset();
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

