#define _POSIX_C_SOURCE 200809L
#include "aether/runtime.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define AETHER_MAX_TENSORS 1024
#define AETHER_MAX_ARGS 1024
#define AETHER_PATH_MAX 1024

typedef struct {
  char name[128];
  aether_dtype_t dtype;
  int32_t rank;
  int64_t dims[AETHER_MAX_RANK];
} TensorSpec;

typedef struct aether_backend_vtable {
  aether_status_t (*init)(aether_session_t *s);
  aether_status_t (*run)(aether_session_t *s,
                         const aether_tensor_desc_t *inputs, int32_t num_inputs,
                         aether_tensor_desc_t *outputs, int32_t num_outputs);
  void (*destroy)(aether_session_t *s);
} aether_backend_vtable_t;

struct aether_session {
  aether_backend_kind_t backend;
  const aether_backend_vtable_t *vtable;

  char package_dir[AETHER_PATH_MAX];
  char artifact_path[AETHER_PATH_MAX];
  char func_name[128];
  char c_symbol[160];
  char target_id[128];
  char qemu_bin[AETHER_PATH_MAX];

  int32_t num_threads;
  int32_t vlen_bits;

  int32_t num_inputs;
  TensorSpec input_specs[AETHER_MAX_TENSORS];

  int32_t num_weights;
  TensorSpec weight_specs[AETHER_MAX_TENSORS];
  aether_tensor_desc_t bound_weights[AETHER_MAX_TENSORS];
  int weight_bound[AETHER_MAX_TENSORS];

  int32_t num_outputs;
  TensorSpec output_specs[AETHER_MAX_TENSORS];

  int64_t workspace_bytes;
  int64_t sram_workspace_bytes;
  int64_t ddr_workspace_bytes;
  void *sram_ws_ptr;
  void *ddr_ws_ptr;

  /* x86_cpu backend state */
  void *dl_handle;
  void *fn_ptr;
  void (*entry_packed)(void **);
  int32_t cuda_full_graph;
  void (*cuda_begin_step)(const void *const *, const size_t *, int32_t,
                          void *const *, const size_t *, int32_t,
                          const void *const *, const size_t *, int32_t);
  int32_t (*cuda_try_replay_graph)(void);
  void (*cuda_end_step)(void);
};

/* --- Public Helpers --- */
aether_session_options_t aether_session_options_default(void) {
  aether_session_options_t opts;
  opts.num_threads = 1;
  opts.qemu_bin = NULL;
  return opts;
}

const char *aether_status_string(aether_status_t st) {
  switch (st) {
    case AETHER_OK: return "AETHER_OK";
    case AETHER_ERR_INVALID_ARG: return "AETHER_ERR_INVALID_ARG";
    case AETHER_ERR_IO: return "AETHER_ERR_IO";
    case AETHER_ERR_PARSE: return "AETHER_ERR_PARSE";
    case AETHER_ERR_DLOPEN: return "AETHER_ERR_DLOPEN";
    case AETHER_ERR_BACKEND: return "AETHER_ERR_BACKEND";
    case AETHER_ERR_MISSING_WEIGHT: return "AETHER_ERR_MISSING_WEIGHT";
    case AETHER_ERR_SHAPE_MISMATCH: return "AETHER_ERR_SHAPE_MISMATCH";
    case AETHER_ERR_EXEC: return "AETHER_ERR_EXEC";
    case AETHER_ERR_OOM: return "AETHER_ERR_OOM";
    case AETHER_ERR_UNSAFE_ROLLBACK: return "AETHER_ERR_UNSAFE_ROLLBACK";
  }
  return "AETHER_ERR_UNKNOWN";
}

const char *aether_backend_name(aether_backend_kind_t kind) {
  switch (kind) {
    case AETHER_BACKEND_X86_CPU: return "x86_cpu";
    case AETHER_BACKEND_RISCV_GC: return "riscv_gc";
    case AETHER_BACKEND_RISCV_GCV: return "riscv_gcv";
    case AETHER_BACKEND_NPU_SIM: return "npu_sim";
    case AETHER_BACKEND_CUDA: return "cuda";
    default: return "unknown";
  }
}

size_t aether_dtype_size(aether_dtype_t dt) {
  switch (dt) {
    case AETHER_DTYPE_F32: return 4;
    case AETHER_DTYPE_F64: return 8;
    case AETHER_DTYPE_I64: return 8;
    case AETHER_DTYPE_I32: return 4;
    case AETHER_DTYPE_I8: return 1;
    case AETHER_DTYPE_U8: return 1;
  }
  return 4;
}

static aether_dtype_t parse_dtype(const char *s) {
  if (strcmp(s, "f32") == 0) return AETHER_DTYPE_F32;
  if (strcmp(s, "f64") == 0) return AETHER_DTYPE_F64;
  if (strcmp(s, "i64") == 0) return AETHER_DTYPE_I64;
  if (strcmp(s, "i32") == 0) return AETHER_DTYPE_I32;
  if (strcmp(s, "i8") == 0) return AETHER_DTYPE_I8;
  if (strcmp(s, "u8") == 0) return AETHER_DTYPE_U8;
  return AETHER_DTYPE_F32;
}

/* --- Minimal Zero-Dependency JSON Scanners (for aether_package.json & runtime_abi.json) --- */
static char *read_entire_file(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  long sz = ftell(f);
  if (sz < 0 || sz > (16L << 20)) { fclose(f); return NULL; }
  rewind(f);
  char *buf = (char *)malloc((size_t)sz + 1);
  if (!buf) { fclose(f); return NULL; }
  if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
    free(buf);
    fclose(f);
    return NULL;
  }
  buf[sz] = '\0';
  fclose(f);
  return buf;
}

static const char *skip_ws(const char *p) {
  while (*p && isspace((unsigned char)*p)) ++p;
  return p;
}

static const char *find_json_key_in_range(const char *start, const char *end, const char *key) {
  char pat[160];
  int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
  if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
  const char *p = start;
  while (p < end) {
    const char *hit = strstr(p, pat);
    if (!hit || hit >= end) return NULL;
    const char *after = skip_ws(hit + n);
    if (after < end && *after == ':') {
      return skip_ws(after + 1);
    }
    p = hit + n;
  }
  return NULL;
}

static int json_get_string_in_range(const char *start, const char *end, const char *key,
                                    char *out, size_t out_sz) {
  const char *v = find_json_key_in_range(start, end, key);
  if (!v || v >= end || *v != '"') return 0;
  ++v;
  size_t i = 0;
  while (v < end && *v && *v != '"') {
    if (*v == '\\' && (v + 1) < end) ++v;
    if (i + 1 < out_sz) out[i++] = *v;
    ++v;
  }
  out[i] = '\0';
  return 1;
}

static int json_get_i64_in_range(const char *start, const char *end, const char *key, int64_t *out) {
  const char *v = find_json_key_in_range(start, end, key);
  if (!v || v >= end) return 0;
  if (*v != '-' && !isdigit((unsigned char)*v)) return 0;
  char *ep = NULL;
  long long val = strtoll(v, &ep, 10);
  if (ep == v) return 0;
  *out = (int64_t)val;
  return 1;
}

static const char *find_matching_bracket(const char *open_p, const char *end, char open_c, char close_c) {
  int depth = 0;
  int in_str = 0;
  for (const char *p = open_p; p < end && *p; ++p) {
    if (*p == '"' && (p == open_p || *(p - 1) != '\\')) {
      in_str = !in_str;
      continue;
    }
    if (in_str) continue;
    if (*p == open_c) depth++;
    else if (*p == close_c) {
      depth--;
      if (depth == 0) return p;
    }
  }
  return NULL;
}

static int parse_tensor_spec_array(const char *json, const char *end, const char *key,
                                   TensorSpec *out_specs, int32_t *out_count) {
  *out_count = 0;
  const char *v = find_json_key_in_range(json, end, key);
  if (!v || v >= end || *v != '[') return 0;
  const char *arr_end = find_matching_bracket(v, end, '[', ']');
  if (!arr_end) return 0;

  const char *p = v + 1;
  while (p < arr_end) {
    p = skip_ws(p);
    if (p >= arr_end) break;
    if (*p == ',') { ++p; continue; }
    if (*p != '{') break;
    const char *obj_end = find_matching_bracket(p, arr_end, '{', '}');
    if (!obj_end) return 0;
    if (*out_count >= AETHER_MAX_TENSORS) return 0;

    TensorSpec *sp = &out_specs[*out_count];
    memset(sp, 0, sizeof(*sp));
    json_get_string_in_range(p, obj_end, "name", sp->name, sizeof(sp->name));
    char dt_buf[32] = "f32";
    json_get_string_in_range(p, obj_end, "dtype", dt_buf, sizeof(dt_buf));
    sp->dtype = parse_dtype(dt_buf);

    const char *dv = find_json_key_in_range(p, obj_end, "dims");
    if (dv && *dv == '[') {
      const char *dend = find_matching_bracket(dv, obj_end, '[', ']');
      if (dend) {
        const char *q = dv + 1;
        while (q < dend && sp->rank < AETHER_MAX_RANK) {
          q = skip_ws(q);
          if (q >= dend) break;
          if (*q == ',') { ++q; continue; }
          char *ep = NULL;
          long long dim = strtoll(q, &ep, 10);
          if (ep == q) break;
          sp->dims[sp->rank++] = (int64_t)dim;
          q = ep;
        }
      }
    }
    (*out_count)++;
    p = obj_end + 1;
  }
  return 1;
}

static int64_t tensor_numel(const aether_tensor_desc_t *t) {
  int64_t n = 1;
  for (int32_t d = 0; d < t->rank; ++d) {
    if (t->shape[d] < 0) return -1;
    n *= t->shape[d];
  }
  return n;
}

static aether_status_t validate_tensor_against_spec(const aether_tensor_desc_t *t, const TensorSpec *sp) {
  if (!t || !t->data) return AETHER_ERR_INVALID_ARG;
  if (t->rank != sp->rank) return AETHER_ERR_SHAPE_MISMATCH;
  if (t->dtype != sp->dtype) {
    /* Allow u8 <-> i8 raw byte aliasing for FP8/UE8M0 weights */
    if (!((t->dtype == AETHER_DTYPE_U8 && sp->dtype == AETHER_DTYPE_I8) ||
          (t->dtype == AETHER_DTYPE_I8 && sp->dtype == AETHER_DTYPE_U8))) {
      return AETHER_ERR_SHAPE_MISMATCH;
    }
  }
  for (int32_t d = 0; d < sp->rank; ++d) {
    if (sp->dims[d] >= 0 && t->shape[d] != sp->dims[d]) return AETHER_ERR_SHAPE_MISMATCH;
  }
  return AETHER_OK;
}

/* ============================================================================
 * Backend 1: Native x86_64 `.so` (`dlopen` + MLIR C-ABI StridedMemRef)
 * ============================================================================ */

/* MLIR C-Interface StridedMemRefType<T, Rank>:
 * { void *allocated; void *aligned; int64_t offset; int64_t sizes[R]; int64_t strides[R]; }
 */
typedef struct {
  void *allocated;
  void *aligned;
  int64_t offset;
  int64_t dims_and_strides[2 * AETHER_MAX_RANK];
} GenericMemRefDesc;

static void fill_memref_desc(GenericMemRefDesc *d, void *data, int32_t rank, const int64_t *shape) {
  memset(d, 0, sizeof(*d));
  d->allocated = data;
  d->aligned = data;
  d->offset = 0;
  int64_t stride = 1;
  for (int32_t i = rank - 1; i >= 0; --i) {
    d->dims_and_strides[i] = shape[i];
    d->dims_and_strides[rank + i] = stride;
    stride *= shape[i];
  }
}

static aether_status_t invoke_ciface_ptrs(void *fn, void **a, int n) {
  switch (n) {
    case 1: ((void (*)(void*))fn)(a[0]); return AETHER_OK;
    case 2: ((void (*)(void*,void*))fn)(a[0],a[1]); return AETHER_OK;
    case 3: ((void (*)(void*,void*,void*))fn)(a[0],a[1],a[2]); return AETHER_OK;
    case 4: ((void (*)(void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3]); return AETHER_OK;
    case 5: ((void (*)(void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4]); return AETHER_OK;
    case 6: ((void (*)(void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5]); return AETHER_OK;
    case 7: ((void (*)(void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6]); return AETHER_OK;
    case 8: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7]); return AETHER_OK;
    case 9: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8]); return AETHER_OK;
    case 10: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]); return AETHER_OK;
    case 11: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10]); return AETHER_OK;
    case 12: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11]); return AETHER_OK;
    case 13: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12]); return AETHER_OK;
    case 14: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12],a[13]); return AETHER_OK;
    case 15: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12],a[13],a[14]); return AETHER_OK;
    case 16: ((void (*)(void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*))fn)(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12],a[13],a[14],a[15]); return AETHER_OK;
    default: return AETHER_ERR_EXEC;
  }
}

static aether_status_t x86_init(aether_session_t *s) {
  s->dl_handle = dlopen(s->artifact_path, RTLD_NOW | RTLD_LOCAL);
  if (!s->dl_handle) return AETHER_ERR_DLOPEN;
  s->fn_ptr = dlsym(s->dl_handle, s->c_symbol);
  { union { void *p; void (*fn)(void **); } up; up.p = dlsym(s->dl_handle, "aether_entry_packed"); s->entry_packed = up.fn; }
  if (!s->fn_ptr) {
    dlclose(s->dl_handle);
    s->dl_handle = NULL;
    return AETHER_ERR_DLOPEN;
  }
  if (s->backend == AETHER_BACKEND_CUDA && s->cuda_full_graph) {
    union { void *p; void (*fn)(const void *const *, const size_t *, int32_t,
                                void *const *, const size_t *, int32_t,
                                const void *const *, const size_t *, int32_t); } u1;
    union { void *p; int32_t (*fn)(void); } u2;
    union { void *p; void (*fn)(void); } u3;
    u1.p = dlsym(s->dl_handle, "aether_cuda_begin_step");
    u2.p = dlsym(s->dl_handle, "aether_cuda_try_replay_graph");
    u3.p = dlsym(s->dl_handle, "aether_cuda_end_step");
    if (u1.p && u2.p && u3.p) {
      s->cuda_begin_step = u1.fn;
      s->cuda_try_replay_graph = u2.fn;
      s->cuda_end_step = u3.fn;
    }
  }
  if (s->sram_workspace_bytes > 0) {
    if (posix_memalign(&s->sram_ws_ptr, 64, (size_t)s->sram_workspace_bytes) != 0) return AETHER_ERR_OOM;
    memset(s->sram_ws_ptr, 0, (size_t)s->sram_workspace_bytes);
  }
  if (s->ddr_workspace_bytes > 0) {
    if (posix_memalign(&s->ddr_ws_ptr, 64, (size_t)s->ddr_workspace_bytes) != 0) return AETHER_ERR_OOM;
    memset(s->ddr_ws_ptr, 0, (size_t)s->ddr_workspace_bytes);
  }
  return AETHER_OK;
}

static aether_status_t x86_run(aether_session_t *s,
                               const aether_tensor_desc_t *inputs, int32_t num_inputs,
                               aether_tensor_desc_t *outputs, int32_t num_outputs) {
  GenericMemRefDesc descs[AETHER_MAX_ARGS];
  void *ptrs[AETHER_MAX_ARGS];
  int idx = 0;

  for (int32_t i = 0; i < num_inputs; ++i) {
    fill_memref_desc(&descs[idx], inputs[i].data, inputs[i].rank, inputs[i].shape);
    ptrs[idx] = &descs[idx];
    idx++;
  }
  for (int32_t i = 0; i < s->num_weights; ++i) {
    fill_memref_desc(&descs[idx], s->bound_weights[i].data, s->bound_weights[i].rank, s->bound_weights[i].shape);
    ptrs[idx] = &descs[idx];
    idx++;
  }
  for (int32_t i = 0; i < num_outputs; ++i) {
    fill_memref_desc(&descs[idx], outputs[i].data, outputs[i].rank, outputs[i].shape);
    ptrs[idx] = &descs[idx];
    idx++;
  }
  if (s->sram_ws_ptr && s->sram_workspace_bytes > 0) {
    int64_t ws_sh[1] = {s->sram_workspace_bytes};
    fill_memref_desc(&descs[idx], s->sram_ws_ptr, 1, ws_sh);
    ptrs[idx] = &descs[idx];
    idx++;
  }
  if (s->ddr_ws_ptr && s->ddr_workspace_bytes > 0) {
    int64_t ws_sh[1] = {s->ddr_workspace_bytes};
    fill_memref_desc(&descs[idx], s->ddr_ws_ptr, 1, ws_sh);
    ptrs[idx] = &descs[idx];
    idx++;
  }
  if (s->cuda_begin_step && s->cuda_try_replay_graph && s->cuda_end_step) {
    const void *in_p[AETHER_MAX_ARGS];
    size_t in_b[AETHER_MAX_ARGS];
    void *out_p[AETHER_MAX_ARGS];
    size_t out_b[AETHER_MAX_ARGS];
    const void *w_p[AETHER_MAX_ARGS];
    size_t w_b[AETHER_MAX_ARGS];
    for (int32_t i = 0; i < num_inputs; ++i) {
      in_p[i] = inputs[i].data;
      in_b[i] = (size_t)tensor_numel(&inputs[i]) * aether_dtype_size(inputs[i].dtype);
    }
    for (int32_t i = 0; i < num_outputs; ++i) {
      out_p[i] = outputs[i].data;
      out_b[i] = (size_t)tensor_numel(&outputs[i]) * aether_dtype_size(outputs[i].dtype);
    }
    for (int32_t i = 0; i < s->num_weights; ++i) {
      w_p[i] = s->bound_weights[i].data;
      w_b[i] = (size_t)tensor_numel(&s->bound_weights[i]) * aether_dtype_size(s->bound_weights[i].dtype);
    }
    s->cuda_begin_step(in_p, in_b, num_inputs, out_p, out_b, num_outputs, w_p, w_b, s->num_weights);
    if (s->cuda_try_replay_graph()) {
      return AETHER_OK;
    }
    aether_status_t st = s->entry_packed ? (s->entry_packed(ptrs), AETHER_OK) : invoke_ciface_ptrs(s->fn_ptr, ptrs, idx);
    s->cuda_end_step();
    return st;
  }
  return s->entry_packed ? (s->entry_packed(ptrs), AETHER_OK) : invoke_ciface_ptrs(s->fn_ptr, ptrs, idx);
}

static void x86_destroy(aether_session_t *s) {
  if (s->dl_handle) { dlclose(s->dl_handle); s->dl_handle = NULL; }
  free(s->sram_ws_ptr); s->sram_ws_ptr = NULL;
  free(s->ddr_ws_ptr); s->ddr_ws_ptr = NULL;
}

static const aether_backend_vtable_t g_x86_vtable = {x86_init, x86_run, x86_destroy};

/* ============================================================================
 * Backend 2: RISC-V 64-bit ELF (`RV64GC` / `RV64GCV` RVV 1.0 via POSIX pipes)
 * ============================================================================ */
static int write_all_fd(int fd, const void *buf, size_t n) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t off = 0;
  while (off < n) {
    ssize_t w = write(fd, p + off, n - off);
    if (w <= 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    off += (size_t)w;
  }
  return 0;
}

static int read_all_fd(int fd, void *buf, size_t n) {
  uint8_t *p = (uint8_t *)buf;
  size_t off = 0;
  while (off < n) {
    ssize_t r = read(fd, p + off, n - off);
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      return -1;
    }
    off += (size_t)r;
  }
  return 0;
}

static aether_status_t riscv_init(aether_session_t *s) {
  if (access(s->artifact_path, X_OK) != 0) return AETHER_ERR_IO;
  if (s->qemu_bin[0] == '\0') {
    const char *home = getenv("HOME");
    if (home) {
      snprintf(s->qemu_bin, sizeof(s->qemu_bin), "%s/.local/bin/qemu-riscv64", home);
      if (access(s->qemu_bin, X_OK) != 0) s->qemu_bin[0] = '\0';
    }
    if (s->qemu_bin[0] == '\0') {
      snprintf(s->qemu_bin, sizeof(s->qemu_bin), "/usr/bin/qemu-riscv64");
    }
  }
  return AETHER_OK;
}

static aether_status_t riscv_run(aether_session_t *s,
                                 const aether_tensor_desc_t *inputs, int32_t num_inputs,
                                 aether_tensor_desc_t *outputs, int32_t num_outputs) {
  int in_pipe[2], out_pipe[2];
  if (pipe(in_pipe) != 0) return AETHER_ERR_EXEC;
  if (pipe(out_pipe) != 0) {
    close(in_pipe[0]); close(in_pipe[1]);
    return AETHER_ERR_EXEC;
  }

  pid_t pid = fork();
  if (pid < 0) {
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    return AETHER_ERR_EXEC;
  }
  if (pid == 0) {
    dup2(in_pipe[0], STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    char th_buf[16];
    snprintf(th_buf, sizeof(th_buf), "%d", s->num_threads > 0 ? s->num_threads : 1);
    setenv("AETHER_RV_THREADS", th_buf, 1);

    char cpu_arg[64];
    char *argv[6];
    int ai = 0;
    argv[ai++] = s->qemu_bin;
    if (s->backend == AETHER_BACKEND_RISCV_GCV) {
      snprintf(cpu_arg, sizeof(cpu_arg), "rv64,v=true,vlen=%d", s->vlen_bits > 0 ? s->vlen_bits : 256);
      static char cpu_flag[] = "-cpu";
      argv[ai++] = cpu_flag;
      argv[ai++] = cpu_arg;
    }
    argv[ai++] = s->artifact_path;
    argv[ai++] = NULL;
    execv(s->qemu_bin, argv);
    _exit(127);
  }

  close(in_pipe[0]);
  close(out_pipe[1]);

  int err = 0;
  for (int32_t i = 0; i < num_inputs && !err; ++i) {
    if (inputs[i].rank > 0)
      err |= write_all_fd(in_pipe[1], inputs[i].shape, (size_t)inputs[i].rank * sizeof(int64_t));
    int64_t n = tensor_numel(&inputs[i]);
    err |= write_all_fd(in_pipe[1], inputs[i].data, (size_t)n * aether_dtype_size(inputs[i].dtype));
  }
  for (int32_t i = 0; i < s->num_weights && !err; ++i) {
    const aether_tensor_desc_t *w = &s->bound_weights[i];
    if (w->rank > 0)
      err |= write_all_fd(in_pipe[1], w->shape, (size_t)w->rank * sizeof(int64_t));
    int64_t n = tensor_numel(w);
    err |= write_all_fd(in_pipe[1], w->data, (size_t)n * aether_dtype_size(w->dtype));
  }
  for (int32_t i = 0; i < num_outputs && !err; ++i) {
    if (outputs[i].rank > 0)
      err |= write_all_fd(in_pipe[1], outputs[i].shape, (size_t)outputs[i].rank * sizeof(int64_t));
  }
  close(in_pipe[1]);

  for (int32_t i = 0; i < num_outputs && !err; ++i) {
    int64_t n = tensor_numel(&outputs[i]);
    err |= read_all_fd(out_pipe[0], outputs[i].data, (size_t)n * aether_dtype_size(outputs[i].dtype));
  }
  close(out_pipe[0]);

  int status = 0;
  waitpid(pid, &status, 0);
  if (err || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return AETHER_ERR_EXEC;
  return AETHER_OK;
}

static void riscv_destroy(aether_session_t *s) { (void)s; }

static const aether_backend_vtable_t g_riscv_vtable = {riscv_init, riscv_run, riscv_destroy};

/* ============================================================================
 * Public Session Lifecycle API
 * ============================================================================ */
aether_status_t aether_session_create(const char *package_path,
                                      const aether_session_options_t *opts,
                                      aether_session_t **out_session) {
  if (!package_path || !out_session) return AETHER_ERR_INVALID_ARG;
  *out_session = NULL;

  char pkg_json_path[AETHER_PATH_MAX];
  char pkg_dir[AETHER_PATH_MAX];
  size_t plen = strlen(package_path);
  if (plen >= 5 && strcmp(package_path + plen - 5, ".json") == 0) {
    snprintf(pkg_json_path, sizeof(pkg_json_path), "%s", package_path);
    const char *slash = strrchr(package_path, '/');
    if (slash) {
      size_t dlen = (size_t)(slash - package_path);
      if (dlen >= sizeof(pkg_dir)) dlen = sizeof(pkg_dir) - 1;
      memcpy(pkg_dir, package_path, dlen);
      pkg_dir[dlen] = '\0';
    } else {
      snprintf(pkg_dir, sizeof(pkg_dir), ".");
    }
  } else {
    snprintf(pkg_dir, sizeof(pkg_dir), "%s", package_path);
    snprintf(pkg_json_path, sizeof(pkg_json_path), "%s/aether_package.json", package_path);
  }

  char *pkg_txt = read_entire_file(pkg_json_path);
  if (!pkg_txt) return AETHER_ERR_IO;
  const char *pkg_end = pkg_txt + strlen(pkg_txt);

  char ver[64] = {0};
  if (!json_get_string_in_range(pkg_txt, pkg_end, "package_version", ver, sizeof(ver)) ||
      strcmp(ver, AETHER_RUNTIME_API_VERSION) != 0) {
    free(pkg_txt);
    return AETHER_ERR_PARSE;
  }

  char backend_str[64] = {0};
  char abi_rel[AETHER_PATH_MAX] = {0};
  char art_rel[AETHER_PATH_MAX] = {0};
  if (!json_get_string_in_range(pkg_txt, pkg_end, "backend", backend_str, sizeof(backend_str)) ||
      !json_get_string_in_range(pkg_txt, pkg_end, "runtime_abi_path", abi_rel, sizeof(abi_rel)) ||
      !json_get_string_in_range(pkg_txt, pkg_end, "artifact_path", art_rel, sizeof(art_rel))) {
    free(pkg_txt);
    return AETHER_ERR_PARSE;
  }

  aether_session_t *s = (aether_session_t *)calloc(1, sizeof(aether_session_t));
  if (!s) { free(pkg_txt); return AETHER_ERR_OOM; }
  snprintf(s->package_dir, sizeof(s->package_dir), "%s", pkg_dir);
  json_get_string_in_range(pkg_txt, pkg_end, "target_id", s->target_id, sizeof(s->target_id));

  if (art_rel[0] == '/') snprintf(s->artifact_path, sizeof(s->artifact_path), "%s", art_rel);
  else snprintf(s->artifact_path, sizeof(s->artifact_path), "%s/%s", pkg_dir, art_rel);

  char abi_full[AETHER_PATH_MAX];
  if (abi_rel[0] == '/') snprintf(abi_full, sizeof(abi_full), "%s", abi_rel);
  else snprintf(abi_full, sizeof(abi_full), "%s/%s", pkg_dir, abi_rel);
  free(pkg_txt);

  if (strcmp(backend_str, "x86_cpu") == 0) {
    s->backend = AETHER_BACKEND_X86_CPU;
    s->vtable = &g_x86_vtable;
  } else if (strcmp(backend_str, "cuda") == 0) {
    s->backend = AETHER_BACKEND_CUDA;
    s->vtable = &g_x86_vtable;
  } else if (strcmp(backend_str, "riscv_gc") == 0) {
    s->backend = AETHER_BACKEND_RISCV_GC;
    s->vtable = &g_riscv_vtable;
  } else if (strcmp(backend_str, "riscv_gcv") == 0) {
    s->backend = AETHER_BACKEND_RISCV_GCV;
    s->vtable = &g_riscv_vtable;
  } else {
    free(s);
    return AETHER_ERR_BACKEND;
  }

  if (opts) {
    s->num_threads = opts->num_threads > 0 ? opts->num_threads : 1;
    if (opts->qemu_bin) snprintf(s->qemu_bin, sizeof(s->qemu_bin), "%s", opts->qemu_bin);
  } else {
    s->num_threads = 1;
  }

  char *abi_txt = read_entire_file(abi_full);
  if (!abi_txt) { free(s); return AETHER_ERR_IO; }
  const char *abi_end = abi_txt + strlen(abi_txt);

  json_get_string_in_range(abi_txt, abi_end, "func_name", s->func_name, sizeof(s->func_name));
  json_get_string_in_range(abi_txt, abi_end, "c_symbol", s->c_symbol, sizeof(s->c_symbol));
  int64_t vlen = 0;
  if (json_get_i64_in_range(abi_txt, abi_end, "vlen_bits", &vlen)) s->vlen_bits = (int32_t)vlen;
  json_get_i64_in_range(abi_txt, abi_end, "workspace_bytes", &s->workspace_bytes);
  if (!json_get_i64_in_range(abi_txt, abi_end, "sram_workspace_bytes", &s->sram_workspace_bytes))
    s->sram_workspace_bytes = s->workspace_bytes;
  json_get_i64_in_range(abi_txt, abi_end, "ddr_workspace_bytes", &s->ddr_workspace_bytes);

  parse_tensor_spec_array(abi_txt, abi_end, "user_inputs", s->input_specs, &s->num_inputs);
  parse_tensor_spec_array(abi_txt, abi_end, "weight_args", s->weight_specs, &s->num_weights);
  parse_tensor_spec_array(abi_txt, abi_end, "outputs", s->output_specs, &s->num_outputs);
  if (strstr(abi_txt, "\"cuda_full_graph\": true") != NULL) s->cuda_full_graph = 1;
  free(abi_txt);

  aether_status_t st = s->vtable->init(s);
  if (st != AETHER_OK) {
    aether_session_destroy(s);
    return st;
  }
  *out_session = s;
  return AETHER_OK;
}

aether_status_t aether_session_set_weight(aether_session_t *s,
                                          const char *weight_name,
                                          const aether_tensor_desc_t *tensor) {
  if (!s || !weight_name || !tensor) return AETHER_ERR_INVALID_ARG;
  for (int32_t i = 0; i < s->num_weights; ++i) {
    if (strcmp(s->weight_specs[i].name, weight_name) == 0) {
      aether_status_t st = validate_tensor_against_spec(tensor, &s->weight_specs[i]);
      if (st != AETHER_OK) return st;
      s->bound_weights[i] = *tensor;
      s->weight_bound[i] = 1;
      return AETHER_OK;
    }
  }
  return AETHER_ERR_MISSING_WEIGHT;
}

aether_status_t aether_session_run(aether_session_t *s,
                                   const aether_tensor_desc_t *inputs,
                                   int32_t num_inputs,
                                   aether_tensor_desc_t *outputs,
                                   int32_t num_outputs) {
  if (!s || !s->vtable) return AETHER_ERR_INVALID_ARG;
  if (num_inputs != s->num_inputs || num_outputs != s->num_outputs) return AETHER_ERR_SHAPE_MISMATCH;
  for (int32_t i = 0; i < num_inputs; ++i) {
    aether_status_t st = validate_tensor_against_spec(&inputs[i], &s->input_specs[i]);
    if (st != AETHER_OK) return st;
  }
  for (int32_t i = 0; i < s->num_weights; ++i) {
    if (!s->weight_bound[i]) return AETHER_ERR_MISSING_WEIGHT;
  }
  for (int32_t i = 0; i < num_outputs; ++i) {
    aether_status_t st = validate_tensor_against_spec(&outputs[i], &s->output_specs[i]);
    if (st != AETHER_OK) return st;
  }
  return s->vtable->run(s, inputs, num_inputs, outputs, num_outputs);
}

aether_status_t aether_session_get_info(const aether_session_t *s, aether_session_info_t *out_info) {
  if (!s || !out_info) return AETHER_ERR_INVALID_ARG;
  memset(out_info, 0, sizeof(*out_info));
  out_info->backend = s->backend;
  out_info->num_inputs = s->num_inputs;
  out_info->num_weights = s->num_weights;
  out_info->num_outputs = s->num_outputs;
  out_info->workspace_bytes = s->workspace_bytes;
  out_info->sram_workspace_bytes = s->sram_workspace_bytes;
  out_info->ddr_workspace_bytes = s->ddr_workspace_bytes;
  out_info->vlen_bits = s->vlen_bits;
  snprintf(out_info->func_name, sizeof(out_info->func_name), "%s", s->func_name);
  snprintf(out_info->target_id, sizeof(out_info->target_id), "%s", s->target_id);
  return AETHER_OK;
}

void *aether_session_get_native_handle(const aether_session_t *s) {
  return s ? s->dl_handle : NULL;
}

void aether_session_destroy(aether_session_t *s) {
  if (!s) return;
  if (s->vtable && s->vtable->destroy) s->vtable->destroy(s);
  free(s);
}

static void fill_spec_info(const TensorSpec *src, aether_tensor_spec_info_t *dst) {
  memset(dst, 0, sizeof(*dst));
  snprintf(dst->name, sizeof(dst->name), "%s", src->name);
  dst->dtype = src->dtype;
  dst->rank = src->rank;
  size_t numel = 1;
  for (int32_t i = 0; i < src->rank && i < AETHER_MAX_RANK; ++i) {
    dst->shape[i] = src->dims[i];
    if (src->dims[i] > 0) numel *= (size_t)src->dims[i];
  }
  dst->numel = numel;
  dst->nbytes = numel * aether_dtype_size(src->dtype);
}

aether_status_t aether_session_get_input_spec(const aether_session_t *s,
                                              int32_t index,
                                              aether_tensor_spec_info_t *out_spec) {
  if (!s || !out_spec || index < 0 || index >= s->num_inputs) return AETHER_ERR_INVALID_ARG;
  fill_spec_info(&s->input_specs[index], out_spec);
  return AETHER_OK;
}

aether_status_t aether_session_get_weight_spec(const aether_session_t *s,
                                               int32_t index,
                                               aether_tensor_spec_info_t *out_spec) {
  if (!s || !out_spec || index < 0 || index >= s->num_weights) return AETHER_ERR_INVALID_ARG;
  fill_spec_info(&s->weight_specs[index], out_spec);
  return AETHER_OK;
}

aether_status_t aether_session_get_output_spec(const aether_session_t *s,
                                               int32_t index,
                                               aether_tensor_spec_info_t *out_spec) {
  if (!s || !out_spec || index < 0 || index >= s->num_outputs) return AETHER_ERR_INVALID_ARG;
  fill_spec_info(&s->output_specs[index], out_spec);
  return AETHER_OK;
}
