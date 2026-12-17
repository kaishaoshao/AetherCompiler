/*===----------------------------------------------------------------------===*\
 * AetherCompiler Commercial C Runtime API (`libaether_rt.a`)
 *
 * 面向未来自研 NPU 与多后端部署的统一零依赖 C99/C++ 运行时接口：
 *   - `aether_session_create()`  : 加载 `aether-compile --backend=...` 产出的部署包
 *                                  (`aether_package.json`)，一次性预分配静态 workspace
 *   - `aether_session_set_weight()`: 零拷贝绑定外部权重张量并校验 dtype/rank/shape
 *   - `aether_session_run()`     : 执行推理（x86_64 `.so` 直调 / RISC-V RVV ELF 执行 /
 *                                  未来挂接真实 NPU 驱动 vtable，调用方零改动！）
 *   - `aether_session_destroy()` : 释放会话与静态工作区
\*===----------------------------------------------------------------------===*/
#ifndef AETHER_RUNTIME_H
#define AETHER_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_RUNTIME_API_VERSION "aether.package.v1"
#define AETHER_MAX_RANK 8

typedef enum aether_status {
  AETHER_OK = 0,
  AETHER_ERR_INVALID_ARG = 1,
  AETHER_ERR_IO = 2,
  AETHER_ERR_PARSE = 3,
  AETHER_ERR_DLOPEN = 4,
  AETHER_ERR_BACKEND = 5,
  AETHER_ERR_MISSING_WEIGHT = 6,
  AETHER_ERR_SHAPE_MISMATCH = 7,
  AETHER_ERR_EXEC = 8,
  AETHER_ERR_OOM = 9,
  AETHER_ERR_UNSAFE_ROLLBACK = 10
} aether_status_t;

typedef enum aether_dtype {
  AETHER_DTYPE_F32 = 0,
  AETHER_DTYPE_F64 = 1,
  AETHER_DTYPE_I64 = 2,
  AETHER_DTYPE_I32 = 3,
  AETHER_DTYPE_I8 = 4,
  AETHER_DTYPE_U8 = 5
} aether_dtype_t;

typedef enum aether_backend_kind {
  AETHER_BACKEND_UNKNOWN = 0,
  AETHER_BACKEND_X86_CPU = 1,
  AETHER_BACKEND_RISCV_GC = 2,
  AETHER_BACKEND_RISCV_GCV = 3,
  AETHER_BACKEND_NPU_SIM = 4,
  AETHER_BACKEND_CUDA = 5
} aether_backend_kind_t;

typedef struct aether_tensor_desc {
  void *data;
  aether_dtype_t dtype;
  int32_t rank;
  int64_t shape[AETHER_MAX_RANK];
} aether_tensor_desc_t;

typedef struct aether_session_options {
  int32_t num_threads;      /* 1..4 for RISC-V clone() pool (0 = default 1) */
  const char *qemu_bin;     /* Optional explicit qemu-riscv64 path */
} aether_session_options_t;

typedef struct aether_session_info {
  aether_backend_kind_t backend;
  int32_t num_inputs;
  int32_t num_weights;
  int32_t num_outputs;
  int64_t workspace_bytes;
  int64_t sram_workspace_bytes;
  int64_t ddr_workspace_bytes;
  int32_t vlen_bits;
  char func_name[128];
  char target_id[128];
} aether_session_info_t;

typedef struct aether_session aether_session_t;

aether_session_options_t aether_session_options_default(void);

aether_status_t aether_session_create(const char *package_path,
                                      const aether_session_options_t *opts,
                                      aether_session_t **out_session);

aether_status_t aether_session_set_weight(aether_session_t *session,
                                          const char *weight_name,
                                          const aether_tensor_desc_t *tensor);

aether_status_t aether_session_run(aether_session_t *session,
                                   const aether_tensor_desc_t *inputs,
                                   int32_t num_inputs,
                                   aether_tensor_desc_t *outputs,
                                   int32_t num_outputs);

aether_status_t aether_session_get_info(const aether_session_t *session,
                                        aether_session_info_t *out_info);


typedef struct aether_tensor_spec_info {
  char name[128];
  aether_dtype_t dtype;
  int32_t rank;
  int64_t shape[AETHER_MAX_RANK];
  size_t numel;
  size_t nbytes;
} aether_tensor_spec_info_t;

aether_status_t aether_session_get_input_spec(const aether_session_t *session,
                                              int32_t index,
                                              aether_tensor_spec_info_t *out_spec);
aether_status_t aether_session_get_weight_spec(const aether_session_t *session,
                                               int32_t index,
                                               aether_tensor_spec_info_t *out_spec);
aether_status_t aether_session_get_output_spec(const aether_session_t *session,
                                               int32_t index,
                                               aether_tensor_spec_info_t *out_spec);

void *aether_session_get_native_handle(const aether_session_t *session);

void aether_session_destroy(aether_session_t *session);

const char *aether_status_string(aether_status_t status);
const char *aether_backend_name(aether_backend_kind_t kind);
size_t aether_dtype_size(aether_dtype_t dtype);

#ifdef __cplusplus
}
#endif

#endif /* AETHER_RUNTIME_H */
