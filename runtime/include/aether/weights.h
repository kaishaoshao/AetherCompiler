/*===----------------------------------------------------------------------===*\
 * AetherCompiler Zero-Copy MMAP Weight Bundle API (`.aetherw` v1)
 *
 * 将任意 HuggingFace / Safetensors 模型权重按编译期 `abi.json` 形状/数据类型
 * 一次性 64 字节对齐打包为单个 `.aetherw` 文件；部署端零 Python、零拷贝 `mmap()`
 * 毫秒级绑定到 `aether_session_t`（支持 28L–80L 任意层数大模型）。
\*===----------------------------------------------------------------------===*/
#ifndef AETHER_WEIGHTS_H
#define AETHER_WEIGHTS_H

#include "aether/runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_WEIGHTS_MAGIC "AETHERW1"

typedef struct aether_weight_bundle aether_weight_bundle_t;

aether_status_t aether_weights_open(const char *path, aether_weight_bundle_t **out_bundle);
int32_t aether_weights_count(const aether_weight_bundle_t *bundle);
aether_status_t aether_weights_bind_all(aether_session_t *session,
                                        const aether_weight_bundle_t *bundle,
                                        int32_t *out_bound_count);
void aether_weights_close(aether_weight_bundle_t *bundle);

#ifdef __cplusplus
}
#endif

#endif /* AETHER_WEIGHTS_H */
