#ifndef AETHER_LLM_SERVER_H
#define AETHER_LLM_SERVER_H

/*===----------------------------------------------------------------------===*\
|* Route K: Pure-C99 Continuous Batching LLM Engine on Route J Dynamic `.so`  *|
|*                                                                            *|
|* Connects ONE dynamic-shape compiled `.so` (`T=?, B=?`) + `.aetherw` mmap   *|
|* weights + O(1) Paged KV block allocator into a true Continuous Batching    *|
|* scheduler mixing Chunked/Full Prefill and Batched Decode in a single step! *|
\*===----------------------------------------------------------------------===*/

#include "aether/runtime.h"
#include "aether/serving.h"
#include "aether/weights.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_LLM_MAX_SEQS 64
#define AETHER_LLM_MAX_GEN_TOKENS 512

typedef struct aether_llm_config {
  const char *package_path;   /* Route J dynamic-T/B `aether_package.json` */
  const char *weights_path;   /* Optional `.aetherw` mmap bundle (NULL = deterministic smoke weights) */
  int32_t max_batch_tokens;   /* Token budget per ragged step (e.g. 64) */
  int32_t max_active_seqs;    /* Max concurrent sequences (<= 64) */
  int32_t eos_token_id;       /* Optional EOS token (-1 = ignore EOS) */
} aether_llm_config_t;

typedef struct aether_llm_step_report {
  int32_t step_id;
  int32_t num_seqs_scheduled;
  int32_t num_prefill_seqs;
  int32_t num_decode_seqs;
  int32_t total_tokens;
  int32_t newly_finished;
  int32_t kv_blocks_used;
  int32_t kv_blocks_total;
  double  step_ms;
} aether_llm_step_report_t;

typedef struct aether_llm_engine aether_llm_engine_t;

aether_status_t aether_llm_engine_create(const aether_llm_config_t *cfg,
                                         aether_llm_engine_t **out_eng);
void aether_llm_engine_destroy(aether_llm_engine_t *eng);

aether_status_t aether_llm_submit(aether_llm_engine_t *eng,
                                  const int32_t *prompt_ids,
                                  int32_t prompt_len,
                                  int32_t max_new_tokens,
                                  int32_t *out_req_id);

aether_status_t aether_llm_step(aether_llm_engine_t *eng,
                                aether_llm_step_report_t *out_rep);

aether_status_t aether_llm_get_output(const aether_llm_engine_t *eng,
                                      int32_t req_id,
                                      int32_t *out_tokens,
                                      int32_t cap,
                                      int32_t *out_len,
                                      int32_t *out_finished);

int32_t aether_llm_num_active(const aether_llm_engine_t *eng);

#ifdef __cplusplus
}
#endif

#endif /* AETHER_LLM_SERVER_H */
