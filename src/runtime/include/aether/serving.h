#ifndef AETHER_SERVING_H
#define AETHER_SERVING_H

/*===----------------------------------------------------------------------===*\
|* AetherCompiler Zero-Dependency Pure-C99 Continuous Batching Serving Engine *|
|*                                                                            *|
|* Layered directly on `libaether_rt.a` (`aether_session_*`), enabling ONE    *|
|* pure-C99 serving binary (zero Python / zero LLVM runtime deps) to serve    *|
|* concurrent requests seamlessly across `x86_cpu`, `riscv_gc`, `riscv_gcv`   *|
|* (4T RVV 1.0), and `cuda` (NVIDIA Blackwell SM120) deployment packages:     *|
|*   - O(1) Free-List Block-Table Paged KV Cache Pool (zero per-step malloc)  *|
|*   - Zero-Copy Prefix Sharing (per-block reference counts)                  *|
|*   - Speculative Decoding Rollback (reclaims abandoned tail KV blocks)      *|
|*   - Token-Budget Continuous Batching Scheduler with KV Preemption & Resume *|
\*===----------------------------------------------------------------------===*/

#include "aether/runtime.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum aether_seq_state {
  AETHER_SEQ_FREE = 0,
  AETHER_SEQ_WAITING = 1,
  AETHER_SEQ_PREFILLING = 2,
  AETHER_SEQ_DECODING = 3,
  AETHER_SEQ_PREEMPTED = 4,
  AETHER_SEQ_FINISHED = 5
} aether_seq_state_t;

typedef struct aether_kv_pool_config {
  int32_t num_blocks;    /* Total physical KV blocks in preallocated pool */
  int32_t num_kv_heads;  /* Number of KV heads (supports GQA) */
  int32_t block_size;    /* Tokens per physical block (e.g. 16) */
  int32_t head_dim;      /* Per-head dimension (e.g. 64) */
} aether_kv_pool_config_t;

typedef struct aether_kv_pool aether_kv_pool_t;

aether_status_t aether_kv_pool_create(const aether_kv_pool_config_t *cfg,
                                      aether_kv_pool_t **out_pool);
void aether_kv_pool_destroy(aether_kv_pool_t *pool);

int32_t aether_kv_pool_num_free(const aether_kv_pool_t *pool);
int32_t aether_kv_pool_num_used(const aether_kv_pool_t *pool);
int32_t aether_kv_pool_refcount(const aether_kv_pool_t *pool, int32_t block_id);

aether_status_t aether_kv_pool_alloc_block(aether_kv_pool_t *pool, int32_t *out_block_id);
aether_status_t aether_kv_pool_retain_block(aether_kv_pool_t *pool, int32_t block_id);
aether_status_t aether_kv_pool_release_block(aether_kv_pool_t *pool, int32_t block_id);

/* Write / read one token's K & V vectors (`num_kv_heads * head_dim` floats) via block_table */
aether_status_t aether_kv_pool_write_token(aether_kv_pool_t *pool,
                                           const int32_t *block_table,
                                           int32_t num_blocks_in_table,
                                           int32_t logical_pos,
                                           const float *k_vec,
                                           const float *v_vec);
aether_status_t aether_kv_pool_read_token(const aether_kv_pool_t *pool,
                                          const int32_t *block_table,
                                          int32_t num_blocks_in_table,
                                          int32_t logical_pos,
                                          float *k_out,
                                          float *v_out);

/* Reference multi-head GQA PagedAttention over a sequence's block_table */
aether_status_t aether_kv_pool_paged_attention_f32(const aether_kv_pool_t *pool,
                                                   const int32_t *block_table,
                                                   int32_t seq_len,
                                                   int32_t num_q_heads,
                                                   const float *q_vec,
                                                   float scale,
                                                   float *out_vec);

/* F2: Ragged Continuous Batching PagedAttention Descriptor
 * Packs variable-length Prefill chunks + Decode tokens across `num_seqs`
 * concurrent requests into ONE ragged batch (CPU reference or 1-launch GPU). */
typedef struct aether_ragged_paged_attn_desc {
  int32_t total_q_tokens;
  int32_t num_seqs;
  int32_t num_q_heads;
  int32_t max_blocks_per_seq;
  int32_t window_tokens;         /* 0 = full causal; >0 = InferGen O(w) sliding window */
  float scale;
  const float *q_ragged;         /* [total_q_tokens, num_q_heads, head_dim] */
  const int32_t *seq_ids;        /* [total_q_tokens] -> owning seq index in [0, num_seqs) */
  const int32_t *q_positions;    /* [total_q_tokens] -> causal logical position */
  const int32_t *block_tables;   /* [num_seqs, max_blocks_per_seq] (-1 = evicted window block) */
  float *out_ragged;             /* [total_q_tokens, num_q_heads, head_dim] */
} aether_ragged_paged_attn_desc_t;

aether_status_t aether_kv_pool_ragged_paged_attention_f32(
    const aether_kv_pool_t *pool,
    const aether_ragged_paged_attn_desc_t *desc);

aether_status_t aether_kv_pool_sync_to_device(aether_kv_pool_t *pool,
                                              const aether_session_t *session);

aether_status_t aether_kv_pool_ragged_paged_attention_exec(
    aether_kv_pool_t *pool,
    const aether_session_t *session,
    const aether_ragged_paged_attn_desc_t *desc,
    int32_t kv_already_resident,
    int32_t *out_used_gpu);

/*===----------------------------------------------------------------------===*/
/* Continuous Batching Serving Engine                                         */
/*===----------------------------------------------------------------------===*/


typedef enum aether_recoverability {
  AETHER_RECOV_ARBITRARY_TRUNCATE = 0,
  AETHER_RECOV_SNAPSHOT_ONLY = 1,
  AETHER_RECOV_BLOCK_BOUNDARY = 2
} aether_recoverability_t;

typedef struct aether_state_contract_info {
  int32_t loaded;
  aether_recoverability_t joint_recoverability;
  int32_t physical_state_count;
  int32_t logical_consumer_count;
  int32_t shared_producer_count;
  int32_t kv_window_tokens;   /* >0 if all KV consumers are bounded O(w); 0 = full prefix */
  size_t total_carry_bytes;   /* Sum of fixed-size recurrent / summary carry bytes */
} aether_state_contract_info_t;

typedef struct aether_serving_config {
  const char *package_path;           /* Path to aether_package.json or package dir */
  const char *state_contract_path;    /* Optional aether.state_contract.v1 JSON path */
  aether_session_options_t sess_opts; /* Threads, qemu_bin, etc. */
  aether_kv_pool_config_t kv_cfg;     /* Preallocated physical Paged KV Pool */
  int32_t max_active_seqs;            /* Max concurrent active sequences */
  int32_t max_batch_tokens;           /* Max tokens scheduled per iteration */
  int32_t max_blocks_per_seq;         /* Max logical blocks per sequence */
} aether_serving_config_t;

typedef struct aether_step_report {
  int32_t step_id;
  int32_t scheduled_prefills;
  int32_t scheduled_decodes;
  int32_t tokens_processed;
  int32_t finished_this_step;
  int32_t preempted_this_step;
  int32_t kv_blocks_used;
  int32_t kv_blocks_total;
  double step_ms;
} aether_step_report_t;

typedef struct aether_serving_stats {
  aether_backend_kind_t backend;
  char entry_func[128];
  int32_t total_steps;
  int32_t total_submitted;
  int32_t completed_requests;
  int32_t active_requests;
  int32_t waiting_requests;
  int32_t preempted_requests;
  int32_t total_preemptions;
  int32_t total_rollbacks;
  int32_t total_prefill_tokens;
  int32_t total_decode_tokens;
  int32_t kv_blocks_used;
  int32_t kv_blocks_total;
  int32_t evicted_window_blocks;
  int32_t active_snapshots;
  int32_t rejected_unsafe_rollbacks;
  aether_recoverability_t joint_recoverability;
  int32_t kv_window_tokens;
  double total_compute_ms;
} aether_serving_stats_t;

typedef struct aether_serving_engine aether_serving_engine_t;

aether_status_t aether_engine_create(const aether_serving_config_t *cfg,
                                     aether_serving_engine_t **out_engine);
void aether_engine_destroy(aether_serving_engine_t *engine);

aether_status_t aether_engine_set_weight(aether_serving_engine_t *engine,
                                         const char *weight_name,
                                         const void *data,
                                         size_t nbytes);

aether_status_t aether_engine_submit(aether_serving_engine_t *engine,
                                     const float *prompt_features,
                                     int32_t prompt_len,
                                     int32_t max_new_tokens,
                                     int32_t *out_req_id);

/* Share the first `num_shared_blocks` physical KV blocks from src_req into dst_req (CoW refcount++) */
aether_status_t aether_engine_share_prefix(aether_serving_engine_t *engine,
                                           int32_t dst_req_id,
                                           int32_t src_req_id,
                                           int32_t num_shared_blocks);

/* Speculative Decoding Rollback: rewind sequence to `new_seq_len` and release abandoned KV blocks */
aether_status_t aether_engine_rollback(aether_serving_engine_t *engine,
                                       int32_t req_id,
                                       int32_t new_seq_len);

/* Execute ONE iteration-level Continuous Batching step across the bound Aether backend */
aether_status_t aether_engine_step(aether_serving_engine_t *engine,
                                   aether_step_report_t *out_report);

aether_seq_state_t aether_engine_get_req_state(const aether_serving_engine_t *engine,
                                               int32_t req_id,
                                               int32_t *out_seq_len,
                                               int32_t *out_num_blocks);

/* Retrieve the latest computed output tensor of `req_id` (for golden parity / serving response) */
aether_status_t aether_engine_get_req_output(const aether_serving_engine_t *engine,
                                             int32_t req_id,
                                             float *out_buf,
                                             size_t max_floats,
                                             size_t *out_floats);


/* O(1) Zero-Copy COW Snapshot of KV blocks (refcount++) + compact recurrent carry */
aether_status_t aether_engine_snapshot(aether_serving_engine_t *engine,
                                       int32_t req_id,
                                       int32_t *out_snapshot_id);
aether_status_t aether_engine_release_snapshot(aether_serving_engine_t *engine,
                                               int32_t snapshot_id);

/* Joint Prefix Recoverability R(S) restore:
 * - Pure KV (`arbitrary_truncate`): directly shares/truncates blocks (`out_replay_tokens = 0`).
 * - Hybrid/Carry (`snapshot_only`): restores latest COW snapshot r <= target_len and sets
 *   `out_replay_tokens = target_len - r` (never performs illegal carry truncation!). */
aether_status_t aether_engine_restore_prefix(aether_serving_engine_t *engine,
                                             int32_t dst_req_id,
                                             int32_t src_req_id,
                                             int32_t target_len,
                                             int32_t *out_restored_pos,
                                             int32_t *out_replay_tokens);

void aether_engine_get_state_contract(const aether_serving_engine_t *engine,
                                      aether_state_contract_info_t *out_info);

void aether_engine_get_stats(const aether_serving_engine_t *engine,
                             aether_serving_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* AETHER_SERVING_H */
