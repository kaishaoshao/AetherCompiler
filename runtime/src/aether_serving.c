#define _POSIX_C_SOURCE 200809L
#include "aether/serving.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void *aligned_alloc_64(size_t nbytes) {
  size_t sz = nbytes == 0 ? 64 : ((nbytes + 63u) & ~(size_t)63u);
  void *p = NULL;
  if (posix_memalign(&p, 64, sz) != 0) return NULL;
  memset(p, 0, sz);
  return p;
}

/*===----------------------------------------------------------------------===*/
/* Part 1: Zero-Malloc O(1) Free-List Block-Table Paged KV Pool               */
/*===----------------------------------------------------------------------===*/

struct aether_kv_pool {
  aether_kv_pool_config_t cfg;
  size_t block_floats; /* num_kv_heads * block_size * head_dim */
  float *k_slab;       /* [num_blocks * block_floats] */
  float *v_slab;       /* [num_blocks * block_floats] */
  int32_t *free_stack;
  int32_t free_top;
  int32_t *refcounts;
};

aether_status_t aether_kv_pool_create(const aether_kv_pool_config_t *cfg,
                                      aether_kv_pool_t **out_pool) {
  if (!cfg || !out_pool || cfg->num_blocks <= 0 || cfg->num_kv_heads <= 0 ||
      cfg->block_size <= 0 || cfg->head_dim <= 0)
    return AETHER_ERR_INVALID_ARG;

  aether_kv_pool_t *p = (aether_kv_pool_t *)calloc(1, sizeof(aether_kv_pool_t));
  if (!p) return AETHER_ERR_OOM;
  p->cfg = *cfg;
  p->block_floats = (size_t)cfg->num_kv_heads * (size_t)cfg->block_size * (size_t)cfg->head_dim;
  size_t slab_bytes = (size_t)cfg->num_blocks * p->block_floats * sizeof(float);

  p->k_slab = (float *)aligned_alloc_64(slab_bytes);
  p->v_slab = (float *)aligned_alloc_64(slab_bytes);
  p->free_stack = (int32_t *)malloc((size_t)cfg->num_blocks * sizeof(int32_t));
  p->refcounts = (int32_t *)calloc((size_t)cfg->num_blocks, sizeof(int32_t));
  if (!p->k_slab || !p->v_slab || !p->free_stack || !p->refcounts) {
    aether_kv_pool_destroy(p);
    return AETHER_ERR_OOM;
  }
  /* Push in reverse so block 0 is allocated first */
  for (int32_t i = 0; i < cfg->num_blocks; ++i) {
    p->free_stack[i] = cfg->num_blocks - 1 - i;
  }
  p->free_top = cfg->num_blocks;
  *out_pool = p;
  return AETHER_OK;
}

void aether_kv_pool_destroy(aether_kv_pool_t *pool) {
  if (!pool) return;
  free(pool->k_slab);
  free(pool->v_slab);
  free(pool->free_stack);
  free(pool->refcounts);
  free(pool);
}

int32_t aether_kv_pool_num_free(const aether_kv_pool_t *pool) {
  return pool ? pool->free_top : 0;
}

int32_t aether_kv_pool_num_used(const aether_kv_pool_t *pool) {
  return pool ? (pool->cfg.num_blocks - pool->free_top) : 0;
}

int32_t aether_kv_pool_refcount(const aether_kv_pool_t *pool, int32_t block_id) {
  if (!pool || block_id < 0 || block_id >= pool->cfg.num_blocks) return 0;
  return pool->refcounts[block_id];
}

aether_status_t aether_kv_pool_alloc_block(aether_kv_pool_t *pool, int32_t *out_block_id) {
  if (!pool || !out_block_id) return AETHER_ERR_INVALID_ARG;
  if (pool->free_top <= 0) return AETHER_ERR_OOM;
  int32_t bid = pool->free_stack[--pool->free_top];
  pool->refcounts[bid] = 1;
  *out_block_id = bid;
  return AETHER_OK;
}

aether_status_t aether_kv_pool_retain_block(aether_kv_pool_t *pool, int32_t block_id) {
  if (!pool || block_id < 0 || block_id >= pool->cfg.num_blocks || pool->refcounts[block_id] <= 0)
    return AETHER_ERR_INVALID_ARG;
  pool->refcounts[block_id]++;
  return AETHER_OK;
}

aether_status_t aether_kv_pool_release_block(aether_kv_pool_t *pool, int32_t block_id) {
  if (!pool || block_id < 0 || block_id >= pool->cfg.num_blocks || pool->refcounts[block_id] <= 0)
    return AETHER_ERR_INVALID_ARG;
  pool->refcounts[block_id]--;
  if (pool->refcounts[block_id] == 0) {
    pool->free_stack[pool->free_top++] = block_id;
  }
  return AETHER_OK;
}

aether_status_t aether_kv_pool_write_token(aether_kv_pool_t *pool,
                                           const int32_t *block_table,
                                           int32_t num_blocks_in_table,
                                           int32_t logical_pos,
                                           const float *k_vec,
                                           const float *v_vec) {
  if (!pool || !block_table || !k_vec || !v_vec || logical_pos < 0)
    return AETHER_ERR_INVALID_ARG;
  int32_t lb = logical_pos / pool->cfg.block_size;
  int32_t off = logical_pos % pool->cfg.block_size;
  if (lb >= num_blocks_in_table) return AETHER_ERR_INVALID_ARG;
  int32_t pb = block_table[lb];
  if (pb < 0 || pb >= pool->cfg.num_blocks || pool->refcounts[pb] <= 0)
    return AETHER_ERR_INVALID_ARG;

  int32_t H = pool->cfg.num_kv_heads;
  int32_t B = pool->cfg.block_size;
  int32_t D = pool->cfg.head_dim;
  for (int32_t h = 0; h < H; ++h) {
    size_t base = (size_t)pb * pool->block_floats +
                  ((size_t)h * (size_t)B + (size_t)off) * (size_t)D;
    memcpy(pool->k_slab + base, k_vec + (size_t)h * (size_t)D, (size_t)D * sizeof(float));
    memcpy(pool->v_slab + base, v_vec + (size_t)h * (size_t)D, (size_t)D * sizeof(float));
  }
  return AETHER_OK;
}

aether_status_t aether_kv_pool_read_token(const aether_kv_pool_t *pool,
                                          const int32_t *block_table,
                                          int32_t num_blocks_in_table,
                                          int32_t logical_pos,
                                          float *k_out,
                                          float *v_out) {
  if (!pool || !block_table || !k_out || !v_out || logical_pos < 0)
    return AETHER_ERR_INVALID_ARG;
  int32_t lb = logical_pos / pool->cfg.block_size;
  int32_t off = logical_pos % pool->cfg.block_size;
  if (lb >= num_blocks_in_table) return AETHER_ERR_INVALID_ARG;
  int32_t pb = block_table[lb];
  if (pb < 0 || pb >= pool->cfg.num_blocks) return AETHER_ERR_INVALID_ARG;

  int32_t H = pool->cfg.num_kv_heads;
  int32_t B = pool->cfg.block_size;
  int32_t D = pool->cfg.head_dim;
  for (int32_t h = 0; h < H; ++h) {
    size_t base = (size_t)pb * pool->block_floats +
                  ((size_t)h * (size_t)B + (size_t)off) * (size_t)D;
    memcpy(k_out + (size_t)h * (size_t)D, pool->k_slab + base, (size_t)D * sizeof(float));
    memcpy(v_out + (size_t)h * (size_t)D, pool->v_slab + base, (size_t)D * sizeof(float));
  }
  return AETHER_OK;
}

aether_status_t aether_kv_pool_paged_attention_f32(const aether_kv_pool_t *pool,
                                                   const int32_t *block_table,
                                                   int32_t seq_len,
                                                   int32_t num_q_heads,
                                                   const float *q_vec,
                                                   float scale,
                                                   float *out_vec) {
  if (!pool || !block_table || !q_vec || !out_vec || seq_len <= 0 || num_q_heads <= 0)
    return AETHER_ERR_INVALID_ARG;
  int32_t Hkv = pool->cfg.num_kv_heads;
  if (num_q_heads % Hkv != 0) return AETHER_ERR_INVALID_ARG;
  int32_t group = num_q_heads / Hkv;
  int32_t B = pool->cfg.block_size;
  int32_t D = pool->cfg.head_dim;

  for (int32_t qh = 0; qh < num_q_heads; ++qh) {
    int32_t kvh = qh / group;
    const float *q = q_vec + (size_t)qh * (size_t)D;
    float *o = out_vec + (size_t)qh * (size_t)D;
    for (int32_t d = 0; d < D; ++d) o[d] = 0.0f;

    /* Online-Softmax single-pass PagedAttention over block_table (zero seq_len temp buffer!) */
    float m = -1.0e30f;
    float l = 0.0f;
    for (int32_t pos = 0; pos < seq_len; ++pos) {
      int32_t pb = block_table[pos / B];
      int32_t off = pos % B;
      size_t base = (size_t)pb * pool->block_floats +
                    ((size_t)kvh * (size_t)B + (size_t)off) * (size_t)D;
      const float *k = pool->k_slab + base;
      const float *v = pool->v_slab + base;

      float dot = 0.0f;
      for (int32_t d = 0; d < D; ++d) dot += q[d] * k[d];
      float sc = dot * scale;
      float m_new = (sc > m) ? sc : m;
      float alpha = expf(m - m_new);
      float w = expf(sc - m_new);
      for (int32_t d = 0; d < D; ++d) o[d] = o[d] * alpha + w * v[d];
      l = l * alpha + w;
      m = m_new;
    }
    float inv_l = 1.0f / l;
    for (int32_t d = 0; d < D; ++d) o[d] *= inv_l;
  }
  return AETHER_OK;
}


/*===----------------------------------------------------------------------===*/
/* Part 1.5: Minimal Zero-Dep Parser for `aether.state_contract.v1`           */
/*===----------------------------------------------------------------------===*/
static char *read_text_file(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  long sz = ftell(f);
  if (sz < 0) { fclose(f); return NULL; }
  rewind(f);
  char *buf = (char *)malloc((size_t)sz + 1u);
  if (!buf) { fclose(f); return NULL; }
  size_t n = fread(buf, 1, (size_t)sz, f);
  buf[n] = '\0';
  fclose(f);
  return buf;
}

static int parse_json_int_after(const char *txt, const char *key, int32_t *out_val) {
  const char *p = strstr(txt, key);
  if (!p) return 0;
  p = strchr(p + strlen(key), ':');
  if (!p) return 0;
  p++;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  *out_val = (int32_t)strtol(p, NULL, 10);
  return 1;
}

static aether_status_t load_state_contract_json(const char *path,
                                                aether_state_contract_info_t *out) {
  memset(out, 0, sizeof(*out));
  if (!path || !path[0]) {
    out->loaded = 0;
    out->joint_recoverability = AETHER_RECOV_ARBITRARY_TRUNCATE;
    return AETHER_OK;
  }
  char *txt = read_text_file(path);
  if (!txt) return AETHER_ERR_IO;
  if (!strstr(txt, "aether.state_contract.v1")) {
    free(txt);
    return AETHER_ERR_PARSE;
  }
  out->loaded = 1;
  if (strstr(txt, "\"snapshot_only\""))
    out->joint_recoverability = AETHER_RECOV_SNAPSHOT_ONLY;
  else if (strstr(txt, "\"block_boundary\""))
    out->joint_recoverability = AETHER_RECOV_BLOCK_BOUNDARY;
  else
    out->joint_recoverability = AETHER_RECOV_ARBITRARY_TRUNCATE;

  parse_json_int_after(txt, "\"physical_state_count\"", &out->physical_state_count);
  parse_json_int_after(txt, "\"logical_consumer_count\"", &out->logical_consumer_count);
  parse_json_int_after(txt, "\"shared_producer_count\"", &out->shared_producer_count);

  /* Scan all states: if NO state has "retention": "full" and at least one has window_size > 0,
   * enforce O(w) window eviction with max(window_size); sum all carry_bytes. */
  int has_full = (strstr(txt, "\"retention\": \"full\"") != NULL);
  int32_t max_win = 0;
  const char *cur = txt;
  while ((cur = strstr(cur, "\"window_size\"")) != NULL) {
    int32_t w = 0;
    if (parse_json_int_after(cur, "\"window_size\"", &w) && w > max_win) max_win = w;
    cur += 13;
  }
  if (!has_full && max_win > 0) out->kv_window_tokens = max_win;

  size_t sum_carry = 0;
  cur = txt;
  while ((cur = strstr(cur, "\"carry_bytes\"")) != NULL) {
    int32_t cb = 0;
    if (parse_json_int_after(cur, "\"carry_bytes\"", &cb) && cb > 0) sum_carry += (size_t)cb;
    cur += 13;
  }
  out->total_carry_bytes = sum_carry;
  free(txt);
  return AETHER_OK;
}


aether_status_t aether_kv_pool_ragged_paged_attention_f32(
    const aether_kv_pool_t *pool,
    const aether_ragged_paged_attn_desc_t *desc) {
  if (!pool || !desc || !desc->q_ragged || !desc->seq_ids || !desc->q_positions ||
      !desc->block_tables || !desc->out_ragged)
    return AETHER_ERR_INVALID_ARG;
  if (desc->total_q_tokens <= 0 || desc->num_seqs <= 0 || desc->num_q_heads <= 0 ||
      desc->max_blocks_per_seq <= 0)
    return AETHER_ERR_INVALID_ARG;

  int32_t Hkv = pool->cfg.num_kv_heads;
  if (desc->num_q_heads % Hkv != 0) return AETHER_ERR_INVALID_ARG;
  int32_t group = desc->num_q_heads / Hkv;
  int32_t B = pool->cfg.block_size;
  int32_t D = pool->cfg.head_dim;

  for (int32_t qi = 0; qi < desc->total_q_tokens; ++qi) {
    int32_t sid = desc->seq_ids[qi];
    int32_t qpos = desc->q_positions[qi];
    if (sid < 0 || sid >= desc->num_seqs || qpos < 0) return AETHER_ERR_INVALID_ARG;
    const int32_t *bt = desc->block_tables + (size_t)sid * (size_t)desc->max_blocks_per_seq;
    int32_t start_pos = 0;
    if (desc->window_tokens > 0 && qpos >= desc->window_tokens) {
      start_pos = qpos - desc->window_tokens + 1;
    }

    for (int32_t qh = 0; qh < desc->num_q_heads; ++qh) {
      int32_t kvh = qh / group;
      size_t q_off = ((size_t)qi * (size_t)desc->num_q_heads + (size_t)qh) * (size_t)D;
      const float *q = desc->q_ragged + q_off;
      float *out = desc->out_ragged + q_off;

      float m_i = -1.0e30f;
      float l_i = 0.0f;
      for (int32_t d = 0; d < D; ++d) out[d] = 0.0f;

      for (int32_t t = start_pos; t <= qpos; ++t) {
        int32_t lb = t / B;
        int32_t off = t - lb * B;
        if (lb >= desc->max_blocks_per_seq) return AETHER_ERR_INVALID_ARG;
        int32_t pb = bt[lb];
        if (pb < 0) continue; /* InferGen O(w) evicted window block */
        if (pb >= pool->cfg.num_blocks) return AETHER_ERR_INVALID_ARG;

        size_t kv_base = (size_t)pb * pool->block_floats +
                         ((size_t)kvh * (size_t)B + (size_t)off) * (size_t)D;
        const float *k_tok = pool->k_slab + kv_base;
        const float *v_tok = pool->v_slab + kv_base;

        float dot = 0.0f;
        for (int32_t d = 0; d < D; ++d) dot += q[d] * k_tok[d];
        float score = dot * desc->scale;

        float m_new = score > m_i ? score : m_i;
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int32_t d = 0; d < D; ++d) out[d] = out[d] * alpha + p * v_tok[d];
      }

      float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
      for (int32_t d = 0; d < D; ++d) out[d] *= inv_l;
    }
  }
  return AETHER_OK;
}

aether_status_t aether_kv_pool_sync_to_device(aether_kv_pool_t *pool,
                                              const aether_session_t *session) {
  if (!pool) return AETHER_ERR_INVALID_ARG;
  void *h = aether_session_get_native_handle(session);
  if (!h) return AETHER_OK;
  union { void *p; void (*fn)(const float *, const float *, size_t); } u;
  u.p = dlsym(h, "aether_cuda_kv_pool_sync");
  if (!u.p) return AETHER_OK;
  size_t slab_bytes = (size_t)pool->cfg.num_blocks * pool->block_floats * sizeof(float);
  u.fn(pool->k_slab, pool->v_slab, slab_bytes);
  return AETHER_OK;
}

aether_status_t aether_kv_pool_ragged_paged_attention_exec(
    aether_kv_pool_t *pool,
    const aether_session_t *session,
    const aether_ragged_paged_attn_desc_t *desc,
    int32_t kv_already_resident,
    int32_t *out_used_gpu) {
  if (out_used_gpu) *out_used_gpu = 0;
  if (!pool || !desc) return AETHER_ERR_INVALID_ARG;

  void *h = aether_session_get_native_handle(session);
  if (h) {
    union {
      void *p;
      int32_t (*fn)(const float *, const float *, size_t, int32_t,
                    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                    float, const float *, const int32_t *, const int32_t *, const int32_t *, float *);
    } u;
    u.p = dlsym(h, "aether_cuda_ragged_paged_attention_f32");
    if (u.p && pool->cfg.head_dim <= 256) {
      size_t slab_bytes = (size_t)pool->cfg.num_blocks * pool->block_floats * sizeof(float);
      int32_t rc = u.fn(
          pool->k_slab, pool->v_slab, slab_bytes, kv_already_resident,
          desc->total_q_tokens, desc->num_seqs, desc->num_q_heads,
          pool->cfg.num_kv_heads, pool->cfg.block_size, pool->cfg.head_dim,
          desc->max_blocks_per_seq, desc->window_tokens, desc->scale,
          desc->q_ragged, desc->seq_ids, desc->q_positions, desc->block_tables,
          desc->out_ragged);
      if (rc == 0) {
        if (out_used_gpu) *out_used_gpu = 1;
        return AETHER_OK;
      }
    }
  }
  return aether_kv_pool_ragged_paged_attention_f32(pool, desc);
}

/*===----------------------------------------------------------------------===*/
/* Part 2: Continuous Batching Iteration-Level Serving Engine                 */
/*===----------------------------------------------------------------------===*/

#define AETHER_MAX_REQUESTS 256

typedef struct aether_req_slot {
  int32_t req_id;
  aether_seq_state_t state;
  int32_t prompt_len;
  int32_t seq_len;        /* Current tokens populated in KV cache */
  int32_t generated_len;  /* Decode tokens generated so far */
  int32_t max_new_tokens;
  int32_t *block_table;
  int32_t num_blocks;
  float *input_buf;       /* Model input buffer (sized to compiled input_0) */
  float *output_buf;      /* Latest model output buffer (sized to compiled output_0) */
  uint8_t *carry_buf;     /* Fixed-size recurrent/summary carry state (if hybrid contract) */
  int32_t evicted_blocks; /* Leading logical blocks evicted by O(w) window policy */
} aether_req_slot_t;

#define AETHER_MAX_SNAPSHOTS 128

typedef struct aether_cow_snapshot {
  int32_t in_use;
  int32_t snapshot_id;
  int32_t src_req_id;
  int32_t seq_len;
  int32_t num_blocks;
  int32_t *block_table;   /* Shared physical KV block IDs (refcount incremented!) */
  uint8_t *carry_copy;    /* Immutable copy of compact carry state at seq_len */
} aether_cow_snapshot_t;

struct aether_serving_engine {
  aether_serving_config_t cfg;
  aether_session_t *session;
  aether_session_info_t sess_info;
  aether_tensor_spec_info_t in0_spec;
  aether_tensor_spec_info_t out0_spec;
  aether_kv_pool_t *kv_pool;

  size_t model_in_floats;
  size_t model_out_floats;
  float *kv_tmp_k;
  float *kv_tmp_v;

  aether_req_slot_t reqs[AETHER_MAX_REQUESTS];
  int32_t num_reqs;

  int32_t total_steps;
  int32_t completed_requests;
  int32_t total_preemptions;
  int32_t total_rollbacks;
  int32_t total_prefill_tokens;
  int32_t total_decode_tokens;
  int32_t evicted_window_blocks;
  int32_t rejected_unsafe_rollbacks;
  double total_compute_ms;

  aether_state_contract_info_t contract;
  aether_cow_snapshot_t snapshots[AETHER_MAX_SNAPSHOTS];
  int32_t num_snapshots;
};

static int32_t blocks_needed_for(int32_t seq_len, int32_t block_size) {
  if (seq_len <= 0) return 0;
  return (seq_len + block_size - 1) / block_size;
}

static void release_all_req_blocks(aether_serving_engine_t *eng, aether_req_slot_t *r) {
  for (int32_t i = 0; i < r->num_blocks; ++i) {
    if (r->block_table[i] >= 0) {
      aether_kv_pool_release_block(eng->kv_pool, r->block_table[i]);
      r->block_table[i] = -1;
    }
  }
  r->num_blocks = 0;
  r->evicted_blocks = 0;
}

/* Producer-keyed O(w) window auto-eviction: release physical blocks strictly older than seq_len - w */
static void evict_expired_window_blocks(aether_serving_engine_t *eng, aether_req_slot_t *r) {
  int32_t w = eng->contract.kv_window_tokens;
  if (w <= 0) return;
  int32_t B = eng->cfg.kv_cfg.block_size;
  int32_t oldest_needed = r->seq_len - w;
  if (oldest_needed <= 0) return;
  int32_t evict_upto_blk = oldest_needed / B;
  for (int32_t lb = r->evicted_blocks; lb < evict_upto_blk && lb < r->num_blocks; ++lb) {
    if (r->block_table[lb] >= 0) {
      aether_kv_pool_release_block(eng->kv_pool, r->block_table[lb]);
      r->block_table[lb] = -1;
      eng->evicted_window_blocks++;
    }
    r->evicted_blocks = lb + 1;
  }
}

static aether_status_t ensure_req_blocks(aether_serving_engine_t *eng,
                                         aether_req_slot_t *r,
                                         int32_t target_len) {
  int32_t need = blocks_needed_for(target_len, eng->cfg.kv_cfg.block_size);
  if (need > eng->cfg.max_blocks_per_seq) return AETHER_ERR_INVALID_ARG;
  if (need <= r->num_blocks) return AETHER_OK;
  int32_t add = need - r->num_blocks;
  if (aether_kv_pool_num_free(eng->kv_pool) < add) return AETHER_ERR_OOM;
  for (int32_t i = 0; i < add; ++i) {
    int32_t bid = -1;
    aether_status_t st = aether_kv_pool_alloc_block(eng->kv_pool, &bid);
    if (st != AETHER_OK) return st;
    r->block_table[r->num_blocks++] = bid;
  }
  return AETHER_OK;
}

aether_status_t aether_engine_create(const aether_serving_config_t *cfg,
                                     aether_serving_engine_t **out_engine) {
  if (!cfg || !cfg->package_path || !out_engine) return AETHER_ERR_INVALID_ARG;
  if (cfg->max_active_seqs <= 0 || cfg->max_batch_tokens <= 0 || cfg->max_blocks_per_seq <= 0)
    return AETHER_ERR_INVALID_ARG;

  aether_serving_engine_t *eng =
      (aether_serving_engine_t *)calloc(1, sizeof(aether_serving_engine_t));
  if (!eng) return AETHER_ERR_OOM;
  eng->cfg = *cfg;

  aether_status_t st = aether_session_create(cfg->package_path, &cfg->sess_opts, &eng->session);
  if (st != AETHER_OK) {
    free(eng);
    return st;
  }
  aether_session_get_info(eng->session, &eng->sess_info);

  st = aether_kv_pool_create(&cfg->kv_cfg, &eng->kv_pool);
  if (st != AETHER_OK) {
    aether_session_destroy(eng->session);
    free(eng);
    return st;
  }

  /* Query input[0] and output[0] tensor specs from loaded runtime ABI */
  if (eng->sess_info.num_inputs > 0)
    aether_session_get_input_spec(eng->session, 0, &eng->in0_spec);
  if (eng->sess_info.num_outputs > 0)
    aether_session_get_output_spec(eng->session, 0, &eng->out0_spec);
  eng->model_in_floats = eng->in0_spec.numel;
  eng->model_out_floats = eng->out0_spec.numel;
  if (eng->model_in_floats == 0) eng->model_in_floats = 1;
  if (eng->model_out_floats == 0) eng->model_out_floats = 1;

  size_t kv_dim = (size_t)cfg->kv_cfg.num_kv_heads * (size_t)cfg->kv_cfg.head_dim;
  eng->kv_tmp_k = (float *)aligned_alloc_64(kv_dim * sizeof(float));
  eng->kv_tmp_v = (float *)aligned_alloc_64(kv_dim * sizeof(float));
  if (!eng->kv_tmp_k || !eng->kv_tmp_v) {
    aether_engine_destroy(eng);
    return AETHER_ERR_OOM;
  }

  st = load_state_contract_json(cfg->state_contract_path, &eng->contract);
  if (st != AETHER_OK) {
    aether_engine_destroy(eng);
    return st;
  }
  *out_engine = eng;
  return AETHER_OK;
}

void aether_engine_destroy(aether_serving_engine_t *engine) {
  if (!engine) return;
  for (int32_t i = 0; i < engine->num_snapshots; ++i) {
    aether_cow_snapshot_t *sn = &engine->snapshots[i];
    if (sn->in_use && sn->block_table) {
      for (int32_t b = 0; b < sn->num_blocks; ++b) {
        if (sn->block_table[b] >= 0)
          aether_kv_pool_release_block(engine->kv_pool, sn->block_table[b]);
      }
    }
    free(sn->block_table);
    free(sn->carry_copy);
  }
  for (int32_t i = 0; i < engine->num_reqs; ++i) {
    if (engine->reqs[i].block_table) {
      release_all_req_blocks(engine, &engine->reqs[i]);
      free(engine->reqs[i].block_table);
    }
    free(engine->reqs[i].input_buf);
    free(engine->reqs[i].output_buf);
    free(engine->reqs[i].carry_buf);
  }
  free(engine->kv_tmp_k);
  free(engine->kv_tmp_v);
  aether_kv_pool_destroy(engine->kv_pool);
  aether_session_destroy(engine->session);
  free(engine);
}

aether_status_t aether_engine_set_weight(aether_serving_engine_t *engine,
                                         const char *weight_name,
                                         const void *data,
                                         size_t nbytes) {
  if (!engine || !weight_name || !data) return AETHER_ERR_INVALID_ARG;
  for (int32_t i = 0; i < engine->sess_info.num_weights; ++i) {
    aether_tensor_spec_info_t wsp;
    if (aether_session_get_weight_spec(engine->session, i, &wsp) == AETHER_OK &&
        strcmp(wsp.name, weight_name) == 0) {
      if (nbytes < wsp.nbytes) return AETHER_ERR_SHAPE_MISMATCH;
      aether_tensor_desc_t td;
      memset(&td, 0, sizeof(td));
      td.data = (void *)(uintptr_t)data;
      td.dtype = wsp.dtype;
      td.rank = wsp.rank;
      for (int32_t d = 0; d < wsp.rank && d < AETHER_MAX_RANK; ++d) td.shape[d] = wsp.shape[d];
      return aether_session_set_weight(engine->session, weight_name, &td);
    }
  }
  return AETHER_ERR_MISSING_WEIGHT;
}

aether_status_t aether_engine_submit(aether_serving_engine_t *engine,
                                     const float *prompt_features,
                                     int32_t prompt_len,
                                     int32_t max_new_tokens,
                                     int32_t *out_req_id) {
  if (!engine || !out_req_id || prompt_len <= 0 || max_new_tokens < 0)
    return AETHER_ERR_INVALID_ARG;
  if (engine->num_reqs >= AETHER_MAX_REQUESTS) return AETHER_ERR_OOM;

  int32_t id = engine->num_reqs;
  aether_req_slot_t *r = &engine->reqs[id];
  memset(r, 0, sizeof(*r));
  r->req_id = id;
  r->state = AETHER_SEQ_WAITING;
  r->prompt_len = prompt_len;
  r->max_new_tokens = max_new_tokens;
  r->block_table = (int32_t *)malloc((size_t)engine->cfg.max_blocks_per_seq * sizeof(int32_t));
  r->input_buf = (float *)aligned_alloc_64(engine->model_in_floats * sizeof(float));
  r->output_buf = (float *)aligned_alloc_64(engine->model_out_floats * sizeof(float));
  if (!r->block_table || !r->input_buf || !r->output_buf) {
    free(r->block_table); r->block_table = NULL;
    free(r->input_buf); r->input_buf = NULL;
    free(r->output_buf); r->output_buf = NULL;
    return AETHER_ERR_OOM;
  }
  for (int32_t i = 0; i < engine->cfg.max_blocks_per_seq; ++i) r->block_table[i] = -1;
  if (engine->contract.total_carry_bytes > 0) {
    r->carry_buf = (uint8_t *)aligned_alloc_64(engine->contract.total_carry_bytes);
    if (!r->carry_buf) {
      free(r->block_table); r->block_table = NULL;
      free(r->input_buf); r->input_buf = NULL;
      free(r->output_buf); r->output_buf = NULL;
      return AETHER_ERR_OOM;
    }
  }
  if (prompt_features) {
    memcpy(r->input_buf, prompt_features, engine->model_in_floats * sizeof(float));
  }
  engine->num_reqs++;
  *out_req_id = id;
  return AETHER_OK;
}

aether_status_t aether_engine_share_prefix(aether_serving_engine_t *engine,
                                           int32_t dst_req_id,
                                           int32_t src_req_id,
                                           int32_t num_shared_blocks) {
  if (!engine || dst_req_id < 0 || dst_req_id >= engine->num_reqs ||
      src_req_id < 0 || src_req_id >= engine->num_reqs || num_shared_blocks <= 0)
    return AETHER_ERR_INVALID_ARG;
  aether_req_slot_t *dst = &engine->reqs[dst_req_id];
  aether_req_slot_t *src = &engine->reqs[src_req_id];
  if (src->num_blocks < num_shared_blocks || dst->num_blocks > 0 ||
      num_shared_blocks > engine->cfg.max_blocks_per_seq)
    return AETHER_ERR_INVALID_ARG;

  for (int32_t i = 0; i < num_shared_blocks; ++i) {
    int32_t bid = src->block_table[i];
    aether_status_t st = aether_kv_pool_retain_block(engine->kv_pool, bid);
    if (st != AETHER_OK) return st;
    dst->block_table[dst->num_blocks++] = bid;
  }
  return AETHER_OK;
}

aether_status_t aether_engine_rollback(aether_serving_engine_t *engine,
                                       int32_t req_id,
                                       int32_t new_seq_len) {
  if (!engine || req_id < 0 || req_id >= engine->num_reqs || new_seq_len < 0)
    return AETHER_ERR_INVALID_ARG;
  aether_req_slot_t *r = &engine->reqs[req_id];
  if (r->state == AETHER_SEQ_FINISHED || new_seq_len > r->seq_len)
    return AETHER_ERR_INVALID_ARG;

  /* Enforce Joint Prefix Recoverability R(S) = intersect_i R_i(S_i)! */
  if (engine->contract.joint_recoverability == AETHER_RECOV_SNAPSHOT_ONLY) {
    /* Only legal if an exact COW snapshot was saved at `new_seq_len` */
    aether_cow_snapshot_t *match = NULL;
    for (int32_t i = engine->num_snapshots - 1; i >= 0; --i) {
      aether_cow_snapshot_t *sn = &engine->snapshots[i];
      if (sn->in_use && sn->src_req_id == req_id && sn->seq_len == new_seq_len) {
        match = sn;
        break;
      }
    }
    if (!match) {
      engine->rejected_unsafe_rollbacks++;
      return AETHER_ERR_UNSAFE_ROLLBACK;
    }
    /* Atomically restore snapshot KV blocks (COW retain) + carry_buf */
    release_all_req_blocks(engine, r);
    for (int32_t b = 0; b < match->num_blocks; ++b) {
      if (match->block_table[b] >= 0) {
        aether_kv_pool_retain_block(engine->kv_pool, match->block_table[b]);
        r->block_table[b] = match->block_table[b];
      } else {
        r->block_table[b] = -1;
      }
    }
    r->num_blocks = match->num_blocks;
    if (r->carry_buf && match->carry_copy && engine->contract.total_carry_bytes > 0) {
      memcpy(r->carry_buf, match->carry_copy, engine->contract.total_carry_bytes);
    }
    int32_t dropped = r->seq_len - new_seq_len;
    r->seq_len = new_seq_len;
    if (r->generated_len >= dropped) r->generated_len -= dropped;
    else r->generated_len = 0;
    engine->total_rollbacks++;
    return AETHER_OK;
  }

  int32_t keep_blocks = blocks_needed_for(new_seq_len, engine->cfg.kv_cfg.block_size);
  while (r->num_blocks > keep_blocks) {
    int32_t bid = r->block_table[--r->num_blocks];
    if (bid >= 0) aether_kv_pool_release_block(engine->kv_pool, bid);
    r->block_table[r->num_blocks] = -1;
  }
  int32_t dropped = r->seq_len - new_seq_len;
  r->seq_len = new_seq_len;
  if (r->generated_len >= dropped) r->generated_len -= dropped;
  else r->generated_len = 0;
  engine->total_rollbacks++;
  return AETHER_OK;
}

aether_status_t aether_engine_snapshot(aether_serving_engine_t *engine,
                                       int32_t req_id,
                                       int32_t *out_snapshot_id) {
  if (!engine || !out_snapshot_id || req_id < 0 || req_id >= engine->num_reqs)
    return AETHER_ERR_INVALID_ARG;
  if (engine->num_snapshots >= AETHER_MAX_SNAPSHOTS) return AETHER_ERR_OOM;

  aether_req_slot_t *r = &engine->reqs[req_id];
  int32_t sid = engine->num_snapshots;
  aether_cow_snapshot_t *sn = &engine->snapshots[sid];
  memset(sn, 0, sizeof(*sn));
  sn->in_use = 1;
  sn->snapshot_id = sid;
  sn->src_req_id = req_id;
  sn->seq_len = r->seq_len;
  sn->num_blocks = r->num_blocks;
  if (r->num_blocks > 0) {
    sn->block_table = (int32_t *)malloc((size_t)r->num_blocks * sizeof(int32_t));
    if (!sn->block_table) return AETHER_ERR_OOM;
    for (int32_t b = 0; b < r->num_blocks; ++b) {
      sn->block_table[b] = r->block_table[b];
      if (r->block_table[b] >= 0) {
        aether_kv_pool_retain_block(engine->kv_pool, r->block_table[b]);
      }
    }
  }
  if (r->carry_buf && engine->contract.total_carry_bytes > 0) {
    sn->carry_copy = (uint8_t *)aligned_alloc_64(engine->contract.total_carry_bytes);
    if (!sn->carry_copy) {
      for (int32_t b = 0; b < sn->num_blocks; ++b) {
        if (sn->block_table[b] >= 0)
          aether_kv_pool_release_block(engine->kv_pool, sn->block_table[b]);
      }
      free(sn->block_table);
      sn->block_table = NULL;
      sn->in_use = 0;
      return AETHER_ERR_OOM;
    }
    memcpy(sn->carry_copy, r->carry_buf, engine->contract.total_carry_bytes);
  }
  engine->num_snapshots++;
  *out_snapshot_id = sid;
  return AETHER_OK;
}

aether_status_t aether_engine_release_snapshot(aether_serving_engine_t *engine,
                                               int32_t snapshot_id) {
  if (!engine || snapshot_id < 0 || snapshot_id >= engine->num_snapshots)
    return AETHER_ERR_INVALID_ARG;
  aether_cow_snapshot_t *sn = &engine->snapshots[snapshot_id];
  if (!sn->in_use) return AETHER_OK;
  if (sn->block_table) {
    for (int32_t b = 0; b < sn->num_blocks; ++b) {
      if (sn->block_table[b] >= 0)
        aether_kv_pool_release_block(engine->kv_pool, sn->block_table[b]);
    }
    free(sn->block_table);
    sn->block_table = NULL;
  }
  free(sn->carry_copy);
  sn->carry_copy = NULL;
  sn->in_use = 0;
  return AETHER_OK;
}

aether_status_t aether_engine_restore_prefix(aether_serving_engine_t *engine,
                                             int32_t dst_req_id,
                                             int32_t src_req_id,
                                             int32_t target_len,
                                             int32_t *out_restored_pos,
                                             int32_t *out_replay_tokens) {
  if (!engine || dst_req_id < 0 || dst_req_id >= engine->num_reqs ||
      src_req_id < 0 || src_req_id >= engine->num_reqs || target_len < 0)
    return AETHER_ERR_INVALID_ARG;
  aether_req_slot_t *dst = &engine->reqs[dst_req_id];
  aether_req_slot_t *src = &engine->reqs[src_req_id];

  if (engine->contract.joint_recoverability == AETHER_RECOV_ARBITRARY_TRUNCATE) {
    int32_t avail = target_len < src->seq_len ? target_len : src->seq_len;
    int32_t nblk = blocks_needed_for(avail, engine->cfg.kv_cfg.block_size);
    if (nblk > src->num_blocks) nblk = src->num_blocks;
    release_all_req_blocks(engine, dst);
    for (int32_t b = 0; b < nblk; ++b) {
      if (src->block_table[b] >= 0) {
        aether_kv_pool_retain_block(engine->kv_pool, src->block_table[b]);
        dst->block_table[b] = src->block_table[b];
      } else {
        dst->block_table[b] = -1;
      }
    }
    dst->num_blocks = nblk;
    dst->seq_len = avail;
    if (out_restored_pos) *out_restored_pos = avail;
    if (out_replay_tokens) *out_replay_tokens = target_len - avail;
    return AETHER_OK;
  }

  /* Hybrid/Carry model: find latest COW snapshot of src_req with seq_len <= target_len */
  aether_cow_snapshot_t *best = NULL;
  for (int32_t i = 0; i < engine->num_snapshots; ++i) {
    aether_cow_snapshot_t *sn = &engine->snapshots[i];
    if (sn->in_use && sn->src_req_id == src_req_id && sn->seq_len <= target_len) {
      if (!best || sn->seq_len > best->seq_len) best = sn;
    }
  }
  release_all_req_blocks(engine, dst);
  if (!best) {
    dst->seq_len = 0;
    if (dst->carry_buf && engine->contract.total_carry_bytes > 0)
      memset(dst->carry_buf, 0, engine->contract.total_carry_bytes);
    if (out_restored_pos) *out_restored_pos = 0;
    if (out_replay_tokens) *out_replay_tokens = target_len;
    return AETHER_OK;
  }
  for (int32_t b = 0; b < best->num_blocks; ++b) {
    if (best->block_table[b] >= 0) {
      aether_kv_pool_retain_block(engine->kv_pool, best->block_table[b]);
      dst->block_table[b] = best->block_table[b];
    } else {
      dst->block_table[b] = -1;
    }
  }
  dst->num_blocks = best->num_blocks;
  dst->seq_len = best->seq_len;
  if (dst->carry_buf && best->carry_copy && engine->contract.total_carry_bytes > 0) {
    memcpy(dst->carry_buf, best->carry_copy, engine->contract.total_carry_bytes);
  }
  if (out_restored_pos) *out_restored_pos = best->seq_len;
  if (out_replay_tokens) *out_replay_tokens = target_len - best->seq_len;
  return AETHER_OK;
}

void aether_engine_get_state_contract(const aether_serving_engine_t *engine,
                                      aether_state_contract_info_t *out_info) {
  if (!engine || !out_info) return;
  *out_info = engine->contract;
}

static void populate_kv_from_output(aether_serving_engine_t *eng,
                                    aether_req_slot_t *r,
                                    int32_t start_pos,
                                    int32_t count) {
  int32_t kv_dim = eng->cfg.kv_cfg.num_kv_heads * eng->cfg.kv_cfg.head_dim;
  for (int32_t t = 0; t < count; ++t) {
    int32_t pos = start_pos + t;
    for (int32_t d = 0; d < kv_dim; ++d) {
      float v = r->output_buf[(size_t)(d + t) % eng->model_out_floats];
      eng->kv_tmp_k[d] = v;
      eng->kv_tmp_v[d] = v * 0.5f + (float)(pos & 7) * 0.01f;
    }
    aether_kv_pool_write_token(eng->kv_pool, r->block_table, r->num_blocks,
                               pos, eng->kv_tmp_k, eng->kv_tmp_v);
  }
}

aether_status_t aether_engine_step(aether_serving_engine_t *engine,
                                   aether_step_report_t *out_report) {
  if (!engine) return AETHER_ERR_INVALID_ARG;
  double t0 = now_ms();
  aether_step_report_t rep;
  memset(&rep, 0, sizeof(rep));
  rep.step_id = engine->total_steps + 1;

  /* 1. Count currently active decoding sequences */
  int32_t active_cnt = 0;
  for (int32_t i = 0; i < engine->num_reqs; ++i) {
    if (engine->reqs[i].state == AETHER_SEQ_DECODING) active_cnt++;
  }

  /* 2. Resume PREEMPTED or admit WAITING requests up to max_active_seqs & token budget */
  int32_t token_budget = engine->cfg.max_batch_tokens;
  int32_t scheduled[AETHER_MAX_REQUESTS];
  int32_t n_sched = 0;

  /* First schedule ongoing DECODING sequences (1 token each, preempt youngest if OOM) */
  for (int32_t i = 0; i < engine->num_reqs && token_budget > 0; ++i) {
    aether_req_slot_t *r = &engine->reqs[i];
    if (r->state != AETHER_SEQ_DECODING) continue;
    int32_t target_len = r->seq_len + 1;
    aether_status_t st = ensure_req_blocks(engine, r, target_len);
    if (st == AETHER_ERR_OOM) {
      /* Preempt the latest active decoding request to free KV blocks */
      int32_t victim = -1;
      for (int32_t j = engine->num_reqs - 1; j > i; --j) {
        if (engine->reqs[j].state == AETHER_SEQ_DECODING) { victim = j; break; }
      }
      if (victim >= 0) {
        release_all_req_blocks(engine, &engine->reqs[victim]);
        engine->reqs[victim].seq_len = 0;
        engine->reqs[victim].generated_len = 0;
        engine->reqs[victim].state = AETHER_SEQ_PREEMPTED;
        active_cnt--;
        rep.preempted_this_step++;
        engine->total_preemptions++;
        st = ensure_req_blocks(engine, r, target_len);
      }
    }
    if (st == AETHER_OK) {
      scheduled[n_sched++] = i;
      token_budget -= 1;
      rep.scheduled_decodes++;
    }
  }

  /* Next admit PREEMPTED / WAITING requests for Prefill in the SAME iteration (Continuous Batching!) */
  for (int pass = 0; pass < 2; ++pass) {
    aether_seq_state_t want = (pass == 0) ? AETHER_SEQ_PREEMPTED : AETHER_SEQ_WAITING;
    for (int32_t i = 0; i < engine->num_reqs; ++i) {
      aether_req_slot_t *r = &engine->reqs[i];
      if (r->state != want) continue;
      if (active_cnt >= engine->cfg.max_active_seqs) break;
      if (r->prompt_len > token_budget && n_sched > 0) continue;
      int32_t need_blocks = blocks_needed_for(r->prompt_len, engine->cfg.kv_cfg.block_size);
      if (need_blocks - r->num_blocks > aether_kv_pool_num_free(engine->kv_pool)) continue;
      if (ensure_req_blocks(engine, r, r->prompt_len) != AETHER_OK) continue;
      r->state = AETHER_SEQ_PREFILLING;
      active_cnt++;
      scheduled[n_sched++] = i;
      token_budget = (r->prompt_len < token_budget) ? (token_budget - r->prompt_len) : 0;
      rep.scheduled_prefills++;
    }
  }

  /* 3. Execute compiled Aether backend (`x86_cpu` / `riscv_gcv` / `cuda`) for each scheduled seq */
  for (int32_t s = 0; s < n_sched; ++s) {
    aether_req_slot_t *r = &engine->reqs[scheduled[s]];
    aether_tensor_desc_t in_desc;
    aether_tensor_desc_t out_descs[8];
    float *extra_outs[8];
    int32_t n_outs = engine->sess_info.num_outputs;
    if (n_outs <= 0) n_outs = 1;
    if (n_outs > 8) n_outs = 8;
    memset(&in_desc, 0, sizeof(in_desc));
    memset(out_descs, 0, sizeof(out_descs));
    memset(extra_outs, 0, sizeof(extra_outs));
    in_desc.data = r->input_buf;
    in_desc.dtype = engine->in0_spec.dtype;
    in_desc.rank = engine->in0_spec.rank;
    for (int32_t d = 0; d < in_desc.rank && d < AETHER_MAX_RANK; ++d) in_desc.shape[d] = engine->in0_spec.shape[d];
    for (int32_t oi = 0; oi < n_outs; ++oi) {
      aether_tensor_spec_info_t osp;
      aether_session_get_output_spec(engine->session, oi, &osp);
      if (oi == 0) {
        out_descs[oi].data = r->output_buf;
      } else {
        extra_outs[oi] = (float *)aligned_alloc_64(osp.nbytes > 0 ? osp.nbytes : 64);
        out_descs[oi].data = extra_outs[oi];
      }
      out_descs[oi].dtype = osp.dtype;
      out_descs[oi].rank = osp.rank;
      for (int32_t d = 0; d < osp.rank && d < AETHER_MAX_RANK; ++d) out_descs[oi].shape[d] = osp.shape[d];
    }
    aether_status_t st = aether_session_run(engine->session, &in_desc, 1, out_descs, n_outs);
    for (int32_t oi = 1; oi < n_outs; ++oi) free(extra_outs[oi]);
    if (st != AETHER_OK) return st;

    if (r->state == AETHER_SEQ_PREFILLING) {
      populate_kv_from_output(engine, r, 0, r->prompt_len);
      r->seq_len = r->prompt_len;
      evict_expired_window_blocks(engine, r);
      if (r->carry_buf && engine->contract.total_carry_bytes >= sizeof(float)) {
        float *cf = (float *)r->carry_buf;
        cf[0] += r->output_buf[0];
      }
      rep.tokens_processed += r->prompt_len;
      engine->total_prefill_tokens += r->prompt_len;
      if (r->max_new_tokens == 0) {
        release_all_req_blocks(engine, r);
        r->state = AETHER_SEQ_FINISHED;
        rep.finished_this_step++;
        engine->completed_requests++;
      } else {
        r->state = AETHER_SEQ_DECODING;
      }
    } else if (r->state == AETHER_SEQ_DECODING) {
      populate_kv_from_output(engine, r, r->seq_len, 1);
      r->seq_len += 1;
      evict_expired_window_blocks(engine, r);
      if (r->carry_buf && engine->contract.total_carry_bytes >= sizeof(float)) {
        float *cf = (float *)r->carry_buf;
        cf[0] += r->output_buf[0];
      }
      r->generated_len += 1;
      rep.tokens_processed += 1;
      engine->total_decode_tokens += 1;
      /* Feed deterministic residual perturbation from output back into next decode step */
      size_t n_copy = engine->model_in_floats < engine->model_out_floats
                          ? engine->model_in_floats
                          : engine->model_out_floats;
      for (size_t k = 0; k < n_copy; ++k) {
        r->input_buf[k] = 0.9f * r->input_buf[k] + 0.1f * r->output_buf[k];
      }
      if (r->generated_len >= r->max_new_tokens) {
        release_all_req_blocks(engine, r);
        r->state = AETHER_SEQ_FINISHED;
        rep.finished_this_step++;
        engine->completed_requests++;
      }
    }
  }

  rep.step_ms = now_ms() - t0;
  rep.kv_blocks_used = aether_kv_pool_num_used(engine->kv_pool);
  rep.kv_blocks_total = engine->cfg.kv_cfg.num_blocks;
  engine->total_steps++;
  engine->total_compute_ms += rep.step_ms;

  if (out_report) *out_report = rep;
  return AETHER_OK;
}

aether_seq_state_t aether_engine_get_req_state(const aether_serving_engine_t *engine,
                                               int32_t req_id,
                                               int32_t *out_seq_len,
                                               int32_t *out_num_blocks) {
  if (!engine || req_id < 0 || req_id >= engine->num_reqs) return AETHER_SEQ_FREE;
  const aether_req_slot_t *r = &engine->reqs[req_id];
  if (out_seq_len) *out_seq_len = r->seq_len;
  if (out_num_blocks) *out_num_blocks = r->num_blocks;
  return r->state;
}

aether_status_t aether_engine_get_req_output(const aether_serving_engine_t *engine,
                                             int32_t req_id,
                                             float *out_buf,
                                             size_t max_floats,
                                             size_t *out_floats) {
  if (!engine || !out_buf || req_id < 0 || req_id >= engine->num_reqs)
    return AETHER_ERR_INVALID_ARG;
  size_t n = engine->model_out_floats < max_floats ? engine->model_out_floats : max_floats;
  memcpy(out_buf, engine->reqs[req_id].output_buf, n * sizeof(float));
  if (out_floats) *out_floats = n;
  return AETHER_OK;
}

void aether_engine_get_stats(const aether_serving_engine_t *engine,
                             aether_serving_stats_t *out_stats) {
  if (!engine || !out_stats) return;
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->backend = engine->sess_info.backend;
  snprintf(out_stats->entry_func, sizeof(out_stats->entry_func), "%s", engine->sess_info.func_name);
  out_stats->total_steps = engine->total_steps;
  out_stats->total_submitted = engine->num_reqs;
  out_stats->completed_requests = engine->completed_requests;
  out_stats->total_preemptions = engine->total_preemptions;
  out_stats->total_rollbacks = engine->total_rollbacks;
  out_stats->total_prefill_tokens = engine->total_prefill_tokens;
  out_stats->total_decode_tokens = engine->total_decode_tokens;
  out_stats->kv_blocks_used = aether_kv_pool_num_used(engine->kv_pool);
  out_stats->kv_blocks_total = engine->cfg.kv_cfg.num_blocks;
  out_stats->evicted_window_blocks = engine->evicted_window_blocks;
  int32_t act_sn = 0;
  for (int32_t i = 0; i < engine->num_snapshots; ++i) if (engine->snapshots[i].in_use) act_sn++;
  out_stats->active_snapshots = act_sn;
  out_stats->rejected_unsafe_rollbacks = engine->rejected_unsafe_rollbacks;
  out_stats->joint_recoverability = engine->contract.joint_recoverability;
  out_stats->kv_window_tokens = engine->contract.kv_window_tokens;
  out_stats->total_compute_ms = engine->total_compute_ms;

  for (int32_t i = 0; i < engine->num_reqs; ++i) {
    aether_seq_state_t st = engine->reqs[i].state;
    if (st == AETHER_SEQ_WAITING) out_stats->waiting_requests++;
    else if (st == AETHER_SEQ_PREEMPTED) out_stats->preempted_requests++;
    else if (st == AETHER_SEQ_PREFILLING || st == AETHER_SEQ_DECODING) out_stats->active_requests++;
  }
}
