#define _POSIX_C_SOURCE 200809L
#include "aether/llm_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct llm_seq {
  int32_t active;
  int32_t finished;
  int32_t prefill_done;
  int32_t req_id;
  int32_t prompt_len;
  int32_t prefill_pos;
  int32_t max_new;
  int32_t gen_len;
  int32_t prompt_ids[AETHER_LLM_MAX_GEN_TOKENS];
  int32_t gen_ids[AETHER_LLM_MAX_GEN_TOKENS];
  int32_t num_blocks;
  int32_t block_table[64];
} llm_seq_t;

struct aether_llm_engine {
  aether_session_t *sess;
  aether_weight_bundle_t *wb;
  void **synth_weights;
  int32_t num_weights;
  int32_t num_inputs;
  int32_t max_batch_tokens;
  int32_t max_active_seqs;
  int32_t eos_token_id;
  int32_t max_blocks_per_seq;
  int32_t num_kv_blocks;
  int32_t block_size;
  int32_t step_counter;
  int32_t next_req_id;

  aether_kv_pool_t *kv_pool;
  void **kv_bufs;
  aether_tensor_desc_t *in_descs;

  int32_t *in_tok;
  int32_t *in_pos;
  int32_t *in_slot;
  int32_t *in_bt;
  int32_t *in_ctx;
  int32_t *in_cu;
  int32_t *out_tok;

  llm_seq_t seqs[AETHER_LLM_MAX_SEQS];
};

static double llm_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static size_t llm_dt_sz(aether_dtype_t dt) {
  return (dt == AETHER_DTYPE_I8 || dt == AETHER_DTYPE_U8) ? 1 : (dt == AETHER_DTYPE_F64 || dt == AETHER_DTYPE_I64 ? 8 : 4);
}

static void *llm_alloc64(size_t nbytes) {
  size_t sz = ((nbytes + 63) / 64) * 64;
  void *p = NULL;
  if (posix_memalign(&p, 64, sz > 0 ? sz : 64) != 0) return NULL;
  memset(p, 0, sz > 0 ? sz : 64);
  return p;
}

static aether_status_t bind_weights_or_synth(aether_llm_engine_t *e, const char *w_path) {
  if (w_path && w_path[0]) {
    aether_status_t st = aether_weights_open(w_path, &e->wb);
    if (st != AETHER_OK) return st;
    int32_t bound = 0;
    st = aether_weights_bind_all(e->sess, e->wb, &bound);
    return (st == AETHER_OK && bound == e->num_weights) ? AETHER_OK : AETHER_ERR_INVALID_ARG;
  }
  e->synth_weights = (void **)calloc((size_t)(e->num_weights + 1), sizeof(void *));
  if (!e->synth_weights) return AETHER_ERR_OOM;
  for (int32_t i = 0; i < e->num_weights; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_weight_spec(e->sess, i, &sp);
    size_t b = sp.numel * llm_dt_sz(sp.dtype);
    e->synth_weights[i] = llm_alloc64(b);
    if (!e->synth_weights[i]) return AETHER_ERR_OOM;
    if (sp.dtype == AETHER_DTYPE_I8 || sp.dtype == AETHER_DTYPE_U8) {
      int8_t *p = (int8_t *)e->synth_weights[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int8_t)(0x30 + (k % 7));
    } else {
      float *p = (float *)e->synth_weights[i];
      float scale = strstr(sp.name, "norm") ? 1.0f : 0.02f;
      for (size_t k = 0; k < sp.numel; ++k) p[k] = scale * (float)(1 + (int)(k % 3));
    }
    aether_tensor_desc_t wd = {e->synth_weights[i], sp.dtype, sp.rank, {0}};
    for (int32_t d = 0; d < sp.rank; ++d) wd.shape[d] = sp.shape[d];
    aether_status_t st = aether_session_set_weight(e->sess, sp.name, &wd);
    if (st != AETHER_OK) return st;
  }
  return AETHER_OK;
}

static aether_status_t ensure_seq_kv_blocks(aether_llm_engine_t *e, llm_seq_t *seq, int32_t need_tokens) {
  int32_t need_blks = (need_tokens + e->block_size - 1) / e->block_size;
  if (need_blks > e->max_blocks_per_seq) return AETHER_ERR_OOM;
  while (seq->num_blocks < need_blks) {
    int32_t blk = -1;
    aether_status_t st = aether_kv_pool_alloc_block(e->kv_pool, &blk);
    if (st != AETHER_OK) return st;
    seq->block_table[seq->num_blocks++] = blk;
  }
  return AETHER_OK;
}

static void release_seq_kv_blocks(aether_llm_engine_t *e, llm_seq_t *seq) {
  for (int32_t i = 0; i < seq->num_blocks; ++i)
    aether_kv_pool_release_block(e->kv_pool, seq->block_table[i]);
  seq->num_blocks = 0;
}

aether_status_t aether_llm_engine_create(const aether_llm_config_t *cfg,
                                         aether_llm_engine_t **out_eng) {
  if (!cfg || !cfg->package_path || !out_eng) return AETHER_ERR_INVALID_ARG;
  aether_llm_engine_t *e = (aether_llm_engine_t *)calloc(1, sizeof(*e));
  if (!e) return AETHER_ERR_OOM;

  aether_status_t st = aether_session_create(cfg->package_path, NULL, &e->sess);
  if (st != AETHER_OK) { free(e); return st; }

  aether_session_info_t info;
  aether_session_get_info(e->sess, &info);
  if (info.num_inputs < 8 || info.num_outputs < 1) {
    aether_llm_engine_destroy(e);
    return AETHER_ERR_INVALID_ARG;
  }
  e->num_inputs = info.num_inputs;
  e->num_weights = info.num_weights;
  e->max_batch_tokens = cfg->max_batch_tokens > 0 ? cfg->max_batch_tokens : 64;
  e->max_active_seqs = (cfg->max_active_seqs > 0 && cfg->max_active_seqs <= AETHER_LLM_MAX_SEQS)
                           ? cfg->max_active_seqs : 16;
  e->eos_token_id = cfg->eos_token_id;
  e->next_req_id = 1;

  aether_tensor_spec_info_t sp_bt, sp_kv;
  aether_session_get_input_spec(e->sess, 3, &sp_bt);
  aether_session_get_input_spec(e->sess, 6, &sp_kv);
  e->max_blocks_per_seq = (int32_t)(sp_bt.shape[1] > 0 ? sp_bt.shape[1] : 16);
  e->num_kv_blocks = (int32_t)(sp_kv.shape[0] > 0 ? sp_kv.shape[0] : 16);
  e->block_size = (int32_t)(sp_kv.shape[1] > 0 ? sp_kv.shape[1] : 16);

  aether_kv_pool_config_t kcfg = {e->num_kv_blocks, 1, e->block_size, 1};
  st = aether_kv_pool_create(&kcfg, &e->kv_pool);
  if (st != AETHER_OK) { aether_llm_engine_destroy(e); return st; }

  st = bind_weights_or_synth(e, cfg->weights_path);
  if (st != AETHER_OK) { aether_llm_engine_destroy(e); return st; }

  e->in_descs = (aether_tensor_desc_t *)calloc((size_t)e->num_inputs, sizeof(*e->in_descs));
  e->kv_bufs = (void **)calloc((size_t)e->num_inputs, sizeof(void *));
  for (int32_t i = 6; i < e->num_inputs; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_input_spec(e->sess, i, &sp);
    e->kv_bufs[i] = llm_alloc64(sp.numel * llm_dt_sz(sp.dtype));
    e->in_descs[i].data = e->kv_bufs[i];
    e->in_descs[i].dtype = sp.dtype;
    e->in_descs[i].rank = sp.rank;
    for (int32_t d = 0; d < sp.rank; ++d) e->in_descs[i].shape[d] = sp.shape[d];
  }
  e->in_tok = (int32_t *)llm_alloc64((size_t)e->max_batch_tokens * 4);
  e->in_pos = (int32_t *)llm_alloc64((size_t)e->max_batch_tokens * 4);
  e->in_slot = (int32_t *)llm_alloc64((size_t)e->max_batch_tokens * 4);
  e->in_bt = (int32_t *)llm_alloc64((size_t)e->max_active_seqs * (size_t)e->max_blocks_per_seq * 4);
  e->in_ctx = (int32_t *)llm_alloc64((size_t)e->max_active_seqs * 4);
  e->in_cu = (int32_t *)llm_alloc64((size_t)(e->max_active_seqs + 1) * 4);
  e->out_tok = (int32_t *)llm_alloc64((size_t)e->max_batch_tokens * 4);

  *out_eng = e;
  return AETHER_OK;
}

void aether_llm_engine_destroy(aether_llm_engine_t *e) {
  if (!e) return;
  for (int i = 0; i < AETHER_LLM_MAX_SEQS; ++i)
    if (e->seqs[i].active) release_seq_kv_blocks(e, &e->seqs[i]);
  if (e->sess) aether_session_destroy(e->sess);
  if (e->wb) aether_weights_close(e->wb);
  if (e->kv_pool) aether_kv_pool_destroy(e->kv_pool);
  if (e->synth_weights) {
    for (int32_t i = 0; i < e->num_weights; ++i) free(e->synth_weights[i]);
    free(e->synth_weights);
  }
  if (e->kv_bufs) {
    for (int32_t i = 6; i < e->num_inputs; ++i) free(e->kv_bufs[i]);
    free(e->kv_bufs);
  }
  free(e->in_descs);
  free(e->in_tok); free(e->in_pos); free(e->in_slot);
  free(e->in_bt); free(e->in_ctx); free(e->in_cu); free(e->out_tok);
  free(e);
}

aether_status_t aether_llm_submit(aether_llm_engine_t *e, const int32_t *prompt_ids,
                                  int32_t prompt_len, int32_t max_new_tokens,
                                  int32_t *out_req_id) {
  if (!e || !prompt_ids || prompt_len <= 0 || prompt_len > AETHER_LLM_MAX_GEN_TOKENS || max_new_tokens <= 0)
    return AETHER_ERR_INVALID_ARG;
  int slot = -1;
  for (int i = 0; i < AETHER_LLM_MAX_SEQS; ++i) {
    if (!e->seqs[i].active) { slot = i; break; }
  }
  if (slot < 0) return AETHER_ERR_OOM;
  llm_seq_t *s = &e->seqs[slot];
  memset(s, 0, sizeof(*s));
  s->active = 1;
  s->req_id = e->next_req_id++;
  s->prompt_len = prompt_len;
  s->max_new = max_new_tokens < AETHER_LLM_MAX_GEN_TOKENS ? max_new_tokens : AETHER_LLM_MAX_GEN_TOKENS;
  memcpy(s->prompt_ids, prompt_ids, (size_t)prompt_len * sizeof(int32_t));
  if (out_req_id) *out_req_id = s->req_id;
  return AETHER_OK;
}

aether_status_t aether_llm_step(aether_llm_engine_t *e, aether_llm_step_report_t *out_rep) {
  if (!e) return AETHER_ERR_INVALID_ARG;
  double t0 = llm_now_ms();
  int sched_slots[AETHER_LLM_MAX_SEQS];
  int sched_is_pf[AETHER_LLM_MAX_SEQS];
  int sched_tok_cnt[AETHER_LLM_MAX_SEQS];
  int32_t B = 0, T = 0, n_pf = 0, n_dec = 0;

  /* Pack active decode + chunked/full prefill requests into ONE ragged batch (T <= max_batch_tokens) */
  for (int i = 0; i < AETHER_LLM_MAX_SEQS && B < e->max_active_seqs && T < e->max_batch_tokens; ++i) {
    llm_seq_t *s = &e->seqs[i];
    if (!s->active || s->finished) continue;
    int32_t budget = e->max_batch_tokens - T;
    int32_t take = 0;
    int is_pf = !s->prefill_done;
    if (is_pf) {
      int32_t rem = s->prompt_len - s->prefill_pos;
      take = rem <= budget ? rem : budget;
      if (ensure_seq_kv_blocks(e, s, s->prefill_pos + take) != AETHER_OK) continue;
    } else {
      take = 1;
      if (ensure_seq_kv_blocks(e, s, s->prompt_len + s->gen_len) != AETHER_OK) continue;
    }
    e->in_cu[B] = T;
    for (int32_t j = 0; j < e->max_blocks_per_seq; ++j)
      e->in_bt[B * e->max_blocks_per_seq + j] = (j < s->num_blocks) ? s->block_table[j] : 0;

    if (is_pf) {
      for (int32_t k = 0; k < take; ++k) {
        int32_t pos = s->prefill_pos + k;
        int32_t blk = s->block_table[pos / e->block_size];
        e->in_tok[T + k] = s->prompt_ids[pos];
        e->in_pos[T + k] = pos;
        e->in_slot[T + k] = blk * e->block_size + (pos % e->block_size);
      }
      e->in_ctx[B] = s->prefill_pos + take;
      n_pf++;
    } else {
      int32_t pos = s->prompt_len + s->gen_len - 1;
      int32_t blk = s->block_table[pos / e->block_size];
      e->in_tok[T] = s->gen_ids[s->gen_len - 1];
      e->in_pos[T] = pos;
      e->in_slot[T] = blk * e->block_size + (pos % e->block_size);
      e->in_ctx[B] = pos + 1;
      n_dec++;
    }
    sched_slots[B] = i;
    sched_is_pf[B] = is_pf;
    sched_tok_cnt[B] = take;
    T += take;
    B++;
  }
  e->in_cu[B] = T;

  if (B == 0) {
    if (out_rep) memset(out_rep, 0, sizeof(*out_rep));
    return AETHER_OK;
  }

  /* Execute ONE dynamic-shape forward pass on the Route J `.so`! */
  e->in_descs[0] = (aether_tensor_desc_t){e->in_tok,  AETHER_DTYPE_I32, 1, {T}};
  e->in_descs[1] = (aether_tensor_desc_t){e->in_pos,  AETHER_DTYPE_I32, 1, {T}};
  e->in_descs[2] = (aether_tensor_desc_t){e->in_slot, AETHER_DTYPE_I32, 1, {T}};
  e->in_descs[3] = (aether_tensor_desc_t){e->in_bt,   AETHER_DTYPE_I32, 2, {B, e->max_blocks_per_seq}};
  e->in_descs[4] = (aether_tensor_desc_t){e->in_ctx,  AETHER_DTYPE_I32, 1, {B}};
  e->in_descs[5] = (aether_tensor_desc_t){e->in_cu,   AETHER_DTYPE_I32, 1, {B + 1}};
  aether_tensor_desc_t out_desc = {e->out_tok, AETHER_DTYPE_I32, 1, {T}};

  aether_status_t st = aether_session_run(e->sess, e->in_descs, e->num_inputs, &out_desc, 1);
  if (st != AETHER_OK) return st;

  int32_t newly_fin = 0;
  for (int32_t b = 0; b < B; ++b) {
    llm_seq_t *s = &e->seqs[sched_slots[b]];
    int32_t last_tok = e->out_tok[e->in_cu[b + 1] - 1];
    if (sched_is_pf[b]) {
      s->prefill_pos += sched_tok_cnt[b];
      if (s->prefill_pos >= s->prompt_len) {
        s->prefill_done = 1;
        s->gen_ids[s->gen_len++] = last_tok;
      }
    } else {
      s->gen_ids[s->gen_len++] = last_tok;
    }
    if (s->prefill_done && (s->gen_len >= s->max_new || (e->eos_token_id >= 0 && last_tok == e->eos_token_id))) {
      s->finished = 1;
      release_seq_kv_blocks(e, s);
      newly_fin++;
    }
  }

  e->step_counter++;
  if (out_rep) {
    out_rep->step_id = e->step_counter;
    out_rep->num_seqs_scheduled = B;
    out_rep->num_prefill_seqs = n_pf;
    out_rep->num_decode_seqs = n_dec;
    out_rep->total_tokens = T;
    out_rep->newly_finished = newly_fin;
    out_rep->kv_blocks_used = aether_kv_pool_num_used(e->kv_pool);
    out_rep->kv_blocks_total = e->num_kv_blocks;
    out_rep->step_ms = llm_now_ms() - t0;
  }
  return AETHER_OK;
}

aether_status_t aether_llm_get_output(const aether_llm_engine_t *e, int32_t req_id,
                                      int32_t *out_tokens, int32_t cap,
                                      int32_t *out_len, int32_t *out_finished) {
  if (!e) return AETHER_ERR_INVALID_ARG;
  for (int i = 0; i < AETHER_LLM_MAX_SEQS; ++i) {
    const llm_seq_t *s = &e->seqs[i];
    if (s->active && s->req_id == req_id) {
      int32_t n = s->gen_len < cap ? s->gen_len : cap;
      if (out_tokens && n > 0) memcpy(out_tokens, s->gen_ids, (size_t)n * sizeof(int32_t));
      if (out_len) *out_len = s->gen_len;
      if (out_finished) *out_finished = s->finished;
      return AETHER_OK;
    }
  }
  return AETHER_ERR_INVALID_ARG;
}

int32_t aether_llm_num_active(const aether_llm_engine_t *e) {
  if (!e) return 0;
  int32_t cnt = 0;
  for (int i = 0; i < AETHER_LLM_MAX_SEQS; ++i)
    if (e->seqs[i].active && !e->seqs[i].finished) cnt++;
  return cnt;
}
