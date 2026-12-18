#include "aether/serving.h"
#include "aether/llm_server.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_deterministic(float *buf, size_t n, uint32_t seed, float scale) {
  uint32_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    buf[i] = (((float)(int32_t)(s >> 8) / 8388608.0f) - 1.0f) * scale;
  }
}


static int run_llm_dynamic_mode(const char *pkg_path, const char *weights_path, int num_reqs) {
  aether_llm_config_t cfg = {pkg_path, weights_path, 32, 16, -1};
  aether_llm_engine_t *eng = NULL;
  aether_status_t st = aether_llm_engine_create(&cfg, &eng);
  if (st != AETHER_OK) {
    fprintf(stderr, "aether_llm_engine_create failed: %s\n", aether_status_string(st));
    return 10;
  }
  int32_t req_ids[16];
  if (num_reqs > 16) num_reqs = 16;
  for (int i = 0; i < num_reqs; ++i) {
    int32_t prompt[6] = {10 + i, 20 + i, 30 + i, 40 + i, 50 + i, 60 + i};
    if (aether_llm_submit(eng, prompt, 3 + (i % 4), 4, &req_ids[i]) != AETHER_OK) {
      aether_llm_engine_destroy(eng);
      return 11;
    }
  }
  while (aether_llm_num_active(eng) > 0) {
    aether_llm_step_report_t rep;
    if (aether_llm_step(eng, &rep) != AETHER_OK) { aether_llm_engine_destroy(eng); return 12; }
    printf("  llm_step=%d | seqs=%d (pf=%d dec=%d) tokens=%d fin=%d | kv=%d/%d | %.2f ms\n",
           rep.step_id, rep.num_seqs_scheduled, rep.num_prefill_seqs, rep.num_decode_seqs,
           rep.total_tokens, rep.newly_finished, rep.kv_blocks_used, rep.kv_blocks_total, rep.step_ms);
  }
  aether_llm_engine_destroy(eng);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr,
            "Usage: aether-serve <aether_package.json> [--state-contract FILE] [--threads N] [--requests K] [--info-only]\n");
    return 1;
  }
  const char *pkg_path = argv[1];
  const char *sc_path = NULL;
  int threads = 1;
  int num_reqs = 4;
  int info_only = 0;
  int llm_dynamic = 0;
  const char *weights_path = NULL;
  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    else if (strcmp(argv[i], "--requests") == 0 && i + 1 < argc) num_reqs = atoi(argv[++i]);
    else if (strcmp(argv[i], "--state-contract") == 0 && i + 1 < argc) sc_path = argv[++i];
    else if (strcmp(argv[i], "--info-only") == 0) info_only = 1;
    else if (strcmp(argv[i], "--llm-dynamic") == 0) llm_dynamic = 1;
    else if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights_path = argv[++i];
  }
  if (llm_dynamic) return run_llm_dynamic_mode(pkg_path, weights_path, num_reqs);

  aether_serving_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.package_path = pkg_path;
  cfg.state_contract_path = sc_path;
  cfg.sess_opts = aether_session_options_default();
  cfg.sess_opts.num_threads = threads;
  cfg.kv_cfg.num_blocks = 32;
  cfg.kv_cfg.num_kv_heads = 2;
  cfg.kv_cfg.block_size = 8;
  cfg.kv_cfg.head_dim = 16;
  cfg.max_active_seqs = 3;
  cfg.max_batch_tokens = 32;
  cfg.max_blocks_per_seq = 16;

  aether_serving_engine_t *eng = NULL;
  aether_status_t st = aether_engine_create(&cfg, &eng);
  if (st != AETHER_OK) {
    fprintf(stderr, "aether_engine_create failed: %s\n", aether_status_string(st));
    return 2;
  }

  aether_serving_stats_t stats;
  aether_engine_get_stats(eng, &stats);
  printf("AetherServe Engine Ready: backend=%s, entry=%s, kv_blocks=%d, threads=%d\n",
         aether_backend_name(stats.backend), stats.entry_func, stats.kv_blocks_total, threads);
  if (info_only) {
    aether_engine_destroy(eng);
    return 0;
  }

  /* Inspect package tensor specs via runtime reflection API */
  aether_session_t *probe = NULL;
  aether_session_info_t info;
  aether_tensor_spec_info_t in0_sp, out0_sp;
  memset(&in0_sp, 0, sizeof(in0_sp));
  memset(&out0_sp, 0, sizeof(out0_sp));
  if (aether_session_create(pkg_path, &cfg.sess_opts, &probe) != AETHER_OK) {
    aether_engine_destroy(eng);
    return 3;
  }
  aether_session_get_info(probe, &info);
  if (info.num_inputs > 0) aether_session_get_input_spec(probe, 0, &in0_sp);
  if (info.num_outputs > 0) aether_session_get_output_spec(probe, 0, &out0_sp);

  /* Bind deterministic weights matching package ABI */
  float **w_ptrs = (float **)calloc((size_t)(info.num_weights + 1), sizeof(float *));
  for (int32_t w = 0; w < info.num_weights; ++w) {
    aether_tensor_spec_info_t wsp;
    aether_session_get_weight_spec(probe, w, &wsp);
    size_t nf = wsp.nbytes / sizeof(float);
    w_ptrs[w] = (float *)malloc(wsp.nbytes > 0 ? wsp.nbytes : 64);
    fill_deterministic(w_ptrs[w], nf, (uint32_t)(100 + w), 0.05f);
    st = aether_engine_set_weight(eng, wsp.name, w_ptrs[w], wsp.nbytes);
    if (st != AETHER_OK) {
      fprintf(stderr, "set_weight(%s) failed: %s\n", wsp.name, aether_status_string(st));
      aether_session_destroy(probe);
      return 4;
    }
  }
  aether_session_destroy(probe);

  size_t in_nf = in0_sp.numel > 0 ? in0_sp.numel : 1;
  size_t out_nf = out0_sp.numel > 0 ? out0_sp.numel : 1;
  float *prompt_buf = (float *)malloc(in_nf * sizeof(float));
  int32_t req_ids[32];
  if (num_reqs > 32) num_reqs = 32;

  /* Submit staggered concurrent requests */
  for (int i = 0; i < num_reqs; ++i) {
    fill_deterministic(prompt_buf, in_nf, (uint32_t)(1000 + i * 17), 0.2f);
    int32_t plen = 6 + (i % 3) * 4;
    int32_t gen = 2 + (i % 2);
    st = aether_engine_submit(eng, prompt_buf, plen, gen, &req_ids[i]);
    if (st != AETHER_OK) { fprintf(stderr, "submit failed\n"); return 5; }
  }

  int did_rollback = 0;
  int32_t saved_snap_id = -1;
  for (int step = 0; step < 32; ++step) {
    aether_step_report_t rep;
    st = aether_engine_step(eng, &rep);
    if (st != AETHER_OK) {
      fprintf(stderr, "step %d failed: %s\n", step, aether_status_string(st));
      return 6;
    }
    printf("  step=%d | prefills=%d decodes=%d tokens=%d finished=%d | kv=%d/%d | %.2f ms\n",
           rep.step_id, rep.scheduled_prefills, rep.scheduled_decodes, rep.tokens_processed,
           rep.finished_this_step, rep.kv_blocks_used, rep.kv_blocks_total, rep.step_ms);

    /* Take COW snapshot after step 0 and test Joint Recoverability R(S) rollback guard */
    if (!did_rollback && step == 0) {
      int32_t sl = 0, nb = 0;
      if (aether_engine_get_req_state(eng, req_ids[0], &sl, &nb) == AETHER_SEQ_DECODING && sl > 4) {
        aether_engine_snapshot(eng, req_ids[0], &saved_snap_id);
        /* Arbitrary truncation: succeeds on pure-KV, rejected safely on hybrid snapshot_only! */
        aether_status_t rbst = aether_engine_rollback(eng, req_ids[0], sl - 2);
        if (rbst == AETHER_ERR_UNSAFE_ROLLBACK) {
          /* Hybrid contract enforced! Roll back legally to saved COW snapshot instead */
          aether_engine_rollback(eng, req_ids[0], sl);
        }
        did_rollback = 1;
      }
    }

    aether_engine_get_stats(eng, &stats);
    if (stats.completed_requests == stats.total_submitted) break;
  }

  if (saved_snap_id >= 0) aether_engine_release_snapshot(eng, saved_snap_id);
  aether_engine_get_stats(eng, &stats);
  float *out_buf = (float *)malloc(out_nf * sizeof(float));
  double checksum = 0.0;
  for (int i = 0; i < num_reqs; ++i) {
    size_t got = 0;
    aether_engine_get_req_output(eng, req_ids[i], out_buf, out_nf, &got);
    for (size_t k = 0; k < got; ++k) checksum += (double)out_buf[k];
  }
  printf("AetherServe Done: completed=%d/%d steps=%d prefill_tok=%d decode_tok=%d rollbacks=%d unsafe_rb_blocked=%d evicted_win=%d kv_leaked=%d checksum=%.6f\n",
         stats.completed_requests, stats.total_submitted, stats.total_steps,
         stats.total_prefill_tokens, stats.total_decode_tokens,
         stats.total_rollbacks, stats.rejected_unsafe_rollbacks, stats.evicted_window_blocks,
         stats.kv_blocks_used, checksum);

  free(out_buf);
  free(prompt_buf);
  for (int32_t w = 0; w < info.num_weights; ++w) free(w_ptrs[w]);
  free(w_ptrs);
  aether_engine_destroy(eng);
  return (stats.completed_requests == stats.total_submitted && stats.kv_blocks_used == 0) ? 0 : 7;
}
