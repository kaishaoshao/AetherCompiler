#include "aether/serving.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_file(const char *path, const char *txt) {
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); exit(1); }
  fputs(txt, f);
  fclose(f);
}

static void test_kv_pool_prefix_and_paged_attention(void) {
  aether_kv_pool_config_t cfg = {8, 2, 4, 4}; /* 8 blocks, 2 kv_heads, B=4, D=4 */
  aether_kv_pool_t *pool = NULL;
  if (aether_kv_pool_create(&cfg, &pool) != AETHER_OK) exit(10);
  if (aether_kv_pool_num_free(pool) != 8) exit(11);

  int32_t b0 = -1, b1 = -1;
  if (aether_kv_pool_alloc_block(pool, &b0) != AETHER_OK) exit(12);
  if (aether_kv_pool_alloc_block(pool, &b1) != AETHER_OK) exit(13);
  int32_t bt[2] = {b0, b1};

  /* Write 6 tokens across 2 blocks (block_size=4) */
  float k_in[8], v_in[8], k_rd[8], v_rd[8];
  for (int pos = 0; pos < 6; ++pos) {
    for (int i = 0; i < 8; ++i) {
      k_in[i] = (float)(pos + 1) * 0.1f + (float)i * 0.05f;
      v_in[i] = (float)(pos + 1) * 0.2f - (float)i * 0.03f;
    }
    if (aether_kv_pool_write_token(pool, bt, 2, pos, k_in, v_in) != AETHER_OK) exit(14);
  }
  if (aether_kv_pool_read_token(pool, bt, 2, 5, k_rd, v_rd) != AETHER_OK) exit(15);
  if (fabsf(k_rd[0] - 0.6f) > 1e-6f || fabsf(v_rd[0] - 1.2f) > 1e-6f) exit(16);

  /* Test GQA PagedAttention: 4 Q heads over 2 KV heads (group=2) */
  float q[16], out[16];
  for (int i = 0; i < 16; ++i) q[i] = 0.25f + 0.05f * (float)(i % 4);
  if (aether_kv_pool_paged_attention_f32(pool, bt, 6, 4, q, 0.5f, out) != AETHER_OK) exit(17);
  /* Heads 0 and 1 share KV head 0 and identical Q slices -> identical output! */
  for (int d = 0; d < 4; ++d) {
    if (fabsf(out[d] - out[4 + d]) > 1e-6f) exit(18);
    if (!isfinite(out[d])) exit(19);
  }

  /* Prefix sharing refcount test */
  if (aether_kv_pool_retain_block(pool, b0) != AETHER_OK) exit(20);
  if (aether_kv_pool_refcount(pool, b0) != 2) exit(21);
  if (aether_kv_pool_release_block(pool, b0) != AETHER_OK) exit(22);
  if (aether_kv_pool_num_used(pool) != 2) exit(23); /* still refcount=1 */
  if (aether_kv_pool_release_block(pool, b0) != AETHER_OK) exit(24);
  if (aether_kv_pool_release_block(pool, b1) != AETHER_OK) exit(25);
  if (aether_kv_pool_num_free(pool) != 8) exit(26); /* 100% reclaimed! */
  aether_kv_pool_destroy(pool);
  printf("  [PASS] Paged KV Pool + GQA PagedAttention + Prefix Refcount\n");
}

static void test_continuous_batching_preemption_and_rollback(const char *mock_so) {
  const char *pkg_dir = "/tmp/aether_c_serving_ut";
  char cmd[256];
  snprintf(cmd, sizeof(cmd), "mkdir -p %s", pkg_dir);
  if (system(cmd) != 0) exit(30);

  char abi_path[256], pkg_path[256];
  snprintf(abi_path, sizeof(abi_path), "%s/mock.runtime_abi.json", pkg_dir);
  snprintf(pkg_path, sizeof(pkg_path), "%s/aether_package.json", pkg_dir);

  write_file(abi_path,
             "{\n"
             "  \"func_name\": \"mock_linear\",\n"
             "  \"c_symbol\": \"_mlir_ciface_mock_linear\",\n"
             "  \"workspace_bytes\": 64,\n"
             "  \"user_inputs\": [{\"name\": \"x\", \"dtype\": \"f32\", \"dims\": [1, 4]}],\n"
             "  \"weight_args\": [{\"name\": \"w\", \"dtype\": \"f32\", \"dims\": [4, 4]}],\n"
             "  \"outputs\": [{\"name\": \"y\", \"dtype\": \"f32\", \"dims\": [1, 4]}]\n"
             "}\n");

  char pkg_json[1024];
  snprintf(pkg_json, sizeof(pkg_json),
           "{\n"
           "  \"package_version\": \"aether.package.v1\",\n"
           "  \"backend\": \"x86_cpu\",\n"
           "  \"artifact_path\": \"%s\",\n"
           "  \"runtime_abi_path\": \"%s\"\n"
           "}\n",
           mock_so, abi_path);
  write_file(pkg_path, pkg_json);

  /* Tight KV pool (only 4 blocks of size 4!) to exercise preemption + resume + rollback */
  aether_serving_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.package_path = pkg_path;
  cfg.sess_opts = aether_session_options_default();
  cfg.kv_cfg.num_blocks = 4;
  cfg.kv_cfg.num_kv_heads = 2;
  cfg.kv_cfg.block_size = 4;
  cfg.kv_cfg.head_dim = 4;
  cfg.max_active_seqs = 3;
  cfg.max_batch_tokens = 16;
  cfg.max_blocks_per_seq = 4;

  aether_serving_engine_t *eng = NULL;
  if (aether_engine_create(&cfg, &eng) != AETHER_OK) exit(31);

  float w[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  if (aether_engine_set_weight(eng, "w", w, sizeof(w)) != AETHER_OK) exit(32);

  float p0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float p1[4] = {2.0f, 1.0f, 0.5f, 0.25f};
  float p2[4] = {0.5f, 0.5f, 0.5f, 0.5f};
  int32_t r0 = -1, r1 = -1, r2 = -1;
  if (aether_engine_submit(eng, p0, 8, 2, &r0) != AETHER_OK) exit(33); /* needs 2 blocks -> 3 blocks on decode */
  if (aether_engine_submit(eng, p1, 8, 2, &r1) != AETHER_OK) exit(34); /* needs 2 blocks -> triggers preemption! */
  if (aether_engine_submit(eng, p2, 4, 1, &r2) != AETHER_OK) exit(35);

  aether_step_report_t rep;
  /* Step 1: admits r0 (2 blocks) + r1 (2 blocks) -> 4/4 KV blocks full! */
  if (aether_engine_step(eng, &rep) != AETHER_OK) exit(36);
  if (rep.scheduled_prefills != 2 || rep.kv_blocks_used != 4) exit(37);

  /* Speculative rollback r0 from 8 -> 3 tokens: reclaims 1 physical KV block immediately! */
  if (aether_engine_rollback(eng, r0, 3) != AETHER_OK) exit(38);
  int32_t sl0 = 0, nb0 = 0;
  aether_engine_get_req_state(eng, r0, &sl0, &nb0);
  if (sl0 != 3 || nb0 != 1) exit(39);

  /* Run remaining steps until all 3 requests finish cleanly */
  aether_serving_stats_t stats;
  for (int s = 0; s < 16; ++s) {
    if (aether_engine_step(eng, &rep) != AETHER_OK) exit(40);
    aether_engine_get_stats(eng, &stats);
    if (stats.completed_requests == 3) break;
  }
  aether_engine_get_stats(eng, &stats);
  if (stats.completed_requests != 3 || stats.kv_blocks_used != 0 || stats.total_rollbacks != 1) {
    fprintf(stderr, "Unexpected serving stats: comp=%d kv_used=%d rb=%d\n",
            stats.completed_requests, stats.kv_blocks_used, stats.total_rollbacks);
    exit(41);
  }

  float out0[4] = {0};
  size_t got0 = 0;
  if (aether_engine_get_req_output(eng, r0, out0, 4, &got0) != AETHER_OK || got0 != 4) exit(42);
  /* mock_linear multiplies by identity matrix -> preserves input vector! */
  if (fabsf(out0[0] - 1.0f) > 1e-5f || fabsf(out0[3] - 4.0f) > 1e-5f) exit(43);

  aether_engine_destroy(eng);
  printf("  [PASS] Continuous Batching + KV Preemption/Resume + Speculative Rollback (0 leaked blocks)\n");
}


static void test_hybrid_state_contract_cow_and_window_eviction(const char *mock_so) {
  const char *pkg_dir = "/tmp/aether_c_serving_hybrid_ut";
  char cmd[256];
  snprintf(cmd, sizeof(cmd), "mkdir -p %s", pkg_dir);
  if (system(cmd) != 0) exit(50);

  char abi_path[256], pkg_path[256], sc_path[256];
  snprintf(abi_path, sizeof(abi_path), "%s/mock.runtime_abi.json", pkg_dir);
  snprintf(pkg_path, sizeof(pkg_path), "%s/aether_package.json", pkg_dir);
  snprintf(sc_path, sizeof(sc_path), "%s/hybrid.state_contract.json", pkg_dir);

  write_file(abi_path,
             "{\n"
             "  \"func_name\": \"mock_linear\",\n"
             "  \"c_symbol\": \"_mlir_ciface_mock_linear\",\n"
             "  \"workspace_bytes\": 64,\n"
             "  \"user_inputs\": [{\"name\": \"x\", \"dtype\": \"f32\", \"dims\": [1, 4]}],\n"
             "  \"weight_args\": [{\"name\": \"w\", \"dtype\": \"f32\", \"dims\": [4, 4]}],\n"
             "  \"outputs\": [{\"name\": \"y\", \"dtype\": \"f32\", \"dims\": [1, 4]}]\n"
             "}\n");
  char pkg_json[1024];
  snprintf(pkg_json, sizeof(pkg_json),
           "{\n  \"package_version\": \"aether.package.v1\",\n  \"backend\": \"x86_cpu\",\n"
           "  \"artifact_path\": \"%s\",\n  \"runtime_abi_path\": \"%s\"\n}\n",
           mock_so, abi_path);
  write_file(pkg_path, pkg_json);

  /* Hybrid contract: O(w=4) window KV + recurrent carry (64B) -> joint R(S) = snapshot_only */
  write_file(sc_path,
             "{\n"
             "  \"schema\": \"aether.state_contract.v1\",\n"
             "  \"model_name\": \"hybrid_win_carry\",\n"
             "  \"joint_recoverability\": \"snapshot_only\",\n"
             "  \"physical_state_count\": 2,\n"
             "  \"logical_consumer_count\": 2,\n"
             "  \"shared_producer_count\": 0,\n"
             "  \"states\": [\n"
             "    {\"kind\": \"kv_window\", \"retention\": \"window\", \"window_size\": 4, \"carry_bytes\": 0},\n"
             "    {\"kind\": \"recurrent_carry\", \"retention\": \"latest_only\", \"window_size\": 0, \"carry_bytes\": 64}\n"
             "  ]\n"
             "}\n");

  aether_serving_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.package_path = pkg_path;
  cfg.state_contract_path = sc_path;
  cfg.sess_opts = aether_session_options_default();
  cfg.kv_cfg.num_blocks = 12;
  cfg.kv_cfg.num_kv_heads = 2;
  cfg.kv_cfg.block_size = 4;
  cfg.kv_cfg.head_dim = 4;
  cfg.max_active_seqs = 4;
  cfg.max_batch_tokens = 32;
  cfg.max_blocks_per_seq = 8;

  aether_serving_engine_t *eng = NULL;
  if (aether_engine_create(&cfg, &eng) != AETHER_OK) exit(51);

  aether_state_contract_info_t sci;
  aether_engine_get_state_contract(eng, &sci);
  if (!sci.loaded || sci.joint_recoverability != AETHER_RECOV_SNAPSHOT_ONLY ||
      sci.kv_window_tokens != 4 || sci.total_carry_bytes != 64) exit(52);

  float w[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  if (aether_engine_set_weight(eng, "w", w, sizeof(w)) != AETHER_OK) exit(53);

  float p0[4] = {1.0f, 0.5f, 0.25f, 0.125f};
  int32_t r0 = -1, r1 = -1;
  if (aether_engine_submit(eng, p0, 4, 6, &r0) != AETHER_OK) exit(54);
  if (aether_engine_submit(eng, p0, 2, 1, &r1) != AETHER_OK) exit(55);

  aether_step_report_t rep;
  /* Step 1: r0 prefills 4 tokens (1 block). Take COW snapshot at pos=4! */
  if (aether_engine_step(eng, &rep) != AETHER_OK) exit(56);
  int32_t snap4 = -1;
  if (aether_engine_snapshot(eng, r0, &snap4) != AETHER_OK) exit(57);

  /* Advance 4 more decode steps: r0 reaches seq_len=8 -> leading block 0 (tokens 0..3)
   * expires past window w=4 and is automatically evicted! */
  for (int s = 0; s < 4; ++s) {
    if (aether_engine_step(eng, &rep) != AETHER_OK) exit(58);
  }
  aether_serving_stats_t stats;
  aether_engine_get_stats(eng, &stats);
  if (stats.evicted_window_blocks < 1) {
    fprintf(stderr, "Expected O(w) window eviction >= 1, got %d\n", stats.evicted_window_blocks);
    exit(59);
  }

  /* Test Joint Recoverability R(S) guard: arbitrary rollback to pos=6 (NO snapshot!) MUST FAIL! */
  if (aether_engine_rollback(eng, r0, 6) != AETHER_ERR_UNSAFE_ROLLBACK) exit(60);

  /* Test Joint Prefix Restore for target_len=6 -> restores COW snapshot @4 + replay_tokens=2! */
  int32_t r2 = -1;
  if (aether_engine_submit(eng, p0, 6, 1, &r2) != AETHER_OK) exit(61);
  int32_t restored_pos = -1, replay_toks = -1;
  if (aether_engine_restore_prefix(eng, r2, r0, 6, &restored_pos, &replay_toks) != AETHER_OK) exit(62);
  if (restored_pos != 4 || replay_toks != 2) {
    fprintf(stderr, "Expected snapshot restore @4 + replay 2, got pos=%d replay=%d\n",
            restored_pos, replay_toks);
    exit(63);
  }

  /* Exact rollback to saved snapshot @4 MUST SUCCEED! */
  if (aether_engine_rollback(eng, r0, 4) != AETHER_OK) exit(64);

  aether_engine_destroy(eng);
  printf("  [PASS] Hybrid State Contract: O(w) Eviction + COW Snapshot + Joint R(S) Rollback Guard\n");
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "Usage: %s <libaether_mock_kernel.so>\n", argv[0]); return 1; }
  test_kv_pool_prefix_and_paged_attention();
  test_continuous_batching_preemption_and_rollback(argv[1]);
  test_hybrid_state_contract_cow_and_window_eviction(argv[1]);
  printf("ALL C99 AETHER SERVING ENGINE TESTS PASSED!\n");
  return 0;
}
