#include "aether/runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: aether-run <package_dir_or_aether_package.json> [--threads N]\n");
    return 1;
  }
  aether_session_options_t opts = aether_session_options_default();
  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      opts.num_threads = atoi(argv[++i]);
    }
  }
  aether_session_t *sess = NULL;
  aether_status_t st = aether_session_create(argv[1], &opts, &sess);
  if (st != AETHER_OK) {
    fprintf(stderr, "aether_session_create failed: %s\n", aether_status_string(st));
    return 2;
  }
  aether_session_info_t info;
  aether_session_get_info(sess, &info);
  printf("AetherRuntime Package Loaded:\n");
  printf("  backend          : %s (vlen=%d, threads=%d)\n",
         aether_backend_name(info.backend), info.vlen_bits, opts.num_threads);
  printf("  entry_func       : %s\n", info.func_name);
  printf("  target_id        : %s\n", info.target_id[0] ? info.target_id : "default");
  printf("  tensors          : inputs=%d, weights=%d, outputs=%d\n",
         info.num_inputs, info.num_weights, info.num_outputs);
  printf("  static_workspace : %lld bytes (sram=%lld, ddr=%lld)\n",
         (long long)info.workspace_bytes,
         (long long)info.sram_workspace_bytes,
         (long long)info.ddr_workspace_bytes);
  aether_session_destroy(sess);
  return 0;
}
