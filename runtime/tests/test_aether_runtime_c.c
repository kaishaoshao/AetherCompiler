#include "aether/runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: aether-runtime-test <path_to_libmock_kernel.so>\n");
    return 1;
  }
  const char *so_path = argv[1];
  const char *pkg_dir = "/tmp/aether_c_rt_unit_pkg";
  char cmd[512];
  snprintf(cmd, sizeof(cmd), "mkdir -p %s", pkg_dir);
  if (system(cmd) != 0) return 2;

  char abi_path[512], pkg_path[512];
  snprintf(abi_path, sizeof(abi_path), "%s/mock_linear.runtime_abi.json", pkg_dir);
  snprintf(pkg_path, sizeof(pkg_path), "%s/aether_package.json", pkg_dir);

  FILE *fa = fopen(abi_path, "wb");
  if (!fa) return 3;
  fprintf(fa,
          "{\n"
          "  \"func_name\": \"mock_linear\",\n"
          "  \"c_symbol\": \"_mlir_ciface_mock_linear\",\n"
          "  \"num_user_inputs\": 1,\n"
          "  \"user_inputs\": [{\"dims\": [2, 3], \"dtype\": \"f32\"}],\n"
          "  \"weight_args\": [{\"name\": \"w\", \"dims\": [3, 2], \"dtype\": \"f32\"}],\n"
          "  \"outputs\": [{\"dims\": [2, 2], \"dtype\": \"f32\"}],\n"
          "  \"workspace_bytes\": 256,\n"
          "  \"sram_workspace_bytes\": 256,\n"
          "  \"ddr_workspace_bytes\": 0\n"
          "}\n");
  fclose(fa);

  FILE *fp = fopen(pkg_path, "wb");
  if (!fp) return 4;
  fprintf(fp,
          "{\n"
          "  \"package_version\": \"aether.package.v1\",\n"
          "  \"backend\": \"x86_cpu\",\n"
          "  \"target_id\": \"x86-64-mock\",\n"
          "  \"artifact_path\": \"%s\",\n"
          "  \"runtime_abi_path\": \"mock_linear.runtime_abi.json\"\n"
          "}\n",
          so_path);
  fclose(fp);

  aether_session_options_t opts = aether_session_options_default();
  aether_session_t *sess = NULL;
  aether_status_t st = aether_session_create(pkg_dir, &opts, &sess);
  if (st != AETHER_OK) {
    fprintf(stderr, "create failed: %s\n", aether_status_string(st));
    return 5;
  }

  aether_session_info_t info;
  aether_session_get_info(sess, &info);
  if (info.backend != AETHER_BACKEND_X86_CPU || info.num_inputs != 1 || info.num_weights != 1 ||
      info.num_outputs != 1 || info.workspace_bytes != 256) {
    fprintf(stderr, "unexpected session info\n");
    aether_session_destroy(sess);
    return 6;
  }

  /* Verify missing-weight error guard */
  float x[6] = {1, 2, 3, 4, 5, 6};
  float w[6] = {1, 0, 0, 1, 1, 1};
  float y[4] = {0, 0, 0, 0};
  aether_tensor_desc_t in_desc = {x, AETHER_DTYPE_F32, 2, {2, 3}};
  aether_tensor_desc_t w_desc = {w, AETHER_DTYPE_F32, 2, {3, 2}};
  aether_tensor_desc_t out_desc = {y, AETHER_DTYPE_F32, 2, {2, 2}};

  if (aether_session_run(sess, &in_desc, 1, &out_desc, 1) != AETHER_ERR_MISSING_WEIGHT) {
    fprintf(stderr, "expected AETHER_ERR_MISSING_WEIGHT\n");
    aether_session_destroy(sess);
    return 7;
  }

  /* Bind weight & execute */
  st = aether_session_set_weight(sess, "w", &w_desc);
  if (st != AETHER_OK) {
    fprintf(stderr, "set_weight failed: %s\n", aether_status_string(st));
    aether_session_destroy(sess);
    return 8;
  }
  st = aether_session_run(sess, &in_desc, 1, &out_desc, 1);
  if (st != AETHER_OK) {
    fprintf(stderr, "run failed: %s\n", aether_status_string(st));
    aether_session_destroy(sess);
    return 9;
  }

  /* Expected: [1*1+2*0+3*1=4, 1*0+2*1+3*1=5; 4*1+5*0+6*1=10, 4*0+5*1+6*1=11] */
  float gold[4] = {4.0f, 5.0f, 10.0f, 11.0f};
  for (int i = 0; i < 4; ++i) {
    if (fabsf(y[i] - gold[i]) > 1e-5f) {
      fprintf(stderr, "mismatch at %d: got %f vs gold %f\n", i, y[i], gold[i]);
      aether_session_destroy(sess);
      return 10;
    }
  }

  aether_session_destroy(sess);
  printf("C Runtime API test PASSED (x86_cpu dlopen + static workspace + exact matmul)!\n");
  return 0;
}
