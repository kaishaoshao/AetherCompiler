#include "aether/npu_isa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file_all(const char *path, size_t *out_sz) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz < 0) { fclose(f); return NULL; }
  uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
  if (!buf) { fclose(f); return NULL; }
  if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
  fclose(f);
  *out_sz = (size_t)sz;
  return buf;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: aether-npu-iss <firmware.aethernpu> [--ddr-in FILE] [--ddr-out FILE] [--disasm]\n");
    return 1;
  }
  const char *fw_path = argv[1];
  const char *ddr_in_path = NULL;
  const char *ddr_out_path = NULL;
  int do_disasm = 0;
  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--ddr-in") == 0 && i + 1 < argc) ddr_in_path = argv[++i];
    else if (strcmp(argv[i], "--ddr-out") == 0 && i + 1 < argc) ddr_out_path = argv[++i];
    else if (strcmp(argv[i], "--disasm") == 0) do_disasm = 1;
  }

  size_t fw_sz = 0;
  uint8_t *fw = read_file_all(fw_path, &fw_sz);
  if (!fw || fw_sz < sizeof(aether_npu_fw_header_t)) {
    fprintf(stderr, "Invalid firmware file: %s\n", fw_path);
    free(fw);
    return 2;
  }
  aether_npu_fw_header_t hdr;
  memcpy(&hdr, fw, sizeof(hdr));
  if (memcmp(hdr.magic, AETHER_NPU_MAGIC, 8) != 0 || hdr.isa_version != AETHER_NPU_ISA_VERSION) {
    fprintf(stderr, "Bad AetherNPU-64 magic/version\n");
    free(fw);
    return 3;
  }
  if (fw_sz < sizeof(hdr) + (size_t)hdr.num_insns * sizeof(uint64_t)) {
    fprintf(stderr, "Truncated instruction stream\n");
    free(fw);
    return 4;
  }
  const uint64_t *insns = (const uint64_t *)(fw + sizeof(hdr));
  if (do_disasm) {
    char line[128];
    for (uint32_t i = 0; i < hdr.num_insns; ++i) {
      aether_npu_disasm_insn(insns[i], line, sizeof(line));
      printf("%04u: %016llx  %s\n", i, (unsigned long long)insns[i], line);
    }
  }

  size_t ddr_sz = (size_t)(hdr.ddr_bytes > 0 ? hdr.ddr_bytes : 4096);
  size_t sram_sz = (size_t)(hdr.sram_bytes > 0 ? hdr.sram_bytes : 4096);
  uint8_t *ddr = (uint8_t *)calloc(1, ddr_sz);
  uint8_t *sram = (uint8_t *)calloc(1, sram_sz);
  if (ddr_in_path) {
    size_t in_sz = 0;
    uint8_t *in_b = read_file_all(ddr_in_path, &in_sz);
    if (!in_b || in_sz > ddr_sz) {
      fprintf(stderr, "Failed loading --ddr-in (%zu > %zu)\n", in_sz, ddr_sz);
      free(in_b); free(ddr); free(sram); free(fw);
      return 5;
    }
    memcpy(ddr, in_b, in_sz);
    free(in_b);
  }

  aether_npu_iss_config_t cfg = aether_npu_iss_default_config();
  aether_npu_iss_stats_t st;
  int rc = aether_npu_iss_exec(insns, hdr.num_insns, ddr, ddr_sz, sram, sram_sz, &cfg, &st);
  if (rc != 0) {
    fprintf(stderr, "ISS execution fault rc=%d\n", rc);
    free(ddr); free(sram); free(fw);
    return 6;
  }
  if (ddr_out_path) {
    FILE *fo = fopen(ddr_out_path, "wb");
    if (!fo || fwrite(ddr, 1, ddr_sz, fo) != ddr_sz) {
      fprintf(stderr, "Failed writing --ddr-out\n");
      if (fo) fclose(fo);
      free(ddr); free(sram); free(fw);
      return 7;
    }
    fclose(fo);
  }

  printf("{\"insns_executed\":%llu,\"total_cycles\":%llu,\"dma_cycles\":%llu,"
         "\"cube_cycles\":%llu,\"vec_cycles\":%llu,\"barriers\":%llu,"
         "\"total_flops\":%llu,\"dma_bytes\":%llu,\"cube_util_pct\":%.2f,\"latency_ms\":%.6f}\n",
         (unsigned long long)st.insns_executed, (unsigned long long)st.total_cycles,
         (unsigned long long)st.dma_cycles, (unsigned long long)st.cube_cycles,
         (unsigned long long)st.vec_cycles, (unsigned long long)st.barrier_count,
         (unsigned long long)st.total_flops, (unsigned long long)st.dma_bytes,
         st.cube_util_pct, st.latency_ms);
  free(ddr); free(sram); free(fw);
  return 0;
}
