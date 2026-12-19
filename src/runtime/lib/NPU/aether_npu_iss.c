#include "aether/npu_isa.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct iss_state {
  uint64_t regs[AETHER_NPU_NUM_REGS];
  uint8_t *ddr;
  size_t ddr_bytes;
  uint8_t *sram;
  size_t sram_bytes;
  aether_npu_iss_config_t cfg;
  uint64_t dma_cyc;
  uint64_t cube_cyc;
  uint64_t vec_cyc;
  uint64_t insns;
  uint64_t barriers;
  uint64_t flops;
  uint64_t dma_bytes;
} iss_state_t;

aether_npu_iss_config_t aether_npu_iss_default_config(void) {
  aether_npu_iss_config_t c;
  c.clock_ghz = 1.5;
  c.cube_macs_per_cyc = 4096;
  c.vec_lanes = 64;
  c.dma_bytes_per_cyc = 256;
  return c;
}

static inline uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }
static inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return b ? (a + b - 1) / b : a; }

static inline float decode_fp8_e4m3fn(uint8_t raw) {
  uint32_t sign = (raw >> 7) & 1u;
  uint32_t exp = (raw >> 3) & 0xFu;
  uint32_t mant = raw & 0x7u;
  float val = 0.0f;
  if (exp == 0u) {
    val = (float)mant * 0.001953125f; /* 2^-9 */
  } else if (exp == 15u && mant == 7u) {
    val = 0.0f;
  } else {
    val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
  }
  return sign ? -val : val;
}

static int check_bounds(uint64_t off, size_t nbytes, size_t limit) {
  return (off <= limit) && (nbytes <= limit - off);
}

static int exec_cube_gemm_f32(iss_state_t *st, uint8_t rd, uint8_t rs0,
                              uint8_t rs1, uint8_t rs2, uint64_t imm40) {
  uint64_t m = (st->regs[rs2] >> 20) & 0xFFFFFu;
  uint64_t n = st->regs[rs2] & 0xFFFFFu;
  uint64_t k = imm40 & 0xFFFFFFFFULL;
  int accum = (int)((imm40 >> 32) & 1ULL);
  size_t szA = (size_t)(m * k * 4), szB = (size_t)(k * n * 4), szC = (size_t)(m * n * 4);
  if (!check_bounds(st->regs[rs0], szA, st->ddr_bytes) ||
      !check_bounds(st->regs[rs1], szB, st->ddr_bytes) ||
      !check_bounds(st->regs[rd],  szC, st->ddr_bytes))
    return -2;
  const float *A = (const float *)(st->ddr + st->regs[rs0]);
  const float *B = (const float *)(st->ddr + st->regs[rs1]);
  float *C = (float *)(st->ddr + st->regs[rd]);
  for (uint64_t i = 0; i < m; ++i) {
    for (uint64_t j = 0; j < n; ++j) {
      float acc = accum ? C[i * n + j] : 0.0f;
      for (uint64_t p = 0; p < k; ++p) acc += A[i * k + p] * B[p * n + j];
      C[i * n + j] = acc;
    }
  }
  uint64_t macs = m * n * k;
  st->flops += 2 * macs;
  st->cube_cyc += max_u64(1, ceil_div_u64(macs, st->cfg.cube_macs_per_cyc));
  return 0;
}

static int exec_cube_gemm_fp8(iss_state_t *st, uint8_t rd, uint8_t rs0,
                              uint8_t rs1, uint8_t rs2, uint64_t imm40) {
  uint64_t m = (imm40 >> 26) & 0x3FFFu;
  uint64_t n = (imm40 >> 13) & 0x1FFFu;
  uint64_t k = imm40 & 0x1FFFu;
  uint64_t kb = (k + 127) / 128;
  uint64_t nb = (n + 127) / 128;
  size_t szA = (size_t)(m * k * 4), szW = (size_t)(k * n);
  size_t szS = (size_t)(kb * nb * 4), szC = (size_t)(m * n * 4);
  if (!check_bounds(st->regs[rs0], szA, st->ddr_bytes) ||
      !check_bounds(st->regs[rs1], szW, st->ddr_bytes) ||
      !check_bounds(st->regs[rs2], szS, st->ddr_bytes) ||
      !check_bounds(st->regs[rd],  szC, st->ddr_bytes))
    return -2;
  const float *A = (const float *)(st->ddr + st->regs[rs0]);
  const uint8_t *Wq = (const uint8_t *)(st->ddr + st->regs[rs1]);
  const float *Sw = (const float *)(st->ddr + st->regs[rs2]);
  float *C = (float *)(st->ddr + st->regs[rd]);
  for (uint64_t i = 0; i < m; ++i) {
    for (uint64_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      uint64_t jb = j >> 7;
      for (uint64_t p = 0; p < k; ++p) {
        float sc = Sw[(p >> 7) * nb + jb];
        acc += A[i * k + p] * decode_fp8_e4m3fn(Wq[p * n + j]) * sc;
      }
      C[i * n + j] = acc;
    }
  }
  uint64_t macs = m * n * k;
  st->flops += 2 * macs;
  st->cube_cyc += max_u64(1, ceil_div_u64(macs, st->cfg.cube_macs_per_cyc * 2ULL));
  return 0;
}

static int exec_vec_binary(iss_state_t *st, uint8_t op, uint8_t rd,
                           uint8_t rs0, uint8_t rs1, uint8_t rs2, uint64_t imm40) {
  if (op == AETHER_NPU_OP_VEC_SWIGLU_F32 && rs2 == 1) {
    uint64_t rows = (imm40 >> 20) & 0xFFFFFu;
    uint64_t cols = imm40 & 0xFFFFFu;
    size_t szIn = (size_t)(rows * cols * 2 * 4), szOut = (size_t)(rows * cols * 4);
    if (!check_bounds(st->regs[rs0], szIn, st->ddr_bytes) ||
        !check_bounds(st->regs[rd], szOut, st->ddr_bytes)) return -2;
    const float *GU = (const float *)(st->ddr + st->regs[rs0]);
    float *Y = (float *)(st->ddr + st->regs[rd]);
    for (uint64_t r = 0; r < rows; ++r) {
      const float *g_row = GU + r * (2 * cols);
      const float *u_row = g_row + cols;
      for (uint64_t c = 0; c < cols; ++c) {
        float g = g_row[c];
        Y[r * cols + c] = (g / (1.0f + expf(-g))) * u_row[c];
      }
    }
    st->flops += 4 * rows * cols;
    st->vec_cyc += max_u64(1, ceil_div_u64(rows * cols, st->cfg.vec_lanes));
    return 0;
  }
  uint64_t count = imm40;
  size_t sz = (size_t)(count * 4);
  if (!check_bounds(st->regs[rs0], sz, st->ddr_bytes) ||
      !check_bounds(st->regs[rs1], sz, st->ddr_bytes) ||
      !check_bounds(st->regs[rd],  sz, st->ddr_bytes))
    return -2;
  const float *A = (const float *)(st->ddr + st->regs[rs0]);
  const float *B = (const float *)(st->ddr + st->regs[rs1]);
  float *Y = (float *)(st->ddr + st->regs[rd]);
  for (uint64_t i = 0; i < count; ++i) {
    if (op == AETHER_NPU_OP_VEC_ADD_F32) Y[i] = A[i] + B[i];
    else if (op == AETHER_NPU_OP_VEC_MUL_F32) Y[i] = A[i] * B[i];
    else {
      float g = A[i];
      Y[i] = (g / (1.0f + expf(-g))) * B[i];
    }
  }
  st->flops += (op == AETHER_NPU_OP_VEC_SWIGLU_F32 ? 4 : 1) * count;
  st->vec_cyc += max_u64(1, ceil_div_u64(count, st->cfg.vec_lanes));
  return 0;
}

static int exec_vec_norm_or_softmax(iss_state_t *st, uint8_t op, uint8_t rd,
                                    uint8_t rs0, uint8_t rs1, uint8_t rs2, uint64_t imm40) {
  uint64_t rows = (imm40 >> 20) & 0xFFFFFu;
  uint64_t cols = imm40 & 0xFFFFFu;
  size_t szX = (size_t)(rows * cols * 4);
  if (!check_bounds(st->regs[rs0], szX, st->ddr_bytes)) return -2;
  const float *X = (const float *)(st->ddr + st->regs[rs0]);

  if (op == AETHER_NPU_OP_VEC_RMSNORM) {
    if (!check_bounds(st->regs[rs1], (size_t)(cols * 4), st->ddr_bytes) ||
        !check_bounds(st->regs[rd], szX, st->ddr_bytes)) return -2;
    const float *W = (const float *)(st->ddr + st->regs[rs1]);
    float *Y = (float *)(st->ddr + st->regs[rd]);
    uint32_t eps_bits = (uint32_t)(st->regs[rs2] & 0xFFFFFFFFULL);
    float eps = 1e-6f;
    memcpy(&eps, &eps_bits, sizeof(float));
    for (uint64_t r = 0; r < rows; ++r) {
      float ss = 0.0f;
      for (uint64_t c = 0; c < cols; ++c) ss += X[r * cols + c] * X[r * cols + c];
      float inv = 1.0f / sqrtf(ss / (float)cols + eps);
      for (uint64_t c = 0; c < cols; ++c) Y[r * cols + c] = X[r * cols + c] * inv * W[c];
    }
  } else if (op == AETHER_NPU_OP_VEC_SOFTMAX) {
    if (!check_bounds(st->regs[rd], szX, st->ddr_bytes)) return -2;
    float *Y = (float *)(st->ddr + st->regs[rd]);
    for (uint64_t r = 0; r < rows; ++r) {
      float mx = X[r * cols];
      for (uint64_t c = 1; c < cols; ++c) if (X[r * cols + c] > mx) mx = X[r * cols + c];
      float sm = 0.0f;
      for (uint64_t c = 0; c < cols; ++c) { Y[r * cols + c] = expf(X[r * cols + c] - mx); sm += Y[r * cols + c]; }
      for (uint64_t c = 0; c < cols; ++c) Y[r * cols + c] /= sm;
    }
  } else { /* ARGMAX */
    if (!check_bounds(st->regs[rd], (size_t)(rows * 4), st->ddr_bytes)) return -2;
    int32_t *O = (int32_t *)(st->ddr + st->regs[rd]);
    for (uint64_t r = 0; r < rows; ++r) {
      int32_t best = 0;
      float bv = X[r * cols];
      for (uint64_t c = 1; c < cols; ++c) {
        if (X[r * cols + c] > bv) { bv = X[r * cols + c]; best = (int32_t)c; }
      }
      O[r] = best;
    }
  }
  st->flops += 4 * rows * cols;
  st->vec_cyc += max_u64(1, ceil_div_u64(rows * cols, st->cfg.vec_lanes));
  return 0;
}

static int exec_single_insn(iss_state_t *st, uint64_t w, int *halted) {
  uint8_t op = aether_npu_dec_op(w);
  uint8_t rd = aether_npu_dec_rd(w);
  uint8_t rs0 = aether_npu_dec_rs0(w);
  uint8_t rs1 = aether_npu_dec_rs1(w);
  uint8_t rs2 = aether_npu_dec_rs2(w);
  uint64_t imm = aether_npu_dec_imm40(w);
  st->insns++;

  switch (op) {
    case AETHER_NPU_OP_NOP: return 0;
    case AETHER_NPU_OP_SET_ADDR:
    case AETHER_NPU_OP_SET_SHAPE:
    case AETHER_NPU_OP_SET_IMM32:
      st->regs[rd] = imm;
      return 0;
    case AETHER_NPU_OP_HALT:
      *halted = 1;
      return 0;
    case AETHER_NPU_OP_DMA_LOAD: {
      size_t nb = (size_t)st->regs[rs1];
      if (!check_bounds(st->regs[rs0], nb, st->ddr_bytes) ||
          !check_bounds(st->regs[rd],  nb, st->sram_bytes)) return -2;
      memcpy(st->sram + st->regs[rd], st->ddr + st->regs[rs0], nb);
      st->dma_bytes += nb;
      st->dma_cyc += max_u64(1, ceil_div_u64(nb, st->cfg.dma_bytes_per_cyc));
      return 0;
    }
    case AETHER_NPU_OP_DMA_STORE: {
      size_t nb = (size_t)st->regs[rs1];
      if (!check_bounds(st->regs[rs0], nb, st->sram_bytes) ||
          !check_bounds(st->regs[rd],  nb, st->ddr_bytes)) return -2;
      memcpy(st->ddr + st->regs[rd], st->sram + st->regs[rs0], nb);
      st->dma_bytes += nb;
      st->dma_cyc += max_u64(1, ceil_div_u64(nb, st->cfg.dma_bytes_per_cyc));
      return 0;
    }
    case AETHER_NPU_OP_CUBE_GEMM_F32: return exec_cube_gemm_f32(st, rd, rs0, rs1, rs2, imm);
    case AETHER_NPU_OP_CUBE_GEMM_FP8: return exec_cube_gemm_fp8(st, rd, rs0, rs1, rs2, imm);
    case AETHER_NPU_OP_VEC_ADD_F32:
    case AETHER_NPU_OP_VEC_MUL_F32:
    case AETHER_NPU_OP_VEC_SWIGLU_F32:
      return exec_vec_binary(st, op, rd, rs0, rs1, rs2, imm);
    case AETHER_NPU_OP_VEC_SILU_F32: {
      size_t sz = (size_t)(imm * 4);
      if (!check_bounds(st->regs[rs0], sz, st->ddr_bytes) ||
          !check_bounds(st->regs[rd],  sz, st->ddr_bytes)) return -2;
      const float *X = (const float *)(st->ddr + st->regs[rs0]);
      float *Y = (float *)(st->ddr + st->regs[rd]);
      for (uint64_t i = 0; i < imm; ++i) Y[i] = X[i] / (1.0f + expf(-X[i]));
      st->flops += 3 * imm;
      st->vec_cyc += max_u64(1, ceil_div_u64(imm, st->cfg.vec_lanes));
      return 0;
    }
    case AETHER_NPU_OP_VEC_RMSNORM:
    case AETHER_NPU_OP_VEC_SOFTMAX:
    case AETHER_NPU_OP_VEC_ARGMAX:
      return exec_vec_norm_or_softmax(st, op, rd, rs0, rs1, rs2, imm);
    case AETHER_NPU_OP_VEC_EMBED: {
      uint64_t t = (imm >> 20) & 0xFFFFFu;
      uint64_t h = imm & 0xFFFFFu;
      if (!check_bounds(st->regs[rs0], (size_t)(t * 4), st->ddr_bytes) ||
          !check_bounds(st->regs[rd],  (size_t)(t * h * 4), st->ddr_bytes)) return -2;
      const int32_t *idx = (const int32_t *)(st->ddr + st->regs[rs0]);
      float *Y = (float *)(st->ddr + st->regs[rd]);
      for (uint64_t i = 0; i < t; ++i) {
        uint64_t row_off = st->regs[rs1] + (uint64_t)idx[i] * h * 4;
        if (!check_bounds(row_off, (size_t)(h * 4), st->ddr_bytes)) return -2;
        memcpy(Y + i * h, st->ddr + row_off, (size_t)(h * 4));
      }
      st->vec_cyc += max_u64(1, ceil_div_u64(t * h, st->cfg.vec_lanes));
      return 0;
    }
    case AETHER_NPU_OP_SYNC_BARRIER: {
      uint64_t sync_t = max_u64(st->dma_cyc, max_u64(st->cube_cyc, st->vec_cyc));
      if (rd & 1u) st->dma_cyc = sync_t;
      if (rd & 2u) st->cube_cyc = sync_t;
      if (rd & 4u) st->vec_cyc = sync_t;
      st->barriers++;
      return 0;
    }
    default: return -3;
  }
}

int aether_npu_iss_exec(const uint64_t *insns, uint32_t num_insns,
                        uint8_t *ddr, size_t ddr_bytes,
                        uint8_t *sram, size_t sram_bytes,
                        const aether_npu_iss_config_t *cfg,
                        aether_npu_iss_stats_t *out_stats) {
  if (!insns || !ddr) return -1;
  iss_state_t st;
  memset(&st, 0, sizeof(st));
  st.ddr = ddr;
  st.ddr_bytes = ddr_bytes;
  st.sram = sram;
  st.sram_bytes = sram_bytes;
  st.cfg = cfg ? *cfg : aether_npu_iss_default_config();

  int halted = 0;
  for (uint32_t pc = 0; pc < num_insns && !halted; ++pc) {
    int rc = exec_single_insn(&st, insns[pc], &halted);
    if (rc != 0) return rc;
  }
  uint64_t tot = max_u64(1, max_u64(st.dma_cyc, max_u64(st.cube_cyc, st.vec_cyc)));
  if (out_stats) {
    out_stats->insns_executed = st.insns;
    out_stats->total_cycles = tot;
    out_stats->dma_cycles = st.dma_cyc;
    out_stats->cube_cycles = st.cube_cyc;
    out_stats->vec_cycles = st.vec_cyc;
    out_stats->barrier_count = st.barriers;
    out_stats->total_flops = st.flops;
    out_stats->dma_bytes = st.dma_bytes;
    out_stats->cube_util_pct = 100.0 * (double)st.cube_cyc / (double)tot;
    out_stats->latency_ms = (double)tot / (st.cfg.clock_ghz * 1e6);
  }
  return 0;
}

void aether_npu_disasm_insn(uint64_t w, char *buf, size_t buf_sz) {
  uint8_t op = aether_npu_dec_op(w);
  uint8_t rd = aether_npu_dec_rd(w), r0 = aether_npu_dec_rs0(w);
  uint8_t r1 = aether_npu_dec_rs1(w), r2 = aether_npu_dec_rs2(w);
  unsigned long long imm = (unsigned long long)aether_npu_dec_imm40(w);
  static const char *names[0x41] = {
      [0x00] = "NOP", [0x01] = "SET_ADDR", [0x02] = "SET_SHAPE", [0x03] = "SET_IMM32", [0x04] = "HALT",
      [0x10] = "DMA_LOAD", [0x11] = "DMA_STORE",
      [0x20] = "CUBE_GEMM_F32", [0x21] = "CUBE_GEMM_FP8",
      [0x30] = "VEC_ADD_F32", [0x31] = "VEC_MUL_F32", [0x32] = "VEC_SILU_F32",
      [0x33] = "VEC_SWIGLU_F32", [0x34] = "VEC_RMSNORM", [0x35] = "VEC_SOFTMAX",
      [0x36] = "VEC_ARGMAX", [0x37] = "VEC_EMBED", [0x40] = "SYNC_BARRIER"
  };
  const char *mn = (op <= 0x40 && names[op]) ? names[op] : "UNKNOWN";
  snprintf(buf, buf_sz, "%-14s R%u, R%u, R%u, R%u, #0x%llx", mn, rd, r0, r1, r2, imm);
}
