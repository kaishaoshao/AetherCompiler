#ifndef AETHER_NPU_ISA_H
#define AETHER_NPU_ISA_H

/*===----------------------------------------------------------------------===*\
|* AetherNPU-64 v1.0 — Fixed-Width 64-bit NPU Instruction Set & ISS API       *|
|*                                                                            *|
|* Encoding (64-bit little-endian word):                                      *|
|*   [63:56] opcode  (8b)                                                     *|
|*   [55:52] rd      (4b) — destination register (R0..R15) or barrier mask    *|
|*   [51:48] rs0     (4b) — source register 0    (R0..R15)                    *|
|*   [47:44] rs1     (4b) — source register 1    (R0..R15)                    *|
|*   [43:40] rs2     (4b) — source register 2    (R0..R15) or flags           *|
|*   [39:0]  imm40   (40b)— byte address, packed 20b:20b shape, or fp32 bits  *|
|*                                                                            *|
|* Hardware Model (3 Concurrent Engines + Scoreboard Barrier):                *|
|*   - DDR unified memory + On-Chip SRAM scratchpad                           *|
|*   - DMA Engine   (DDR <-> SRAM async transfers)                            *|
|*   - Cube Unit    (FP32 & zero-materialization FP8 E4M3FN Block-128 GEMM)   *|
|*   - Vector Unit  (Add, Mul, SiLU, SwiGLU, RMSNorm, Softmax, Embed, Argmax) *|
\*===----------------------------------------------------------------------===*/

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_NPU_MAGIC "AETHNPU1"
#define AETHER_NPU_ISA_VERSION 1u
#define AETHER_NPU_NUM_REGS 16

typedef enum aether_npu_opcode {
  AETHER_NPU_OP_NOP            = 0x00,
  AETHER_NPU_OP_SET_ADDR       = 0x01, /* R[rd] = imm40 (byte offset in DDR/SRAM) */
  AETHER_NPU_OP_SET_SHAPE      = 0x02, /* R[rd] = imm40 ((d0 << 20) | d1) */
  AETHER_NPU_OP_SET_IMM32      = 0x03, /* R[rd] = imm32 (scalar int/f32 bits) */
  AETHER_NPU_OP_HALT           = 0x04,

  AETHER_NPU_OP_DMA_LOAD       = 0x10, /* SRAM[R[rd]] <- DDR[R[rs0]], bytes = R[rs1] */
  AETHER_NPU_OP_DMA_STORE      = 0x11, /* DDR[R[rd]]  <- SRAM[R[rs0]], bytes = R[rs1] */

  AETHER_NPU_OP_CUBE_GEMM_F32  = 0x20, /* C[R[rd]] = A[R[rs0]] @ B[R[rs1]]; R[rs2]=(M<<20)|N, imm40=K|(acc<<32) */
  AETHER_NPU_OP_CUBE_GEMM_FP8  = 0x21, /* C[R[rd]] = A[R[rs0]] @ deq(Wq[R[rs1]], Sw[R[rs2]]); imm40=(M<<26)|(N<<13)|K */

  AETHER_NPU_OP_VEC_ADD_F32    = 0x30, /* Y[R[rd]] = A[R[rs0]] + B[R[rs1]], count = imm40 */
  AETHER_NPU_OP_VEC_MUL_F32    = 0x31, /* Y[R[rd]] = A[R[rs0]] * B[R[rs1]], count = imm40 */
  AETHER_NPU_OP_VEC_SILU_F32   = 0x32, /* Y[R[rd]] = silu(X[R[rs0]]), count = imm40 */
  AETHER_NPU_OP_VEC_SWIGLU_F32 = 0x33, /* Y[R[rd]] = silu(G[R[rs0]]) * U[R[rs1]], count = imm40 */
  AETHER_NPU_OP_VEC_RMSNORM    = 0x34, /* Y[R[rd]] = rmsnorm(X[R[rs0]], W[R[rs1]], eps=R[rs2]), imm40=(M<<20)|H */
  AETHER_NPU_OP_VEC_SOFTMAX    = 0x35, /* Y[R[rd]] = softmax(X[R[rs0]]), imm40=(M<<20)|N */
  AETHER_NPU_OP_VEC_ARGMAX     = 0x36, /* OutI32[R[rd]] = argmax(X[R[rs0]]), imm40=(M<<20)|V */
  AETHER_NPU_OP_VEC_EMBED      = 0x37, /* Y[R[rd]] = Table[R[rs1]][Idx[R[rs0]]], imm40=(T<<20)|H */

  AETHER_NPU_OP_SYNC_BARRIER   = 0x40  /* Synchronize engines indicated by rd mask (1=DMA,2=Cube,4=Vec,7=All) */
} aether_npu_opcode_t;

static inline uint64_t aether_npu_encode(uint8_t op, uint8_t rd, uint8_t rs0,
                                         uint8_t rs1, uint8_t rs2, uint64_t imm40) {
  return ((uint64_t)op << 56) |
         (((uint64_t)(rd & 0xFu)) << 52) |
         (((uint64_t)(rs0 & 0xFu)) << 48) |
         (((uint64_t)(rs1 & 0xFu)) << 44) |
         (((uint64_t)(rs2 & 0xFu)) << 40) |
         (imm40 & 0xFFFFFFFFFFULL);
}

static inline uint8_t  aether_npu_dec_op(uint64_t w)    { return (uint8_t)((w >> 56) & 0xFFu); }
static inline uint8_t  aether_npu_dec_rd(uint64_t w)    { return (uint8_t)((w >> 52) & 0xFu); }
static inline uint8_t  aether_npu_dec_rs0(uint64_t w)   { return (uint8_t)((w >> 48) & 0xFu); }
static inline uint8_t  aether_npu_dec_rs1(uint64_t w)   { return (uint8_t)((w >> 44) & 0xFu); }
static inline uint8_t  aether_npu_dec_rs2(uint64_t w)   { return (uint8_t)((w >> 40) & 0xFu); }
static inline uint64_t aether_npu_dec_imm40(uint64_t w) { return w & 0xFFFFFFFFFFULL; }

/* Binary `.aethernpu` v1 Firmware File Header (32 bytes, packed little-endian) */
typedef struct aether_npu_fw_header {
  char     magic[8];        /* "AETHNPU1" */
  uint32_t isa_version;     /* 1 */
  uint32_t num_insns;       /* Number of 64-bit instructions */
  uint64_t ddr_bytes;       /* Required unified DDR memory size */
  uint64_t sram_bytes;      /* Required on-chip SRAM size */
} aether_npu_fw_header_t;

typedef struct aether_npu_iss_config {
  double   clock_ghz;         /* Core clock (e.g. 1.5 GHz) */
  uint32_t cube_macs_per_cyc; /* Systolic MACs/cycle (e.g. 4096 for 64x64 Cube) */
  uint32_t vec_lanes;         /* Vector FP32 lanes/cycle (e.g. 64) */
  uint32_t dma_bytes_per_cyc; /* DDR bandwidth in bytes/cycle (e.g. 256) */
} aether_npu_iss_config_t;

typedef struct aether_npu_iss_stats {
  uint64_t insns_executed;
  uint64_t total_cycles;
  uint64_t dma_cycles;
  uint64_t cube_cycles;
  uint64_t vec_cycles;
  uint64_t barrier_count;
  uint64_t total_flops;
  uint64_t dma_bytes;
  double   cube_util_pct;
  double   latency_ms;
} aether_npu_iss_stats_t;

aether_npu_iss_config_t aether_npu_iss_default_config(void);

/* Execute a 64-bit instruction stream bit-accurately on caller-supplied DDR & SRAM buffers. */
int aether_npu_iss_exec(const uint64_t *insns, uint32_t num_insns,
                        uint8_t *ddr, size_t ddr_bytes,
                        uint8_t *sram, size_t sram_bytes,
                        const aether_npu_iss_config_t *cfg,
                        aether_npu_iss_stats_t *out_stats);

/* Format a single 64-bit instruction into human-readable NPU assembly. */
void aether_npu_disasm_insn(uint64_t word, char *buf, size_t buf_sz);

#ifdef __cplusplus
}
#endif

#endif /* AETHER_NPU_ISA_H */
