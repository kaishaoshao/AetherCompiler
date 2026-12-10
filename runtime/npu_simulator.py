"""
Runtime: C99-Accelerated Functional & Cycle-Accurate NPU Microcode Simulator (`AetherNpuSimulator`).

Executes real assembled `.bin` binary microcode streams (`NpuProgram`) targeting the
Cloud AI NPU/DSA (`64x64 MAC Systolic Array + 64-lane Vector Unit + 32MB On-Chip SRAM + HBM`):
  1. Genuine binary microcode decoding (`uint32_t[8]` little-endian 256-bit descriptors).
  2. Strict hardware SRAM (32MB) and HBM bounds enforcement (raises fault with exact PC on OOB).
  3. True 3-engine concurrent cycle model (DMA / Matrix / Vector) synchronized via 16 hardware
     scoreboard events (`SYNC_SET` / `SYNC_WAIT`), measuring real DMA double-buffering overlap!
  4. Native C99 bit-exact execution for ALL 7 hardware precisions (`FP32`, `BF16`, `FP16`,
     `FP8_E4M3`, `W8A8`, `W4A8`, `W4A16`) and ALL on-chip LLM vector ops (`RMSNorm`,
     `FusedAddRMSNorm`, `RoPE`, `Softmax`, `SiLU*Mul`, `DynQuant`, `PagedKVAppend`, `PagedAttn`).
  5. Roofline & Chrome Trace (`trace.json`) profiler export for visualizing pipeline bubbles.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from compiler.backend.npu_isa import (
    HEADER_BYTES,
    INSTR_BYTES,
    NpuDtype,
    NpuEngine,
    NpuOpcode,
    NpuProgram,
    dtype_byte_size,
)
from compiler.frontend.numeric_types import FP8_E4M3_DECODE_LUT
from compiler.ir.target_desc import CloudNpuProfile


def _format_fp8_lut_c() -> str:
    lines = ["static const float NPU_FP8_E4M3_LUT[256] = {"]
    row: List[str] = []
    for idx, val in enumerate(FP8_E4M3_DECODE_LUT):
        if math.isnan(val):
            s = "0.0f"
        else:
            s = f"{val:.9g}f"
            if "." not in s and "e" not in s and "E" not in s:
                s = s[:-1] + ".0f"
        row.append(s)
        if len(row) == 8:
            comma = "," if idx < 255 else ""
            lines.append("    " + ", ".join(row) + comma)
            row = []
    lines.append("};")
    return "\n".join(lines)


_NPU_SIM_C_SOURCE_TEMPLATE = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define NPU_MAGIC_U32       0x55504E41u  // "ANPU" little-endian
#define NPU_ISA_VERSION     1u
#define NPU_HEADER_BYTES    32u
#define NPU_INSTR_BYTES     32u
#define SRAM_ADDR_NONE      0xFFFFFFFFu

// Error / Stop codes
#define NPU_OK                  0
#define NPU_STOP_BARRIER        1
#define NPU_STOP_P2P            2
#define NPU_ERR_BAD_BINARY     -1
#define NPU_ERR_SRAM_OOB       -2
#define NPU_ERR_HBM_OOB        -3
#define NPU_ERR_BAD_OPCODE     -4
#define NPU_ERR_BAD_REG        -5
#define NPU_ERR_BAD_EVENT      -6
#define NPU_ERR_BAD_DTYPE      -7

// Engines
#define ENG_CTRL    0
#define ENG_DMA     1
#define ENG_MAT     2
#define ENG_VEC     3

// Opcodes
#define OP_NOP              0x00u
#define OP_HALT             0x01u
#define OP_SYNC_SET         0x02u
#define OP_SYNC_WAIT        0x03u
#define OP_CORE_BARRIER     0x04u
#define OP_SET_HBM_BASE     0x05u
#define OP_DMA_LOAD_2D      0x10u
#define OP_DMA_STORE_2D     0x11u
#define OP_DMA_COPY_SRAM    0x12u
#define OP_DMA_P2P_SEND     0x14u
#define OP_DMA_P2P_RECV     0x15u
#define OP_MAT_GEMM         0x20u
#define OP_MAT_MOE_SWIGLU   0x21u
#define OP_VEC_RMSNORM      0x30u
#define OP_VEC_ROPE         0x31u
#define OP_VEC_SOFTMAX      0x32u
#define OP_VEC_SILU_MUL     0x33u
#define OP_VEC_ADD          0x34u
#define OP_VEC_MUL          0x35u
#define OP_VEC_CAST         0x36u
#define OP_VEC_DYN_QUANT    0x37u
#define OP_VEC_EMBEDDING    0x38u
#define OP_VEC_PAGED_KV_APP 0x39u
#define OP_VEC_PAGED_ATTN   0x3Au
#define OP_VEC_LAYERNORM    0x3Bu
#define OP_VEC_GELU         0x3Cu
#define OP_VEC_SCALE        0x3Du

// Dtypes
#define DT_FP32     0u
#define DT_BF16     1u
#define DT_FP16     2u
#define DT_FP8      3u
#define DT_INT8     4u
#define DT_INT4     5u

// Matrix precision modes
#define PREC_FP32   0u
#define PREC_BF16   1u
#define PREC_FP16   2u
#define PREC_FP8    3u
#define PREC_W8A8   4u
#define PREC_W4A8   5u
#define PREC_W4A16  6u

// Flags
#define FLAG_MAT_ACCUM       (1u << 0)
#define FLAG_MAT_OUT_FP32    (1u << 1)
#define FLAG_MAT_TRANSPOSE_B (1u << 2)
#define FLAG_MAT_A_FP16      (1u << 3)
#define FLAG_MAT_RELU        (1u << 4)
#define FLAG_DMA_ZERO        (1u << 0)
#define FLAG_VEC_RESIDUAL    (1u << 0)
#define FLAG_VEC_BCAST_B     (1u << 1)
#define FLAG_VEC_CAUSAL      (1u << 2)
#define FLAG_VEC_OUT_FP32    (1u << 3)
#define FLAG_VEC_PER_GROUP   (1u << 4)
#define FLAG_VEC_RELU        (1u << 5)

__FP8_LUT__

// --- Bit-Exact Low-Precision Converters ---
static inline float npu_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t npu_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(float));
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static inline float npu_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(float));
    return f;
}

static inline uint16_t npu_f32_to_fp16(float f) {
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u;
    memcpy(&u, &f, sizeof(float));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) { rounded = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static inline uint8_t npu_f32_to_fp8(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(float));
    uint8_t sign = (u & 0x80000000u) ? 0x80u : 0x00u;
    float av = fabsf(f);
    if (av == 0.0f) return sign;
    if (av >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (av < 0.015625f) {
        int m = (int)(av * 512.0f + 0.5f);
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    int32_t exp_u = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    uint32_t rbias = 0x0007FFFFu + ((mant >> 20) & 1u);
    int m_int = (int)((mant + rbias) >> 20);
    if (m_int >= 8) { m_int = 0; exp_u++; }
    int e_b = exp_u + 7;
    if (e_b >= 15 && m_int >= 7) { e_b = 15; m_int = 6; }
    if (e_b >= 15) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint8_t)e_b << 3) | (uint8_t)(m_int & 7));
}

static inline float npu_load_elem(const uint8_t* base, uint64_t idx, uint32_t dt) {
    if (dt == DT_FP32) return ((const float*)base)[idx];
    if (dt == DT_BF16) return npu_bf16_to_f32(((const uint16_t*)base)[idx]);
    if (dt == DT_FP16) return npu_fp16_to_f32(((const uint16_t*)base)[idx]);
    if (dt == DT_FP8)  return NPU_FP8_E4M3_LUT[base[idx]];
    if (dt == DT_INT8) return (float)((const int8_t*)base)[idx];
    if (dt == DT_INT4) {
        uint8_t packed = base[idx >> 1];
        int8_t q = (idx & 1u) ? ((int8_t)(packed) >> 4) : ((int8_t)(packed << 4) >> 4);
        return (float)q;
    }
    return 0.0f;
}

static inline void npu_store_elem(uint8_t* base, uint64_t idx, float v, uint32_t dt) {
    if (dt == DT_FP32) { ((float*)base)[idx] = v; return; }
    if (dt == DT_BF16) { ((uint16_t*)base)[idx] = npu_f32_to_bf16(v); return; }
    if (dt == DT_FP16) { ((uint16_t*)base)[idx] = npu_f32_to_fp16(v); return; }
    if (dt == DT_FP8)  { base[idx] = npu_f32_to_fp8(v); return; }
    if (dt == DT_INT8) {
        int32_t q = (int32_t)lrintf(v);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        ((int8_t*)base)[idx] = (int8_t)q;
        return;
    }
}

static inline uint64_t npu_elem_bytes(uint64_t n_elems, uint32_t dt) {
    if (dt == DT_FP32) return n_elems * 4u;
    if (dt == DT_BF16 || dt == DT_FP16) return n_elems * 2u;
    if (dt == DT_FP8 || dt == DT_INT8) return n_elems;
    if (dt == DT_INT4) return (n_elems + 1u) >> 1;
    return 0u;
}

typedef struct {
    uint32_t mac_rows;
    uint32_t mac_cols;
    uint32_t sram_bytes;
    uint32_t dma_startup_cycles;
    uint32_t matrix_drain_cycles;
    uint32_t vector_lanes;
    uint32_t vector_startup_cycles;
    double   clock_ghz;
    double   dma_bytes_per_cycle;
    double   sram_bytes_per_cycle;
    double   pcie_bytes_per_cycle;
    double   hbm_bytes_per_cycle;
} NpuSimConfig;

typedef struct {
    uint32_t pc;
    uint32_t opcode;
    uint32_t engine;
    uint32_t reserved;
    uint64_t start_cycle;
    uint64_t end_cycle;
    uint64_t bytes_moved;
    uint64_t macs;
} NpuTraceRecord;

typedef struct {
    int32_t  status;
    int32_t  fault_pc;
    uint64_t instructions_executed;
    uint64_t total_cycles;
    uint64_t dma_busy_cycles;
    uint64_t matrix_busy_cycles;
    uint64_t vector_busy_cycles;
    uint64_t hbm_read_bytes;
    uint64_t hbm_write_bytes;
    uint64_t sram_copy_bytes;
    uint64_t pcie_bytes;
    uint64_t total_macs;
    uint64_t total_vec_ops;
    uint32_t trace_count;
    uint32_t trace_truncated;
} NpuSimStats;

static inline uint64_t u64_max(uint64_t a, uint64_t b) { return a > b ? a : b; }
static inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return b == 0 ? 0 : (a + b - 1u) / b; }

static inline void record_trace(
    NpuTraceRecord* trace_buf, uint32_t trace_cap, NpuSimStats* stats,
    uint32_t pc, uint32_t op, uint32_t eng,
    uint64_t start_c, uint64_t end_c, uint64_t bytes_m, uint64_t macs
) {
    if (!trace_buf || trace_cap == 0) return;
    if (stats->trace_count < trace_cap) {
        NpuTraceRecord* r = &trace_buf[stats->trace_count++];
        r->pc = pc;
        r->opcode = op;
        r->engine = eng;
        r->reserved = 0;
        r->start_cycle = start_c;
        r->end_cycle = end_c;
        r->bytes_moved = bytes_m;
        r->macs = macs;
    } else {
        stats->trace_truncated = 1;
    }
}

#define CHECK_SRAM(addr, nbytes) do { \
    if ((uint64_t)(addr) + (uint64_t)(nbytes) > (uint64_t)sram_size) { \
        stats->status = NPU_ERR_SRAM_OOB; stats->fault_pc = (int32_t)pc; return NPU_ERR_SRAM_OOB; \
    } \
} while (0)

#define CHECK_HBM(addr, nbytes) do { \
    if ((uint64_t)(addr) + (uint64_t)(nbytes) > (uint64_t)hbm_size) { \
        stats->status = NPU_ERR_HBM_OOB; stats->fault_pc = (int32_t)pc; return NPU_ERR_HBM_OOB; \
    } \
} while (0)

typedef struct {
    uint32_t pc;
    uint32_t num_insns;
    int32_t  halted;
    int32_t  waiting_barrier;
    uint32_t barrier_mask;
    uint32_t barrier_id;
    int32_t  waiting_p2p;
    int32_t  p2p_is_send;
    uint32_t p2p_peer;
    uint32_t p2p_tag;
    uint64_t p2p_hbm_addr;
    uint32_t p2p_bytes;
    uint32_t reserved;
    uint64_t hbm_regs[16];
    uint64_t eng_clock[4];
    uint64_t event_ready[16];
    NpuSimStats stats;
} NpuCoreState;

int32_t npu_sim_init_core(
    const uint8_t* prog_bin,
    uint64_t prog_len,
    NpuCoreState* st
) {
    memset(st, 0, sizeof(NpuCoreState));
    st->stats.fault_pc = -1;
    if (!prog_bin || prog_len < NPU_HEADER_BYTES) {
        st->stats.status = NPU_ERR_BAD_BINARY;
        return NPU_ERR_BAD_BINARY;
    }
    uint32_t hdr[8];
    memcpy(hdr, prog_bin, NPU_HEADER_BYTES);
    if (hdr[0] != NPU_MAGIC_U32 || hdr[1] != NPU_ISA_VERSION) {
        st->stats.status = NPU_ERR_BAD_BINARY;
        return NPU_ERR_BAD_BINARY;
    }
    uint32_t num_insns = hdr[2];
    if (NPU_HEADER_BYTES + (uint64_t)num_insns * NPU_INSTR_BYTES != prog_len) {
        st->stats.status = NPU_ERR_BAD_BINARY;
        return NPU_ERR_BAD_BINARY;
    }
    st->num_insns = num_insns;
    return NPU_OK;
}

int32_t npu_sim_step_core(
    const uint8_t* prog_bin,
    uint8_t* hbm,
    uint64_t hbm_size,
    uint8_t* sram,
    uint64_t sram_size,
    const NpuSimConfig* cfg,
    NpuCoreState* st,
    NpuTraceRecord* trace_buf,
    uint32_t trace_cap,
    int32_t stop_on_barrier,
    int32_t stop_on_p2p,
    int32_t allow_inner_omp
) {
    if (!prog_bin || !cfg || !st) return NPU_ERR_BAD_BINARY;
    if (st->halted) return NPU_OK;

    NpuSimStats* stats = &st->stats;
    uint64_t* hbm_regs = st->hbm_regs;
    uint64_t* eng_clock = st->eng_clock;
    uint64_t* event_ready = st->event_ready;
    uint32_t num_insns = st->num_insns;

    uint32_t mac_r = cfg->mac_rows > 0 ? cfg->mac_rows : 64u;
    uint32_t mac_c = cfg->mac_cols > 0 ? cfg->mac_cols : 64u;
    uint32_t v_lanes = cfg->vector_lanes > 0 ? cfg->vector_lanes : 64u;
    double dma_bpc = cfg->dma_bytes_per_cycle > 0.0 ? cfg->dma_bytes_per_cycle : 256.0;
    double sram_bpc = cfg->sram_bytes_per_cycle > 0.0 ? cfg->sram_bytes_per_cycle : 4096.0;
    double pcie_bpc = cfg->pcie_bytes_per_cycle > 0.0 ? cfg->pcie_bytes_per_cycle : 32.0;

    for (uint32_t pc = st->pc; pc < num_insns; ++pc) {
        st->pc = pc + 1u;
        uint32_t w[8];
        memcpy(w, prog_bin + NPU_HEADER_BYTES + (uint64_t)pc * NPU_INSTR_BYTES, NPU_INSTR_BYTES);
        uint32_t op   = w[0] & 0xFFu;
        uint32_t fl   = (w[0] >> 8) & 0xFFu;
        uint32_t mode = (w[0] >> 16) & 0xFFu;
        uint32_t aux  = (w[0] >> 24) & 0xFFu;
        stats->instructions_executed++;

        if (op == OP_NOP) {
            continue;
        }
        if (op == OP_HALT) {
            st->halted = 1;
            break;
        }
        if (op == OP_SYNC_SET) {
            if (aux > ENG_VEC || w[1] >= 16u) {
                stats->status = NPU_ERR_BAD_EVENT; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_EVENT;
            }
            event_ready[w[1]] = eng_clock[aux];
            continue;
        }
        if (op == OP_SYNC_WAIT) {
            if (aux > ENG_VEC || w[1] >= 16u) {
                stats->status = NPU_ERR_BAD_EVENT; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_EVENT;
            }
            if (eng_clock[aux] < event_ready[w[1]]) {
                eng_clock[aux] = event_ready[w[1]];
            }
            continue;
        }
        if (op == OP_CORE_BARRIER) {
            if (stop_on_barrier) {
                st->waiting_barrier = 1;
                st->barrier_mask = w[1];
                st->barrier_id = w[2];
                return NPU_STOP_BARRIER;
            }
            uint64_t mx = u64_max(eng_clock[ENG_DMA], u64_max(eng_clock[ENG_MAT], eng_clock[ENG_VEC]));
            eng_clock[ENG_DMA] = eng_clock[ENG_MAT] = eng_clock[ENG_VEC] = mx + 8u;
            continue;
        }
        if (op == OP_SET_HBM_BASE) {
            if (aux >= 16u) {
                stats->status = NPU_ERR_BAD_REG; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_REG;
            }
            hbm_regs[aux] = ((uint64_t)w[2] << 32) | (uint64_t)w[1];
            continue;
        }

        // --- DMA ENGINE ---
        if (op == OP_DMA_LOAD_2D || op == OP_DMA_STORE_2D) {
            uint64_t hbm_addr = ((uint64_t)w[2] << 32) | (uint64_t)w[1];
            uint32_t sram_addr = w[3];
            uint32_t rows = w[4] & 0xFFFFu;
            uint32_t row_bytes = (w[4] >> 16) & 0xFFFFu;
            uint32_t h_stride = w[5];
            uint32_t s_stride = w[6];

            if (rows > 0 && row_bytes > 0) {
                uint64_t h_span = (uint64_t)(rows - 1u) * (uint64_t)h_stride + (uint64_t)row_bytes;
                uint64_t s_span = (uint64_t)(rows - 1u) * (uint64_t)s_stride + (uint64_t)row_bytes;
                CHECK_HBM(hbm_addr, h_span);
                CHECK_SRAM(sram_addr, s_span);
                if (op == OP_DMA_LOAD_2D) {
                    if (h_stride == row_bytes && s_stride == row_bytes) {
                        memcpy(sram + sram_addr, hbm + hbm_addr, (size_t)rows * (size_t)row_bytes);
                    } else {
                        for (uint32_t r = 0; r < rows; ++r) {
                            memcpy(sram + sram_addr + (uint64_t)r * s_stride,
                                   hbm + hbm_addr + (uint64_t)r * h_stride, row_bytes);
                        }
                    }
                } else {
                    if (h_stride == row_bytes && s_stride == row_bytes) {
                        memcpy(hbm + hbm_addr, sram + sram_addr, (size_t)rows * (size_t)row_bytes);
                    } else {
                        for (uint32_t r = 0; r < rows; ++r) {
                            memcpy(hbm + hbm_addr + (uint64_t)r * h_stride,
                                   sram + sram_addr + (uint64_t)r * s_stride, row_bytes);
                        }
                    }
                }
            }
            uint64_t xfer = (uint64_t)rows * (uint64_t)row_bytes;
            uint64_t cyc = (uint64_t)cfg->dma_startup_cycles + (uint64_t)ceil((double)xfer / dma_bpc);
            uint64_t st = eng_clock[ENG_DMA];
            eng_clock[ENG_DMA] = st + cyc;
            stats->dma_busy_cycles += cyc;
            if (op == OP_DMA_LOAD_2D) stats->hbm_read_bytes += xfer;
            else stats->hbm_write_bytes += xfer;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_DMA, st, st + cyc, xfer, 0);
            continue;
        }

        if (op == OP_DMA_COPY_SRAM) {
            uint32_t src = w[1], dst = w[2], nb = w[3];
            uint32_t w4 = w[4];
            uint64_t xfer = nb;
            if (w4 != 0) {
                uint32_t rows = w4 & 0xFFFFu;
                uint32_t rb = (w4 >> 16) & 0xFFFFu;
                uint32_t s_str = w[5], d_str = w[6];
                if (rows > 0 && rb > 0) {
                    uint64_t d_span = (uint64_t)(rows - 1u) * (uint64_t)d_str + (uint64_t)rb;
                    CHECK_SRAM(dst, d_span);
                    if (fl & FLAG_DMA_ZERO) {
                        for (uint32_t r = 0; r < rows; ++r) memset(sram + dst + (uint64_t)r * d_str, 0, rb);
                    } else {
                        uint64_t s_span = (uint64_t)(rows - 1u) * (uint64_t)s_str + (uint64_t)rb;
                        CHECK_SRAM(src, s_span);
                        for (uint32_t r = 0; r < rows; ++r) {
                            memmove(sram + dst + (uint64_t)r * d_str, sram + src + (uint64_t)r * s_str, rb);
                        }
                    }
                }
                xfer = (uint64_t)rows * (uint64_t)rb;
            } else {
                CHECK_SRAM(dst, nb);
                if (fl & FLAG_DMA_ZERO) {
                    memset(sram + dst, 0, nb);
                } else {
                    CHECK_SRAM(src, nb);
                    memmove(sram + dst, sram + src, nb);
                }
            }
            uint64_t cyc = 4u + (uint64_t)ceil((double)xfer / sram_bpc);
            uint64_t st = eng_clock[ENG_DMA];
            eng_clock[ENG_DMA] = st + cyc;
            stats->dma_busy_cycles += cyc;
            stats->sram_copy_bytes += xfer;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_DMA, st, st + cyc, xfer, 0);
            continue;
        }

        if (op == OP_DMA_P2P_SEND || op == OP_DMA_P2P_RECV) {
            uint64_t hbm_addr = ((uint64_t)w[2] << 32) | (uint64_t)w[1];
            uint32_t nb = w[3];
            CHECK_HBM(hbm_addr, nb);
            if (stop_on_p2p) {
                st->waiting_p2p = 1;
                st->p2p_is_send = (op == OP_DMA_P2P_SEND) ? 1 : 0;
                st->p2p_peer = aux;
                st->p2p_hbm_addr = hbm_addr;
                st->p2p_bytes = nb;
                st->p2p_tag = w[4];
                return NPU_STOP_P2P;
            }
            uint64_t cyc = 1200u + (uint64_t)ceil((double)nb / pcie_bpc);
            uint64_t st_c = eng_clock[ENG_DMA];
            eng_clock[ENG_DMA] = st_c + cyc;
            stats->dma_busy_cycles += cyc;
            stats->pcie_bytes += nb;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_DMA, st_c, st_c + cyc, nb, 0);
            continue;
        }

        // --- MATRIX SYSTOLIC ENGINE (64x64 MAC) ---
        if (op == OP_MAT_GEMM) {
            uint32_t sram_a = w[1], sram_b = w[2], sram_c = w[3];
            uint32_t sram_sb = w[4], sram_sa = w[5];
            uint32_t M = w[6] & 0xFFFFu;
            uint32_t N = (w[6] >> 16) & 0xFFFFu;
            uint32_t K = w[7] & 0xFFFFu;
            uint32_t gs = (aux > 0) ? (1u << aux) : 0u;
            int accum = (fl & FLAG_MAT_ACCUM) != 0;
            int out_fp32 = (fl & FLAG_MAT_OUT_FP32) != 0;
            int trans_b = (fl & FLAG_MAT_TRANSPOSE_B) != 0;
            int a_fp16 = (fl & FLAG_MAT_A_FP16) != 0;
            int do_relu = (fl & FLAG_MAT_RELU) != 0;

            uint32_t a_dt = DT_FP32, b_dt = DT_FP32, c_dt = DT_FP32;
            double rate_mult = 1.0;
            if (mode == PREC_FP32) {
                a_dt = DT_FP32; b_dt = DT_FP32; c_dt = DT_FP32; rate_mult = 0.5;
            } else if (mode == PREC_BF16) {
                a_dt = DT_BF16; b_dt = DT_BF16; c_dt = out_fp32 ? DT_FP32 : DT_BF16; rate_mult = 1.0;
            } else if (mode == PREC_FP16) {
                a_dt = DT_FP16; b_dt = DT_FP16; c_dt = out_fp32 ? DT_FP32 : DT_FP16; rate_mult = 1.0;
            } else if (mode == PREC_FP8) {
                a_dt = DT_FP8;  b_dt = DT_FP8;  c_dt = out_fp32 ? DT_FP32 : DT_FP8;  rate_mult = 2.0;
            } else if (mode == PREC_W8A8) {
                a_dt = DT_INT8; b_dt = DT_INT8; c_dt = out_fp32 ? DT_FP32 : DT_BF16; rate_mult = 2.0;
            } else if (mode == PREC_W4A8) {
                a_dt = DT_INT8; b_dt = DT_INT4; c_dt = out_fp32 ? DT_FP32 : DT_BF16; rate_mult = 2.0;
            } else if (mode == PREC_W4A16) {
                a_dt = a_fp16 ? DT_FP16 : DT_BF16;
                b_dt = DT_INT4;
                c_dt = out_fp32 ? DT_FP32 : a_dt;
                rate_mult = 1.0;
            } else {
                stats->status = NPU_ERR_BAD_DTYPE; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_DTYPE;
            }

            CHECK_SRAM(sram_a, npu_elem_bytes((uint64_t)M * K, a_dt));
            CHECK_SRAM(sram_b, npu_elem_bytes((uint64_t)K * N, b_dt));
            CHECK_SRAM(sram_c, npu_elem_bytes((uint64_t)M * N, c_dt));

            const float* scale_a_ptr = NULL;
            const float* scale_b_ptr = NULL;
            if (sram_sa != SRAM_ADDR_NONE) {
                CHECK_SRAM(sram_sa, (uint64_t)M * 4u);
                scale_a_ptr = (const float*)(sram + sram_sa);
            }
            if (sram_sb != SRAM_ADDR_NONE) {
                uint64_t sb_cnt = (gs > 0) ? ceil_div_u64((uint64_t)K * N, gs) : (uint64_t)N;
                CHECK_SRAM(sram_sb, sb_cnt * 4u);
                scale_b_ptr = (const float*)(sram + sram_sb);
            }

            const uint8_t* ptr_a = sram + sram_a;
            const uint8_t* ptr_b = sram + sram_b;
            uint8_t* ptr_c = sram + sram_c;

            // Fast multi-threaded C99 systolic math (bit-exact per-(m,n) k-order, 100% deterministic!)
            uint64_t total_out = (uint64_t)M * (uint64_t)N;
            int use_omp = allow_inner_omp && ((uint64_t)M * (uint64_t)N * (uint64_t)K >= 65536u) && (total_out >= 64u);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(use_omp)
            #endif
            for (int64_t out_i = 0; out_i < (int64_t)total_out; ++out_i) {
                uint32_t m = (uint32_t)((uint64_t)out_i / N);
                uint32_t n = (uint32_t)((uint64_t)out_i % N);
                float sa = scale_a_ptr ? scale_a_ptr[m] : 1.0f;
                float acc = accum ? npu_load_elem(ptr_c, (uint64_t)out_i, c_dt) : 0.0f;
                if (!scale_b_ptr && !trans_b && a_dt == DT_FP32 && b_dt == DT_FP32) {
                    const float* fa = ((const float*)ptr_a) + (uint64_t)m * K;
                    const float* fb = (const float*)ptr_b;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += fa[k] * fb[(uint64_t)k * N + n];
                    }
                } else if (!scale_b_ptr && trans_b && a_dt == DT_BF16 && b_dt == DT_BF16) {
                    const uint16_t* ha = ((const uint16_t*)ptr_a) + (uint64_t)m * K;
                    const uint16_t* hb = ((const uint16_t*)ptr_b) + (uint64_t)n * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += npu_bf16_to_f32(ha[k]) * npu_bf16_to_f32(hb[k]);
                    }
                } else if (!scale_b_ptr && !trans_b && a_dt == DT_BF16 && b_dt == DT_BF16) {
                    const uint16_t* ha = ((const uint16_t*)ptr_a) + (uint64_t)m * K;
                    const uint16_t* hb = (const uint16_t*)ptr_b;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += npu_bf16_to_f32(ha[k]) * npu_bf16_to_f32(hb[(uint64_t)k * N + n]);
                    }
                } else {
                    for (uint32_t k = 0; k < K; ++k) {
                        float av = npu_load_elem(ptr_a, (uint64_t)m * K + k, a_dt);
                        uint64_t b_idx = trans_b ? ((uint64_t)n * K + k) : ((uint64_t)k * N + n);
                        float bv = npu_load_elem(ptr_b, b_idx, b_dt);
                        if (scale_b_ptr) {
                            uint64_t s_idx = (gs > 0) ? (b_idx / gs) : (uint64_t)n;
                            bv *= scale_b_ptr[s_idx];
                        }
                        acc += (av * sa) * bv;
                    }
                }
                if (do_relu && acc < 0.0f) acc = 0.0f;
                npu_store_elem(ptr_c, (uint64_t)out_i, acc, c_dt);
            }

            uint64_t m_tiles = ceil_div_u64(M, mac_r);
            uint64_t n_tiles = ceil_div_u64(N, mac_c);
            uint64_t active_cyc = (uint64_t)ceil((double)(m_tiles * n_tiles * (uint64_t)K) / rate_mult);
            uint64_t drain_cyc = accum ? 0u : (uint64_t)cfg->matrix_drain_cycles;
            uint64_t cyc = active_cyc + drain_cyc;
            uint64_t macs = (uint64_t)M * (uint64_t)N * (uint64_t)K;
            uint64_t st = eng_clock[ENG_MAT];
            eng_clock[ENG_MAT] = st + cyc;
            stats->matrix_busy_cycles += cyc;
            stats->total_macs += macs;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_MAT, st, st + cyc, 0, macs);
            continue;
        }

        // --- VECTOR LLM ENGINE (64-lane SIMD) ---
        if (op == OP_VEC_RMSNORM) {
            uint32_t sx = w[1], sw = w[2], sout = w[3], sres = w[4], sres_out = w[5];
            uint32_t M = w[6] & 0xFFFFu;
            uint32_t D = (w[6] >> 16) & 0xFFFFu;
            float eps;
            memcpy(&eps, &w[7], sizeof(float));
            int has_res = (fl & FLAG_VEC_RESIDUAL) != 0 && sres != SRAM_ADDR_NONE;

            uint64_t md_bytes = npu_elem_bytes((uint64_t)M * D, mode);
            uint64_t d_bytes  = npu_elem_bytes((uint64_t)D, mode);
            CHECK_SRAM(sx, md_bytes);
            CHECK_SRAM(sw, d_bytes);
            CHECK_SRAM(sout, md_bytes);
            if (has_res) {
                CHECK_SRAM(sres, md_bytes);
                if (sres_out != SRAM_ADDR_NONE) CHECK_SRAM(sres_out, md_bytes);
            }
            for (uint32_t m = 0; m < M; ++m) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    uint64_t idx = (uint64_t)m * D + d;
                    float v = npu_load_elem(sram + sx, idx, mode);
                    if (has_res) {
                        v += npu_load_elem(sram + sres, idx, mode);
                        if (sres_out != SRAM_ADDR_NONE) npu_store_elem(sram + sres_out, idx, v, mode);
                    }
                    sq += (double)v * (double)v;
                }
                float inv = 1.0f / sqrtf((float)(sq / (double)D) + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    uint64_t idx = (uint64_t)m * D + d;
                    float v = (has_res && sres_out != SRAM_ADDR_NONE)
                              ? npu_load_elem(sram + sres_out, idx, mode)
                              : (npu_load_elem(sram + sx, idx, mode) + (has_res ? npu_load_elem(sram + sres, idx, mode) : 0.0f));
                    float wv = npu_load_elem(sram + sw, d, mode);
                    npu_store_elem(sram + sout, idx, v * inv * wv, mode);
                }
            }
            uint64_t elems = (uint64_t)M * D;
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(elems * 3u, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += elems * 3u;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_ROPE) {
            uint32_t sinp = w[1], scos = w[2], ssin = w[3], sout = w[4];
            uint32_t M = w[5] & 0xFFFFu;
            uint32_t H = (w[5] >> 16) & 0xFFFFu;
            uint32_t Hd = w[6] & 0xFFFFu;
            uint32_t half = Hd / 2u;
            uint64_t tot = (uint64_t)M * H * Hd;
            CHECK_SRAM(sinp, npu_elem_bytes(tot, mode));
            CHECK_SRAM(sout, npu_elem_bytes(tot, mode));
            CHECK_SRAM(scos, npu_elem_bytes((uint64_t)M * Hd, mode));
            CHECK_SRAM(ssin, npu_elem_bytes((uint64_t)M * Hd, mode));
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t h = 0; h < H; ++h) {
                    uint64_t base = ((uint64_t)m * H + h) * Hd;
                    for (uint32_t d = 0; d < half; ++d) {
                        float x1 = npu_load_elem(sram + sinp, base + d, mode);
                        float x2 = npu_load_elem(sram + sinp, base + d + half, mode);
                        float c1 = npu_load_elem(sram + scos, (uint64_t)m * Hd + d, mode);
                        float s1 = npu_load_elem(sram + ssin, (uint64_t)m * Hd + d, mode);
                        float c2 = npu_load_elem(sram + scos, (uint64_t)m * Hd + d + half, mode);
                        float s2 = npu_load_elem(sram + ssin, (uint64_t)m * Hd + d + half, mode);
                        npu_store_elem(sram + sout, base + d, x1 * c1 - x2 * s1, mode);
                        npu_store_elem(sram + sout, base + d + half, x2 * c2 + x1 * s2, mode);
                    }
                }
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(tot * 2u, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += tot * 2u;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_SOFTMAX) {
            uint32_t sinp = w[1], sout = w[2];
            uint32_t M = w[3] & 0xFFFFu;
            uint32_t N = (w[3] >> 16) & 0xFFFFu;
            float scale;
            memcpy(&scale, &w[4], sizeof(float));
            int causal = (fl & FLAG_VEC_CAUSAL) != 0;
            uint64_t tot = (uint64_t)M * N;
            CHECK_SRAM(sinp, npu_elem_bytes(tot, mode));
            CHECK_SRAM(sout, npu_elem_bytes(tot, mode));
            for (uint32_t m = 0; m < M; ++m) {
                uint32_t lim = causal ? ((m + 1u < N) ? (m + 1u) : N) : N;
                float mx = -1e30f;
                for (uint32_t n = 0; n < lim; ++n) {
                    float v = npu_load_elem(sram + sinp, (uint64_t)m * N + n, mode) * scale;
                    if (v > mx) mx = v;
                }
                double sum = 0.0;
                for (uint32_t n = 0; n < N; ++n) {
                    if (n < lim) {
                        float e = expf(npu_load_elem(sram + sinp, (uint64_t)m * N + n, mode) * scale - mx);
                        npu_store_elem(sram + sout, (uint64_t)m * N + n, e, mode);
                        sum += (double)e;
                    } else {
                        npu_store_elem(sram + sout, (uint64_t)m * N + n, 0.0f, mode);
                    }
                }
                float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
                for (uint32_t n = 0; n < lim; ++n) {
                    float e = npu_load_elem(sram + sout, (uint64_t)m * N + n, mode);
                    npu_store_elem(sram + sout, (uint64_t)m * N + n, e * inv, mode);
                }
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(tot * 4u, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += tot * 4u;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_SILU_MUL) {
            uint32_t sgate = w[1], sup = w[2], sout = w[3], cnt = w[4];
            uint64_t nb = npu_elem_bytes(cnt, mode);
            CHECK_SRAM(sgate, nb);
            if (sup != SRAM_ADDR_NONE) CHECK_SRAM(sup, nb);
            CHECK_SRAM(sout, nb);
            for (uint32_t i = 0; i < cnt; ++i) {
                float g = npu_load_elem(sram + sgate, i, mode);
                float u = (sup != SRAM_ADDR_NONE) ? npu_load_elem(sram + sup, i, mode) : 1.0f;
                float silu = g / (1.0f + expf(-g));
                npu_store_elem(sram + sout, i, silu * u, mode);
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64((uint64_t)cnt * 2u, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += (uint64_t)cnt * 2u;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_ADD || op == OP_VEC_MUL) {
            uint32_t sa = w[1], sb = w[2], sout = w[3], cnt = w[4], bcols = w[5];
            int bcast = (fl & FLAG_VEC_BCAST_B) != 0 && bcols > 0;
            CHECK_SRAM(sa, npu_elem_bytes(cnt, mode));
            CHECK_SRAM(sb, npu_elem_bytes(bcast ? bcols : cnt, mode));
            CHECK_SRAM(sout, npu_elem_bytes(cnt, mode));
            for (uint32_t i = 0; i < cnt; ++i) {
                float va = npu_load_elem(sram + sa, i, mode);
                float vb = npu_load_elem(sram + sb, bcast ? (i % bcols) : i, mode);
                float r = (op == OP_VEC_ADD) ? (va + vb) : (va * vb);
                if (op == OP_VEC_ADD && (fl & FLAG_VEC_RELU) && r < 0.0f) r = 0.0f;
                npu_store_elem(sram + sout, i, r, mode);
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(cnt, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += cnt;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_CAST) {
            uint32_t ssrc = w[1], sdst = w[2], cnt = w[3];
            uint32_t src_dt = mode, dst_dt = aux;
            CHECK_SRAM(ssrc, npu_elem_bytes(cnt, src_dt));
            CHECK_SRAM(sdst, npu_elem_bytes(cnt, dst_dt));
            for (uint32_t i = 0; i < cnt; ++i) {
                float v = npu_load_elem(sram + ssrc, i, src_dt);
                npu_store_elem(sram + sdst, i, v, dst_dt);
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(cnt, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += cnt;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_DYN_QUANT) {
            uint32_t ssrc = w[1], sq = w[2], ssc = w[3];
            uint32_t M = w[4] & 0xFFFFu;
            uint32_t K = (w[4] >> 16) & 0xFFFFu;
            uint64_t tot = (uint64_t)M * K;
            CHECK_SRAM(ssrc, npu_elem_bytes(tot, mode));
            CHECK_SRAM(sq, tot);
            CHECK_SRAM(ssc, (uint64_t)M * 4u);
            int8_t* qout = (int8_t*)(sram + sq);
            float* scales = (float*)(sram + ssc);
            for (uint32_t m = 0; m < M; ++m) {
                float mx = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    float av = fabsf(npu_load_elem(sram + ssrc, (uint64_t)m * K + k, mode));
                    if (av > mx) mx = av;
                }
                float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
                float inv = 1.0f / sc;
                scales[m] = sc;
                for (uint32_t k = 0; k < K; ++k) {
                    float v = npu_load_elem(sram + ssrc, (uint64_t)m * K + k, mode);
                    int32_t q = (int32_t)lrintf(v * inv);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qout[(uint64_t)m * K + k] = (int8_t)q;
                }
            }
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(tot * 2u, v_lanes);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += tot * 2u;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_EMBEDDING) {
            if (aux >= 16u) {
                stats->status = NPU_ERR_BAD_REG; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_REG;
            }
            uint64_t tab_hbm = hbm_regs[aux];
            uint32_t sids = w[1], sout = w[2];
            uint32_t M = w[3] & 0xFFFFu;
            uint32_t D = (w[3] >> 16) & 0xFFFFu;
            uint64_t row_bytes = npu_elem_bytes(D, mode);
            CHECK_SRAM(sids, (uint64_t)M * 4u);
            CHECK_SRAM(sout, (uint64_t)M * row_bytes);
            const float* ids = (const float*)(sram + sids);
            for (uint32_t m = 0; m < M; ++m) {
                int64_t row = (int64_t)llroundf(ids[m]);
                if (row < 0) row = 0;
                uint64_t src_off = tab_hbm + (uint64_t)row * row_bytes;
                CHECK_HBM(src_off, row_bytes);
                memcpy(sram + sout + (uint64_t)m * row_bytes, hbm + src_off, (size_t)row_bytes);
            }
            uint64_t xfer = (uint64_t)M * row_bytes;
            uint64_t cyc = cfg->dma_startup_cycles + (uint64_t)ceil((double)xfer / dma_bpc);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->hbm_read_bytes += xfer;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, xfer, 0);
            continue;
        }

        if (op == OP_VEC_PAGED_KV_APP) {
            uint32_t k_reg = aux & 0xFu;
            uint32_t v_reg = (aux >> 4) & 0xFu;
            uint64_t k_hbm = hbm_regs[k_reg];
            uint64_t v_hbm = hbm_regs[v_reg];
            uint32_t sk = w[1], sv = w[2], sslots = w[3];
            uint32_t M = w[4] & 0xFFFFu;
            uint32_t kv_dim = (w[4] >> 16) & 0xFFFFu;
            uint64_t row_bytes = npu_elem_bytes(kv_dim, mode);
            int has_v = (sv != SRAM_ADDR_NONE);
            CHECK_SRAM(sk, (uint64_t)M * row_bytes);
            if (has_v) CHECK_SRAM(sv, (uint64_t)M * row_bytes);
            CHECK_SRAM(sslots, (uint64_t)M * 4u);
            const float* slots = (const float*)(sram + sslots);
            uint64_t written = 0;
            for (uint32_t m = 0; m < M; ++m) {
                int32_t slot = (int32_t)lrintf(slots[m]);
                if (slot < 0) continue; // padding guard
                uint64_t dst_off = (uint64_t)slot * row_bytes;
                CHECK_HBM(k_hbm + dst_off, row_bytes);
                memcpy(hbm + k_hbm + dst_off, sram + sk + (uint64_t)m * row_bytes, (size_t)row_bytes);
                written += row_bytes;
                if (has_v) {
                    CHECK_HBM(v_hbm + dst_off, row_bytes);
                    memcpy(hbm + v_hbm + dst_off, sram + sv + (uint64_t)m * row_bytes, (size_t)row_bytes);
                    written += row_bytes;
                }
            }
            uint64_t cyc = cfg->vector_startup_cycles + (uint64_t)ceil((double)written / dma_bpc);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->hbm_write_bytes += written;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, written, 0);
            continue;
        }

        if (op == OP_VEC_PAGED_ATTN) {
            uint32_t k_reg = aux & 0xFu;
            uint32_t v_reg = (aux >> 4) & 0xFu;
            uint64_t k_hbm = hbm_regs[k_reg];
            uint64_t v_hbm = hbm_regs[v_reg];
            uint32_t sq = w[1], sout = w[2], sbt = w[3], sctx = w[4];
            uint32_t M = w[5] & 0xFFFFu;
            uint32_t H = (w[5] >> 16) & 0xFFFFu;
            uint32_t KV = w[6] & 0xFFFFu;
            uint32_t Hd = (w[6] >> 16) & 0xFFFFu;
            uint32_t blk = w[7] & 0xFFFFu;
            if (blk == 0) blk = 16u;
            int causal = (fl & FLAG_VEC_CAUSAL) != 0;

            uint32_t q_dim = H * Hd;
            uint32_t kv_dim = KV * Hd;
            CHECK_SRAM(sq, npu_elem_bytes((uint64_t)M * q_dim, mode));
            CHECK_SRAM(sout, npu_elem_bytes((uint64_t)M * q_dim, mode));
            CHECK_SRAM(sctx, 4u);
            int32_t ctx_len = (int32_t)lrintf(((const float*)(sram + sctx))[0]);
            if (ctx_len < 1) ctx_len = 1;
            uint32_t num_blks = (uint32_t)ceil_div_u64((uint64_t)ctx_len, blk);
            CHECK_SRAM(sbt, (uint64_t)num_blks * 4u);
            const float* btab = (const float*)(sram + sbt);

            uint32_t gqa_ratio = (KV > 0) ? (H / KV) : 1u;
            if (gqa_ratio == 0) gqa_ratio = 1u;
            uint16_t sc_bf16 = (uint16_t)((w[7] >> 16) & 0xFFFFu);
            float inv_sqrt_d = (sc_bf16 != 0u) ? npu_bf16_to_f32(sc_bf16) : (1.0f / sqrtf((float)Hd));
            uint64_t kv_row_bytes = npu_elem_bytes(kv_dim, mode);

            float* scores = (float*)malloc((size_t)ctx_len * sizeof(float));
            if (!scores) {
                stats->status = NPU_ERR_BAD_BINARY; stats->fault_pc = (int32_t)pc; return NPU_ERR_BAD_BINARY;
            }
            for (uint32_t m = 0; m < M; ++m) {
                int32_t max_pos = (causal && M > 1) ? (int32_t)(m + 1u) : ctx_len;
                if (max_pos > ctx_len) max_pos = ctx_len;
                for (uint32_t h = 0; h < H; ++h) {
                    uint32_t kvh = h / gqa_ratio;
                    uint64_t q_base = ((uint64_t)m * H + h) * Hd;
                    float mx = -1e30f;
                    for (int32_t p = 0; p < max_pos; ++p) {
                        int32_t pb = (int32_t)lrintf(btab[p / (int32_t)blk]);
                        uint64_t phys_slot = (uint64_t)pb * blk + (uint64_t)(p % (int32_t)blk);
                        CHECK_HBM(k_hbm + phys_slot * kv_row_bytes, kv_row_bytes);
                        const uint8_t* k_row = hbm + k_hbm + phys_slot * kv_row_bytes;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < Hd; ++d) {
                            float qv = npu_load_elem(sram + sq, q_base + d, mode);
                            float kv = npu_load_elem(k_row, (uint64_t)kvh * Hd + d, mode);
                            dot += qv * kv;
                        }
                        dot *= inv_sqrt_d;
                        scores[p] = dot;
                        if (dot > mx) mx = dot;
                    }
                    double denom = 0.0;
                    for (int32_t p = 0; p < max_pos; ++p) {
                        scores[p] = expf(scores[p] - mx);
                        denom += (double)scores[p];
                    }
                    float inv_den = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
                    for (uint32_t d = 0; d < Hd; ++d) {
                        float acc = 0.0f;
                        for (int32_t p = 0; p < max_pos; ++p) {
                            int32_t pb = (int32_t)lrintf(btab[p / (int32_t)blk]);
                            uint64_t phys_slot = (uint64_t)pb * blk + (uint64_t)(p % (int32_t)blk);
                            CHECK_HBM(v_hbm + phys_slot * kv_row_bytes, kv_row_bytes);
                            const uint8_t* v_row = hbm + v_hbm + phys_slot * kv_row_bytes;
                            float vv = npu_load_elem(v_row, (uint64_t)kvh * Hd + d, mode);
                            acc += (scores[p] * inv_den) * vv;
                        }
                        npu_store_elem(sram + sout, q_base + d, acc, mode);
                    }
                }
            }
            free(scores);

            uint64_t kv_read_bytes = 2u * (uint64_t)ctx_len * kv_row_bytes;
            uint64_t attn_macs = 2u * (uint64_t)M * (uint64_t)H * (uint64_t)ctx_len * (uint64_t)Hd;
            uint64_t mem_cyc = (uint64_t)ceil((double)kv_read_bytes / dma_bpc);
            uint64_t cmp_cyc = ceil_div_u64(attn_macs, v_lanes * 2u);
            uint64_t cyc = cfg->vector_startup_cycles + u64_max(mem_cyc, cmp_cyc);
            uint64_t st = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st + cyc;
            stats->vector_busy_cycles += cyc;
            stats->hbm_read_bytes += kv_read_bytes;
            stats->total_vec_ops += attn_macs;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st, st + cyc, kv_read_bytes, 0);
            continue;
        }

        if (op == OP_VEC_LAYERNORM) {
            uint32_t sx = w[1], sg = w[2], sb = w[3], sout = w[4];
            uint32_t M = w[5] & 0xFFFFu;
            uint32_t D = (w[5] >> 16) & 0xFFFFu;
            float eps; memcpy(&eps, &w[6], sizeof(float));
            int has_beta = (sb != SRAM_ADDR_NONE);
            CHECK_SRAM(sx, npu_elem_bytes((uint64_t)M * D, mode));
            CHECK_SRAM(sg, npu_elem_bytes(D, mode));
            if (has_beta) CHECK_SRAM(sb, npu_elem_bytes(D, mode));
            CHECK_SRAM(sout, npu_elem_bytes((uint64_t)M * D, mode));
            for (uint32_t m = 0; m < M; ++m) {
                uint64_t base = (uint64_t)m * D;
                double sum = 0.0;
                for (uint32_t d = 0; d < D; ++d) sum += (double)npu_load_elem(sram + sx, base + d, mode);
                double mean = sum / (double)D;
                double vsum = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double diff = (double)npu_load_elem(sram + sx, base + d, mode) - mean;
                    vsum += diff * diff;
                }
                double inv = 1.0 / sqrt(vsum / (double)D + (double)eps);
                for (uint32_t d = 0; d < D; ++d) {
                    double xv = (double)npu_load_elem(sram + sx, base + d, mode);
                    double gv = (double)npu_load_elem(sram + sg, d, mode);
                    double bv = has_beta ? (double)npu_load_elem(sram + sb, d, mode) : 0.0;
                    npu_store_elem(sram + sout, base + d, (float)((xv - mean) * inv * gv + bv), mode);
                }
            }
            uint64_t ops_n = 5u * (uint64_t)M * D;
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(ops_n, v_lanes);
            uint64_t st_c = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st_c + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += ops_n;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st_c, st_c + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_GELU) {
            uint32_t sx = w[1], sup = w[2], sout = w[3], cnt = w[4];
            int has_up = (sup != SRAM_ADDR_NONE);
            CHECK_SRAM(sx, npu_elem_bytes(cnt, mode));
            if (has_up) CHECK_SRAM(sup, npu_elem_bytes(cnt, mode));
            CHECK_SRAM(sout, npu_elem_bytes(cnt, mode));
            const float inv_sqrt2 = 0.7071067811865475f;
            for (uint32_t i = 0; i < cnt; ++i) {
                float x = npu_load_elem(sram + sx, i, mode);
                float g = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
                if (has_up) g *= npu_load_elem(sram + sup, i, mode);
                npu_store_elem(sram + sout, i, g, mode);
            }
            uint64_t ops_n = (has_up ? 4u : 3u) * (uint64_t)cnt;
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(ops_n, v_lanes);
            uint64_t st_c = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st_c + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += ops_n;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st_c, st_c + cyc, 0, 0);
            continue;
        }

        if (op == OP_VEC_SCALE) {
            uint32_t sx = w[1], sres = w[2], sout = w[3], cnt = w[4];
            float alpha; memcpy(&alpha, &w[5], sizeof(float));
            int has_res = (sres != SRAM_ADDR_NONE);
            CHECK_SRAM(sx, npu_elem_bytes(cnt, mode));
            if (has_res) CHECK_SRAM(sres, npu_elem_bytes(cnt, mode));
            CHECK_SRAM(sout, npu_elem_bytes(cnt, mode));
            for (uint32_t i = 0; i < cnt; ++i) {
                float x = npu_load_elem(sram + sx, i, mode) * alpha;
                if (has_res) x += npu_load_elem(sram + sres, i, mode);
                npu_store_elem(sram + sout, i, x, mode);
            }
            uint64_t ops_n = (has_res ? 2u : 1u) * (uint64_t)cnt;
            uint64_t cyc = cfg->vector_startup_cycles + ceil_div_u64(ops_n, v_lanes);
            uint64_t st_c = eng_clock[ENG_VEC];
            eng_clock[ENG_VEC] = st_c + cyc;
            stats->vector_busy_cycles += cyc;
            stats->total_vec_ops += ops_n;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_VEC, st_c, st_c + cyc, 0, 0);
            continue;
        }

        if (op == OP_MAT_MOE_SWIGLU) {
            uint32_t sx = w[1], sout = w[2];
            uint32_t M = w[3] & 0xFFFFu;
            uint32_t H = (w[3] >> 16) & 0xFFFFu;
            uint32_t I = w[4] & 0xFFFFu;
            uint32_t E = (w[4] >> 16) & 0xFFFFu;
            uint32_t top_k = aux;
            if (top_k > E) top_k = E;
            uint32_t k_start = w[6] & 0xFFu;
            uint32_t k_end = (w[6] >> 8) & 0xFFu;
            if (k_end == 0u || k_end > top_k) k_end = top_k;
            if (k_start > k_end) k_start = k_end;
            uint32_t k_slice = k_end - k_start;
            uint32_t w_prec = fl & 0x0Fu;
            uint32_t gs_log2 = (fl >> 4) & 0x0Fu;
            uint32_t gs = (gs_log2 > 0u) ? (1u << gs_log2) : 0u;
            uint32_t w_dt = (w_prec == 1u) ? DT_INT8 : ((w_prec == 2u) ? DT_INT4 : mode);
            double rate_mult = (w_prec == 1u || w_prec == 2u) ? 2.0 : ((mode == DT_FP32) ? 0.5 : 1.0);

            uint64_t r_hbm = hbm_regs[4];
            uint64_t in_hbm = hbm_regs[5];
            uint64_t out_hbm = hbm_regs[6];
            uint64_t in_sc_hbm = hbm_regs[7];
            uint64_t out_sc_hbm = hbm_regs[8];

            CHECK_SRAM(sx, npu_elem_bytes((uint64_t)M * H, mode));
            CHECK_SRAM(sout, npu_elem_bytes((uint64_t)M * H, mode));
            uint64_t router_bytes = npu_elem_bytes((uint64_t)E * H, mode);
            uint64_t exp_in_elems = (uint64_t)(2u * I) * H;
            uint64_t exp_out_elems = (uint64_t)H * I;
            uint64_t exp_in_bytes = npu_elem_bytes(exp_in_elems, w_dt);
            uint64_t exp_out_bytes = npu_elem_bytes(exp_out_elems, w_dt);
            CHECK_HBM(r_hbm, router_bytes);
            CHECK_HBM(in_hbm, (uint64_t)E * exp_in_bytes);
            CHECK_HBM(out_hbm, (uint64_t)E * exp_out_bytes);

            uint64_t exp_in_sc_n = (w_prec > 0u && gs > 0u) ? (exp_in_elems / gs) : 0u;
            uint64_t exp_out_sc_n = (w_prec > 0u && gs > 0u) ? (exp_out_elems / gs) : 0u;
            if (exp_in_sc_n > 0u) CHECK_HBM(in_sc_hbm, (uint64_t)E * exp_in_sc_n * 4u);
            if (exp_out_sc_n > 0u) CHECK_HBM(out_sc_hbm, (uint64_t)E * exp_out_sc_n * 4u);

            uint8_t* exp_used = (uint8_t*)calloc((size_t)E, 1u);
            const uint8_t* router_ptr = hbm + r_hbm;
            const uint8_t* in_ptr = hbm + in_hbm;
            const uint8_t* out_ptr = hbm + out_hbm;
            const float* in_sc_ptr = (exp_in_sc_n > 0u) ? (const float*)(hbm + in_sc_hbm) : NULL;
            const float* out_sc_ptr = (exp_out_sc_n > 0u) ? (const float*)(hbm + out_sc_hbm) : NULL;

            for (uint32_t m = 0; m < M; ++m) {
                float* x_row = (float*)malloc((size_t)H * sizeof(float));
                for (uint32_t h = 0; h < H; ++h) x_row[h] = npu_load_elem(sram + sx, (uint64_t)m * H + h, mode);

                // 1. Router GEMM: logits[E] = x_row[H] @ router_w[E, H]^T
                float* r_logits = (float*)malloc((size_t)E * sizeof(float));
                for (uint32_t e = 0; e < E; ++e) {
                    float acc = 0.0f;
                    uint64_t eb = (uint64_t)e * H;
                    for (uint32_t h = 0; h < H; ++h) acc += x_row[h] * npu_load_elem(router_ptr, eb + h, mode);
                    r_logits[e] = acc;
                }

                // 2. Top-K selection + Softmax over Top-K (Granite / Mixtral exact gating!)
                uint32_t* tk_idx = (uint32_t*)malloc((size_t)top_k * sizeof(uint32_t));
                float* tk_val = (float*)malloc((size_t)top_k * sizeof(float));
                uint8_t* picked = (uint8_t*)calloc((size_t)E, 1u);
                float max_lg = -1e30f;
                for (uint32_t k = 0; k < top_k; ++k) {
                    uint32_t best_e = 0u;
                    float best_v = -1e30f;
                    for (uint32_t e = 0; e < E; ++e) {
                        if (!picked[e] && r_logits[e] > best_v) { best_v = r_logits[e]; best_e = e; }
                    }
                    picked[best_e] = 1u;
                    tk_idx[k] = best_e;
                    tk_val[k] = best_v;
                    if (k >= k_start && k < k_end) exp_used[best_e] = 1u;
                    if (best_v > max_lg) max_lg = best_v;
                }
                double sm_sum = 0.0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    tk_val[k] = expf(tk_val[k] - max_lg);
                    sm_sum += (double)tk_val[k];
                }
                float inv_sm = (sm_sum > 0.0) ? (float)(1.0 / sm_sum) : 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) tk_val[k] *= inv_sm;

                // 3. Active Top-K Experts SwiGLU FFN for this core's [k_start, k_end) slice!
                float* exp_outs = (float*)calloc((size_t)(k_slice > 0u ? k_slice : 1u) * H, sizeof(float));
                #pragma omp parallel for schedule(static) if(k_slice >= 2)
                for (int ki = 0; ki < (int)k_slice; ++ki) {
                    uint32_t e = tk_idx[k_start + (uint32_t)ki];
                    const uint8_t* w_in_e = in_ptr + (uint64_t)e * exp_in_bytes;
                    const uint8_t* w_out_e = out_ptr + (uint64_t)e * exp_out_bytes;
                    const float* sc_in_e = in_sc_ptr ? (in_sc_ptr + (uint64_t)e * exp_in_sc_n) : NULL;
                    const float* sc_out_e = out_sc_ptr ? (out_sc_ptr + (uint64_t)e * exp_out_sc_n) : NULL;
                    float* gate_up = (float*)malloc((size_t)(2u * I) * sizeof(float));
                    uint32_t g_in = (gs > 0u) ? (H / gs) : 0u;
                    for (uint32_t r = 0; r < 2u * I; ++r) {
                        float acc = 0.0f;
                        uint64_t rb = (uint64_t)r * H;
                        if (sc_in_e) {
                            for (uint32_t g = 0; g < g_in; ++g) {
                                float sc = sc_in_e[(uint64_t)r * g_in + g];
                                uint32_t h0 = g * gs;
                                float psum = 0.0f;
                                for (uint32_t j = 0; j < gs; ++j) {
                                    psum += x_row[h0 + j] * npu_load_elem(w_in_e, rb + h0 + j, w_dt);
                                }
                                acc += psum * sc;
                            }
                        } else {
                            for (uint32_t h = 0; h < H; ++h) {
                                acc += x_row[h] * npu_load_elem(w_in_e, rb + h, w_dt);
                            }
                        }
                        gate_up[r] = acc;
                    }
                    // SwiGLU: silu(chunk0) * chunk1
                    for (uint32_t i = 0; i < I; ++i) {
                        float gv = gate_up[i];
                        float uv = gate_up[I + i];
                        gate_up[i] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                    // Down projection: [1, I] @ w_out_e[H, I]^T -> [1, H]
                    float* dst_e = exp_outs + (uint64_t)ki * H;
                    uint32_t g_out = (gs > 0u) ? (I / gs) : 0u;
                    for (uint32_t r = 0; r < H; ++r) {
                        float acc = 0.0f;
                        uint64_t rb = (uint64_t)r * I;
                        if (sc_out_e) {
                            for (uint32_t g = 0; g < g_out; ++g) {
                                float sc = sc_out_e[(uint64_t)r * g_out + g];
                                uint32_t i0 = g * gs;
                                float psum = 0.0f;
                                for (uint32_t j = 0; j < gs; ++j) {
                                    psum += gate_up[i0 + j] * npu_load_elem(w_out_e, rb + i0 + j, w_dt);
                                }
                                acc += psum * sc;
                            }
                        } else {
                            for (uint32_t i = 0; i < I; ++i) {
                                acc += gate_up[i] * npu_load_elem(w_out_e, rb + i, w_dt);
                            }
                        }
                        dst_e[r] = acc;
                    }
                    free(gate_up);
                }

                // 4. Deterministic weighted scatter-add for this core's [k_start, k_end) slice
                for (uint32_t h = 0; h < H; ++h) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < k_slice; ++k) acc += tk_val[k_start + k] * exp_outs[(uint64_t)k * H + h];
                    npu_store_elem(sram + sout, (uint64_t)m * H + h, acc, mode);
                }

                free(exp_outs); free(picked); free(tk_val); free(tk_idx); free(r_logits); free(x_row);
            }

            // Sparse MoE Hardware Cycle & HBM Bandwidth Accounting (ONLY this core's unique active experts!)
            uint64_t e_unique = 0u;
            for (uint32_t e = 0; e < E; ++e) e_unique += exp_used[e];
            free(exp_used);
            uint64_t hbm_moved = router_bytes + e_unique * (exp_in_bytes + exp_out_bytes + (exp_in_sc_n + exp_out_sc_n) * 4u);
            uint64_t moe_macs = (uint64_t)M * (uint64_t)H * (uint64_t)E
                              + (uint64_t)M * (uint64_t)k_slice * (3u * (uint64_t)H * (uint64_t)I);
            double eff_macs_cyc = (double)((uint64_t)mac_r * (uint64_t)(cfg->mac_cols > 0 ? cfg->mac_cols : 64u)) * rate_mult;
            uint64_t mat_cyc = (uint64_t)cfg->matrix_drain_cycles + (uint64_t)ceil((double)moe_macs / eff_macs_cyc);
            uint64_t mem_cyc = (uint64_t)cfg->dma_startup_cycles + (uint64_t)ceil((double)hbm_moved / dma_bpc);
            uint64_t cyc = u64_max(mat_cyc, mem_cyc);
            uint64_t st_c = eng_clock[ENG_MAT];
            eng_clock[ENG_MAT] = st_c + cyc;
            stats->matrix_busy_cycles += mat_cyc;
            stats->dma_busy_cycles += mem_cyc;
            stats->hbm_read_bytes += hbm_moved;
            stats->total_macs += moe_macs;
            record_trace(trace_buf, trace_cap, stats, pc, op, ENG_MAT, st_c, st_c + cyc, hbm_moved, moe_macs);
            continue;
        }

        stats->status = NPU_ERR_BAD_OPCODE;
        stats->fault_pc = (int32_t)pc;
        return NPU_ERR_BAD_OPCODE;
    }

    st->halted = 1;
    stats->total_cycles = u64_max(eng_clock[ENG_DMA], u64_max(eng_clock[ENG_MAT], eng_clock[ENG_VEC]));
    stats->status = NPU_OK;
    return NPU_OK;
}

int32_t npu_sim_execute(
    const uint8_t* prog_bin,
    uint64_t prog_len,
    uint8_t* hbm,
    uint64_t hbm_size,
    uint8_t* sram,
    uint64_t sram_size,
    const NpuSimConfig* cfg,
    NpuSimStats* stats,
    NpuTraceRecord* trace_buf,
    uint32_t trace_cap
) {
    NpuCoreState st;
    int32_t rc = npu_sim_init_core(prog_bin, prog_len, &st);
    if (rc != NPU_OK) {
        *stats = st.stats;
        return rc;
    }
    rc = npu_sim_step_core(prog_bin, hbm, hbm_size, sram, sram_size, cfg, &st, trace_buf, trace_cap, 0, 0, 1);
    *stats = st.stats;
    return rc;
}

int32_t npu_sim_execute_multicore(
    uint32_t num_cores,
    const uint8_t** prog_bins,
    const uint64_t* prog_lens,
    uint8_t* shared_hbm,
    uint64_t hbm_size,
    uint8_t** core_srams,
    uint64_t sram_size_per_core,
    const NpuSimConfig* cfg,
    NpuSimStats* stats_out,
    NpuTraceRecord** trace_bufs,
    uint32_t trace_cap_per_core,
    uint32_t* out_barrier_count
) {
    if (num_cores == 0 || num_cores > 64 || !prog_bins || !core_srams || !cfg) {
        return NPU_ERR_BAD_BINARY;
    }
    NpuCoreState states[64];
    for (uint32_t c = 0; c < num_cores; ++c) {
        int32_t rc = npu_sim_init_core(prog_bins[c], prog_lens[c], &states[c]);
        if (rc != NPU_OK) {
            if (stats_out) stats_out[c] = states[c].stats;
            return rc;
        }
    }

    double hbm_bpc = (cfg->hbm_bytes_per_cycle > 0.0) ? cfg->hbm_bytes_per_cycle : 1024.0;
    uint32_t barriers = 0;
    uint64_t epoch_base_cyc = 0;

    while (1) {
        int any_active = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (!states[c].halted) { any_active = 1; break; }
        }
        if (!any_active) break;

        uint64_t prev_hbm[64];
        for (uint32_t c = 0; c < num_cores; ++c) {
            prev_hbm[c] = states[c].stats.hbm_read_bytes + states[c].stats.hbm_write_bytes;
        }

        int32_t rcs[64];
        memset(rcs, 0, sizeof(rcs));
        int allow_inner = (num_cores == 1) ? 1 : 0;

        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(num_cores > 1)
        #endif
        for (int32_t c = 0; c < (int32_t)num_cores; ++c) {
            if (!states[c].halted) {
                NpuTraceRecord* tb = trace_bufs ? trace_bufs[c] : NULL;
                rcs[c] = npu_sim_step_core(
                    prog_bins[c], shared_hbm, hbm_size,
                    core_srams[c], sram_size_per_core,
                    cfg, &states[c], tb, trace_cap_per_core,
                    1, 0, allow_inner
                );
            }
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (rcs[c] < 0) {
                if (stats_out) {
                    for (uint32_t k = 0; k < num_cores; ++k) stats_out[k] = states[k].stats;
                }
                return rcs[c];
            }
        }

        // Shared Chip-Level HBM Bandwidth Contention Accounting across concurrent cores in this epoch
        uint64_t epoch_hbm_bytes = 0;
        uint64_t max_dma_end = epoch_base_cyc;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint64_t cur_hbm = states[c].stats.hbm_read_bytes + states[c].stats.hbm_write_bytes;
            epoch_hbm_bytes += (cur_hbm - prev_hbm[c]);
            if (states[c].eng_clock[ENG_DMA] > max_dma_end) {
                max_dma_end = states[c].eng_clock[ENG_DMA];
            }
        }
        uint64_t min_chip_hbm_cyc = (uint64_t)ceil((double)epoch_hbm_bytes / hbm_bpc);
        uint64_t hbm_contended_end = epoch_base_cyc + min_chip_hbm_cyc;
        if (hbm_contended_end > max_dma_end) {
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (states[c].eng_clock[ENG_DMA] < hbm_contended_end) {
                    states[c].eng_clock[ENG_DMA] = hbm_contended_end;
                }
            }
        }

        // Synchronize all cores that hit CORE_BARRIER (8-cycle on-chip NoC barrier)
        int any_barrier = 0;
        uint64_t max_all = epoch_base_cyc;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint64_t cmx = u64_max(states[c].eng_clock[ENG_DMA], u64_max(states[c].eng_clock[ENG_MAT], states[c].eng_clock[ENG_VEC]));
            if (cmx > max_all) max_all = cmx;
            if (states[c].waiting_barrier) any_barrier = 1;
        }
        if (any_barrier) {
            barriers++;
            uint64_t sync_cyc = max_all + 8u;
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (states[c].waiting_barrier) {
                    states[c].waiting_barrier = 0;
                    states[c].eng_clock[ENG_DMA] = sync_cyc;
                    states[c].eng_clock[ENG_MAT] = sync_cyc;
                    states[c].eng_clock[ENG_VEC] = sync_cyc;
                }
            }
            epoch_base_cyc = sync_cyc;
        } else {
            epoch_base_cyc = max_all;
        }
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        states[c].stats.total_cycles = u64_max(
            states[c].eng_clock[ENG_DMA],
            u64_max(states[c].eng_clock[ENG_MAT], states[c].eng_clock[ENG_VEC])
        );
        states[c].stats.status = NPU_OK;
        if (stats_out) stats_out[c] = states[c].stats;
    }
    if (out_barrier_count) *out_barrier_count = barriers;
    return NPU_OK;
}
"""


class _C_NpuSimConfig(ctypes.Structure):
    _fields_ = [
        ("mac_rows", ctypes.c_uint32),
        ("mac_cols", ctypes.c_uint32),
        ("sram_bytes", ctypes.c_uint32),
        ("dma_startup_cycles", ctypes.c_uint32),
        ("matrix_drain_cycles", ctypes.c_uint32),
        ("vector_lanes", ctypes.c_uint32),
        ("vector_startup_cycles", ctypes.c_uint32),
        ("clock_ghz", ctypes.c_double),
        ("dma_bytes_per_cycle", ctypes.c_double),
        ("sram_bytes_per_cycle", ctypes.c_double),
        ("pcie_bytes_per_cycle", ctypes.c_double),
        ("hbm_bytes_per_cycle", ctypes.c_double),
    ]


class _C_NpuTraceRecord(ctypes.Structure):
    _fields_ = [
        ("pc", ctypes.c_uint32),
        ("opcode", ctypes.c_uint32),
        ("engine", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("start_cycle", ctypes.c_uint64),
        ("end_cycle", ctypes.c_uint64),
        ("bytes_moved", ctypes.c_uint64),
        ("macs", ctypes.c_uint64),
    ]


class _C_NpuSimStats(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("fault_pc", ctypes.c_int32),
        ("instructions_executed", ctypes.c_uint64),
        ("total_cycles", ctypes.c_uint64),
        ("dma_busy_cycles", ctypes.c_uint64),
        ("matrix_busy_cycles", ctypes.c_uint64),
        ("vector_busy_cycles", ctypes.c_uint64),
        ("hbm_read_bytes", ctypes.c_uint64),
        ("hbm_write_bytes", ctypes.c_uint64),
        ("sram_copy_bytes", ctypes.c_uint64),
        ("pcie_bytes", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("total_vec_ops", ctypes.c_uint64),
        ("trace_count", ctypes.c_uint32),
        ("trace_truncated", ctypes.c_uint32),
    ]


_STATUS_NAMES = {
    0: "OK",
    -1: "BAD_BINARY",
    -2: "SRAM_OUT_OF_BOUNDS",
    -3: "HBM_OUT_OF_BOUNDS",
    -4: "INVALID_OPCODE",
    -5: "INVALID_HBM_REGISTER",
    -6: "INVALID_SYNC_EVENT",
    -7: "INVALID_DTYPE",
}

_CACHED_SIM_LIB: Optional[ctypes.CDLL] = None


def _get_compiled_npu_sim_lib() -> ctypes.CDLL:
    global _CACHED_SIM_LIB
    if _CACHED_SIM_LIB is not None:
        return _CACHED_SIM_LIB

    c_src = _NPU_SIM_C_SOURCE_TEMPLATE.replace("__FP8_LUT__", _format_fp8_lut_c())
    src_hash = hashlib.sha256(c_src.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "aether_npu_sim_cache")
    os.makedirs(cache_dir, exist_ok=True)
    c_path = os.path.join(cache_dir, f"npu_sim_{src_hash}.c")
    so_path = os.path.join(cache_dir, f"npu_sim_{src_hash}.so")

    if not os.path.exists(so_path):
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_src)
        cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            # Fallback without -march=native / -fopenmp
            cmd_fb = ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"]
            res2 = subprocess.run(cmd_fb, capture_output=True, text=True)
            if res2.returncode != 0:
                raise RuntimeError(f"Failed to compile C99 NPU Simulator:\n{res2.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.npu_sim_execute.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(_C_NpuSimConfig),
        ctypes.POINTER(_C_NpuSimStats),
        ctypes.POINTER(_C_NpuTraceRecord),
        ctypes.c_uint32,
    ]
    lib.npu_sim_execute.restype = ctypes.c_int32

    lib.npu_sim_init_core.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]
    lib.npu_sim_init_core.restype = ctypes.c_int32

    lib.npu_sim_step_core.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_uint64,
        ctypes.POINTER(_C_NpuSimConfig), ctypes.c_void_p,
        ctypes.POINTER(_C_NpuTraceRecord), ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.npu_sim_step_core.restype = ctypes.c_int32

    lib.npu_sim_execute_multicore.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint64,
        ctypes.POINTER(_C_NpuSimConfig),
        ctypes.POINTER(_C_NpuSimStats),
        ctypes.POINTER(ctypes.POINTER(_C_NpuTraceRecord)),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.npu_sim_execute_multicore.restype = ctypes.c_int32

    _CACHED_SIM_LIB = lib
    return lib


class NpuHardwareFault(RuntimeError):
    """Raised when the NPU microcode triggers a hardware exception (e.g. 32MB SRAM OOB)."""
    def __init__(self, status_code: int, fault_pc: int, message: str = ""):
        self.status_code = status_code
        self.fault_pc = fault_pc
        name = _STATUS_NAMES.get(status_code, f"UNKNOWN({status_code})")
        super().__init__(f"NPU Hardware Fault [{name}] at PC={fault_pc}: {message}")


@dataclass
class TraceEvent:
    pc: int
    opcode: NpuOpcode
    engine: NpuEngine
    start_cycle: int
    end_cycle: int
    bytes_moved: int
    macs: int


@dataclass
class NpuExecutionReport:
    profile: CloudNpuProfile
    instructions_executed: int
    total_cycles: int
    dma_busy_cycles: int
    matrix_busy_cycles: int
    vector_busy_cycles: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    sram_copy_bytes: int
    pcie_bytes: int
    total_macs: int
    total_vec_ops: int
    trace: List[TraceEvent] = field(default_factory=list)

    @property
    def estimated_time_us(self) -> float:
        """Simulated wall-clock time in microseconds at profile.clock_ghz."""
        return self.total_cycles / (self.profile.clock_ghz * 1e3)

    @property
    def serial_cycles_sum(self) -> int:
        return self.dma_busy_cycles + self.matrix_busy_cycles + self.vector_busy_cycles

    @property
    def overlapped_cycles(self) -> int:
        """Cycles saved by concurrent DMA / Matrix / Vector execution (double buffering!)."""
        return max(0, self.serial_cycles_sum - self.total_cycles)

    @property
    def overlap_speedup(self) -> float:
        return (self.serial_cycles_sum / self.total_cycles) if self.total_cycles > 0 else 1.0

    @property
    def mac_utilization_pct(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        peak_macs = self.total_cycles * self.profile.macs_per_cycle
        return 100.0 * self.total_macs / peak_macs

    @property
    def effective_hbm_bw_gbs(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        total_hbm = self.hbm_read_bytes + self.hbm_write_bytes
        return (total_hbm / self.total_cycles) * self.profile.clock_ghz

    @property
    def hbm_bw_utilization_pct(self) -> float:
        return 100.0 * self.effective_hbm_bw_gbs / max(self.profile.dma_bw_gbs_per_core, 1e-6)

    @property
    def bottleneck(self) -> str:
        mx = max(self.dma_busy_cycles, self.matrix_busy_cycles, self.vector_busy_cycles)
        if mx == 0:
            return "Idle"
        if self.matrix_busy_cycles == mx:
            return "Compute-Bound (64x64 Matrix)"
        if self.dma_busy_cycles == mx:
            return "Memory-Bound (DMA/HBM)"
        return "Vector-Bound (LLM Vector Unit)"

    def summary(self) -> str:
        return (
            f"[NPU Sim Report] cycles={self.total_cycles:,} ({self.estimated_time_us:.2f} us @ {self.profile.clock_ghz:.2f}GHz) | "
            f"DMA={self.dma_busy_cycles:,} MAT={self.matrix_busy_cycles:,} VEC={self.vector_busy_cycles:,} | "
            f"Overlap={self.overlapped_cycles:,} cyc ({self.overlap_speedup:.2f}x) | "
            f"MACs={self.total_macs:,} (Util={self.mac_utilization_pct:.1f}%) | "
            f"HBM R/W={self.hbm_read_bytes / 1e6:.2f}/{self.hbm_write_bytes / 1e6:.2f} MB "
            f"({self.effective_hbm_bw_gbs:.1f} GB/s) | Bottleneck={self.bottleneck}"
        )

    def to_chrome_trace(self) -> Dict[str, Any]:
        """Exports a Chrome Tracing / Perfetto JSON dictionary for 3-engine timeline visualization."""
        events: List[Dict[str, Any]] = [
            {"name": "process_name", "ph": "M", "pid": 1, "tid": 0, "args": {"name": self.profile.name}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": int(NpuEngine.DMA), "args": {"name": "1_DMA_Engine"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": int(NpuEngine.MATRIX), "args": {"name": "2_Matrix_64x64"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": int(NpuEngine.VECTOR), "args": {"name": "3_Vector_LLM"}},
        ]
        # Convert cycles to microseconds for Chrome Trace (1 cycle = 1ns @ 1GHz -> 0.001 us)
        ns_per_cyc = 1.0 / max(self.profile.clock_ghz, 1e-6)
        for ev in self.trace:
            dur_cyc = max(1, ev.end_cycle - ev.start_cycle)
            events.append({
                "name": ev.opcode.name,
                "cat": ev.engine.name,
                "ph": "X",
                "pid": 1,
                "tid": int(ev.engine),
                "ts": round(ev.start_cycle * ns_per_cyc * 1e-3, 4),
                "dur": round(dur_cyc * ns_per_cyc * 1e-3, 4),
                "args": {
                    "pc": ev.pc,
                    "start_cycle": ev.start_cycle,
                    "end_cycle": ev.end_cycle,
                    "cycles": dur_cyc,
                    "bytes": ev.bytes_moved,
                    "macs": ev.macs,
                },
            })
        return {"traceEvents": events, "displayTimeUnit": "ns"}

    def save_chrome_trace(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_chrome_trace(), f, indent=2)
        return path


# --- Packing helpers for feeding typed data into simulated HBM ---

def pack_f32_bytes(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def unpack_f32_bytes(raw: bytes) -> List[float]:
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw[: n * 4]))


def pack_bf16_bytes(values: Sequence[float]) -> bytes:
    out = bytearray(len(values) * 2)
    for i, f in enumerate(values):
        u = struct.unpack("<I", struct.pack("<f", float(f)))[0]
        bias = 0x7FFF + ((u >> 16) & 1)
        h = ((u + bias) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, h)
    return bytes(out)


def unpack_bf16_bytes(raw: bytes) -> List[float]:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}H", raw[: n * 2])
    return [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in vals]


def pack_int8_bytes(values: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(values)}b", *[max(-128, min(127, int(v))) for v in values])


def pack_int4_bytes(values: Sequence[int]) -> bytes:
    """Packs signed 4-bit integers [-8, 7] into bytes (2 nibbles/byte: low=even, high=odd)."""
    out = bytearray((len(values) + 1) // 2)
    for i, v in enumerate(values):
        q = max(-8, min(7, int(v))) & 0x0F
        if i & 1:
            out[i >> 1] |= (q << 4)
        else:
            out[i >> 1] |= q
    return bytes(out)


class AetherNpuSimulator:
    """
    Host-side controller for the C99-accelerated Cloud NPU microcode simulator.
    Owns a simulated HBM buffer and a strictly-bounded On-Chip SRAM buffer (`profile.sram_bytes_per_core`).
    """

    def __init__(
        self,
        profile: Optional[CloudNpuProfile] = None,
        hbm_sim_bytes: int = 16 * 1024 * 1024,
    ):
        self.profile = profile or CloudNpuProfile()
        self.hbm_size = int(hbm_sim_bytes)
        self.sram_size = int(self.profile.sram_bytes_per_core)
        self._hbm = (ctypes.c_uint8 * self.hbm_size)()
        self._sram = (ctypes.c_uint8 * self.sram_size)()
        self._lib = _get_compiled_npu_sim_lib()

    def reset_sram(self) -> None:
        ctypes.memset(self._sram, 0, self.sram_size)

    def reset_hbm(self) -> None:
        ctypes.memset(self._hbm, 0, self.hbm_size)

    def write_hbm_bytes(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self.hbm_size:
            raise ValueError(f"HBM write OOB: [{offset}, {offset + len(data)}) > {self.hbm_size}")
        ctypes.memmove(ctypes.addressof(self._hbm) + offset, data, len(data))

    def load_hbm_from_file(self, offset: int, filepath: str) -> int:
        """Zero-copy streams a binary file (e.g. weights.bin) directly into simulated HBM."""
        file_size = os.path.getsize(filepath)
        if offset < 0 or offset + file_size > self.hbm_size:
            raise ValueError(f"HBM file load OOB: [{offset}, {offset + file_size}) > {self.hbm_size}")
        mv = memoryview(self._hbm).cast("B")[offset : offset + file_size]
        with open(filepath, "rb") as f:
            n_read = f.readinto(mv)
        return int(n_read or 0)

    def read_hbm_bytes(self, offset: int, num_bytes: int) -> bytes:
        if offset < 0 or offset + num_bytes > self.hbm_size:
            raise ValueError(f"HBM read OOB: [{offset}, {offset + num_bytes}) > {self.hbm_size}")
        return ctypes.string_at(ctypes.addressof(self._hbm) + offset, num_bytes)

    def write_hbm_f32(self, offset: int, values: Sequence[float]) -> None:
        self.write_hbm_bytes(offset, pack_f32_bytes(values))

    def read_hbm_f32(self, offset: int, count: int) -> List[float]:
        return unpack_f32_bytes(self.read_hbm_bytes(offset, count * 4))

    def write_hbm_bf16(self, offset: int, values: Sequence[float]) -> None:
        self.write_hbm_bytes(offset, pack_bf16_bytes(values))

    def read_hbm_bf16(self, offset: int, count: int) -> List[float]:
        return unpack_bf16_bytes(self.read_hbm_bytes(offset, count * 2))

    def read_sram_bytes(self, offset: int, num_bytes: int) -> bytes:
        if offset < 0 or offset + num_bytes > self.sram_size:
            raise ValueError(f"SRAM read OOB: [{offset}, {offset + num_bytes}) > {self.sram_size}")
        return ctypes.string_at(ctypes.addressof(self._sram) + offset, num_bytes)

    def run_binary(
        self,
        program_bytes: bytes,
        max_trace_events: int = 8192,
    ) -> NpuExecutionReport:
        prog_buf = (ctypes.c_uint8 * len(program_bytes)).from_buffer_copy(program_bytes)
        c_cfg = _C_NpuSimConfig(
            mac_rows=self.profile.mac_rows,
            mac_cols=self.profile.mac_cols,
            sram_bytes=self.sram_size,
            dma_startup_cycles=self.profile.dma_startup_cycles,
            matrix_drain_cycles=self.profile.matrix_pipeline_latency_cycles,
            vector_lanes=self.profile.vector_lanes,
            vector_startup_cycles=self.profile.vector_startup_cycles,
            clock_ghz=self.profile.clock_ghz,
            dma_bytes_per_cycle=self.profile.dma_bytes_per_cycle,
            sram_bytes_per_cycle=self.profile.sram_bw_gbs_per_core / max(self.profile.clock_ghz, 1e-6),
            pcie_bytes_per_cycle=self.profile.pcie_bytes_per_cycle,
            hbm_bytes_per_cycle=self.profile.hbm_bytes_per_cycle,
        )
        c_stats = _C_NpuSimStats()
        trace_arr = (_C_NpuTraceRecord * max(1, max_trace_events))() if max_trace_events > 0 else None
        trace_ptr = ctypes.cast(trace_arr, ctypes.POINTER(_C_NpuTraceRecord)) if trace_arr is not None else None

        rc = self._lib.npu_sim_execute(
            ctypes.byref(prog_buf),
            len(program_bytes),
            ctypes.byref(self._hbm),
            self.hbm_size,
            ctypes.byref(self._sram),
            self.sram_size,
            ctypes.byref(c_cfg),
            ctypes.byref(c_stats),
            trace_ptr,
            max_trace_events,
        )
        if rc != 0:
            raise NpuHardwareFault(rc, c_stats.fault_pc, f"status={rc}")

        events: List[TraceEvent] = []
        if trace_arr is not None:
            for i in range(c_stats.trace_count):
                r = trace_arr[i]
                events.append(TraceEvent(
                    pc=r.pc,
                    opcode=NpuOpcode(r.opcode),
                    engine=NpuEngine(r.engine),
                    start_cycle=r.start_cycle,
                    end_cycle=r.end_cycle,
                    bytes_moved=r.bytes_moved,
                    macs=r.macs,
                ))

        return NpuExecutionReport(
            profile=self.profile,
            instructions_executed=c_stats.instructions_executed,
            total_cycles=c_stats.total_cycles,
            dma_busy_cycles=c_stats.dma_busy_cycles,
            matrix_busy_cycles=c_stats.matrix_busy_cycles,
            vector_busy_cycles=c_stats.vector_busy_cycles,
            hbm_read_bytes=c_stats.hbm_read_bytes,
            hbm_write_bytes=c_stats.hbm_write_bytes,
            sram_copy_bytes=c_stats.sram_copy_bytes,
            pcie_bytes=c_stats.pcie_bytes,
            total_macs=c_stats.total_macs,
            total_vec_ops=c_stats.total_vec_ops,
            trace=events,
        )

    def run_program(
        self,
        program: NpuProgram,
        max_trace_events: int = 8192,
    ) -> NpuExecutionReport:
        return self.run_binary(program.assemble(), max_trace_events=max_trace_events)
