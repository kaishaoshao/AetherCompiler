"""
Backend: C99-Accelerated Zero-Copy Streaming `.safetensors` Offline Quantizer & HBM Weight Packer.

Eliminates Python `list[float]` memory explosion so real 494M+ parameter models (`Qwen2.5-0.5B`,
`1.5B`, `7B`) pack directly from `.safetensors` raw bytes into an aligned HBM binary image
(`weights.bin`) in < 1 second:
  - Streams tensors one-by-one from single or sharded HuggingFace `.safetensors` files
  - Transposes PyTorch `[out_features, in_features]` -> `[in_features, out_features]` in C99
    (or preserves `[out_features, in_features]` with `transpose_b=True` for `tie_word_embeddings`)
  - Quantizes/packs directly into hardware formats:
      `fp32`, `bf16`, `fp16`, `fp8_e4m3`, `int8` (W8A8), `int4` (W4A8 / W4A16, 2 nibbles/byte)
      + contiguous per-group FP32 scale tensors aligned to 64 bytes
  - Also includes a C99 deterministic synthetic weight generator for full 24-layer Qwen2.5-0.5B
    offline bring-up and CI verification when HF checkpoints are not locally downloaded.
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
from typing import Any, Dict, List, Optional, Tuple

from compiler.backend.npu_isa import NpuDtype
from compiler.backend.npu_sram_planner import align_up
from compiler.frontend.numeric_types import FP8_E4M3_DECODE_LUT


# Source safetensors dtype codes
SRC_F32 = 0
SRC_BF16 = 1
SRC_F16 = 2

# Destination hardware dtype codes (matches NpuDtype)
DST_FP32 = int(NpuDtype.FP32)
DST_BF16 = int(NpuDtype.BF16)
DST_FP16 = int(NpuDtype.FP16)
DST_FP8 = int(NpuDtype.FP8_E4M3)
DST_INT8 = int(NpuDtype.INT8)
DST_INT4 = int(NpuDtype.INT4)


_PACKER_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SRC_F32   0
#define SRC_BF16  1
#define SRC_F16   2

#define DST_FP32  0
#define DST_BF16  1
#define DST_FP16  2
#define DST_FP8   3
#define DST_INT8  4
#define DST_INT4  5

static inline float pk_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static inline uint16_t pk_f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static inline float pk_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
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
    float f; memcpy(&f, &out, 4); return f;
}

static inline uint16_t pk_f32_to_fp16(float f) {
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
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

static inline uint8_t pk_f32_to_fp8(float f) {
    uint32_t u; memcpy(&u, &f, 4);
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

static inline float read_src(const uint8_t* src, uint64_t idx, int src_dt) {
    if (src_dt == SRC_F32)  return ((const float*)src)[idx];
    if (src_dt == SRC_BF16) return pk_bf16_to_f32(((const uint16_t*)src)[idx]);
    if (src_dt == SRC_F16)  return pk_fp16_to_f32(((const uint16_t*)src)[idx]);
    return 0.0f;
}

static inline float pk_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) { float f; memcpy(&f, &sign, 4); return f; }
        float v = (float)mant * 0.001953125f; // mant * 2^-9
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f; // NaN -> 0
    uint32_t f32_u = sign | ((exp + 120u) << 23) | (mant << 20);
    float f; memcpy(&f, &f32_u, 4); return f;
}

static void quant_and_pack_f32(
    const float* vals,
    uint64_t total,
    int dst_dt,
    int group_size,
    uint8_t* dst_data,
    float* dst_scales
) {
    if (dst_dt == DST_FP32) {
        memcpy(dst_data, vals, (size_t)total * 4u);
        return;
    }
    if (dst_dt == DST_BF16) {
        uint16_t* out = (uint16_t*)dst_data;
        for (uint64_t i = 0; i < total; ++i) out[i] = pk_f32_to_bf16(vals[i]);
        return;
    }
    if (dst_dt == DST_FP16) {
        uint16_t* out = (uint16_t*)dst_data;
        for (uint64_t i = 0; i < total; ++i) out[i] = pk_f32_to_fp16(vals[i]);
        return;
    }
    if (dst_dt == DST_FP8) {
        for (uint64_t i = 0; i < total; ++i) dst_data[i] = pk_f32_to_fp8(vals[i]);
        return;
    }
    if (dst_dt == DST_INT8) {
        int8_t* out = (int8_t*)dst_data;
        uint64_t gs = (group_size > 0) ? (uint64_t)group_size : total;
        uint64_t ng = (total + gs - 1u) / gs;
        for (uint64_t g = 0; g < ng; ++g) {
            uint64_t st = g * gs;
            uint64_t en = st + gs;
            if (en > total) en = total;
            float mx = 0.0f;
            for (uint64_t i = st; i < en; ++i) {
                float av = fabsf(vals[i]);
                if (av > mx) mx = av;
            }
            float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1e-7f;
            float inv = 1.0f / sc;
            if (dst_scales) dst_scales[g] = sc;
            for (uint64_t i = st; i < en; ++i) {
                int32_t q = (int32_t)lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out[i] = (int8_t)q;
            }
        }
        return;
    }
    if (dst_dt == DST_INT4) {
        uint64_t nbytes = (total + 1u) >> 1;
        memset(dst_data, 0, (size_t)nbytes);
        uint64_t gs = (group_size > 0) ? (uint64_t)group_size : total;
        uint64_t ng = (total + gs - 1u) / gs;
        for (uint64_t g = 0; g < ng; ++g) {
            uint64_t st = g * gs;
            uint64_t en = st + gs;
            if (en > total) en = total;
            float mx = 0.0f;
            for (uint64_t i = st; i < en; ++i) {
                float av = fabsf(vals[i]);
                if (av > mx) mx = av;
            }
            float sc = (mx > 1e-12f) ? (mx / 7.0f) : 1e-7f;
            float inv = 1.0f / sc;
            if (dst_scales) dst_scales[g] = sc;
            for (uint64_t i = st; i < en; ++i) {
                int32_t q = (int32_t)lrintf(vals[i] * inv);
                if (q > 7) q = 7;
                if (q < -8) q = -8;
                uint8_t nib = (uint8_t)(q & 0x0F);
                if (i & 1u) dst_data[i >> 1] |= (uint8_t)(nib << 4);
                else dst_data[i >> 1] |= nib;
            }
        }
    }
}

int32_t npu_pack_tensor(
    const uint8_t* src,
    int32_t src_dt,
    uint64_t rows,
    uint64_t cols,
    int32_t transpose_2d,
    int32_t dst_dt,
    int32_t group_size,
    uint8_t* dst_data,
    float* dst_scales
) {
    uint64_t total = rows * cols;
    if (total == 0) return 0;

    // Fast zero-temp-buffer path when no transpose & direct BF16->BF16 or F32->F32
    if (!transpose_2d && src_dt == SRC_BF16 && dst_dt == DST_BF16) {
        memcpy(dst_data, src, (size_t)total * 2u);
        return 0;
    }
    if (!transpose_2d && src_dt == SRC_F32 && dst_dt == DST_FP32) {
        memcpy(dst_data, src, (size_t)total * 4u);
        return 0;
    }
    if (!transpose_2d && src_dt == SRC_F16 && dst_dt == DST_FP16) {
        memcpy(dst_data, src, (size_t)total * 2u);
        return 0;
    }

    float* tmp = (float*)malloc((size_t)total * sizeof(float));
    if (!tmp) return -1;

    if (transpose_2d) {
        // src is [rows, cols] -> tmp is [cols, rows]
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t c = 0; c < cols; ++c) {
                tmp[c * rows + r] = read_src(src, r * cols + c, src_dt);
            }
        }
    } else {
        for (uint64_t i = 0; i < total; ++i) {
            tmp[i] = read_src(src, i, src_dt);
        }
    }

    quant_and_pack_f32(tmp, total, dst_dt, group_size, dst_data, dst_scales);
    free(tmp);
    return 0;
}

static inline uint64_t xorshift64(uint64_t* state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

int32_t npu_fill_synthetic_tensor(
    uint64_t seed,
    uint64_t total,
    int32_t is_norm_gamma,
    float scale,
    int32_t dst_dt,
    int32_t group_size,
    uint8_t* dst_data,
    float* dst_scales
) {
    if (total == 0) return 0;
    uint64_t st = seed ? seed : 0x9E3779B97F4A7C15ULL;
    float* tmp = (float*)malloc((size_t)total * sizeof(float));
    if (!tmp) return -1;
    for (uint64_t i = 0; i < total; ++i) {
        uint64_t r = xorshift64(&st);
        float u = (float)((r >> 40) & 0xFFFFFFu) / 16777216.0f;  // [0, 1)
        if (is_norm_gamma) {
            tmp[i] = 0.95f + 0.10f * u;
        } else {
            tmp[i] = (2.0f * u - 1.0f) * scale;
        }
    }
    quant_and_pack_f32(tmp, total, dst_dt, group_size, dst_data, dst_scales);
    free(tmp);
    return 0;
}

int32_t npu_pack_fp8_block_tensor(
    const uint8_t* w_fp8,
    uint64_t rows,
    uint64_t cols,
    const uint8_t* scale_inv,
    int32_t scale_src_dt,
    uint64_t sc_rows,
    uint64_t sc_cols,
    uint64_t blk_r,
    uint64_t blk_c,
    int32_t transpose_2d,
    int32_t dst_dt,
    int32_t group_size,
    uint8_t* dst_data,
    float* dst_scales
) {
    uint64_t total = rows * cols;
    if (total == 0) return 0;
    float* tmp = (float*)malloc((size_t)total * sizeof(float));
    if (!tmp) return -1;
    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t sr = (blk_r > 0) ? (r / blk_r) : 0;
        if (sr >= sc_rows) sr = sc_rows - 1;
        for (uint64_t c = 0; c < cols; ++c) {
            uint64_t sc = (blk_c > 0) ? (c / blk_c) : 0;
            if (sc >= sc_cols) sc = sc_cols - 1;
            float s = read_src(scale_inv, sr * sc_cols + sc, scale_src_dt);
            float v = pk_fp8_e4m3_to_f32(w_fp8[r * cols + c]) * s;
            if (transpose_2d) tmp[c * rows + r] = v;
            else tmp[r * cols + c] = v;
        }
    }
    quant_and_pack_f32(tmp, total, dst_dt, group_size, dst_data, dst_scales);
    free(tmp);
    return 0;
}

int32_t npu_pack_awq_tensor(
    const uint32_t* qweight,
    const uint32_t* qzeros,
    const uint8_t* scales,
    int32_t scale_src_dt,
    uint64_t in_features,
    uint64_t out_features,
    uint64_t awq_group_size,
    int32_t dst_dt,
    int32_t group_size,
    uint8_t* dst_data,
    float* dst_scales
) {
    // AutoAWQ GEMM packing order: 8 x 4-bit nibbles per uint32 -> [0, 2, 4, 6, 1, 3, 5, 7]
    static const uint32_t AWQ_ORDER[8] = {0u, 2u, 4u, 6u, 1u, 3u, 5u, 7u};
    uint64_t total = in_features * out_features;
    if (total == 0) return 0;
    uint64_t pack_cols = out_features / 8u;
    uint64_t num_groups = (in_features + awq_group_size - 1u) / awq_group_size;
    float* tmp = (float*)malloc((size_t)total * sizeof(float));
    if (!tmp) return -1;
    for (uint64_t k = 0; k < in_features; ++k) {
        uint64_t g = k / awq_group_size;
        if (g >= num_groups) g = num_groups - 1;
        for (uint64_t j = 0; j < pack_cols; ++j) {
            uint32_t qw = qweight[k * pack_cols + j];
            uint32_t qz = qzeros[g * pack_cols + j];
            uint64_t n_base = j * 8u;
            for (uint32_t b = 0; b < 8u; ++b) {
                uint32_t n = (uint32_t)(n_base + AWQ_ORDER[b]);
                int32_t q = (int32_t)((qw >> (4u * b)) & 0x0Fu);
                int32_t z = (int32_t)((qz >> (4u * b)) & 0x0Fu);
                float sc = read_src(scales, g * out_features + n, scale_src_dt);
                tmp[k * out_features + n] = (float)(q - z) * sc;
            }
        }
    }
    quant_and_pack_f32(tmp, total, dst_dt, group_size, dst_data, dst_scales);
    free(tmp);
    return 0;
}
"""

_CACHED_PACKER_LIB: Optional[ctypes.CDLL] = None


def _get_compiled_weight_packer_lib() -> ctypes.CDLL:
    global _CACHED_PACKER_LIB
    if _CACHED_PACKER_LIB is not None:
        return _CACHED_PACKER_LIB

    src_hash = hashlib.sha256(_PACKER_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "aether_npu_sim_cache")
    os.makedirs(cache_dir, exist_ok=True)
    c_path = os.path.join(cache_dir, f"npu_packer_{src_hash}.c")
    so_path = os.path.join(cache_dir, f"npu_packer_{src_hash}.so")

    if not os.path.exists(so_path):
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_PACKER_C_SOURCE)
        res = subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            res2 = subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"],
                capture_output=True, text=True,
            )
            if res2.returncode != 0:
                raise RuntimeError(f"Failed to compile C99 NPU weight packer:\n{res2.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.npu_pack_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.npu_pack_tensor.restype = ctypes.c_int32
    lib.npu_fill_synthetic_tensor.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.npu_fill_synthetic_tensor.restype = ctypes.c_int32
    lib.npu_pack_fp8_block_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.npu_pack_fp8_block_tensor.restype = ctypes.c_int32
    lib.npu_pack_awq_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.npu_pack_awq_tensor.restype = ctypes.c_int32
    _CACHED_PACKER_LIB = lib
    return lib


def _src_dtype_code(st_dtype: str) -> int:
    d = st_dtype.upper()
    if d in ("F32", "FLOAT32"):
        return SRC_F32
    if d in ("BF16", "BFLOAT16"):
        return SRC_BF16
    if d in ("F16", "FLOAT16"):
        return SRC_F16
    raise ValueError(f"Unsupported safetensors source dtype: {st_dtype!r}")


def _dst_dtype_code(name: str) -> int:
    d = name.lower()
    if d in ("fp32", "float32", "f32"):
        return DST_FP32
    if d in ("bf16", "bfloat16"):
        return DST_BF16
    if d in ("fp16", "float16", "f16"):
        return DST_FP16
    if d in ("fp8", "fp8_e4m3"):
        return DST_FP8
    if d in ("int8", "i8", "w8a8"):
        return DST_INT8
    if d in ("int4", "i4", "w4a8", "w4a16"):
        return DST_INT4
    raise ValueError(f"Unsupported destination NPU weight dtype: {name!r}")


def packed_tensor_sizes(num_elements: int, dst_dt: int, group_size: int = 32) -> Tuple[int, int]:
    """Returns `(data_bytes, scales_bytes)` for a packed hardware weight tensor."""
    if dst_dt == DST_FP32:
        return num_elements * 4, 0
    if dst_dt in (DST_BF16, DST_FP16):
        return num_elements * 2, 0
    if dst_dt == DST_FP8:
        return num_elements, 0
    if dst_dt == DST_INT8:
        gs = group_size if group_size > 0 else num_elements
        ng = (num_elements + gs - 1) // gs
        return num_elements, ng * 4
    if dst_dt == DST_INT4:
        gs = group_size if group_size > 0 else num_elements
        ng = (num_elements + gs - 1) // gs
        return (num_elements + 1) // 2, ng * 4
    raise ValueError(f"Unknown dst_dt={dst_dt}")


class SafeTensorsStreamReader:
    """
    Zero-copy streaming reader for single (`model.safetensors`) or sharded
    (`model.safetensors.index.json`) HuggingFace SafeTensors checkpoints.
    Reads ONLY the JSON header on init; fetches one raw tensor byte slice at a time.
    """

    def __init__(self, checkpoint_dir_or_file: str):
        self._entries: Dict[str, Tuple[str, int, int, str, List[int]]] = {}
        if os.path.isdir(checkpoint_dir_or_file):
            idx_path = os.path.join(checkpoint_dir_or_file, "model.safetensors.index.json")
            single_path = os.path.join(checkpoint_dir_or_file, "model.safetensors")
            if os.path.exists(idx_path):
                with open(idx_path, "r", encoding="utf-8") as f:
                    idx_data = json.load(f)
                shard_files = sorted(set(idx_data.get("weight_map", {}).values()))
                for sf in shard_files:
                    self._index_file(os.path.join(checkpoint_dir_or_file, sf))
            elif os.path.exists(single_path):
                self._index_file(single_path)
            else:
                st_files = sorted(
                    os.path.join(checkpoint_dir_or_file, fn)
                    for fn in os.listdir(checkpoint_dir_or_file)
                    if fn.endswith(".safetensors")
                )
                if not st_files:
                    raise FileNotFoundError(f"No .safetensors files found in {checkpoint_dir_or_file}")
                for sf in st_files:
                    self._index_file(sf)
        else:
            self._index_file(checkpoint_dir_or_file)

    def _index_file(self, filepath: str) -> None:
        with open(filepath, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = info["data_offsets"]
            self._entries[name] = (
                filepath,
                data_base + int(off0),
                int(off1) - int(off0),
                str(info["dtype"]),
                [int(d) for d in info["shape"]],
            )

    def has_tensor(self, name: str) -> bool:
        return name in self._entries

    def tensor_names(self) -> List[str]:
        return list(self._entries.keys())

    def get_meta(self, name: str) -> Tuple[str, List[int]]:
        _, _, _, dt, shape = self._entries[name]
        return dt, shape

    def read_raw_bytes(self, name: str) -> Tuple[bytes, str, List[int]]:
        filepath, abs_off, nbytes, dt, shape = self._entries[name]
        with open(filepath, "rb") as f:
            f.seek(abs_off)
            raw = f.read(nbytes)
        return raw, dt, shape


def pack_raw_tensor_c99(
    raw_bytes: bytes,
    src_dtype: str,
    shape: Tuple[int, ...],
    dst_dtype: str,
    transpose_2d: bool = False,
    group_size: int = 32,
) -> Tuple[bytes, Optional[bytes]]:
    """Packs one raw safetensors byte buffer via C99 into `(packed_data, packed_scales)`."""
    lib = _get_compiled_weight_packer_lib()
    src_code = _src_dtype_code(src_dtype)
    dst_code = _dst_dtype_code(dst_dtype)
    if len(shape) == 2:
        rows, cols = int(shape[0]), int(shape[1])
    else:
        rows = 1
        cols = 1
        for d in shape:
            cols *= int(d)
    total = rows * cols
    data_b, scale_b = packed_tensor_sizes(total, dst_code, group_size)
    src_buf = (ctypes.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes)
    dst_buf = (ctypes.c_uint8 * max(1, data_b))()
    sc_buf = (ctypes.c_float * max(1, scale_b // 4))() if scale_b > 0 else None

    rc = lib.npu_pack_tensor(
        ctypes.byref(src_buf), src_code, rows, cols,
        1 if transpose_2d else 0, dst_code, group_size,
        ctypes.byref(dst_buf), ctypes.byref(sc_buf) if sc_buf is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"C99 npu_pack_tensor failed with code {rc}")
    return (
        ctypes.string_at(ctypes.addressof(dst_buf), data_b),
        ctypes.string_at(ctypes.addressof(sc_buf), scale_b) if scale_b > 0 else None,
    )


def generate_synthetic_tensor_c99(
    seed: int,
    num_elements: int,
    dst_dtype: str,
    is_norm_gamma: bool = False,
    scale: float = 0.04,
    group_size: int = 32,
) -> Tuple[bytes, Optional[bytes]]:
    """Generates deterministic synthetic weights directly in packed hardware bytes via C99."""
    lib = _get_compiled_weight_packer_lib()
    dst_code = _dst_dtype_code(dst_dtype)
    data_b, scale_b = packed_tensor_sizes(num_elements, dst_code, group_size)
    dst_buf = (ctypes.c_uint8 * max(1, data_b))()
    sc_buf = (ctypes.c_float * max(1, scale_b // 4))() if scale_b > 0 else None
    rc = lib.npu_fill_synthetic_tensor(
        seed & 0xFFFFFFFFFFFFFFFF, num_elements,
        1 if is_norm_gamma else 0, float(scale),
        dst_code, group_size,
        ctypes.byref(dst_buf), ctypes.byref(sc_buf) if sc_buf is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"C99 npu_fill_synthetic_tensor failed with code {rc}")
    return (
        ctypes.string_at(ctypes.addressof(dst_buf), data_b),
        ctypes.string_at(ctypes.addressof(sc_buf), scale_b) if scale_b > 0 else None,
    )


@dataclass
class PackedWeightEntry:
    name: str
    hbm_offset: int
    data_bytes: int
    dtype: str
    shape: Tuple[int, ...]
    scale_hbm_offset: Optional[int] = None
    scale_bytes: int = 0
    group_size: int = 0
    transpose_b: bool = False


@dataclass
class HbmWeightManifest:
    total_weight_bytes: int
    entries: Dict[str, PackedWeightEntry] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_weight_bytes": self.total_weight_bytes,
            "entries": {
                k: {
                    "name": v.name,
                    "hbm_offset": v.hbm_offset,
                    "data_bytes": v.data_bytes,
                    "dtype": v.dtype,
                    "shape": list(v.shape),
                    "scale_hbm_offset": v.scale_hbm_offset,
                    "scale_bytes": v.scale_bytes,
                    "group_size": v.group_size,
                    "transpose_b": v.transpose_b,
                }
                for k, v in self.entries.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HbmWeightManifest":
        entries = {}
        for k, v in data["entries"].items():
            entries[k] = PackedWeightEntry(
                name=v["name"],
                hbm_offset=int(v["hbm_offset"]),
                data_bytes=int(v["data_bytes"]),
                dtype=str(v["dtype"]),
                shape=tuple(int(d) for d in v["shape"]),
                scale_hbm_offset=int(v["scale_hbm_offset"]) if v.get("scale_hbm_offset") is not None else None,
                scale_bytes=int(v.get("scale_bytes", 0)),
                group_size=int(v.get("group_size", 0)),
                transpose_b=bool(v.get("transpose_b", False)),
            )
        return cls(total_weight_bytes=int(data["total_weight_bytes"]), entries=entries)


def pack_llm_weights_to_hbm_bin(
    config: Dict[str, Any],
    output_bin_path: str,
    precision: str = "bf16",
    group_size: int = 32,
    safetensors_reader: Optional[SafeTensorsStreamReader] = None,
    synthetic_seed: int = 2026,
    alignment: int = 64,
) -> HbmWeightManifest:
    """
    Model-agnostic zero-Python-float-list weight packer for ANY HuggingFace CausalLM
    (Qwen2/2.5, Qwen3, Llama-2/3, Mistral, Gemma-2/3) via declarative `ModelArchSpec`.
    Streams real `.safetensors` OR deterministic synthetic weights directly into an aligned
    HBM weight binary image `weights.bin` via C99!

    Precision mapping:
      - `"fp32"`  : activations=fp32, linear weights=fp32
      - `"bf16"`  : activations=bf16, linear weights=bf16
      - `"fp16"`  : activations=fp16, linear weights=fp16
      - `"fp8"`   : activations=bf16 (or fp8), linear weights=fp8_e4m3
      - `"w8a8"`  : activations=bf16 (on-chip VEC_DYN_QUANT->int8), linear weights=int8 + scales
      - `"w4a8"`  : activations=bf16 (on-chip VEC_DYN_QUANT->int8), linear weights=int4 + scales
      - `"w4a16"` : activations=bf16, linear weights=int4 + scales
    """
    from compiler.frontend.model_frontend import ModelArchSpec

    prec = precision.lower()
    act_dtype = "fp32" if prec == "fp32" else ("fp16" if prec == "fp16" else "bf16")
    if prec in ("fp32", "bf16", "fp16"):
        lin_w_dtype = prec
    elif prec in ("fp8", "fp8_e4m3"):
        lin_w_dtype = "fp8_e4m3"
    elif prec == "w8a8":
        lin_w_dtype = "int8"
    elif prec in ("w4a8", "w4a16"):
        lin_w_dtype = "int4"
    else:
        raise ValueError(f"Unsupported NPU precision: {precision!r}")

    spec = ModelArchSpec.from_hf_config(config, safetensors_reader=safetensors_reader)
    vocab_size = spec.vocab_size
    hidden_size = spec.hidden_size
    intermediate_size = spec.intermediate_size
    num_layers = spec.num_layers
    head_dim = spec.head_dim
    q_dim = spec.q_dim
    kv_dim = spec.kv_dim
    tie_emb = spec.tie_word_embeddings
    has_attn_bias = spec.has_attn_bias
    has_qk_norm = spec.has_qk_norm

    entries: Dict[str, PackedWeightEntry] = {}
    cursor = 0
    seed_ctr = synthetic_seed * 1009 + 7

    with open(output_bin_path, "wb") as f_out:
        def _write_aligned(blob: bytes) -> int:
            nonlocal cursor
            pad = align_up(cursor, alignment) - cursor
            if pad > 0:
                f_out.write(b"\x00" * pad)
                cursor += pad
            off = cursor
            f_out.write(blob)
            cursor += len(blob)
            return off

        def _pack_one(
            local_name: str,
            hf_names: List[str],
            shape: Tuple[int, ...],
            dst_dt: str,
            transpose_hf: bool = False,
            is_norm: bool = False,
            is_bias: bool = False,
            transpose_b_flag: bool = False,
        ) -> PackedWeightEntry:
            nonlocal seed_ctr
            seed_ctr += 1
            data_blob: Optional[bytes] = None
            sc_blob: Optional[bytes] = None
            if safetensors_reader is not None:
                found_name = None
                for cand in hf_names:
                    if safetensors_reader.has_tensor(cand):
                        found_name = cand
                        break
                if found_name is not None:
                    raw, src_dt, raw_shape = safetensors_reader.read_raw_bytes(found_name)
                    need_t = transpose_hf and (not transpose_b_flag) and len(raw_shape) == 2
                    if src_dt.upper() in ("F8_E4M3", "FP8_E4M3"):
                        # HuggingFace / Qwen3 / DeepSeek FP8 Block-Scaled checkpoint (`weight_scale_inv`)
                        sc_name = f"{found_name}_scale_inv"
                        if not safetensors_reader.has_tensor(sc_name):
                            raise KeyError(f"FP8 tensor '{found_name}' missing companion '{sc_name}'")
                        sc_raw, sc_dt, sc_shape = safetensors_reader.read_raw_bytes(sc_name)
                        qcfg = config.get("quantization_config") or {}
                        blk = qcfg.get("weight_block_size", [128, 128])
                        br, bc = int(blk[0]), int(blk[1])
                        lib = _get_compiled_weight_packer_lib()
                        dst_code = _dst_dtype_code(dst_dt)
                        rows, cols = int(raw_shape[0]), int(raw_shape[1])
                        data_b, scale_b = packed_tensor_sizes(rows * cols, dst_code, group_size)
                        w_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
                        s_buf = (ctypes.c_uint8 * len(sc_raw)).from_buffer_copy(sc_raw)
                        dst_buf = (ctypes.c_uint8 * max(1, data_b))()
                        sc_buf = (ctypes.c_float * max(1, scale_b // 4))() if scale_b > 0 else None
                        rc = lib.npu_pack_fp8_block_tensor(
                            ctypes.byref(w_buf), rows, cols,
                            ctypes.byref(s_buf), _src_dtype_code(sc_dt), int(sc_shape[0]), int(sc_shape[1]),
                            br, bc, 1 if need_t else 0, dst_code, group_size,
                            ctypes.byref(dst_buf), ctypes.byref(sc_buf) if sc_buf is not None else None,
                        )
                        if rc != 0:
                            raise RuntimeError(f"C99 npu_pack_fp8_block_tensor failed with code {rc}")
                        data_blob = ctypes.string_at(ctypes.addressof(dst_buf), data_b)
                        sc_blob = ctypes.string_at(ctypes.addressof(sc_buf), scale_b) if sc_buf is not None else None
                    else:
                        # HF linear weights are [out_features, in_features]; transpose to [in, out] unless transpose_b_flag
                        data_blob, sc_blob = pack_raw_tensor_c99(
                            raw, src_dt, tuple(raw_shape), dst_dt,
                            transpose_2d=need_t, group_size=group_size,
                        )
                elif any(c.endswith(".weight") and safetensors_reader.has_tensor(c[:-7] + ".qweight") for c in hf_names):
                    # Pre-quantized AWQ GEMM INT4 checkpoint (`qweight`, `qzeros`, `scales`)
                    awq_prefix = next(c[:-7] for c in hf_names if c.endswith(".weight") and safetensors_reader.has_tensor(c[:-7] + ".qweight"))
                    qw_raw, _, qw_shape = safetensors_reader.read_raw_bytes(awq_prefix + ".qweight")
                    qz_raw, _, _ = safetensors_reader.read_raw_bytes(awq_prefix + ".qzeros")
                    sc_raw, sc_dt, sc_shape = safetensors_reader.read_raw_bytes(awq_prefix + ".scales")
                    in_f, out_f = int(qw_shape[0]), int(sc_shape[1])
                    qcfg = config.get("quantization_config") or {}
                    awq_gs = int(qcfg.get("group_size", 128))
                    lib = _get_compiled_weight_packer_lib()
                    dst_code = _dst_dtype_code(dst_dt)
                    data_b, scale_b = packed_tensor_sizes(in_f * out_f, dst_code, group_size)
                    qw_buf = (ctypes.c_uint8 * len(qw_raw)).from_buffer_copy(qw_raw)
                    qz_buf = (ctypes.c_uint8 * len(qz_raw)).from_buffer_copy(qz_raw)
                    s_buf = (ctypes.c_uint8 * len(sc_raw)).from_buffer_copy(sc_raw)
                    dst_buf = (ctypes.c_uint8 * max(1, data_b))()
                    sc_buf = (ctypes.c_float * max(1, scale_b // 4))() if scale_b > 0 else None
                    rc = lib.npu_pack_awq_tensor(
                        ctypes.byref(qw_buf), ctypes.byref(qz_buf), ctypes.byref(s_buf), _src_dtype_code(sc_dt),
                        in_f, out_f, awq_gs, dst_code, group_size,
                        ctypes.byref(dst_buf), ctypes.byref(sc_buf) if sc_buf is not None else None,
                    )
                    if rc != 0:
                        raise RuntimeError(f"C99 npu_pack_awq_tensor failed with code {rc}")
                    data_blob = ctypes.string_at(ctypes.addressof(dst_buf), data_b)
                    sc_blob = ctypes.string_at(ctypes.addressof(sc_buf), scale_b) if sc_buf is not None else None
                elif is_bias:
                    # Bias absent in checkpoint -> zero-fill cleanly
                    num_el = 1
                    for d in shape:
                        num_el *= d
                    data_blob, sc_blob = generate_synthetic_tensor_c99(
                        seed_ctr, num_el, dst_dt, is_norm_gamma=False, scale=0.0, group_size=group_size,
                    )
                else:
                    raise KeyError(f"Missing tensor {hf_names} in SafeTensors checkpoint!")
            else:
                num_el = 1
                for d in shape:
                    num_el *= d
                scale = 0.01 if is_bias else (0.04 / math.sqrt(max(1, shape[0] / 64.0)))
                data_blob, sc_blob = generate_synthetic_tensor_c99(
                    seed_ctr, num_el, dst_dt, is_norm_gamma=is_norm, scale=scale, group_size=group_size,
                )

            data_off = _write_aligned(data_blob)
            sc_off = _write_aligned(sc_blob) if sc_blob is not None else None
            ent = PackedWeightEntry(
                name=local_name,
                hbm_offset=data_off,
                data_bytes=len(data_blob),
                dtype=dst_dt,
                shape=shape,
                scale_hbm_offset=sc_off,
                scale_bytes=len(sc_blob) if sc_blob is not None else 0,
                group_size=group_size if sc_blob is not None else 0,
                transpose_b=transpose_b_flag,
            )
            entries[local_name] = ent
            return ent

        # 1. Token Embedding [vocab_size, hidden_size] (kept in act_dtype for fast lookup & tie_word_embeddings!)
        emb_ent = _pack_one(
            "embed_tokens_weight",
            ["model.embed_tokens.weight", "embed_tokens.weight", "embed_tokens_weight"],
            (vocab_size, hidden_size),
            act_dtype,
        )

        # 2. Transformer Decoder Layers (0 .. num_layers - 1)
        for l in range(num_layers):
            p = f"layer_{l}"
            hf_p = f"model.layers.{l}"
            _pack_one(f"{p}_input_norm_weight", [f"{hf_p}.input_layernorm.weight", f"{p}_input_norm_weight"], (hidden_size,), act_dtype, is_norm=True)
            _pack_one(f"{p}_attn_q_weight", [f"{hf_p}.self_attn.q_proj.weight", f"{p}_attn_q_weight"], (hidden_size, q_dim), lin_w_dtype, transpose_hf=True)
            if has_attn_bias:
                _pack_one(f"{p}_attn_q_bias", [f"{hf_p}.self_attn.q_proj.bias", f"{p}_attn_q_bias"], (q_dim,), act_dtype, is_bias=True)
            _pack_one(f"{p}_attn_k_weight", [f"{hf_p}.self_attn.k_proj.weight", f"{p}_attn_k_weight"], (hidden_size, kv_dim), lin_w_dtype, transpose_hf=True)
            if has_attn_bias:
                _pack_one(f"{p}_attn_k_bias", [f"{hf_p}.self_attn.k_proj.bias", f"{p}_attn_k_bias"], (kv_dim,), act_dtype, is_bias=True)
            _pack_one(f"{p}_attn_v_weight", [f"{hf_p}.self_attn.v_proj.weight", f"{p}_attn_v_weight"], (hidden_size, kv_dim), lin_w_dtype, transpose_hf=True)
            if has_attn_bias:
                _pack_one(f"{p}_attn_v_bias", [f"{hf_p}.self_attn.v_proj.bias", f"{p}_attn_v_bias"], (kv_dim,), act_dtype, is_bias=True)
            if has_qk_norm:
                _pack_one(f"{p}_attn_q_norm_weight", [f"{hf_p}.self_attn.q_norm.weight", f"{p}_attn_q_norm_weight"], (head_dim,), act_dtype, is_norm=True)
                _pack_one(f"{p}_attn_k_norm_weight", [f"{hf_p}.self_attn.k_norm.weight", f"{p}_attn_k_norm_weight"], (head_dim,), act_dtype, is_norm=True)
            _pack_one(f"{p}_attn_out_weight", [f"{hf_p}.self_attn.o_proj.weight", f"{p}_attn_out_weight"], (q_dim, hidden_size), lin_w_dtype, transpose_hf=True)
            _pack_one(f"{p}_post_norm_weight", [f"{hf_p}.post_attention_layernorm.weight", f"{p}_post_norm_weight"], (hidden_size,), act_dtype, is_norm=True)
            if spec.num_local_experts > 0:
                E = spec.num_local_experts
                _pack_one(
                    f"{p}_moe_router_weight",
                    [f"{hf_p}.block_sparse_moe.router.layer.weight", f"{hf_p}.mlp.gate.weight", f"{p}_moe_router_weight"],
                    (E, hidden_size), act_dtype, transpose_hf=False,
                )
                _pack_one(
                    f"{p}_moe_input_weight",
                    [f"{hf_p}.block_sparse_moe.input_linear.weight", f"{p}_moe_input_weight"],
                    (E, 2 * intermediate_size, hidden_size), lin_w_dtype, transpose_hf=False,
                )
                _pack_one(
                    f"{p}_moe_output_weight",
                    [f"{hf_p}.block_sparse_moe.output_linear.weight", f"{p}_moe_output_weight"],
                    (E, hidden_size, intermediate_size), lin_w_dtype, transpose_hf=False,
                )
            else:
                _pack_one(f"{p}_mlp_gate_weight", [f"{hf_p}.mlp.gate_proj.weight", f"{p}_mlp_gate_weight"], (hidden_size, intermediate_size), lin_w_dtype, transpose_hf=True)
                _pack_one(f"{p}_mlp_up_weight", [f"{hf_p}.mlp.up_proj.weight", f"{p}_mlp_up_weight"], (hidden_size, intermediate_size), lin_w_dtype, transpose_hf=True)
                _pack_one(f"{p}_mlp_down_weight", [f"{hf_p}.mlp.down_proj.weight", f"{p}_mlp_down_weight"], (intermediate_size, hidden_size), lin_w_dtype, transpose_hf=True)

        # 3. Final RMSNorm & LM Head
        _pack_one("norm_weight", ["model.norm.weight", "norm.weight", "norm_weight"], (hidden_size,), act_dtype, is_norm=True)

        has_separate_lm = False
        if safetensors_reader is not None:
            lm_cand = (
                "lm_head.weight"
                if safetensors_reader.has_tensor("lm_head.weight")
                else ("lm_head_weight" if safetensors_reader.has_tensor("lm_head_weight") else None)
            )
            if lm_cand is not None:
                if tie_emb:
                    # Some HF checkpoints (e.g. Qwen3-0.6B) physically duplicate `lm_head.weight`
                    # even when `tie_word_embeddings=True`. Deduplicate when bit-identical to save HBM!
                    emb_cand = next(
                        (c for c in ("model.embed_tokens.weight", "embed_tokens.weight", "embed_tokens_weight")
                         if safetensors_reader.has_tensor(c)),
                        None,
                    )
                    if emb_cand is not None:
                        emb_raw, _, _ = safetensors_reader.read_raw_bytes(emb_cand)
                        lm_raw, _, _ = safetensors_reader.read_raw_bytes(lm_cand)
                        has_separate_lm = (emb_raw != lm_raw)
                    else:
                        has_separate_lm = True
                else:
                    has_separate_lm = True
        if tie_emb and not has_separate_lm:
            # Zero-copy weight tying! lm_head aliases embed_tokens [vocab, hidden] with transpose_b=True!
            entries["lm_head_weight"] = PackedWeightEntry(
                name="lm_head_weight",
                hbm_offset=emb_ent.hbm_offset,
                data_bytes=emb_ent.data_bytes,
                dtype=emb_ent.dtype,
                shape=(vocab_size, hidden_size),
                scale_hbm_offset=None,
                scale_bytes=0,
                group_size=0,
                transpose_b=True,
            )
        else:
            # Separate lm_head stored in [vocab, hidden] with transpose_b=True (contiguous K-rows!)
            _pack_one(
                "lm_head_weight",
                ["lm_head.weight", "lm_head_weight"],
                (vocab_size, hidden_size),
                act_dtype,
                transpose_hf=False,
                transpose_b_flag=True,
            )

        # Pad file end to 64B alignment
        end_pad = align_up(cursor, alignment) - cursor
        if end_pad > 0:
            f_out.write(b"\x00" * end_pad)
            cursor += end_pad

    return HbmWeightManifest(total_weight_bytes=cursor, entries=entries)


# Backward-compatible alias
pack_qwen2_weights_to_hbm_bin = pack_llm_weights_to_hbm_bin
