#!/usr/bin/env python3
"""Route 3B Flagship: Full 28-Layer Real `Qwen3-0.6B-FP8` (E4M3FN 128x128 Block-Quantized)
+ Paged KV-Cache End-to-End Autoregressive Generation in ONE Standalone Zero-Malloc RISC-V ELF!

Highlights vs BF16 28L:
  - Weight pack shrinks from 1,191 MB (BF16) -> 752 MB (FP8 layers + BF16 tied embed/head),
    and all 28 Transformer layers' projection weights shrink 2x (880 MB -> 440 MB) / 4x vs FP32!
  - Zero 60 MB per-layer FP32 unpack buffer in `.bss`: raw `mmap`'d 1-byte FP8 weights
    stream DIRECTLY into MLIR's fused `--aether-to-linalg=fuse-dequant-matmul=true` kernel
    (512 B stack row decode + Broadcast-FMA, 0 intermediate [K, N] FP32 materialization, 0 mallocs!).
  - Verifies 100% exact token parity & full 151,936-vocab logits CosSim=1.000000 vs PyTorch FP8 Golden!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[3]
for _p in (_AETHER_REPO, _AETHER_REPO / 'python', _AETHER_REPO / 'backends/riscv', _AETHER_REPO / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu_sim', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np

RV_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(RV_DIR) not in sys.path:
    sys.path.insert(0, str(RV_DIR))
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))

from compile_riscv import _find_tool, compile_aetherbc_to_riscv
from run_riscv_qemu import _find_qemu_riscv64


NUM_LAYERS = 28
HIDDEN = 1024
INTER = 3072
N_Q = 16
N_KV = 8
HD = 128
VOCAB = 151936
NUM_BLOCKS = 8
BLOCK_SIZE = 8
ROPE_THETA = 1000000.0
EPS = 1e-6

# Per-layer tensors in packed FP8 layout (all 64-byte aligned inside each layer record!):
# (wname, safetensors_key, shape_in_graph, dtype_tag, transpose_2d)
FP8_LAYER_SPECS = [
    ("ln1.w", "input_layernorm.weight", (HIDDEN,), "f32", False),
    ("qn.w", "self_attn.q_norm.weight", (HD,), "f32", False),
    ("kn.w", "self_attn.k_norm.weight", (HD,), "f32", False),
    ("ln2.w", "post_attention_layernorm.weight", (HIDDEN,), "f32", False),
    ("q.qw", "self_attn.q_proj.weight", (HIDDEN, N_Q * HD), "i8", True),
    ("q.sc", "self_attn.q_proj.weight_scale_inv", (HIDDEN // 128, (N_Q * HD) // 128), "f32", True),
    ("k.qw", "self_attn.k_proj.weight", (HIDDEN, N_KV * HD), "i8", True),
    ("k.sc", "self_attn.k_proj.weight_scale_inv", (HIDDEN // 128, (N_KV * HD) // 128), "f32", True),
    ("v.qw", "self_attn.v_proj.weight", (HIDDEN, N_KV * HD), "i8", True),
    ("v.sc", "self_attn.v_proj.weight_scale_inv", (HIDDEN // 128, (N_KV * HD) // 128), "f32", True),
    ("o.qw", "self_attn.o_proj.weight", (N_Q * HD, HIDDEN), "i8", True),
    ("o.sc", "self_attn.o_proj.weight_scale_inv", ((N_Q * HD) // 128, HIDDEN // 128), "f32", True),
    ("gate.qw", "mlp.gate_proj.weight", (HIDDEN, INTER), "i8", True),
    ("gate.sc", "mlp.gate_proj.weight_scale_inv", (HIDDEN // 128, INTER // 128), "f32", True),
    ("up.qw", "mlp.up_proj.weight", (HIDDEN, INTER), "i8", True),
    ("up.sc", "mlp.up_proj.weight_scale_inv", (HIDDEN // 128, INTER // 128), "f32", True),
    ("down.qw", "mlp.down_proj.weight", (INTER, HIDDEN), "i8", True),
    ("down.sc", "mlp.down_proj.weight_scale_inv", (INTER // 128, HIDDEN // 128), "f32", True),
]


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _compute_layer_layout() -> tuple[dict[str, int], int]:
    offsets: dict[str, int] = {}
    cur = 0
    for wname, _, sh, dtag, _ in FP8_LAYER_SPECS:
        offsets[wname] = cur
        eb = 1 if dtag == "i8" else 4
        cur = _align64(cur + int(np.prod(sh)) * eb)
    return offsets, cur


LAYER_OFFSETS, LAYER_STRIDE_BYTES = _compute_layer_layout()
EMBED_BYTES = _align64(VOCAB * HIDDEN * 2)  # BF16 tied embed/lm_head
NORM_BYTES = _align64(HIDDEN * 4)           # FP32 final norm


def _pack_qwen3_fp8_weights(model_dir: Path, pack_path: Path) -> int:
    """Pack real Qwen3-0.6B-FP8 weights into zero-copy mmap binary (~752 MB total, 440 MB for all 28 layers)."""
    expected_bytes = EMBED_BYTES + NORM_BYTES + NUM_LAYERS * LAYER_STRIDE_BYTES
    if pack_path.is_file() and pack_path.stat().st_size == expected_bytes:
        return expected_bytes

    import torch
    from safetensors import safe_open

    st_path = sorted(model_dir.glob("*.safetensors"))[0]
    tmp_pack = pack_path.with_suffix(".tmp")
    with safe_open(str(st_path), framework="pt", device="cpu") as f, open(tmp_pack, "wb") as out:
        def _write_padded(raw: bytes) -> None:
            out.write(raw)
            pad = _align64(len(raw)) - len(raw)
            if pad:
                out.write(b"\x00" * pad)

        _write_padded(f.get_tensor("model.embed_tokens.weight").contiguous().view(torch.uint16).numpy().tobytes())
        _write_padded(f.get_tensor("model.norm.weight").float().contiguous().numpy().tobytes())
        for li in range(NUM_LAYERS):
            pfx = f"model.layers.{li}."
            for _, sf_key, _, dtag, do_t in FP8_LAYER_SPECS:
                t = f.get_tensor(pfx + sf_key)
                if do_t:
                    t = t.T
                if dtag == "i8":
                    raw = t.contiguous().view(torch.uint8).numpy().tobytes()
                else:
                    raw = t.float().contiguous().numpy().tobytes()
                _write_padded(raw)
    tmp_pack.replace(pack_path)
    assert pack_path.stat().st_size == expected_bytes
    return expected_bytes


def _precompute_rope_tables(max_pos: int = 64) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HD, 2, dtype=np.float64) / float(HD)))
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _build_qwen3_fp8_layer_and_norm_bcs(work_dir: Path) -> tuple[Path, Path]:
    """Export frozen `.aetherbc` for 1 zero-materialization FP8 PagedAttention layer + Final RMSNorm."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    with Graph(
        "qwen3_fp8_paged_layer_step",
        [
            TensorType(DType.f32, [1, HIDDEN], device=dev),
            TensorType(DType.f32, [1, 1, HD], device=dev),
            TensorType(DType.f32, [1, 1, HD], device=dev),
            BufferType(DType.f32, [NUM_BLOCKS, BLOCK_SIZE, N_KV, HD], device=dev),
            BufferType(DType.f32, [NUM_BLOCKS, BLOCK_SIZE, N_KV, HD], device=dev),
            TensorType(DType.i32, [1], device=dev),
            TensorType(DType.i32, [1, NUM_BLOCKS], device=dev),
            TensorType(DType.i32, [1], device=dev),
            TensorType(DType.i32, [2], device=dev),
        ],
    ) as g:
        x, cos_r, sin_r, k_pool, v_pool, slot_map, blk_tbl, ctx_len, cu_q = g.inputs
        w = {}
        for wname, _, sh, dtag, _ in FP8_LAYER_SPECS:
            dt = DType.fp8_e4m3fn if dtag == "i8" else DType.f32
            w[wname] = g.add_weight(Weight(wname, dt, list(sh), device=dev))

        def _fp8_mm(inp, pfx_name: str, in_f: int, out_f: int):
            w_deq = ops.quant_dequantize(
                w[f"{pfx_name}.qw"],
                w[f"{pfx_name}.sc"],
                scheme="fp8_block",
                bits=8,
                group_shape=[128, 128],
                out_dtype=DType.f32,
                out_shape=[in_f, out_f],
            )
            return ops.matmul(inp, w_deq)

        h1 = ops.rms_norm(x, w["ln1.w"], eps=EPS)
        q = ops.reshape(_fp8_mm(h1, "q", HIDDEN, N_Q * HD), [1, N_Q, HD])
        k = ops.reshape(_fp8_mm(h1, "k", HIDDEN, N_KV * HD), [1, N_KV, HD])
        v = ops.reshape(_fp8_mm(h1, "v", HIDDEN, N_KV * HD), [1, N_KV, HD])

        q = ops.rms_norm(q, w["qn.w"], eps=EPS)
        k = ops.rms_norm(k, w["kn.w"], eps=EPS)

        half = HD // 2
        q1, q2 = ops.slice_axis(q, axis=2, start=0, end=half), ops.slice_axis(q, axis=2, start=half, end=HD)
        q_rot = ops.add(
            ops.mul(q, ops.broadcast_to(cos_r, [1, N_Q, HD])),
            ops.mul(ops.concat([ops.neg(q2), q1], axis=2), ops.broadcast_to(sin_r, [1, N_Q, HD])),
        )
        k1, k2 = ops.slice_axis(k, axis=2, start=0, end=half), ops.slice_axis(k, axis=2, start=half, end=HD)
        k_rot = ops.add(
            ops.mul(k, ops.broadcast_to(cos_r, [1, N_KV, HD])),
            ops.mul(ops.concat([ops.neg(k2), k1], axis=2), ops.broadcast_to(sin_r, [1, N_KV, HD])),
        )

        ops.paged_kv_write(k_rot, v, k_pool, v_pool, slot_map)
        attn = ops.paged_attention(
            q_rot, k_pool, v_pool, blk_tbl, ctx_len, cu_q, scale=1.0 / math.sqrt(float(HD)), causal=True
        )
        h_mid = ops.add(x, _fp8_mm(ops.reshape(attn, [1, N_Q * HD]), "o", N_Q * HD, HIDDEN))

        h2 = ops.rms_norm(h_mid, w["ln2.w"], eps=EPS)
        gate = ops.silu(_fp8_mm(h2, "gate", HIDDEN, INTER))
        up = _fp8_mm(h2, "up", HIDDEN, INTER)
        down = _fp8_mm(ops.mul(gate, up), "down", INTER, HIDDEN)
        g.output(ops.add(h_mid, down))

    layer_bc = work_dir / "qwen3_fp8_paged_layer_step.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(layer_bc, opt_pipeline=False)

    with Graph("qwen3_fp8_final_norm", [TensorType(DType.f32, [1, HIDDEN], device=dev)]) as gn:
        xn = gn.inputs[0]
        wn = gn.add_weight(Weight("final.w", DType.f32, [HIDDEN], device=dev))
        gn.output(ops.rms_norm(xn, wn, eps=EPS))

    norm_bc = work_dir / "qwen3_fp8_final_norm.aetherbc"
    CompiledModel(gn.build_ir(run_pipeline=True)).export_aetherbc(norm_bc, opt_pipeline=False)
    return layer_bc, norm_bc


def _emit_fp8_driver_c(layer_abi: dict, norm_abi: dict) -> str:
    """Generate freestanding C driver streaming zero-copy mmap'd FP8 weights directly into MLIR fused kernel!"""
    def _proto(abi: dict) -> str:
        parts = []
        for idx, a in enumerate(abi["user_inputs"] + abi["weight_args"] + abi["outputs"]):
            parts.append(f"MemRef_{a['dtype']}_{len(a['dims'])}d *a{idx}")
        if abi.get("workspace_bytes", 0) > 0:
            parts.append("MemRef_i8_1d *ws")
        return ", ".join(parts)

    layer_ws = max(64, int(layer_abi.get("workspace_bytes", 0)))
    norm_ws = max(64, int(norm_abi.get("workspace_bytes", 0)))
    layer_extra = ", &d_lws" if int(layer_abi.get("workspace_bytes", 0)) > 0 else ""
    norm_extra = ", &d_nws" if int(norm_abi.get("workspace_bytes", 0)) > 0 else ""

    w_desc_lines = []
    w_call_args = []
    for wi, wspec in enumerate(layer_abi["weight_args"]):
        wname = wspec["name"]
        sh = wspec["dims"]
        dt = wspec["dtype"]
        off = LAYER_OFFSETS[wname]
        ctype = "int8_t" if dt == "i8" else "float"
        if len(sh) == 1:
            w_desc_lines.append(
                f"      MemRef_{dt}_1d wd{wi} = {{ ({ctype} *)(lbase + {off}), ({ctype} *)(lbase + {off}), 0, {{{sh[0]}}}, {{1}} }};"
            )
        else:
            w_desc_lines.append(
                f"      MemRef_{dt}_2d wd{wi} = {{ ({ctype} *)(lbase + {off}), ({ctype} *)(lbase + {off}), 0, {{{sh[0]}, {sh[1]}}}, {{{sh[1]}, 1}} }};"
            )
        w_call_args.append(f"&wd{wi}")

    return f"""#include <stddef.h>
#include <stdint.h>

extern void rv_read_exact(int fd, void *buf, size_t n);
extern void rv_write_exact(int fd, const void *buf, size_t n);
extern int rv_open_ro(const char *path);
extern void *rv_mmap_ro(int fd, size_t len);
extern void rv_munmap(void *ptr, size_t len);
extern void rv_close(int fd);
extern void aether_rv_begin_model(void);
extern void aether_rv_end_model(void);

typedef struct {{ int8_t *a; int8_t *b; int64_t o; int64_t s[1]; int64_t st[1]; }} MemRef_i8_1d;
typedef struct {{ int8_t *a; int8_t *b; int64_t o; int64_t s[2]; int64_t st[2]; }} MemRef_i8_2d;
typedef struct {{ int32_t *a; int32_t *b; int64_t o; int64_t s[1]; int64_t st[1]; }} MemRef_i32_1d;
typedef struct {{ int32_t *a; int32_t *b; int64_t o; int64_t s[2]; int64_t st[2]; }} MemRef_i32_2d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[1]; int64_t st[1]; }} MemRef_f32_1d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[2]; int64_t st[2]; }} MemRef_f32_2d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[3]; int64_t st[3]; }} MemRef_f32_3d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[4]; int64_t st[4]; }} MemRef_f32_4d;

extern void _mlir_ciface_{layer_abi["func_name"]}({_proto(layer_abi)});
extern void _mlir_ciface_{norm_abi["func_name"]}({_proto(norm_abi)});

#define N_LAYERS {NUM_LAYERS}
#define HIDDEN {HIDDEN}
#define VOCAB {VOCAB}
#define EMBED_BYTES {EMBED_BYTES}ULL
#define NORM_BYTES {NORM_BYTES}ULL
#define LAYER_STRIDE {LAYER_STRIDE_BYTES}ULL
#define KV_POOL_ELEMS ({NUM_BLOCKS} * {BLOCK_SIZE} * {N_KV} * {HD})

// Notice: ZERO 60 MB g_layer_w unpack buffer! FP8 weights stream ZERO-COPY from mmap!
static float g_k_pools[N_LAYERS][KV_POOL_ELEMS] __attribute__((aligned(64)));
static float g_v_pools[N_LAYERS][KV_POOL_ELEMS] __attribute__((aligned(64)));
static float g_h0[HIDDEN] __attribute__((aligned(64)));
static float g_h1[HIDDEN] __attribute__((aligned(64)));
static float g_h_norm[HIDDEN] __attribute__((aligned(64)));
static float g_logits[VOCAB] __attribute__((aligned(64)));
static float g_cos_tbl[64 * {HD}] __attribute__((aligned(64)));
static float g_sin_tbl[64 * {HD}] __attribute__((aligned(64)));
static int8_t g_layer_ws[{layer_ws}] __attribute__((aligned(128)));
static int8_t g_norm_ws[{norm_ws}] __attribute__((aligned(128)));

static inline float bf16_to_f32(uint16_t b) {{
  union {{ uint32_t u; float f; }} v;
  v.u = ((uint32_t)b) << 16;
  return v.f;
}}

int aether_rv_main(void) {{
  uint32_t path_len = 0;
  rv_read_exact(0, &path_len, sizeof(uint32_t));
  char pack_path[512];
  if (path_len >= sizeof(pack_path)) return 2;
  rv_read_exact(0, pack_path, path_len);
  pack_path[path_len] = '\\0';

  uint64_t pack_bytes = 0;
  int32_t n_prompt = 0, max_new = 0;
  rv_read_exact(0, &pack_bytes, sizeof(uint64_t));
  rv_read_exact(0, &n_prompt, sizeof(int32_t));
  rv_read_exact(0, &max_new, sizeof(int32_t));

  int32_t prompt_ids[64], gen_ids[64];
  rv_read_exact(0, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
  rv_read_exact(0, g_cos_tbl, sizeof(g_cos_tbl));
  rv_read_exact(0, g_sin_tbl, sizeof(g_sin_tbl));

  int fd = rv_open_ro(pack_path);
  const uint8_t *pack = (const uint8_t *)rv_mmap_ro(fd, (size_t)pack_bytes);
  const uint16_t *embed_bf16 = (const uint16_t *)pack;
  float *final_norm_w = (float *)(pack + EMBED_BYTES);
  const uint8_t *layers_base = pack + EMBED_BYTES + NORM_BYTES;

  int32_t slot_map[1], ctx_len[1], cu_q[2] = {{0, 1}}, blk_tbl[{NUM_BLOCKS}];
  for (int b = 0; b < {NUM_BLOCKS}; ++b) blk_tbl[b] = b;

  MemRef_i32_1d d_slot = {{ slot_map, slot_map, 0, {{1}}, {{1}} }};
  MemRef_i32_2d d_blk  = {{ blk_tbl, blk_tbl, 0, {{1, {NUM_BLOCKS}}}, {{{NUM_BLOCKS}, 1}} }};
  MemRef_i32_1d d_ctx  = {{ ctx_len, ctx_len, 0, {{1}}, {{1}} }};
  MemRef_i32_1d d_cuq  = {{ cu_q, cu_q, 0, {{2}}, {{1}} }};
  MemRef_i8_1d  d_lws  = {{ g_layer_ws, g_layer_ws, 0, {{{layer_ws}}}, {{1}} }};
  MemRef_i8_1d  d_nws  = {{ g_norm_ws, g_norm_ws, 0, {{{norm_ws}}}, {{1}} }};
  MemRef_f32_1d d_fnw  = {{ final_norm_w, final_norm_w, 0, {{HIDDEN}}, {{1}} }};

  aether_rv_begin_model();

  int32_t cur_tok = prompt_ids[0];
  int32_t total_steps = n_prompt + max_new - 1;
  int32_t gen_idx = 0;

  for (int32_t step = 0; step < total_steps; ++step) {{
    if (step < n_prompt) cur_tok = prompt_ids[step];
    const uint16_t *erow = embed_bf16 + ((size_t)cur_tok * HIDDEN);
    for (int j = 0; j < HIDDEN; ++j) g_h0[j] = bf16_to_f32(erow[j]);

    slot_map[0] = step;
    ctx_len[0] = step + 1;
    float *cos_p = g_cos_tbl + ((size_t)step * {HD});
    float *sin_p = g_sin_tbl + ((size_t)step * {HD});
    MemRef_f32_3d d_cos = {{ cos_p, cos_p, 0, {{1, 1, {HD}}}, {{{HD}, {HD}, 1}} }};
    MemRef_f32_3d d_sin = {{ sin_p, sin_p, 0, {{1, 1, {HD}}}, {{{HD}, {HD}, 1}} }};

    float *in_ptr = g_h0, *out_ptr = g_h1;
    for (int li = 0; li < N_LAYERS; ++li) {{
      const uint8_t *lbase = layers_base + ((size_t)li * LAYER_STRIDE);
      MemRef_f32_2d d_x   = {{ in_ptr, in_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_2d d_out = {{ out_ptr, out_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_4d d_kp  = {{ g_k_pools[li], g_k_pools[li], 0, {{{NUM_BLOCKS}, {BLOCK_SIZE}, {N_KV}, {HD}}}, {{{BLOCK_SIZE}*{N_KV}*{HD}, {N_KV}*{HD}, {HD}, 1}} }};
      MemRef_f32_4d d_vp  = {{ g_v_pools[li], g_v_pools[li], 0, {{{NUM_BLOCKS}, {BLOCK_SIZE}, {N_KV}, {HD}}}, {{{BLOCK_SIZE}*{N_KV}*{HD}, {N_KV}*{HD}, {HD}, 1}} }};
{chr(10).join(w_desc_lines)}

      _mlir_ciface_{layer_abi["func_name"]}(
          &d_x, &d_cos, &d_sin, &d_kp, &d_vp, &d_slot, &d_blk, &d_ctx, &d_cuq,
          {", ".join(w_call_args)}, &d_out{layer_extra});

      float *tmp = in_ptr; in_ptr = out_ptr; out_ptr = tmp;
    }}

    if (step >= n_prompt - 1) {{
      MemRef_f32_2d d_in_n  = {{ in_ptr, in_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_2d d_out_n = {{ g_h_norm, g_h_norm, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      _mlir_ciface_{norm_abi["func_name"]}(&d_in_n, &d_fnw, &d_out_n{norm_extra});

      int32_t best_id = 0;
      float best_val = -1.0e30f;
      for (int32_t v = 0; v < VOCAB; ++v) {{
        const uint16_t *wrow = embed_bf16 + ((size_t)v * HIDDEN);
        float acc = 0.0f;
        for (int j = 0; j < HIDDEN; ++j) acc += g_h_norm[j] * bf16_to_f32(wrow[j]);
        g_logits[v] = acc;
        if (acc > best_val) {{ best_val = acc; best_id = v; }}
      }}
      gen_ids[gen_idx++] = best_id;
      cur_tok = best_id;
    }}
  }}

  aether_rv_end_model();

  rv_write_exact(1, gen_ids, (size_t)max_new * sizeof(int32_t));
  rv_write_exact(1, g_logits, sizeof(g_logits));
  rv_munmap((void *)pack, (size_t)pack_bytes);
  rv_close(fd);
  return 0;
}}
"""


def _run_pytorch_28l_fp8_golden(model_dir: Path, prompt_ids: list[int], max_new_tokens: int) -> tuple[list[int], np.ndarray]:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    cos_np, sin_np = _precompute_rope_tables(64)
    cos_t, sin_t = torch.from_numpy(cos_np), torch.from_numpy(sin_np)

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w

    def _rope(x: torch.Tensor, pos: int) -> torch.Tensor:
        c, s = cos_t[pos].view(1, 1, HD), sin_t[pos].view(1, 1, HD)
        return x * c + torch.cat([-x[..., HD // 2 :], x[..., : HD // 2]], dim=-1) * s

    def _deq(key_base: str) -> torch.Tensor:
        w = sd[key_base + ".weight"].float()
        sc = sd[key_base + ".weight_scale_inv"].float()
        return w * sc.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)

    embed_w = sd["model.embed_tokens.weight"].float()
    final_w = sd["model.norm.weight"].float()
    k_caches = [torch.zeros((64, N_KV, HD), dtype=torch.float32) for _ in range(NUM_LAYERS)]
    v_caches = [torch.zeros((64, N_KV, HD), dtype=torch.float32) for _ in range(NUM_LAYERS)]

    gen_ids: list[int] = []
    last_logits = None
    cur_tok = prompt_ids[0]
    total_steps = len(prompt_ids) + max_new_tokens - 1

    with torch.no_grad():
        for step in range(total_steps):
            if step < len(prompt_ids):
                cur_tok = prompt_ids[step]
            h = embed_w[cur_tok : cur_tok + 1]
            for li in range(NUM_LAYERS):
                pfx = f"model.layers.{li}."
                h1 = _rms(h, sd[pfx + "input_layernorm.weight"].float())
                q = F.linear(h1, _deq(pfx + "self_attn.q_proj")).view(1, N_Q, HD)
                k = F.linear(h1, _deq(pfx + "self_attn.k_proj")).view(1, N_KV, HD)
                v = F.linear(h1, _deq(pfx + "self_attn.v_proj")).view(1, N_KV, HD)
                q = _rope(_rms(q, sd[pfx + "self_attn.q_norm.weight"].float()), step)
                k = _rope(_rms(k, sd[pfx + "self_attn.k_norm.weight"].float()), step)
                k_caches[li][step], v_caches[li][step] = k[0], v[0]

                k_ctx = k_caches[li][: step + 1].repeat_interleave(N_Q // N_KV, dim=1)
                v_ctx = v_caches[li][: step + 1].repeat_interleave(N_Q // N_KV, dim=1)
                probs = torch.softmax(torch.einsum("qhd,khd->hqk", q, k_ctx) * (1.0 / math.sqrt(float(HD))), dim=-1)
                attn = torch.einsum("hqk,khd->qhd", probs, v_ctx).reshape(1, N_Q * HD)
                h_mid = h + F.linear(attn, _deq(pfx + "self_attn.o_proj"))

                h2 = _rms(h_mid, sd[pfx + "post_attention_layernorm.weight"].float())
                gate = F.silu(F.linear(h2, _deq(pfx + "mlp.gate_proj")))
                up = F.linear(h2, _deq(pfx + "mlp.up_proj"))
                h = h_mid + F.linear(gate * up, _deq(pfx + "mlp.down_proj"))

            if step >= len(prompt_ids) - 1:
                logits = F.linear(_rms(h, final_w), embed_w)[0]
                next_tok = int(torch.argmax(logits).item())
                gen_ids.append(next_tok)
                cur_tok = next_tok
                last_logits = logits.numpy()
    return gen_ids, last_logits


def run_qwen3_28l_fp8_riscv_generate(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen3-0.6B-FP8",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 4,
    *,
    arch: str = "rv64gcv",
    vlen_bits: int = 256,
    outline_ukernel: bool = True,
    num_threads: int = 1,
) -> dict:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompt_ids = list(tok.encode(prompt).ids)

    pack_path = Path("/tmp/aether_qwen3_0_6b_fp8_pack.bin")
    pack_bytes = _pack_qwen3_fp8_weights(root, pack_path)

    with tempfile.TemporaryDirectory(prefix="aether_qwen3_28l_fp8_rv_") as td:
        wd = Path(td)
        layer_bc, norm_bc = _build_qwen3_fp8_layer_and_norm_bcs(wd)

        layer_abi = compile_aetherbc_to_riscv(
            layer_bc,
            wd / f"layer_{arch}",
            arch=arch,
            vlen_bits=vlen_bits,
            fuse=True,
            fuse_dequant_matmul=True,
            target_profile="rv64gcv-v256",
            static_plan=True,
            outline_ukernel=outline_ukernel,
        )
        norm_abi = compile_aetherbc_to_riscv(
            norm_bc,
            wd / f"norm_{arch}",
            arch=arch,
            vlen_bits=vlen_bits,
            fuse=True,
            target_profile="rv64gcv-v256",
            static_plan=True,
        )

        driver_c = wd / "qwen3_28l_fp8_driver.c"
        driver_c.write_text(_emit_fp8_driver_c(layer_abi, norm_abi), encoding="utf-8")
        elf_path = wd / f"qwen3_28l_fp8_generate.{arch}.elf"
        clang_bin = _find_tool("clang-19")
        rt_c = REPO_ROOT / "src" / "backends" / "riscv" / "runtime" / "riscv_freestanding_rt.c"
        uk_c = REPO_ROOT / "src" / "backends" / "riscv" / "runtime" / "rvv_microkernel.c"
        link_cmd = [
            clang_bin,
            "--target=riscv64-unknown-linux-gnu",
            f"-march={arch}",
            "-mabi=lp64d",
            "-O3",
            "-ffreestanding",
            "-nostdlib",
            "-static",
            "-fuse-ld=lld-19",
            str(Path(layer_abi["elf_path"]).with_suffix(".o")),
            str(Path(norm_abi["elf_path"]).with_suffix(".o")),
            str(driver_c),
            str(rt_c),
            *([str(uk_c)] if outline_ukernel else []),
            "-o",
            str(elf_path),
        ]
        subprocess.run(link_cmd, check=True)
        elf_kb = elf_path.stat().st_size / 1024.0

        cos_tbl, sin_tbl = _precompute_rope_tables(64)
        pack_b = str(pack_path).encode("utf-8")
        stdin_payload = (
            struct.pack("<I", len(pack_b))
            + pack_b
            + struct.pack("<Qii", pack_bytes, len(prompt_ids), max_new_tokens)
            + np.array(prompt_ids, dtype=np.int32).tobytes()
            + cos_tbl.tobytes()
            + sin_tbl.tobytes()
        )

        qemu_cmd = [_find_qemu_riscv64()]
        if arch == "rv64gcv":
            qemu_cmd.extend(["-cpu", f"rv64,v=true,vlen={vlen_bits}"])
        qemu_cmd.append(str(elf_path))

        run_env = os.environ.copy()
        run_env["AETHER_RV_THREADS"] = str(int(num_threads))

        t_rv0 = time.perf_counter()
        proc = subprocess.run(qemu_cmd, input=stdin_payload, capture_output=True, check=True, env=run_env)
        rv_s = time.perf_counter() - t_rv0

    gen_bytes = max_new_tokens * 4
    rv_gen_ids = np.frombuffer(proc.stdout[:gen_bytes], dtype=np.int32).tolist()
    rv_logits = np.frombuffer(proc.stdout[gen_bytes : gen_bytes + VOCAB * 4], dtype=np.float32).copy()
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    m_alloc = re.search(r"model_alloc_count=(\d+)", stderr_txt)
    model_allocs = int(m_alloc.group(1)) if m_alloc else -1

    pt_gen_ids, pt_logits = _run_pytorch_28l_fp8_golden(root, prompt_ids, max_new_tokens)
    a64, b64 = rv_logits.astype(np.float64), pt_logits.astype(np.float64)
    cos_sim = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    max_diff = float(np.max(np.abs(a64 - b64)))
    rv_text = tok.decode(prompt_ids + rv_gen_ids)
    pt_text = tok.decode(prompt_ids + pt_gen_ids)

    print(
        f"[Full 28-Layer Real Qwen3-0.6B-FP8 (E4M3FN Zero-Mat) LIVE on QEMU 8.2.2 {arch.upper()} VLEN={vlen_bits if arch=='rv64gcv' else 0} ({num_threads}T)]\n"
        f"  Weight Pack      : {pack_bytes/1e6:.1f} MB total (all 28 FP8 layers={NUM_LAYERS*LAYER_STRIDE_BYTES/1e6:.1f} MB vs 880 MB BF16, -50%!)\n"
        f"  ELF & Telemetry  : {elf_kb:.1f} KB ELF, layer .bss ws={layer_abi['workspace_bytes']/1024:.1f} KB, dyn_allocs={layer_abi['remaining_dynamic_allocs']}, model_allocs={model_allocs}\n"
        f"  UKernel & RVV 1.0: outlined_fp8_calls={layer_abi['outlined_fp8_ukernel_calls']}/layer ({layer_abi['outlined_fp8_ukernel_calls']*NUM_LAYERS}/token), RVV insns={layer_abi['rvv_vector_insn_count']}\n"
        f"  RISC-V FP8 Output: {rv_text!r} (gen_ids={rv_gen_ids}, qemu={rv_s:.2f}s)\n"
        f"  PyTorch FP8 Gold : {pt_text!r} (gen_ids={pt_gen_ids})\n"
        f"  Logits Parity    : CosSim={cos_sim:.6f}, MaxAbsDiff={max_diff:.2e} (151,936 vocab) | ExactTokenMatch={rv_gen_ids == pt_gen_ids}"
    )

    assert model_allocs == 0 and layer_abi["remaining_dynamic_allocs"] == 0
    if outline_ukernel:
        assert layer_abi["outlined_fp8_ukernel_calls"] == 7
    assert rv_gen_ids == pt_gen_ids, f"FP8 Token mismatch: {rv_gen_ids} vs {pt_gen_ids}"
    assert cos_sim > 0.999999
    return {
        "arch": arch,
        "vlen_bits": vlen_bits if arch == "rv64gcv" else 0,
        "num_threads": num_threads,
        "pack_mb": pack_bytes / 1e6,
        "layers_mb": NUM_LAYERS * LAYER_STRIDE_BYTES / 1e6,
        "elf_kb": elf_kb,
        "layer_ws_kb": layer_abi["workspace_bytes"] / 1024.0,
        "outlined_fp8_calls": layer_abi["outlined_fp8_ukernel_calls"],
        "rvv_insns": layer_abi["rvv_vector_insn_count"],
        "model_allocs": model_allocs,
        "rv_gen_ids": rv_gen_ids,
        "pt_gen_ids": pt_gen_ids,
        "rv_text": rv_text,
        "cos_sim": cos_sim,
        "max_diff": max_diff,
        "qemu_s": rv_s,
    }


if __name__ == "__main__":
    run_qwen3_28l_fp8_riscv_generate()
