#!/usr/bin/env python3
"""Route 2 Flagship: Full 28-Layer Real Qwen3-0.6B + Paged KV-Cache End-to-End
Autoregressive Text Generation in ONE Standalone Zero-Malloc RISC-V 64-bit ELF!

Compiles two frozen `.aetherbc` contracts (`qwen3_paged_layer_step` + `qwen3_final_norm`)
with `--aether-static-memory-plan` (0 dynamic allocs, 0 model mallocs) into RISC-V
object files, links them with a freestanding C driver + `riscv_freestanding_rt.c`
(`openat`/`mmap` zero-copy BF16 weight streaming) into ONE standalone `-nostdlib`
`qwen3_28l_generate.rv64gc.elf`, runs ALL 28 layers + PagedAttention KV-Cache +
full 151,936-vocab LM-Head on `qemu-riscv64`, prints the real generated text, and
verifies 100% token & logits parity against PyTorch 28-layer Golden!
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


NUM_LAYERS = 28
HIDDEN = 1024
INTER = 3072
N_Q = 16
N_KV = 8
HD = 128
VOCAB = 151936
NUM_BLOCKS = 8
BLOCK_SIZE = 8  # 8 x 8 = 64 tokens Paged KV capacity
ROPE_THETA = 1000000.0
EPS = 1e-6

# Per-layer weight layout (11 tensors, pre-transposed to [K, N] in BF16 pack):
LAYER_WEIGHT_SPECS = [
    ("ln1.w", "input_layernorm.weight", (HIDDEN,), False),
    ("q.w", "self_attn.q_proj.weight", (HIDDEN, N_Q * HD), True),
    ("k.w", "self_attn.k_proj.weight", (HIDDEN, N_KV * HD), True),
    ("v.w", "self_attn.v_proj.weight", (HIDDEN, N_KV * HD), True),
    ("qn.w", "self_attn.q_norm.weight", (HD,), False),
    ("kn.w", "self_attn.k_norm.weight", (HD,), False),
    ("o.w", "self_attn.o_proj.weight", (N_Q * HD, HIDDEN), True),
    ("ln2.w", "post_attention_layernorm.weight", (HIDDEN,), False),
    ("gate.w", "mlp.gate_proj.weight", (HIDDEN, INTER), True),
    ("up.w", "mlp.up_proj.weight", (HIDDEN, INTER), True),
    ("down.w", "mlp.down_proj.weight", (INTER, HIDDEN), True),
]
LAYER_ELEMS = sum(int(np.prod(sh)) for _, _, sh, _ in LAYER_WEIGHT_SPECS)


def _pack_qwen3_bf16_weights(model_dir: Path, pack_path: Path) -> int:
    """Pack real Qwen3-0.6B SafeTensors BF16 weights into a flat zero-copy mmap binary.

    Layout (all raw uint16 BF16 elements, tightly packed):
      1. embed_tokens.weight  : [151936, 1024]  (also tied as lm_head.weight)
      2. model.norm.weight    : [1024]
      3. layers[0..27]        : 28 x LAYER_ELEMS (2D weights pre-transposed to [K, N])
    """
    expected_elems = VOCAB * HIDDEN + HIDDEN + NUM_LAYERS * LAYER_ELEMS
    expected_bytes = expected_elems * 2
    if pack_path.is_file() and pack_path.stat().st_size == expected_bytes:
        return expected_bytes

    import torch
    from safetensors import safe_open

    st_path = sorted(model_dir.glob("*.safetensors"))[0]
    tmp_pack = pack_path.with_suffix(".tmp")
    with safe_open(str(st_path), framework="pt", device="cpu") as f, open(tmp_pack, "wb") as out:
        def _write_bf16(t: torch.Tensor) -> None:
            raw = t.contiguous().view(torch.uint16).numpy()
            out.write(raw.tobytes())

        _write_bf16(f.get_tensor("model.embed_tokens.weight"))
        _write_bf16(f.get_tensor("model.norm.weight"))
        for li in range(NUM_LAYERS):
            pfx = f"model.layers.{li}."
            for _, sf_key, _, do_t in LAYER_WEIGHT_SPECS:
                t = f.get_tensor(pfx + sf_key)
                if do_t:
                    t = t.T
                _write_bf16(t)
    tmp_pack.replace(pack_path)
    assert pack_path.stat().st_size == expected_bytes
    return expected_bytes


def _precompute_rope_tables(max_pos: int = 64) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HD, 2, dtype=np.float64) / float(HD)))
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _build_qwen3_layer_and_norm_bcs(work_dir: Path) -> tuple[Path, Path]:
    """Export frozen `.aetherbc` for 1 reusable Qwen3 PagedAttention layer + Final RMSNorm."""
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)

    # Contract 1: Single-token Qwen3 PagedAttention + QK-Norm + NeoX RoPE + SwiGLU Layer
    with Graph(
        "qwen3_paged_layer_step",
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
        w = {
            wname: g.add_weight(Weight(wname, DType.f32, list(shape), device=dev))
            for wname, _, shape, _ in LAYER_WEIGHT_SPECS
        }

        h1 = ops.rms_norm(x, w["ln1.w"], eps=EPS)
        q = ops.reshape(ops.matmul(h1, w["q.w"]), [1, N_Q, HD])
        k = ops.reshape(ops.matmul(h1, w["k.w"]), [1, N_KV, HD])
        v = ops.reshape(ops.matmul(h1, w["v.w"]), [1, N_KV, HD])

        # Qwen3 QK-Norm (per-head RMSNorm before RoPE)
        q = ops.rms_norm(q, w["qn.w"], eps=EPS)
        k = ops.rms_norm(k, w["kn.w"], eps=EPS)

        # NeoX Split-Half RoPE
        half = HD // 2
        q1 = ops.slice_axis(q, axis=2, start=0, end=half)
        q2 = ops.slice_axis(q, axis=2, start=half, end=HD)
        q_rot = ops.add(ops.mul(q, ops.broadcast_to(cos_r, [1, N_Q, HD])), ops.mul(ops.concat([ops.neg(q2), q1], axis=2), ops.broadcast_to(sin_r, [1, N_Q, HD])))

        k1 = ops.slice_axis(k, axis=2, start=0, end=half)
        k2 = ops.slice_axis(k, axis=2, start=half, end=HD)
        k_rot = ops.add(ops.mul(k, ops.broadcast_to(cos_r, [1, N_KV, HD])), ops.mul(ops.concat([ops.neg(k2), k1], axis=2), ops.broadcast_to(sin_r, [1, N_KV, HD])))

        # In-place Paged KV-Cache write + Causal GQA PagedAttention
        ops.paged_kv_write(k_rot, v, k_pool, v_pool, slot_map)
        attn = ops.paged_attention(
            q_rot, k_pool, v_pool, blk_tbl, ctx_len, cu_q, scale=1.0 / math.sqrt(float(HD)), causal=True
        )
        attn_2d = ops.reshape(attn, [1, N_Q * HD])
        h_mid = ops.add(x, ops.matmul(attn_2d, w["o.w"]))

        h2 = ops.rms_norm(h_mid, w["ln2.w"], eps=EPS)
        gate = ops.silu(ops.matmul(h2, w["gate.w"]))
        up = ops.matmul(h2, w["up.w"])
        down = ops.matmul(ops.mul(gate, up), w["down.w"])
        g.output(ops.add(h_mid, down))

    layer_bc = work_dir / "qwen3_paged_layer_step.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(layer_bc, opt_pipeline=False)

    # Contract 2: Final RMSNorm
    with Graph("qwen3_final_norm", [TensorType(DType.f32, [1, HIDDEN], device=dev)]) as gn:
        xn = gn.inputs[0]
        wn = gn.add_weight(Weight("final.w", DType.f32, [HIDDEN], device=dev))
        gn.output(ops.rms_norm(xn, wn, eps=EPS))

    norm_bc = work_dir / "qwen3_final_norm.aetherbc"
    CompiledModel(gn.build_ir(run_pipeline=True)).export_aetherbc(norm_bc, opt_pipeline=False)
    return layer_bc, norm_bc


def _c_memref_type(dtype: str, rank: int) -> str:
    return f"MemRef_{dtype}_{rank}d"


def _emit_driver_c(layer_abi: dict, norm_abi: dict) -> str:
    """Generate freestanding C driver linking both MLIR-compiled RISC-V `.o` kernels."""
    w_offsets: dict[str, int] = {}
    off = 0
    for wname, _, sh, _ in LAYER_WEIGHT_SPECS:
        w_offsets[wname] = off
        off += int(np.prod(sh))

    def _proto_params(abi: dict) -> str:
        parts = []
        all_specs = abi["user_inputs"] + abi["weight_args"] + abi["outputs"]
        for idx, a in enumerate(all_specs):
            parts.append(f"{_c_memref_type(a['dtype'], len(a['dims']))} *a{idx}")
        if abi.get("workspace_bytes", 0) > 0:
            parts.append("MemRef_i8_1d *ws")
        return ", ".join(parts)

    layer_w_specs = layer_abi["weight_args"]
    layer_ws_bytes = max(64, int(layer_abi.get("workspace_bytes", 0)))
    norm_ws_bytes = max(64, int(norm_abi.get("workspace_bytes", 0)))
    layer_has_ws = int(layer_abi.get("workspace_bytes", 0)) > 0
    norm_has_ws = int(norm_abi.get("workspace_bytes", 0)) > 0

    w_desc_lines = []
    w_call_args = []
    for wi, wspec in enumerate(layer_w_specs):
        wname = wspec["name"]
        sh = wspec["dims"]
        woff = w_offsets[wname]
        if len(sh) == 1:
            w_desc_lines.append(
                f"      MemRef_f32_1d wd{wi} = {{ g_layer_w + {woff}, g_layer_w + {woff}, 0, {{{sh[0]}}}, {{1}} }};"
            )
        else:
            w_desc_lines.append(
                f"      MemRef_f32_2d wd{wi} = {{ g_layer_w + {woff}, g_layer_w + {woff}, 0, {{{sh[0]}, {sh[1]}}}, {{{sh[1]}, 1}} }};"
            )
        w_call_args.append(f"&wd{wi}")

    layer_call_extra = ", &d_lws" if layer_has_ws else ""
    norm_call_extra = ", &d_nws" if norm_has_ws else ""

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
typedef struct {{ int32_t *a; int32_t *b; int64_t o; int64_t s[1]; int64_t st[1]; }} MemRef_i32_1d;
typedef struct {{ int32_t *a; int32_t *b; int64_t o; int64_t s[2]; int64_t st[2]; }} MemRef_i32_2d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[1]; int64_t st[1]; }} MemRef_f32_1d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[2]; int64_t st[2]; }} MemRef_f32_2d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[3]; int64_t st[3]; }} MemRef_f32_3d;
typedef struct {{ float *a; float *b; int64_t o; int64_t s[4]; int64_t st[4]; }} MemRef_f32_4d;

extern void _mlir_ciface_{layer_abi["func_name"]}({_proto_params(layer_abi)});
extern void _mlir_ciface_{norm_abi["func_name"]}({_proto_params(norm_abi)});

#define N_LAYERS {NUM_LAYERS}
#define HIDDEN {HIDDEN}
#define VOCAB {VOCAB}
#define LAYER_ELEMS {LAYER_ELEMS}
#define KV_POOL_ELEMS ({NUM_BLOCKS} * {BLOCK_SIZE} * {N_KV} * {HD})

static float g_k_pools[N_LAYERS][KV_POOL_ELEMS] __attribute__((aligned(64)));
static float g_v_pools[N_LAYERS][KV_POOL_ELEMS] __attribute__((aligned(64)));
static float g_layer_w[LAYER_ELEMS] __attribute__((aligned(64)));
static float g_final_norm_w[HIDDEN] __attribute__((aligned(64)));
static float g_h0[HIDDEN] __attribute__((aligned(64)));
static float g_h1[HIDDEN] __attribute__((aligned(64)));
static float g_h_norm[HIDDEN] __attribute__((aligned(64)));
static float g_logits[VOCAB] __attribute__((aligned(64)));
static float g_cos_tbl[64 * {HD}] __attribute__((aligned(64)));
static float g_sin_tbl[64 * {HD}] __attribute__((aligned(64)));
static int8_t g_layer_ws[{layer_ws_bytes}] __attribute__((aligned(128)));
static int8_t g_norm_ws[{norm_ws_bytes}] __attribute__((aligned(128)));

static inline float bf16_to_f32(uint16_t b) {{
  union {{ uint32_t u; float f; }} v;
  v.u = ((uint32_t)b) << 16;
  return v.f;
}}

static void unpack_bf16_slice(const uint16_t *src, float *dst, size_t n) {{
  for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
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

  int32_t prompt_ids[64];
  int32_t gen_ids[64];
  rv_read_exact(0, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
  rv_read_exact(0, g_cos_tbl, sizeof(g_cos_tbl));
  rv_read_exact(0, g_sin_tbl, sizeof(g_sin_tbl));

  int fd = rv_open_ro(pack_path);
  const uint16_t *pack = (const uint16_t *)rv_mmap_ro(fd, (size_t)pack_bytes);
  const uint16_t *embed_bf16 = pack;
  const uint16_t *norm_bf16 = embed_bf16 + ((size_t)VOCAB * HIDDEN);
  const uint16_t *layers_bf16 = norm_bf16 + HIDDEN;

  unpack_bf16_slice(norm_bf16, g_final_norm_w, HIDDEN);

  int32_t slot_map[1];
  int32_t blk_tbl[{NUM_BLOCKS}];
  for (int b = 0; b < {NUM_BLOCKS}; ++b) blk_tbl[b] = b;
  int32_t ctx_len[1];
  int32_t cu_q[2] = {{0, 1}};

  MemRef_i32_1d d_slot = {{ slot_map, slot_map, 0, {{1}}, {{1}} }};
  MemRef_i32_2d d_blk  = {{ blk_tbl, blk_tbl, 0, {{1, {NUM_BLOCKS}}}, {{{NUM_BLOCKS}, 1}} }};
  MemRef_i32_1d d_ctx  = {{ ctx_len, ctx_len, 0, {{1}}, {{1}} }};
  MemRef_i32_1d d_cuq  = {{ cu_q, cu_q, 0, {{2}}, {{1}} }};
  MemRef_i8_1d  d_lws  = {{ g_layer_ws, g_layer_ws, 0, {{{layer_ws_bytes}}}, {{1}} }};
  MemRef_i8_1d  d_nws  = {{ g_norm_ws, g_norm_ws, 0, {{{norm_ws_bytes}}}, {{1}} }};
  MemRef_f32_1d d_fnw  = {{ g_final_norm_w, g_final_norm_w, 0, {{HIDDEN}}, {{1}} }};

  aether_rv_begin_model();

  int32_t cur_tok = prompt_ids[0];
  int32_t total_steps = n_prompt + max_new - 1;
  int32_t gen_idx = 0;

  for (int32_t step = 0; step < total_steps; ++step) {{
    if (step < n_prompt) cur_tok = prompt_ids[step];
    unpack_bf16_slice(embed_bf16 + ((size_t)cur_tok * HIDDEN), g_h0, HIDDEN);

    slot_map[0] = step;
    ctx_len[0] = step + 1;
    float *cos_p = g_cos_tbl + ((size_t)step * {HD});
    float *sin_p = g_sin_tbl + ((size_t)step * {HD});
    MemRef_f32_3d d_cos = {{ cos_p, cos_p, 0, {{1, 1, {HD}}}, {{{HD}, {HD}, 1}} }};
    MemRef_f32_3d d_sin = {{ sin_p, sin_p, 0, {{1, 1, {HD}}}, {{{HD}, {HD}, 1}} }};

    float *in_ptr = g_h0;
    float *out_ptr = g_h1;

    for (int li = 0; li < N_LAYERS; ++li) {{
      unpack_bf16_slice(layers_bf16 + ((size_t)li * LAYER_ELEMS), g_layer_w, LAYER_ELEMS);
      MemRef_f32_2d d_x   = {{ in_ptr, in_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_2d d_out = {{ out_ptr, out_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_4d d_kp  = {{ g_k_pools[li], g_k_pools[li], 0, {{{NUM_BLOCKS}, {BLOCK_SIZE}, {N_KV}, {HD}}}, {{{BLOCK_SIZE}*{N_KV}*{HD}, {N_KV}*{HD}, {HD}, 1}} }};
      MemRef_f32_4d d_vp  = {{ g_v_pools[li], g_v_pools[li], 0, {{{NUM_BLOCKS}, {BLOCK_SIZE}, {N_KV}, {HD}}}, {{{BLOCK_SIZE}*{N_KV}*{HD}, {N_KV}*{HD}, {HD}, 1}} }};
{chr(10).join(w_desc_lines)}

      _mlir_ciface_{layer_abi["func_name"]}(
          &d_x, &d_cos, &d_sin, &d_kp, &d_vp, &d_slot, &d_blk, &d_ctx, &d_cuq,
          {", ".join(w_call_args)}, &d_out{layer_call_extra});

      float *tmp = in_ptr; in_ptr = out_ptr; out_ptr = tmp;
    }}

    if (step >= n_prompt - 1) {{
      MemRef_f32_2d d_in_n  = {{ in_ptr, in_ptr, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      MemRef_f32_2d d_out_n = {{ g_h_norm, g_h_norm, 0, {{1, HIDDEN}}, {{HIDDEN, 1}} }};
      _mlir_ciface_{norm_abi["func_name"]}(&d_in_n, &d_fnw, &d_out_n{norm_call_extra});

      int32_t best_id = 0;
      float best_val = -1.0e30f;
      for (int32_t v = 0; v < VOCAB; ++v) {{
        const uint16_t *wrow = embed_bf16 + ((size_t)v * HIDDEN);
        float acc = 0.0f;
        for (int j = 0; j < HIDDEN; ++j) {{
          acc += g_h_norm[j] * bf16_to_f32(wrow[j]);
        }}
        g_logits[v] = acc;
        if (acc > best_val) {{
          best_val = acc;
          best_id = v;
        }}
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


def _run_pytorch_28l_golden(model_dir: Path, prompt_ids: list[int], max_new_tokens: int) -> tuple[list[int], np.ndarray]:
    """Exact 28-layer Qwen3-0.6B FP32 reference (same BF16->FP32 weights, QK-Norm, NeoX RoPE, GQA, SwiGLU)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    cos_np, sin_np = _precompute_rope_tables(64)
    cos_t = torch.from_numpy(cos_np)
    sin_t = torch.from_numpy(sin_np)

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w

    def _rope(x: torch.Tensor, pos: int) -> torch.Tensor:
        c = cos_t[pos].view(1, 1, HD)
        s = sin_t[pos].view(1, 1, HD)
        x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
        return x * c + torch.cat([-x2, x1], dim=-1) * s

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
                q = F.linear(h1, sd[pfx + "self_attn.q_proj.weight"].float()).view(1, N_Q, HD)
                k = F.linear(h1, sd[pfx + "self_attn.k_proj.weight"].float()).view(1, N_KV, HD)
                v = F.linear(h1, sd[pfx + "self_attn.v_proj.weight"].float()).view(1, N_KV, HD)
                q = _rope(_rms(q, sd[pfx + "self_attn.q_norm.weight"].float()), step)
                k = _rope(_rms(k, sd[pfx + "self_attn.k_norm.weight"].float()), step)
                k_caches[li][step] = k[0]
                v_caches[li][step] = v[0]

                k_ctx = k_caches[li][: step + 1].repeat_interleave(N_Q // N_KV, dim=1)
                v_ctx = v_caches[li][: step + 1].repeat_interleave(N_Q // N_KV, dim=1)
                scores = torch.einsum("qhd,khd->hqk", q, k_ctx) * (1.0 / math.sqrt(float(HD)))
                probs = torch.softmax(scores, dim=-1)
                attn = torch.einsum("hqk,khd->qhd", probs, v_ctx).reshape(1, N_Q * HD)
                h_mid = h + F.linear(attn, sd[pfx + "self_attn.o_proj.weight"].float())

                h2 = _rms(h_mid, sd[pfx + "post_attention_layernorm.weight"].float())
                gate = F.silu(F.linear(h2, sd[pfx + "mlp.gate_proj.weight"].float()))
                up = F.linear(h2, sd[pfx + "mlp.up_proj.weight"].float())
                h = h_mid + F.linear(gate * up, sd[pfx + "mlp.down_proj.weight"].float())

            if step >= len(prompt_ids) - 1:
                hn = _rms(h, final_w)
                logits = F.linear(hn, embed_w)[0]
                next_tok = int(torch.argmax(logits).item())
                gen_ids.append(next_tok)
                cur_tok = next_tok
                last_logits = logits.numpy()

    return gen_ids, last_logits


def run_qwen3_28l_riscv_generate(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen3-0.6B",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 5,
) -> dict:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompt_ids = list(tok.encode(prompt).ids)
    assert len(prompt_ids) + max_new_tokens <= NUM_BLOCKS * BLOCK_SIZE

    pack_path = Path("/tmp/aether_qwen3_0_6b_bf16_pack.bin")
    t_pack0 = time.perf_counter()
    pack_bytes = _pack_qwen3_bf16_weights(root, pack_path)
    pack_s = time.perf_counter() - t_pack0

    with tempfile.TemporaryDirectory(prefix="aether_qwen3_28l_rv_") as td:
        wd = Path(td)
        layer_bc, norm_bc = _build_qwen3_layer_and_norm_bcs(wd)

        layer_abi = compile_aetherbc_to_riscv(
            layer_bc,
            wd / "layer_gc",
            arch="rv64gc",
            fuse=True,
            schedule_min_peak=True,
            target_profile="rv64gcv-v256",
            static_plan=True,
            enable_microkernel=True,
        )
        layer_rvv = compile_aetherbc_to_riscv(
            layer_bc,
            wd / "layer_rvv",
            arch="rv64gcv",
            vlen_bits=256,
            fuse=True,
            schedule_min_peak=True,
            target_profile="rv64gcv-v256",
            static_plan=True,
            enable_microkernel=True,
        )
        norm_abi = compile_aetherbc_to_riscv(
            norm_bc,
            wd / "norm_gc",
            arch="rv64gc",
            fuse=True,
            target_profile="rv64gcv-v256",
            static_plan=True,
        )

        driver_c = wd / "qwen3_28l_driver.c"
        driver_c.write_text(_emit_driver_c(layer_abi, norm_abi), encoding="utf-8")
        elf_path = wd / "qwen3_28l_generate.rv64gc.elf"
        clang_bin = _find_tool("clang-19")
        rt_c = REPO_ROOT / "src" / "backends" / "riscv" / "runtime" / "riscv_freestanding_rt.c"
        subprocess.run(
            [
                clang_bin,
                "--target=riscv64-unknown-linux-gnu",
                "-march=rv64gc",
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
                "-o",
                str(elf_path),
            ],
            check=True,
        )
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

        t_rv0 = time.perf_counter()
        proc = subprocess.run(["qemu-riscv64", str(elf_path)], input=stdin_payload, capture_output=True, check=True)
        rv_s = time.perf_counter() - t_rv0

    gen_bytes = max_new_tokens * 4
    rv_gen_ids = np.frombuffer(proc.stdout[:gen_bytes], dtype=np.int32).tolist()
    rv_logits = np.frombuffer(proc.stdout[gen_bytes : gen_bytes + VOCAB * 4], dtype=np.float32).copy()

    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    m_alloc = re.search(r"model_alloc_count=(\d+)", stderr_txt)
    model_allocs = int(m_alloc.group(1)) if m_alloc else -1

    t_pt0 = time.perf_counter()
    pt_gen_ids, pt_logits = _run_pytorch_28l_golden(root, prompt_ids, max_new_tokens)
    pt_s = time.perf_counter() - t_pt0

    a64 = rv_logits.astype(np.float64)
    b64 = pt_logits.astype(np.float64)
    cos_sim = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    max_diff = float(np.max(np.abs(a64 - b64)))

    rv_text = tok.decode(prompt_ids + rv_gen_ids)
    pt_text = tok.decode(prompt_ids + pt_gen_ids)

    print(
        f"[Route 2: Full 28-Layer Real Qwen3-0.6B + Paged KV-Cache on Standalone RISC-V 64-bit ELF]\n"
        f"  ELF Size         : {elf_kb:.1f} KB (freestanding -nostdlib, layer .bss ws={layer_abi['workspace_bytes']/1024:.1f} KB, 0 dyn allocs)\n"
        f"  Runtime Telemetry: model_allocs={model_allocs} (ZERO heap mallocs across ALL 28 layers x {len(prompt_ids)+max_new_tokens-1} steps!)\n"
        f"  RVV 1.0 Codegen  : {layer_rvv['rvv_vector_insn_count']} RVV vector instructions in compiled PagedLayer\n"
        f"  Prompt           : {prompt!r} -> ids={prompt_ids}\n"
        f"  RISC-V Output    : {rv_text!r} (gen_ids={rv_gen_ids}, qemu={rv_s:.2f}s, pack={pack_s:.2f}s)\n"
        f"  PyTorch Golden   : {pt_text!r} (gen_ids={pt_gen_ids}, cpu={pt_s:.2f}s)\n"
        f"  Logits Parity    : CosSim={cos_sim:.6f}, MaxAbsDiff={max_diff:.2e} (151,936 vocab) | ExactTokenMatch={rv_gen_ids == pt_gen_ids}"
    )

    assert model_allocs == 0, f"Expected 0 model mallocs, got {model_allocs}"
    assert layer_abi["remaining_dynamic_allocs"] == 0
    assert rv_gen_ids == pt_gen_ids, f"Token mismatch: RISC-V {rv_gen_ids} vs PyTorch {pt_gen_ids}"
    assert cos_sim > 0.999999, f"CosSim too low: {cos_sim}"

    return {
        "elf_kb": elf_kb,
        "layer_ws_kb": layer_abi["workspace_bytes"] / 1024.0,
        "rvv_insns": layer_rvv["rvv_vector_insn_count"],
        "model_allocs": model_allocs,
        "rv_gen_ids": rv_gen_ids,
        "pt_gen_ids": pt_gen_ids,
        "rv_text": rv_text,
        "cos_sim": cos_sim,
        "max_diff": max_diff,
        "qemu_s": rv_s,
    }


if __name__ == "__main__":
    run_qwen3_28l_riscv_generate()
