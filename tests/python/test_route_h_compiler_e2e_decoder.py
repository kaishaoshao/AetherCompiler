"""Route H End-to-End Compiler-Compiled Multi-Layer LLM Decoder Tests.

Verifies that genuine multi-layer Transformer Decoders (RMSNorm + Q/K/V +
PagedKVWrite + GQA PagedAttention + O-Proj + Residual + RMSNorm + Gate/Up +
SwiGLU + Down + Residual) in BOTH FP32 and FP8 E4M3FN Block-128 compile
100% through the real MLIR pipeline (.aetherbc -> .mid.mlir -> .cuda.mlir /
.x86.ll -> AOT .so & standalone ELF) with:
  1. `cuda_full_graph == True` and `cuda_remaining_cpu_ops == 0` for BOTH
     batched (`B=2, T=4`) AND single-token decode (`B=1, T=1`, guarding against
     `--canonicalize` 1-iteration `scf.for` folding!).
  2. Automatic MLIR outlining of `paged_kv_write`, `paged_attention`,
     `fp8_zero_init` -> `@aether_cuda_fp8_e4m3_gemm_b128_zero`, horizontal
     `Gate+Up+SwiGLU`, and `Add+RMSNorm`.
  3. Unlimited-arity `aether_entry_packed` ABI exported in both x86 and CUDA
     shared libraries, plus standalone zero-Python ELF linking.
  4. Real pure-C99 `libaether_rt.a` (`aether_session_run`) execution on x86_cpu.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_LLVM19 = (
    shutil.which("clang-19") is not None
    or Path("/usr/lib/llvm-19/bin/clang-19").exists()
)
HAS_AETHER_OPT = (
    REPO_ROOT / "build" / "bin" / "aether-opt"
).exists()
HAS_AETHER_RT = (REPO_ROOT / "build" / "lib" / "libaether_rt.a").exists()


def _build_decoder_bc(
    out_bc: Path,
    *,
    num_layers: int,
    num_tokens: int,
    hidden: int,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    inter: int,
    num_blocks: int,
    block_size: int,
    batch_size: int,
    max_blocks_per_seq: int,
    fp8: bool,
    name: str,
) -> Path:
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    dev = DeviceRef.CPU(0)
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim

    inputs = [
        TensorType(DType.f32, [num_tokens, hidden], device=dev),
        TensorType(DType.i32, [num_tokens], device=dev),
        TensorType(DType.i32, [batch_size, max_blocks_per_seq], device=dev),
        TensorType(DType.i32, [batch_size], device=dev),
        TensorType(DType.i32, [batch_size + 1], device=dev),
    ]
    for _ in range(num_layers):
        inputs.append(BufferType(DType.f32, [num_blocks, block_size, n_kv, head_dim], device=dev))
        inputs.append(BufferType(DType.f32, [num_blocks, block_size, n_kv, head_dim], device=dev))

    with Graph(name, inputs) as g:
        h = g.inputs[0]
        slot_mapping = g.inputs[1]
        block_tables = g.inputs[2]
        context_lens = g.inputs[3]
        cu_seqlens_q = g.inputs[4]

        def linear(x_in, wname: str, k_dim: int, n_dim: int):
            if fp8:
                qw = g.add_weight(Weight(f"{wname}.q", DType.fp8_e4m3fn, [k_dim, n_dim], device=dev))
                sc = g.add_weight(Weight(f"{wname}.s", DType.f32, [k_dim // 128, n_dim // 128], device=dev))
                w = ops.quant_dequantize(
                    qw,
                    sc,
                    scheme="fp8_block",
                    bits=8,
                    group_shape=[128, 128],
                    out_dtype=DType.f32,
                    out_shape=[k_dim, n_dim],
                )
                return ops.matmul(x_in, w)
            w = g.add_weight(Weight(wname, DType.f32, [k_dim, n_dim], device=dev))
            return ops.matmul(x_in, w)

        for l in range(num_layers):
            k_cache = g.inputs[5 + 2 * l]
            v_cache = g.inputs[5 + 2 * l + 1]

            w_ln1 = g.add_weight(Weight(f"l{l}.ln1", DType.f32, [hidden], device=dev))
            x_ln1 = ops.rms_norm(h, w_ln1, eps=1e-6)

            q = ops.reshape(linear(x_ln1, f"l{l}.wq", hidden, q_dim), [num_tokens, n_heads, head_dim])
            k = ops.reshape(linear(x_ln1, f"l{l}.wk", hidden, kv_dim), [num_tokens, n_kv, head_dim])
            v = ops.reshape(linear(x_ln1, f"l{l}.wv", hidden, kv_dim), [num_tokens, n_kv, head_dim])

            ops.paged_kv_write(k, v, k_cache, v_cache, slot_mapping)
            attn_3d = ops.paged_attention(
                q,
                k_cache,
                v_cache,
                block_tables,
                context_lens,
                cu_seqlens_q,
                scale=1.0 / math.sqrt(head_dim),
                causal=True,
            )
            attn_2d = ops.reshape(attn_3d, [num_tokens, q_dim])
            o_proj = linear(attn_2d, f"l{l}.wo", q_dim, hidden)
            h_mid = ops.add(h, o_proj)

            w_ln2 = g.add_weight(Weight(f"l{l}.ln2", DType.f32, [hidden], device=dev))
            x_ln2 = ops.rms_norm(h_mid, w_ln2, eps=1e-6)

            gate = linear(x_ln2, f"l{l}.wgate", hidden, inter)
            up = linear(x_ln2, f"l{l}.wup", hidden, inter)
            ffn_act = ops.mul(ops.silu(gate), up)
            down = linear(ffn_act, f"l{l}.wdown", inter, hidden)
            h = ops.add(h_mid, down)

        g.output(h)

    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(out_bc, opt_pipeline=False)
    return out_bc


def _write_pkg_json(pkg_dir: Path, tag: str, backend: str, abi: dict) -> Path:
    so_name = Path(abi["shared_library"]).name
    abi_copy = dict(abi)
    abi_copy["shared_library"] = so_name
    abi_file = pkg_dir / f"{tag}.abi.json"
    abi_file.write_text(json.dumps(abi_copy, indent=2), encoding="utf-8")
    pkg_file = pkg_dir / f"{tag}.pkg.json"
    pkg_file.write_text(
        json.dumps(
            {
                "package_version": "aether.package.v1",
                "backend": backend,
                "target_id": abi.get("sm_arch", "x86_64"),
                "runtime_abi_path": abi_file.name,
                "artifact_path": so_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return pkg_file


def _run_c99_x86_smoke(pkg_json: Path, tmp_path: Path) -> tuple[float, float]:
    """Compile and execute a minimal pure-C99 libaether_rt.a harness (ZERO Python runtime!)."""
    harness_c = tmp_path / "c99_smoke.c"
    harness_c.write_text(
        r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aether/runtime.h"

static size_t dt_sz(aether_dtype_t dt) {
  return (dt == AETHER_DTYPE_I8 || dt == AETHER_DTYPE_U8) ? 1 : (dt == AETHER_DTYPE_F64 || dt == AETHER_DTYPE_I64 ? 8 : 4);
}

int main(int argc, char **argv) {
  aether_session_t *s = NULL;
  if (aether_session_create(argv[1], NULL, &s) != AETHER_OK) return 10;
  aether_session_info_t info;
  aether_session_get_info(s, &info);

  aether_tensor_desc_t *ins = calloc((size_t)info.num_inputs, sizeof(*ins));
  void **ib = calloc((size_t)info.num_inputs, sizeof(void *));
  void **wb = calloc((size_t)info.num_weights, sizeof(void *));
  aether_tensor_desc_t *outs = calloc((size_t)info.num_outputs, sizeof(*outs));
  void **ob = calloc((size_t)info.num_outputs, sizeof(void *));

  int64_t num_tokens = 1, batch = 1;
  for (int32_t i = 0; i < info.num_inputs; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_input_spec(s, i, &sp);
    size_t b = sp.numel * dt_sz(sp.dtype);
    ib[i] = calloc(1, b + 64);
    ins[i].data = ib[i]; ins[i].dtype = sp.dtype; ins[i].rank = sp.rank;
    for (int32_t d = 0; d < sp.rank; ++d) ins[i].shape[d] = sp.shape[d];
    if (i == 0) {
      num_tokens = sp.shape[0];
      float *p = (float *)ib[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = 0.05f * (float)((int)(k % 7) - 3);
    } else if (i == 1) {
      int32_t *p = (int32_t *)ib[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int32_t)k;
    } else if (i == 2) {
      batch = sp.shape[0];
      int32_t *p = (int32_t *)ib[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int32_t)(k % 4);
    } else if (i == 3) {
      int32_t *p = (int32_t *)ib[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int32_t)(num_tokens / batch);
    } else if (i == 4) {
      int32_t *p = (int32_t *)ib[i];
      int64_t per = num_tokens / batch;
      for (int64_t j = 0; j <= batch; ++j) p[j] = (int32_t)(j * per);
    }
  }
  for (int32_t i = 0; i < info.num_weights; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_weight_spec(s, i, &sp);
    size_t b = sp.numel * dt_sz(sp.dtype);
    wb[i] = calloc(1, b + 64);
    if (sp.dtype == AETHER_DTYPE_I8 || sp.dtype == AETHER_DTYPE_U8) {
      int8_t *p = (int8_t *)wb[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int8_t)((k & 1) ? 0x38 : 0xb8); /* +/-1.0 in E4M3FN */
    } else if (strstr(sp.name, ".ln")) {
      float *p = (float *)wb[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = 1.0f;
    } else if (strstr(sp.name, ".s")) {
      float *p = (float *)wb[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = 0.02f;
    } else {
      float *p = (float *)wb[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = ((k % 5) == 0 ? 0.02f : -0.01f);
    }
    aether_tensor_desc_t wd = {wb[i], sp.dtype, sp.rank, {0}};
    for (int32_t d = 0; d < sp.rank; ++d) wd.shape[d] = sp.shape[d];
    if (aether_session_set_weight(s, sp.name, &wd) != AETHER_OK) return 11;
  }
  for (int32_t i = 0; i < info.num_outputs; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_output_spec(s, i, &sp);
    ob[i] = calloc(1, sp.numel * dt_sz(sp.dtype) + 64);
    outs[i].data = ob[i]; outs[i].dtype = sp.dtype; outs[i].rank = sp.rank;
    for (int32_t d = 0; d < sp.rank; ++d) outs[i].shape[d] = sp.shape[d];
  }
  if (aether_session_run(s, ins, info.num_inputs, outs, info.num_outputs) != AETHER_OK) return 12;

  aether_tensor_spec_info_t osp, ksp;
  aether_session_get_output_spec(s, 0, &osp);
  aether_session_get_input_spec(s, 5, &ksp);
  const float *op = (const float *)ob[0];
  const float *kp = (const float *)ib[5];
  double ol2 = 0.0, kl2 = 0.0;
  for (size_t k = 0; k < osp.numel; ++k) ol2 += (double)op[k] * (double)op[k];
  for (size_t k = 0; k < ksp.numel; ++k) kl2 += (double)kp[k] * (double)kp[k];
  printf("%.6f %.6f\n", sqrt(ol2), sqrt(kl2));

  aether_session_destroy(s);
  for (int32_t i = 0; i < info.num_inputs; ++i) free(ib[i]);
  for (int32_t i = 0; i < info.num_weights; ++i) free(wb[i]);
  for (int32_t i = 0; i < info.num_outputs; ++i) free(ob[i]);
  free(ib); free(wb); free(ob); free(ins); free(outs);
  return 0;
}
""",
        encoding="utf-8",
    )
    bin_path = tmp_path / "c99_smoke"
    clang_bin = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    subprocess.run(
        [
            clang_bin,
            "-O2",
            f"-I{REPO_ROOT / 'src' / 'runtime' / 'include'}",
            str(harness_c),
            str(REPO_ROOT / "build" / "lib" / "libaether_rt.a"),
            "-ldl",
            "-lm",
            "-pthread",
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    res = subprocess.run([str(bin_path), str(pkg_json)], capture_output=True, text=True, check=True)
    ol2, kl2 = (float(x) for x in res.stdout.strip().split())
    return ol2, kl2


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and HAS_AETHER_RT), reason="Requires LLVM-19, aether-opt, libaether_rt.a")
def test_route_h_2layer_fp32_full_decoder_x86_and_cuda(tmp_path: Path):
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda
    from backends.x86.compile_x86 import compile_midend_to_so

    bc = _build_decoder_bc(
        tmp_path / "dec2l_fp32.aetherbc",
        num_layers=2,
        num_tokens=4,
        hidden=128,
        n_heads=4,
        n_kv=2,
        head_dim=32,
        inter=256,
        num_blocks=8,
        block_size=16,
        batch_size=2,
        max_blocks_per_seq=4,
        fp8=False,
        name="dec2l_fp32",
    )
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)
    cuda_abi = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cuda", fuse_horizontal_mlp=True, fuse_add_rmsnorm=True
    )
    x86_abi = compile_midend_to_so(mid["midend_manifest_path"], tmp_path / "x86")

    assert cuda_abi["cuda_full_graph"] is True
    assert cuda_abi["cuda_remaining_cpu_ops"] == 0
    assert cuda_abi["outlined_cuda_paged_kv_calls"] == 2
    assert cuda_abi["outlined_cuda_paged_attn_calls"] == 2
    assert cuda_abi["outlined_cuda_fused_gate_up_swiglu_calls"] == 2
    assert cuda_abi["outlined_cuda_fused_add_rmsnorm_calls"] == 3

    # Verify both .so export unlimited-arity packed thunk `aether_entry_packed`
    for so in (x86_abi["shared_library"], cuda_abi["shared_library"]):
        nm = subprocess.run(["nm", "-D", so], capture_output=True, text=True, check=True)
        assert "aether_entry_packed" in nm.stdout

    # Verify all 28 PTX kernels including MLIR PagedKVWrite + PagedAttention are emitted
    ptx = Path(cuda_abi["ptx_path"]).read_text(encoding="utf-8")
    assert ".visible .entry aether_ptx_mlir_paged_kv_write_f32" in ptx
    assert ".visible .entry aether_ptx_mlir_paged_attention_f32" in ptx
    assert ptx.count(".visible .entry ") >= 28

    # Execute x86_cpu via pure-C99 libaether_rt.a
    pkg = _write_pkg_json(Path(x86_abi["shared_library"]).parent, "x86_2l", "x86_cpu", x86_abi)
    out_l2, kv_l2 = _run_c99_x86_smoke(pkg, tmp_path)
    assert math.isfinite(out_l2) and out_l2 > 0.0
    assert math.isfinite(kv_l2) and kv_l2 > 0.0


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and HAS_AETHER_RT), reason="Requires LLVM-19, aether-opt, libaether_rt.a")
def test_route_h_4layer_fp8_b1_decode_and_standalone_elf(tmp_path: Path):
    """Covers B=1 decode (`num_tokens=1, batch_size=1`) canonicalize loop-folding immunity + FP8 zero-init fusion + standalone static-linked ELF."""
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda
    from backends.x86.compile_x86 import compile_midend_to_so

    bc = _build_decoder_bc(
        tmp_path / "dec4l_fp8_b1.aetherbc",
        num_layers=4,
        num_tokens=1,
        hidden=256,
        n_heads=4,
        n_kv=2,
        head_dim=64,
        inter=512,
        num_blocks=8,
        block_size=16,
        batch_size=1,
        max_blocks_per_seq=4,
        fp8=True,
        name="dec4l_fp8_b1",
    )
    mid = compile_aetherbc_to_midend(
        bc, tmp_path / "mid", fuse=True, fuse_dequant_matmul=True, static_plan=True
    )
    cuda_abi = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cuda", fuse_horizontal_mlp=True, fuse_add_rmsnorm=True
    )
    x86_abi = compile_midend_to_so(mid["midend_manifest_path"], tmp_path / "x86")

    assert cuda_abi["cuda_full_graph"] is True
    assert cuda_abi["cuda_remaining_cpu_ops"] == 0
    # Route H+: `fuse_horizontal_mlp=True` fuses 4x (Gate+Up FP8 + SwiGLU) -> 4 fused calls!
    assert cuda_abi["outlined_cuda_fp8_calls"] == 20
    assert cuda_abi["outlined_cuda_fused_fp8_gate_up_swiglu_calls"] == 4
    # 1 remaining elementwise op is the final layer residual `add` (no trailing norm after L3)
    assert cuda_abi["outlined_cuda_swiglu_calls"] == 1
    assert cuda_abi["outlined_cuda_paged_kv_calls"] == 4
    assert cuda_abi["outlined_cuda_paged_attn_calls"] == 4
    assert cuda_abi["outlined_cuda_fused_add_rmsnorm_calls"] == 7

    # Execute x86_cpu FP8 B=1 decoder via pure-C99 libaether_rt.a
    pkg = _write_pkg_json(Path(x86_abi["shared_library"]).parent, "x86_4l_fp8", "x86_cpu", x86_abi)
    out_l2, kv_l2 = _run_c99_x86_smoke(pkg, tmp_path)
    assert math.isfinite(out_l2) and out_l2 > 0.0
    assert math.isfinite(kv_l2) and kv_l2 > 0.0

    # Verify standalone zero-Python, zero-dlopen(model) ELF binary links and executes cleanly
    cuda_dir = tmp_path / "cuda"
    main_c = tmp_path / "standalone_main.c"
    main_c.write_text(
        r"""
#include <stdio.h>
extern void aether_entry_packed(void **args);
int main(void) {
  printf("STANDALONE_ELF_OK %d\n", aether_entry_packed != NULL ? 1 : 0);
  return 0;
}
""",
        encoding="utf-8",
    )
    elf_path = tmp_path / "dec4l_fp8_b1_standalone"
    clang_bin = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    subprocess.run(
        [
            clang_bin,
            "-O2",
            "-Wno-override-module",
            f"-I{cuda_dir}",
            str(cuda_dir / "dec4l_fp8_b1.cuda.ll"),
            str(cuda_dir / "dec4l_fp8_b1.entry_thunk.c"),
            str(REPO_ROOT / "src" / "backends" / "cuda" / "runtime" / "cuda_driver_rt.c"),
            str(main_c),
            "-ldl",
            "-lm",
            "-o",
            str(elf_path),
        ],
        check=True,
    )
    run_res = subprocess.run([str(elf_path)], capture_output=True, text=True, check=True)
    assert "STANDALONE_ELF_OK 1" in run_res.stdout


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and HAS_AETHER_RT), reason="Requires LLVM-19, aether-opt, libaether_rt.a")
def test_route_hplus_qwen3_2layer_fp8_full_graph_and_aetherw_mmap_c99(tmp_path: Path):
    """Route H+ E2E test:
    1. Real 2-layer `PagedQwen3ForCausalLM` (FP8 Block-128, embed_tokens + q_norm/k_norm +
       ragged_neox_rope + paged_kv_write + paged_attention + SwiGLU + lm_head) compiles to
       `cuda_full_graph=True, cuda_remaining_cpu_ops=0` with horizontal FP8 QKV & Gate+Up+SwiGLU fusion.
    2. Commercial zero-copy `.aetherw` mmap weight bundle (`aether_weights_open` +
       `aether_weights_bind_all` + `aether_session_run`) executes in pure-C99 `libaether_rt.a`
       on `x86_cpu` with exact numerical agreement vs NumPy.
    """
    import numpy as np
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, TensorType, Weight, ops
    from aether.models.qwen3.config import Qwen3Config
    from aether.models.qwen3.paged_model import PagedQwen3ForCausalLM
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda
    from backends.x86.compile_x86 import compile_midend_to_so
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from aether_weight_pack import pack_arrays_to_aetherw

    # --- Part 1: 2-Layer FP8 PagedQwen3ForCausalLM -> 100% CUDA Full-Graph + Horizontal Fusion ---
    dev = DeviceRef.CPU(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        quant_method="fp8",
        weight_block_size=(128, 128),
    )
    model = PagedQwen3ForCausalLM(cfg, dtype=DType.f32, device=dev)
    inputs = [
        TensorType(DType.i32, [1], device=dev),
        TensorType(DType.i32, [1], device=dev),
        TensorType(DType.i32, [1], device=dev),
        TensorType(DType.i32, [1, 4], device=dev),
        TensorType(DType.i32, [1], device=dev),
        TensorType(DType.i32, [2], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        inputs.append(BufferType(DType.f32, [8, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))
        inputs.append(BufferType(DType.f32, [8, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))

    with Graph("qwen3_2l_fp8_rhplus", inputs) as g:
        g.output(model(*g.inputs))
    q_bc = tmp_path / "qwen3_2l_fp8.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(q_bc, opt_pipeline=True)

    q_mid = compile_aetherbc_to_midend(q_bc, tmp_path / "q_mid", fuse=True, fuse_dequant_matmul=True, static_plan=True)
    q_cuda = compile_midend_to_cuda(
        q_mid["midend_manifest_path"],
        tmp_path / "q_cuda",
        fuse_horizontal_mlp=True,
        fuse_horizontal_qkv=True,
        fuse_add_rmsnorm=True,
    )
    assert q_cuda["cuda_full_graph"] is True
    assert q_cuda["cuda_remaining_cpu_ops"] == 0
    assert q_cuda["outlined_cuda_embed_calls"] == 1
    assert q_cuda["outlined_cuda_rope_calls"] == 4
    assert q_cuda["outlined_cuda_fused_fp8_qkv_calls"] == 2
    assert q_cuda["outlined_cuda_fused_fp8_gate_up_swiglu_calls"] == 2
    assert q_cuda["outlined_cuda_fp8_calls"] == 4
    assert q_cuda["outlined_cuda_paged_kv_calls"] == 2
    assert q_cuda["outlined_cuda_paged_attn_calls"] == 2
    assert q_cuda["outlined_cuda_swiglu_calls"] == 0

    # --- Part 2: Zero-Copy `.aetherw` mmap Bundle + Pure-C99 `libaether_rt.a` Execution ---
    with Graph("mlp_aetherw_smoke", [TensorType(DType.f32, [2, 8], device=dev)]) as mg:
        x = mg.inputs[0]
        w1 = mg.add_weight(Weight("fc1.weight", DType.f32, [8, 16], device=dev))
        w2 = mg.add_weight(Weight("fc2.weight", DType.f32, [16, 4], device=dev))
        h = ops.silu(ops.matmul(x, w1))
        mg.output(ops.matmul(h, w2))
    m_bc = tmp_path / "mlp.aetherbc"
    CompiledModel(mg.build_ir(run_pipeline=True)).export_aetherbc(m_bc, opt_pipeline=True)
    m_mid = compile_aetherbc_to_midend(m_bc, tmp_path / "m_mid", fuse=True, static_plan=True)
    m_x86 = compile_midend_to_so(m_mid["midend_manifest_path"], tmp_path / "m_x86")
    m_pkg = _write_pkg_json(Path(m_x86["shared_library"]).parent, "mlp_x86", "x86_cpu", m_x86)

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((2, 8)).astype(np.float32)
    w1_np = rng.standard_normal((8, 16)).astype(np.float32) * 0.2
    w2_np = rng.standard_normal((16, 4)).astype(np.float32) * 0.2
    h_ref = x_np @ w1_np
    y_ref = (h_ref / (1.0 + np.exp(-h_ref))) @ w2_np

    aetherw_path = tmp_path / "mlp.aetherw"
    pk_info = pack_arrays_to_aetherw(
        {"fc1.weight": w1_np, "fc2.weight": w2_np},
        Path(m_x86["runtime_abi_path"]),
        aetherw_path,
    )
    assert pk_info["num_tensors"] == 2
    x_bin = tmp_path / "x.bin"
    y_bin = tmp_path / "y.bin"
    x_np.tofile(x_bin)

    c_src = tmp_path / "run_aetherw.c"
    c_src.write_text(
        r"""
#include <stdio.h>
#include <stdlib.h>
#include "aether/runtime.h"
#include "aether/weights.h"
int main(int argc, char **argv) {
  aether_session_t *sess = NULL;
  aether_weight_bundle_t *wb = NULL;
  int32_t bound = 0;
  if (aether_session_create(argv[1], NULL, &sess) != AETHER_OK) return 1;
  if (aether_weights_open(argv[2], &wb) != AETHER_OK) return 2;
  if (aether_weights_bind_all(sess, wb, &bound) != AETHER_OK || bound != 2) return 3;
  float x[16], y[8];
  FILE *fx = fopen(argv[3], "rb");
  if (!fx || fread(x, sizeof(float), 16, fx) != 16) return 4;
  fclose(fx);
  aether_tensor_desc_t in0 = {x, AETHER_DTYPE_F32, 2, {2, 8}};
  aether_tensor_desc_t out0 = {y, AETHER_DTYPE_F32, 2, {2, 4}};
  if (aether_session_run(sess, &in0, 1, &out0, 1) != AETHER_OK) return 5;
  FILE *fy = fopen(argv[4], "wb");
  if (!fy || fwrite(y, sizeof(float), 8, fy) != 8) return 6;
  fclose(fy);
  aether_session_destroy(sess);
  aether_weights_close(wb);
  return 0;
}
""",
        encoding="utf-8",
    )
    runner = tmp_path / "run_aetherw"
    clang_bin = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    subprocess.run(
        [
            clang_bin,
            "-O2",
            f"-I{REPO_ROOT / 'src' / 'runtime' / 'include'}",
            str(c_src),
            str(REPO_ROOT / "build" / "lib" / "libaether_rt.a"),
            "-ldl",
            "-lm",
            "-pthread",
            "-o",
            str(runner),
        ],
        check=True,
    )
    subprocess.run([str(runner), str(m_pkg), str(aetherw_path), str(x_bin), str(y_bin)], check=True)
    y_got = np.fromfile(y_bin, dtype=np.float32).reshape(2, 4)
    np.testing.assert_allclose(y_got, y_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and HAS_AETHER_RT), reason="Requires LLVM-19, aether-opt, libaether_rt.a")
def test_route_hpp_and_route_j_dynamic_qwen3_single_so_e2e(tmp_path: Path):
    """Route H++ + Route J E2E test:
    ONE SINGLE dynamic-shape (`T = SymbolicDim('T'), B = SymbolicDim('B')`) 2-layer FP8
    `PagedQwen3ForCausalLM(..., return_argmax=True)`:
      1. Compiles to CUDA with `cuda_full_graph=True, cuda_remaining_cpu_ops=0,
         fused_fp8_qkv=2, fused_fp8_gate_up_swiglu=2, argmax=1` and dynamic `dims=[-1]`.
      2. Compiles to ONE SINGLE x86 `.so` and executes 3 DIFFERENT dynamic shapes in ONE
         pure-C99 `libaether_rt.a` session (`T=4,B=1` Prefill -> `T=1,B=1` Decode ->
         `T=3,B=3` Batched Decode), verifying valid token IDs in `[0, vocab_size)`!
    """
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, SymbolicDim, TensorType, ops
    from aether.models.qwen3.config import Qwen3Config
    from aether.models.qwen3.paged_model import PagedQwen3ForCausalLM
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda
    from backends.x86.compile_x86 import compile_midend_to_so

    dev = DeviceRef.CPU(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
        quant_method="fp8",
        weight_block_size=(128, 128),
    )
    T, B = SymbolicDim("T"), SymbolicDim("B")
    model = PagedQwen3ForCausalLM(cfg, dtype=DType.f32, device=dev, return_argmax=True)
    inputs = [
        TensorType(DType.i32, [T], device=dev),
        TensorType(DType.i32, [T], device=dev),
        TensorType(DType.i32, [T], device=dev),
        TensorType(DType.i32, [B, 4], device=dev),
        TensorType(DType.i32, [B], device=dev),
        TensorType(DType.i32, [B + 1], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        inputs.append(BufferType(DType.f32, [16, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))
        inputs.append(BufferType(DType.f32, [16, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))

    with Graph("qwen3_2l_dyn_j_test", inputs) as g:
        ops.assume(T, "le", 16)
        ops.assume(B, "le", 16)
        g.output(model(*g.inputs))
    bc = tmp_path / "qwen3_dyn_j.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)

    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, fuse_dequant_matmul=True, static_plan=True)
    cu = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cu",
        fuse_horizontal_mlp=True, fuse_horizontal_qkv=True, fuse_add_rmsnorm=True,
    )
    assert cu["cuda_full_graph"] is True
    assert cu["cuda_remaining_cpu_ops"] == 0
    assert cu["outlined_cuda_fused_fp8_qkv_calls"] == 2
    assert cu["outlined_cuda_fused_fp8_gate_up_swiglu_calls"] == 2
    assert cu["outlined_cuda_argmax_calls"] == 1
    assert cu["user_inputs"][0]["dims"] == [-1]

    # Compile ONE SINGLE x86 `.so` and run T=4 Prefill -> T=1 Decode -> T=3,B=3 Batched Decode in C99!
    x86 = compile_midend_to_so(mid["midend_manifest_path"], tmp_path / "x86")
    pkg = _write_pkg_json(Path(x86["shared_library"]).parent, "qwen3_dyn_x86", "x86_cpu", x86)

    c_src = tmp_path / "run_dyn_j.c"
    c_src.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aether/runtime.h"

static size_t dt_sz(aether_dtype_t dt) { return (dt == AETHER_DTYPE_I8 || dt == AETHER_DTYPE_U8) ? 1 : 4; }

int main(int argc, char **argv) {
  aether_session_t *s = NULL;
  if (aether_session_create(argv[1], NULL, &s) != AETHER_OK) return 1;
  aether_session_info_t info;
  aether_session_get_info(s, &info);

  void **wbufs = (void **)calloc((size_t)info.num_weights, sizeof(void *));
  for (int32_t i = 0; i < info.num_weights; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_weight_spec(s, i, &sp);
    size_t b = sp.numel * dt_sz(sp.dtype);
    wbufs[i] = aligned_alloc(64, ((b + 63) / 64) * 64);
    if (sp.dtype == AETHER_DTYPE_I8) {
      int8_t *p = (int8_t *)wbufs[i];
      for (size_t k = 0; k < sp.numel; ++k) p[k] = (int8_t)(0x30 + (k % 7));
    } else {
      float *p = (float *)wbufs[i];
      float val = strstr(sp.name, "norm") ? 1.0f : 0.02f;
      for (size_t k = 0; k < sp.numel; ++k) p[k] = val * (float)(1 + (int)(k % 3));
    }
    aether_tensor_desc_t wd = {wbufs[i], sp.dtype, sp.rank, {0}};
    for (int32_t d = 0; d < sp.rank; ++d) wd.shape[d] = sp.shape[d];
    if (aether_session_set_weight(s, sp.name, &wd) != AETHER_OK) return 2;
  }

  int32_t tok[16] = {1, 2, 3, 4}, pos[16] = {0, 1, 2, 3}, slot[16] = {0, 1, 2, 3};
  int32_t bt[16 * 4] = {0}, ctx[16] = {0}, cu[17] = {0}, out[16] = {-1};
  for (int i = 0; i < 64; ++i) bt[i] = i % 16;

  aether_tensor_desc_t ins[10];
  void *kv[4];
  for (int i = 0; i < 4; ++i) {
    aether_tensor_spec_info_t sp;
    aether_session_get_input_spec(s, 6 + i, &sp);
    size_t b = sp.numel * 4;
    kv[i] = aligned_alloc(64, ((b + 63) / 64) * 64);
    memset(kv[i], 0, b);
    ins[6 + i] = (aether_tensor_desc_t){kv[i], AETHER_DTYPE_F32, 4, {sp.shape[0], sp.shape[1], sp.shape[2], sp.shape[3]}};
  }
  aether_tensor_desc_t outs[1];

  /* Run 1: Single-pass Prefill T=4, B=1 */
  ctx[0] = 4; cu[0] = 0; cu[1] = 4;
  ins[0] = (aether_tensor_desc_t){tok,  AETHER_DTYPE_I32, 1, {4}};
  ins[1] = (aether_tensor_desc_t){pos,  AETHER_DTYPE_I32, 1, {4}};
  ins[2] = (aether_tensor_desc_t){slot, AETHER_DTYPE_I32, 1, {4}};
  ins[3] = (aether_tensor_desc_t){bt,   AETHER_DTYPE_I32, 2, {1, 4}};
  ins[4] = (aether_tensor_desc_t){ctx,  AETHER_DTYPE_I32, 1, {1}};
  ins[5] = (aether_tensor_desc_t){cu,   AETHER_DTYPE_I32, 1, {2}};
  outs[0] = (aether_tensor_desc_t){out, AETHER_DTYPE_I32, 1, {4}};
  if (aether_session_run(s, ins, 10, outs, 1) != AETHER_OK) return 3;
  int r1 = out[3];

  /* Run 2: Decode T=1, B=1 on SAME .so */
  tok[0] = r1; pos[0] = 4; slot[0] = 4; ctx[0] = 5; cu[0] = 0; cu[1] = 1;
  ins[0].shape[0] = 1; ins[1].shape[0] = 1; ins[2].shape[0] = 1; outs[0].shape[0] = 1;
  if (aether_session_run(s, ins, 10, outs, 1) != AETHER_OK) return 4;
  int r2 = out[0];

  /* Run 3: Batched Decode T=3, B=3 on SAME .so */
  for (int b = 0; b < 3; ++b) { tok[b] = 10 + b; pos[b] = 2; slot[b] = b * 16 + 2; ctx[b] = 3; cu[b] = b; }
  cu[3] = 3;
  ins[0].shape[0] = 3; ins[1].shape[0] = 3; ins[2].shape[0] = 3;
  ins[3].shape[0] = 3; ins[4].shape[0] = 3; ins[5].shape[0] = 4; outs[0].shape[0] = 3;
  if (aether_session_run(s, ins, 10, outs, 1) != AETHER_OK) return 5;
  printf("DYN_X86_OK %d %d %d %d %d\n", r1, r2, out[0], out[1], out[2]);

  aether_session_destroy(s);
  for (int i = 0; i < 4; ++i) free(kv[i]);
  for (int32_t i = 0; i < info.num_weights; ++i) free(wbufs[i]);
  free(wbufs);
  return 0;
}
""",
        encoding="utf-8",
    )
    runner = tmp_path / "run_dyn_j"
    clang_bin = shutil.which("clang-19") or "/usr/lib/llvm-19/bin/clang-19"
    subprocess.run(
        [
            clang_bin, "-O2", f"-I{REPO_ROOT / 'src' / 'runtime' / 'include'}",
            str(c_src), str(REPO_ROOT / "build" / "lib" / "libaether_rt.a"),
            "-ldl", "-lm", "-pthread", "-o", str(runner),
        ],
        check=True,
    )
    res = subprocess.run([str(runner), str(pkg)], capture_output=True, text=True, check=True)
    assert "DYN_X86_OK " in res.stdout
    toks = [int(x) for x in res.stdout.strip().split()[1:]]
    assert len(toks) == 5 and all(0 <= t < cfg.vocab_size for t in toks)
