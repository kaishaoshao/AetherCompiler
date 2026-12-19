"""Route B (AetherNPU-64 64-bit ISA & pure-C99 ISS), Route K (C99 Continuous Batching
on Route J dynamic `.so` + OpenAI HTTP/SSE server), and Repo Complexity Audit Tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import urllib.request

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ISS_BIN = REPO_ROOT / "build" / "bin" / "aether-npu-iss"
SERVE_BIN = REPO_ROOT / "build" / "bin" / "aether-serve"
RT_SHARED = REPO_ROOT / "build" / "src" / "runtime" / "libaether_rt_shared.so"
HAS_LLVM19 = (shutil.which("clang-19") is not None or Path("/usr/lib/llvm-19/bin/clang-19").is_file())
HAS_AETHER_OPT = (REPO_ROOT / "build" / "bin" / "aether-opt").is_file()


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and ISS_BIN.is_file()), reason="Requires LLVM-19, aether-opt, aether-npu-iss")
def test_route_b_npu_64bit_isa_compile_iss_exec_and_x86_parity(tmp_path: Path):
    """Compile RMSNorm + SwiGLU FFN + Residual Add via Contract #2 -> `npu_isa` plugin backend
    into binary `.aethernpu` 64-bit firmware, execute bit-accurately on pure-C99 `aether-npu-iss`,
    and verify numerical parity (`CosSim > 0.999999`, `MaxDiff < 1e-5`) against `x86_cpu` `.so`!
    """
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.registry import compile_midend_for_backend
    from backends.npu.isa.compile_npu_isa import execute_npu_isa_firmware
    from backends.x86.compile_x86 import compile_midend_to_so
    from backends.x86.run_so_runtime import StandaloneAetherSoRuntime

    dev = DeviceRef.CPU(0)
    M, H, Inter = 4, 32, 64
    with Graph("npu64_swiglu_block", [TensorType(DType.f32, [M, H], device=dev)]) as g:
        x = g.inputs[0]
        wn = g.add_weight(Weight("w_norm", DType.f32, [H], device=dev))
        wg = g.add_weight(Weight("w_gate", DType.f32, [H, Inter], device=dev))
        wu = g.add_weight(Weight("w_up", DType.f32, [H, Inter], device=dev))
        wd = g.add_weight(Weight("w_down", DType.f32, [Inter, H], device=dev))
        h = ops.rms_norm(x, wn, eps=1e-6)
        act = ops.mul(ops.silu(ops.matmul(h, wg)), ops.matmul(h, wu))
        out = ops.add(x, ops.matmul(act, wd))
        g.output(out)

    bc = tmp_path / "npu64_ffn.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)

    # Dispatch through Route I's plugin registry (`npu_isa`)!
    npu_dir = tmp_path / "npu_out"
    pkg_info = compile_midend_for_backend("npu_isa", Path(mid["midend_manifest_path"]), npu_dir, tmp_path)
    fw_path = tmp_path / pkg_info["artifact_path"]
    abi_path = tmp_path / pkg_info["runtime_abi_path"]
    assert fw_path.is_file() and fw_path.read_bytes()[:8] == b"AETHNPU1"
    assert pkg_info["npu_num_insns"] > 10

    # Also compile same Contract #2 midend to x86_cpu `.so` for ground-truth numerical parity
    x86_abi = compile_midend_to_so(mid["midend_manifest_path"], tmp_path / "x86_out")

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((M, H)).astype(np.float32) * 0.5
    w_gate = rng.standard_normal((H, Inter)).astype(np.float32) * 0.15
    w_up = rng.standard_normal((H, Inter)).astype(np.float32) * 0.15
    weights = {
        "w_norm": np.ones((H,), dtype=np.float32) + rng.standard_normal((H,)).astype(np.float32) * 0.05,
        "w_gate": w_gate,
        "w_up": w_up,
        "fused::w_gate|w_up": np.ascontiguousarray(np.concatenate([w_gate, w_up], axis=1)),
        "w_down": rng.standard_normal((Inter, H)).astype(np.float32) * 0.15,
    }

    (y_npu,), stats = execute_npu_isa_firmware(abi_path, [x_np], weights)
    rt = StandaloneAetherSoRuntime(x86_abi["runtime_abi_path"], weights)
    (y_x86,) = rt.execute([x_np], [(M, H)])

    max_diff = float(np.max(np.abs(y_npu - y_x86)))
    cos = float(np.dot(y_npu.ravel(), y_x86.ravel()) / (np.linalg.norm(y_npu) * np.linalg.norm(y_x86)))
    assert cos > 0.999999 and max_diff < 1e-5, f"NPU ISS vs x86 mismatch: cos={cos}, max_diff={max_diff}"
    assert stats["insns_executed"] == pkg_info["npu_num_insns"]
    assert stats["total_cycles"] > 0 and stats["cube_cycles"] > 0 and stats["dma_bytes"] > 0


@pytest.mark.skipif(not ISS_BIN.is_file(), reason="Requires build/bin/aether-npu-iss")
def test_route_b_npu_isa_fp8_block128_and_argmax_direct_iss(tmp_path: Path):
    """Directly test 64-bit `CUBE_GEMM_FP8` (FP8 E4M3FN Block-128) + `VEC_ARGMAX` on `aether-npu-iss`."""
    from backends.npu.isa.compile_npu_isa import (
        OP_CUBE_GEMM_FP8, OP_HALT, OP_SET_ADDR, OP_SYNC_BARRIER, OP_VEC_ARGMAX, encode_insn,
    )

    M, K, N = 2, 128, 128
    # Build deterministic FP8 E4M3FN weights (0x38 = +1.0, 0x3C = +1.5, 0xB8 = -1.0)
    rng = np.random.default_rng(11)
    A = rng.standard_normal((M, K)).astype(np.float32)
    lut = np.array([0x38, 0x3C, 0xB8, 0xBC], dtype=np.uint8)
    lut_f = np.array([1.0, 1.5, -1.0, -1.5], dtype=np.float32)
    idx = rng.integers(0, 4, size=(K, N))
    Wq = lut[idx]
    Wf = lut_f[idx]
    Sw = np.array([[0.25]], dtype=np.float32)
    C_ref = (A @ (Wf * 0.25)).astype(np.float32)
    arg_ref = np.argmax(C_ref, axis=-1).astype(np.int32)

    off_A = 0
    off_W = 2048
    off_S = 2048 + K * N
    off_C = 2048 + K * N + 64
    off_O = off_C + M * N * 4
    ddr_sz = off_O + 64
    ddr = bytearray(ddr_sz)
    ddr[off_A : off_A + A.nbytes] = A.tobytes()
    ddr[off_W : off_W + Wq.nbytes] = Wq.tobytes()
    ddr[off_S : off_S + Sw.nbytes] = Sw.tobytes()

    code = [
        encode_insn(OP_SET_ADDR, rd=0, imm40=off_C),
        encode_insn(OP_SET_ADDR, rd=1, imm40=off_A),
        encode_insn(OP_SET_ADDR, rd=2, imm40=off_W),
        encode_insn(OP_SET_ADDR, rd=3, imm40=off_S),
        encode_insn(OP_CUBE_GEMM_FP8, rd=0, rs0=1, rs1=2, rs2=3, imm40=(M << 26) | (N << 13) | K),
        encode_insn(OP_SYNC_BARRIER, rd=7),
        encode_insn(OP_SET_ADDR, rd=4, imm40=off_O),
        encode_insn(OP_VEC_ARGMAX, rd=4, rs0=0, imm40=(M << 20) | N),
        encode_insn(OP_SYNC_BARRIER, rd=7),
        encode_insn(OP_HALT),
    ]
    fw = tmp_path / "fp8_argmax.aethernpu"
    with open(fw, "wb") as f:
        f.write(struct.pack("<8sIIQQ", b"AETHNPU1", 1, len(code), ddr_sz, 4096))
        for w in code:
            f.write(struct.pack("<Q", w))
    in_b = tmp_path / "in.bin"
    out_b = tmp_path / "out.bin"
    in_b.write_bytes(ddr)

    res = subprocess.run([str(ISS_BIN), str(fw), "--ddr-in", str(in_b), "--ddr-out", str(out_b)], text=True, capture_output=True, check=True)
    stats = json.loads(res.stdout.strip().splitlines()[-1])
    out_bytes = out_b.read_bytes()
    C_got = np.frombuffer(out_bytes, dtype=np.float32, count=M * N, offset=off_C).reshape(M, N)
    arg_got = np.frombuffer(out_bytes, dtype=np.int32, count=M, offset=off_O)
    np.testing.assert_allclose(C_got, C_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(arg_got, arg_ref)
    assert stats["insns_executed"] == len(code)


@pytest.mark.skipif(not (HAS_LLVM19 and HAS_AETHER_OPT and SERVE_BIN.is_file() and RT_SHARED.is_file()), reason="Requires LLVM-19, aether-opt, aether-serve, libaether_rt_shared.so")
def test_route_k_c99_continuous_batching_and_openai_http_sse_server(tmp_path: Path):
    """Compile ONE Route J dynamic-T/B 2-layer FP8 Qwen3 `.so` and verify:
    1. Pure-C99 `aether-serve <pkg.json> --llm-dynamic --requests 3` (zero Python Continuous Batching);
    2. Live OpenAI-compatible HTTP/1.1 server (`GET /health`, `GET /v1/models`, `POST /v1/completions`,
       and `POST /v1/chat/completions` with real `stream=True` SSE chunks ending in `[DONE]`)!
    """
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, SymbolicDim, TensorType, ops
    from aether.models.qwen3.config import Qwen3Config
    from aether.models.qwen3.paged_model import PagedQwen3ForCausalLM
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.x86.compile_x86 import compile_midend_to_so
    from tools.aether_openai_server import C99ContinuousBatchingBackend, make_openai_server

    dev = DeviceRef.CPU(0)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        quant_method="fp8", weight_block_size=(128, 128),
    )
    T, B = SymbolicDim("T"), SymbolicDim("B")
    model = PagedQwen3ForCausalLM(cfg, dtype=DType.f32, device=dev, return_argmax=True)
    inputs = [
        TensorType(DType.i32, [T], device=dev), TensorType(DType.i32, [T], device=dev),
        TensorType(DType.i32, [T], device=dev), TensorType(DType.i32, [B, 4], device=dev),
        TensorType(DType.i32, [B], device=dev), TensorType(DType.i32, [B + 1], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        inputs.append(BufferType(DType.f32, [16, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))
        inputs.append(BufferType(DType.f32, [16, 16, cfg.num_key_value_heads, cfg.head_dim], device=dev))

    with Graph("qwen3_2l_route_k", inputs) as g:
        ops.assume(T, "le", 32)
        ops.assume(B, "le", 16)
        g.output(model(*g.inputs))
    bc = tmp_path / "qwen3_k.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, fuse_dequant_matmul=True, static_plan=True)
    x86 = compile_midend_to_so(mid["midend_manifest_path"], tmp_path / "x86")

    pkg_dir = Path(x86["shared_library"]).parent
    pkg_p = pkg_dir / "qwen3_k.pkg.json"
    pkg_p.write_text(json.dumps({
        "package_version": "aether.package.v1",
        "backend": "x86_cpu",
        "target_id": "x86_64",
        "runtime_abi_path": Path(x86["runtime_abi_path"]).name,
        "artifact_path": Path(x86["shared_library"]).name,
    }, indent=2), encoding="utf-8")

    # 1. Pure-C99 zero-Python `aether-serve --llm-dynamic` multi-request Continuous Batching!
    serve_res = subprocess.run(
        [str(SERVE_BIN), str(pkg_p), "--llm-dynamic", "--requests", "3"],
        text=True, capture_output=True, check=True,
    )
    assert "llm_step=1 | seqs=3 (pf=3 dec=0)" in serve_res.stdout
    assert "fin=3 | kv=0/16" in serve_res.stdout  # All KV blocks cleanly reclaimed!

    # 2. Live OpenAI-compatible HTTP/1.1 + SSE streaming server backed by `libaether_rt_shared.so`!
    be = C99ContinuousBatchingBackend(pkg_p, vocab_size=256, max_batch_tokens=32, max_active_seqs=8)
    srv = make_openai_server(be, "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            assert json.loads(r.read())["data"][0]["id"] == "aether-qwen3-dynamic"

        # Non-streaming POST /v1/completions
        req1 = urllib.request.Request(
            f"{base}/v1/completions",
            data=json.dumps({"prompt": "hello", "max_tokens": 3, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req1, timeout=15) as r:
            body1 = json.loads(r.read())
            assert body1["object"] == "text_completion"
            assert body1["usage"]["completion_tokens"] == 3
            assert len(body1["choices"][0]["token_ids"]) == 3

        # Streaming SSE POST /v1/chat/completions
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=15) as r:
            sse_text = r.read().decode("utf-8")
        data_lines = [ln for ln in sse_text.splitlines() if ln.startswith("data: ")]
        assert len(data_lines) == 4  # 3 token chunks + [DONE]
        assert data_lines[-1] == "data: [DONE]"
        first_chunk = json.loads(data_lines[0][len("data: "):])
        assert first_chunk["object"] == "chat.completion.chunk"
    finally:
        srv.shutdown()
        srv.server_close()
        be.close()


def test_repo_complexity_auditor_and_new_code_hygiene():
    """Verify repo-wide complexity auditor runs cleanly and new Route B/K code maintains low CC."""
    from tools.complexity_audit import audit_repository

    rep = audit_repository(REPO_ROOT)
    s = rep["summary"]
    assert s["total_core_files"] >= 150
    assert s["green_pct"] >= 85.0, f"Too many high-complexity functions: green_pct={s['green_pct']}"
    assert s["avg_cc"] <= 9.0, f"Mean CC too high: {s['avg_cc']}"

    # Every function in our new Route B & Route K C99/Python files must remain cleanly modular!
    for f in rep["top_cc_hotspots"]:
        assert f["file"] not in (
            "src/runtime/lib/NPU/aether_npu_iss.c",
            "src/runtime/lib/Serving/aether_llm_engine.c",
            "tools/aether_openai_server.py",
        ), f"New Route B/K file appeared in Top-15 complexity hotspots: {f}"
