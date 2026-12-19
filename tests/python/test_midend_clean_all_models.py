"""Midend Completeness Verification Suite:
1. Native x86_64 `.so` numeric parity vs NumPy/reference golden for:
   - `mxfp4` (packed `u8` + UE8M0 E8M0 scale, group=[1, 32])
   - `awq_int4` (AutoAWQ `[0, 16, 4, 20, 8, 24, 12, 28]` + `qzeros`)
   - `matmul` with folded `broadcast_to` RHS (dynamic `[B, M, K] @ broadcast([K, N])`)
2. Full `compile_aetherbc_to_midend` (aether-to-linalg -> one-shot-bufferize ->
   linalg-fuse -> static-memory-plan) across ALL 11 model families in `models/`!
"""
from __future__ import annotations

import ctypes
import inspect
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LLVM_BIN = Path("/usr/lib/llvm-19/bin")


def _tool(name: str) -> str | None:
    cand = LLVM_BIN / name
    return str(cand) if cand.is_file() else shutil.which(name)


def _aether_opt() -> str | None:
    cand = REPO_ROOT / "build" / "bin" / "aether-opt"
    return str(cand) if cand.is_file() else shutil.which("aether-opt")


def _has_tools() -> bool:
    return bool(_aether_opt() and _tool("mlir-opt") and _tool("mlir-translate") and _tool("clang-19"))


def _mr_cls(rank: int):
    fields = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64)]
    if rank > 0:
        fields += [("sizes", ctypes.c_int64 * rank), ("strides", ctypes.c_int64 * rank)]
    return type(f"MR{rank}", (ctypes.Structure,), {"_fields_": fields})


def _to_mr(arr: np.ndarray):
    arr = np.ascontiguousarray(arr)
    cls = _mr_cls(arr.ndim)
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    sizes = (ctypes.c_int64 * arr.ndim)(*arr.shape)
    strides = (ctypes.c_int64 * arr.ndim)(*(s // arr.itemsize for s in arr.strides))
    return cls(ptr, ptr, 0, sizes, strides), arr


def _compile_mlir_to_so(tmp_path: Path, mlir_text: str, name: str) -> ctypes.CDLL:
    in_p = tmp_path / f"{name}.mlir"
    lin_p = tmp_path / f"{name}.lin.mlir"
    llvm_p = tmp_path / f"{name}.llvm.mlir"
    ll_p = tmp_path / f"{name}.ll"
    so_p = tmp_path / f"{name}.so"
    in_p.write_text(mlir_text, encoding="utf-8")
    subprocess.run([_aether_opt(), str(in_p), "--aether-to-linalg", "-o", str(lin_p)], check=True)
    lines = []
    for line in lin_p.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("func.func @") and "llvm.emit_c_interface" not in line:
            line = line.replace("attributes {", "attributes {llvm.emit_c_interface, ", 1)
        lines.append(line)
    lin_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pipe = ",".join([
        "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}",
        "convert-linalg-to-loops", "lower-affine", "convert-scf-to-cf",
        "expand-strided-metadata", "finalize-memref-to-llvm", "convert-math-to-llvm",
        "convert-arith-to-llvm", "convert-func-to-llvm", "convert-cf-to-llvm",
        "convert-index-to-llvm", "reconcile-unrealized-casts",
    ])
    subprocess.run([_tool("mlir-opt"), str(lin_p), f"--pass-pipeline=builtin.module({pipe})", "-o", str(llvm_p)], check=True)
    subprocess.run([_tool("mlir-translate"), "--mlir-to-llvmir", str(llvm_p), "-o", str(ll_p)], check=True)
    stub_c = tmp_path / f"{name}_stub.c"
    stub_c.write_text(
        "#include <stdint.h>\n"
        "typedef struct { float *alloc; float *align; int64_t off; int64_t sz[2]; int64_t st[2]; } MR2F;\n"
        "void _mlir_ciface_aether_custom_vendor_my_op(const MR2F *in, const MR2F *out) {\n"
        "  for (int64_t i = 0; i < in->sz[0]; ++i)\n"
        "    for (int64_t j = 0; j < in->sz[1]; ++j)\n"
        "      out->align[out->off + i * out->st[0] + j * out->st[1]] =\n"
        "        2.0f * in->align[in->off + i * in->st[0] + j * in->st[1]];\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run([_tool("clang-19"), "-shared", "-fPIC", "-O2", "-Wno-override-module", str(ll_p), str(stub_c), "-o", str(so_p)], check=True)
    return ctypes.CDLL(str(so_p))


def _invoke_sret(lib: ctypes.CDLL, name: str, inputs: list[np.ndarray], out_shape: tuple[int, ...]) -> np.ndarray:
    fn = getattr(lib, f"_mlir_ciface_{name}")
    out_cls = _mr_cls(len(out_shape))
    out_mr = out_cls()
    in_pairs = [_to_mr(a) for a in inputs]
    fn.argtypes = [ctypes.POINTER(out_cls)] + [ctypes.POINTER(type(m)) for m, _ in in_pairs]
    fn.restype = None
    fn(ctypes.byref(out_mr), *[ctypes.byref(m) for m, _ in in_pairs])
    n = int(np.prod(out_shape))
    ptr = ctypes.cast(out_mr.aligned, ctypes.POINTER(ctypes.c_float))
    return np.ctypeslib.as_array(ptr, shape=(n,)).copy().reshape(out_shape)


@pytest.mark.skipif(not _has_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_midend_mxfp4_awq_and_folded_bcast_matmul_parity(tmp_path: Path):
    mlir = (REPO_ROOT / "tests/mlir/Conversion/aether_midend_complete_ops.mlir").read_text(encoding="utf-8")
    lib = _compile_mlir_to_so(tmp_path, mlir, "mid_complete")
    rng = np.random.default_rng(7)

    # 1. MXFP4 packed u8 + UE8M0
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    q_mx = rng.integers(0, 256, size=(4, 16), dtype=np.uint8)
    s_mx = rng.integers(124, 130, size=(4, 1), dtype=np.uint8)
    got_mx = _invoke_sret(lib, "test_mxfp4_dequant", [q_mx, s_mx], (4, 32))
    lo = lut[q_mx & 0xF]
    hi = lut[(q_mx >> 4) & 0xF]
    ref_mx = np.stack([lo, hi], axis=-1).reshape(4, 32) * (2.0 ** (s_mx.astype(np.float32) - 127.0))
    np.testing.assert_allclose(got_mx, ref_mx, rtol=1e-6, atol=1e-6)

    # 2. AWQ INT4 ([0, 16, 4, 20, 8, 24, 12, 28] + qzeros)
    q_awq = rng.integers(0, 0x7FFFFFFF, size=(4, 2), dtype=np.int32)
    z_awq = rng.integers(0, 0x7FFFFFFF, size=(2, 2), dtype=np.int32)
    s_awq = rng.uniform(0.05, 0.5, size=(2, 16)).astype(np.float32)
    got_awq = _invoke_sret(lib, "test_awq_int4_dequant", [q_awq, s_awq, z_awq], (4, 16))
    shifts = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype=np.int32)
    qw_u = ((q_awq[..., None] >> shifts) & 0xF).reshape(4, 16).astype(np.float32)
    qz_u = ((z_awq[..., None] >> shifts) & 0xF).reshape(2, 16).astype(np.float32)
    ref_awq = (qw_u - np.repeat(qz_u, 2, axis=0)) * np.repeat(s_awq, 2, axis=0)
    np.testing.assert_allclose(got_awq, ref_awq, rtol=1e-5, atol=1e-5)

    # 3. Folded broadcast_to RHS matmul (dynamic B=3, M=5)
    a3 = rng.standard_normal((3, 5, 8), dtype=np.float32)
    w2 = rng.standard_normal((8, 4), dtype=np.float32)
    got_mm = _invoke_sret(lib, "test_folded_bcast_matmul", [a3, w2], (3, 5, 4))
    ref_mm = a3 @ w2
    np.testing.assert_allclose(got_mm, ref_mm, rtol=1e-5, atol=1e-5)

    # 4. rebind + modular call + external custom op DPS (2x scale via linked C stub!)
    xc = rng.standard_normal((5, 8), dtype=np.float32)
    got_cust = _invoke_sret(lib, "test_rebind_call_custom", [xc], (5, 8))
    np.testing.assert_allclose(got_cust, 2.0 * xc, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not _has_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_all_11_model_families_compile_through_midend(tmp_path: Path):
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from aether.dtype import DType, DeviceRef
    from aether.graph import BufferType, Graph, SymbolicDim, TensorType
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend

    dev = DeviceRef.NPU(0)
    B, S = SymbolicDim("B"), SymbolicDim("S")

    def kv(n_l, n_kv, hd, max_s=64):
        return [BufferType(DType.f32, [max_s, n_kv, hd], device=dev) for _ in range(2 * n_l)]

    builders = {}

    def _qwen3():
        from aether.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
        m = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8), dtype=DType.f32, device=dev)
        with Graph("qwen3", [TensorType(DType.i64, [S], device=dev), *kv(2, 2, 8), TensorType(DType.i64, [], device=dev)]) as g:
            g.output(m(g.inputs[0], g.inputs[-1], *g.inputs[1:-1]))
        return g
    builders["qwen3"] = _qwen3

    def _qwen4():
        from aether.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM
        m = Qwen4MoeForCausalLM(Qwen4MoeConfig.tiny(), dtype=DType.f32, device=dev)
        with Graph("qwen4_dyn", [TensorType(DType.i64, [B, S], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["qwen4_moe"] = _qwen4

    def _ds_v4():
        from aether.models.deepseek_v4 import DeepSeekV4Config, DeepSeekV4ForCausalLM
        m = DeepSeekV4ForCausalLM(DeepSeekV4Config.tiny())
        with Graph("ds_v4", [TensorType(DType.i64, [1, 4], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["deepseek_v4"] = _ds_v4

    def _kimi_k3():
        from aether.models.kimi_k3 import KimiK3Config, KimiK3ForCausalLM
        m = KimiK3ForCausalLM(KimiK3Config.tiny())
        with Graph("kimi_k3", [TensorType(DType.i64, [1, 4], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["kimi_k3"] = _kimi_k3

    def _granite():
        from aether.models.granite_moe import GraniteMoeConfig, GraniteMoeForCausalLM
        cfg = GraniteMoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2)
        m = GraniteMoeForCausalLM(cfg, dtype=DType.f32, device=dev)
        hd = cfg.hidden_size // cfg.num_attention_heads
        with Graph("granite", [TensorType(DType.i64, [S], device=dev), *kv(2, 2, hd), TensorType(DType.i64, [], device=dev)]) as g:
            g.output(m(g.inputs[0], g.inputs[-1], *g.inputs[1:-1]))
        return g
    builders["granite_moe"] = _granite

    def _awq():
        from aether.models.qwen2_awq import Qwen2AWQConfig, Qwen2AWQForCausalLM
        cfg = Qwen2AWQConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, group_size=16)
        m = Qwen2AWQForCausalLM(cfg, dtype=DType.f32, device=dev)
        hd = cfg.hidden_size // cfg.num_attention_heads
        with Graph("qwen2_awq", [TensorType(DType.i64, [S], device=dev), *kv(2, 2, hd), TensorType(DType.i64, [], device=dev)]) as g:
            g.output(m(g.inputs[0], g.inputs[-1], *g.inputs[1:-1]))
        return g
    builders["qwen2_awq"] = _awq

    def _mamba():
        from aether.models.mamba import MambaConfig, MambaForCausalLM
        sig = inspect.signature(MambaConfig)
        kw = {k: v for k, v in dict(vocab_size=64, hidden_size=32, num_hidden_layers=2, state_size=8, conv_kernel=4).items() if k in sig.parameters}
        cfg = MambaConfig(**kw)
        m = MambaForCausalLM(cfg, dtype=DType.f32, device=dev)
        st = []
        for _ in range(2):
            st += [BufferType(DType.f32, [cfg.intermediate_size, cfg.conv_kernel], device=dev), BufferType(DType.f32, [cfg.intermediate_size, cfg.state_size], device=dev)]
        with Graph("mamba", [TensorType(DType.i64, [S], device=dev), *st]) as g:
            g.output(m(g.inputs[0], *g.inputs[1:]))
        return g
    builders["mamba"] = _mamba

    def _ds_moe():
        from aether.models.deepseek_moe import DeepSeekMoEConfig, DeepSeekMoEBlock
        sig = inspect.signature(DeepSeekMoEConfig)
        kw = {k: v for k, v in dict(hidden_size=32, intermediate_size=16, moe_intermediate_size=16, num_experts=4, n_shared_experts=1, num_experts_per_tok=2, top_k=2).items() if k in sig.parameters}
        m = DeepSeekMoEBlock(DeepSeekMoEConfig(**kw), layer_idx=0, device=dev)
        with Graph("ds_moe", [TensorType(DType.f32, [4, 32], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["deepseek_moe"] = _ds_moe

    def _vit():
        from aether.models.vit import ViTConfig, ViTForImageClassification
        m = ViTForImageClassification(ViTConfig(image_size=16, patch_size=4, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_labels=10), dtype=DType.f32, device=dev)
        with Graph("vit", [TensorType(DType.f32, [1, 3, 16, 16], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["vit"] = _vit

    def _whisper():
        from aether.models.whisper import WhisperConfig, WhisperEncoder
        cfg = WhisperConfig(vocab_size=64, d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64, decoder_layers=2, decoder_attention_heads=4, decoder_ffn_dim=64, num_mel_bins=16, max_source_positions=8, max_target_positions=8)
        m = WhisperEncoder(cfg, device=dev)
        with Graph("whisper", [TensorType(DType.f32, [1, 16, 16], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["whisper"] = _whisper

    def _smolvlm():
        from aether.models.smolvlm import SmolVLMConfig, SmolVLMVisionProjector
        cfg = SmolVLMConfig(vision_image_size=16, vision_patch_size=4, vision_hidden_size=32, vision_intermediate_size=64, vision_num_layers=1, vision_num_heads=4, scale_factor=2, text_hidden_size=32, text_intermediate_size=64, text_num_layers=1, text_num_heads=4, text_num_kv_heads=2, text_head_dim=8)
        m = SmolVLMVisionProjector(cfg, dtype=DType.f32, device=dev)
        with Graph("smolvlm", [TensorType(DType.f32, [1, 3, 16, 16], device=dev)]) as g:
            g.output(m(g.inputs[0]))
        return g
    builders["smolvlm"] = _smolvlm

    assert len(builders) == 11
    for name, fn in builders.items():
        g = fn()
        sub = tmp_path / name
        sub.mkdir()
        bc = sub / f"{name}.aetherbc"
        CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
        mid = compile_aetherbc_to_midend(bc, sub / "mid", fuse=True, static_plan=True)
        mid_ir = Path(mid["mid_mlir_path"]).read_text(encoding="utf-8")
        # Zero residual `aether.*` dialect ops (attributes & sanitized custom symbols excluded)
        for line in mid_ir.splitlines():
            st = line.strip()
            assert not st.startswith('"aether.'), f"{name}: unlowered op: {st}"
            assert " = aether." not in st, f"{name}: unlowered op: {st}"
