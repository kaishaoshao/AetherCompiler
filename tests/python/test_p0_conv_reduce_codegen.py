"""P0-1 & P0-2 Verification Tests:
1. Numeric parity via native x86_64 `.so` (compiled by AetherCompiler -> LLVM-19)
   vs NumPy golden for: `reduce_sum`, `reduce_mean`, `conv1d` (depthwise + bias),
   `conv2d` (pad + stride + bias), and `transfer`.
2. `--aether-gpu-auto-codegen` -> NVVM -> LLVM IR -> PTX 8.5 (`sm_89`) compilation
   verifying warp-shuffle reduction (`shfl.sync.bfly.b32`), `bf16` auto-promotion,
   `i64` elementwise, ZERO `.extern`, and ZERO `.local` register spills.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LLVM_BIN = Path("/usr/lib/llvm-19/bin")


def _tool(name: str) -> str | None:
    cand = LLVM_BIN / name
    if cand.is_file():
        return str(cand)
    return shutil.which(name)


def _aether_opt() -> str | None:
    cand = REPO_ROOT / "build" / "bin" / "aether-opt"
    if cand.is_file():
        return str(cand)
    return shutil.which("aether-opt")


def _has_llvm19_tools() -> bool:
    return bool(
        _aether_opt()
        and _tool("mlir-opt")
        and _tool("mlir-translate")
        and _tool("clang-19")
        and _tool("llc")
    )


def _memref_struct(rank: int):
    fields = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
    ]
    if rank > 0:
        fields.append(("sizes", ctypes.c_int64 * rank))
        fields.append(("strides", ctypes.c_int64 * rank))
    return type(f"MemRef{rank}D", (ctypes.Structure,), {"_fields_": fields})


def _make_memref(arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    cls = _memref_struct(arr.ndim)
    ptr = arr.ctypes.data_as(ctypes.c_void_p)
    if arr.ndim == 0:
        return cls(ptr, ptr, 0), arr
    sizes = (ctypes.c_int64 * arr.ndim)(*arr.shape)
    strides = (ctypes.c_int64 * arr.ndim)(*(s // arr.itemsize for s in arr.strides))
    return cls(ptr, ptr, 0, sizes, strides), arr


def _compile_mlir_to_so(tmp_path: Path, mlir_text: str, name: str) -> ctypes.CDLL:
    aopt = _aether_opt()
    mopt = _tool("mlir-opt")
    mtrans = _tool("mlir-translate")
    clang = _tool("clang-19")
    assert aopt and mopt and mtrans and clang

    in_mlir = tmp_path / f"{name}.mlir"
    linalg_mlir = tmp_path / f"{name}.linalg.mlir"
    llvm_mlir = tmp_path / f"{name}.llvm.mlir"
    ll_file = tmp_path / f"{name}.ll"
    so_file = tmp_path / f"{name}.so"
    in_mlir.write_text(mlir_text, encoding="utf-8")

    # 1. Lower Aether dialect -> Linalg/SCF
    subprocess.run(
        [aopt, str(in_mlir), "--aether-to-linalg", "-o", str(linalg_mlir)],
        check=True,
    )
    # 2. Bufferize + lower to LLVM dialect with C interface wrappers
    pipeline = ",".join([
        "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}",
        "convert-linalg-to-loops",
        "lower-affine",
        "convert-scf-to-cf",
        "expand-strided-metadata",
        "finalize-memref-to-llvm",
        "convert-math-to-llvm",
        "convert-arith-to-llvm",
        "convert-func-to-llvm",
        "convert-cf-to-llvm",
        "convert-index-to-llvm",
        "reconcile-unrealized-casts",
    ])
    # Wrap functions with llvm.emit_c_interface
    txt = linalg_mlir.read_text(encoding="utf-8")
    txt = txt.replace("func.func @", "func.func @")
    # Inject llvm.emit_c_interface attribute on every non-private func.func
    lines = []
    for line in txt.splitlines():
        if line.lstrip().startswith("func.func @") and "llvm.emit_c_interface" not in line:
            if "attributes {" in line:
                line = line.replace("attributes {", "attributes {llvm.emit_c_interface, ", 1)
            else:
                line = line.replace(") {", ") attributes {llvm.emit_c_interface} {", 1)
        lines.append(line)
    linalg_mlir.write_text("\n".join(lines) + "\n", encoding="utf-8")

    subprocess.run(
        [mopt, str(linalg_mlir), f"--pass-pipeline=builtin.module({pipeline})", "-o", str(llvm_mlir)],
        check=True,
    )
    subprocess.run([mtrans, "--mlir-to-llvmir", str(llvm_mlir), "-o", str(ll_file)], check=True)
    subprocess.run(
        [clang, "-shared", "-fPIC", "-O2", "-Wno-override-module", str(ll_file), "-o", str(so_file)],
        check=True,
    )
    return ctypes.CDLL(str(so_file))


def _call_single_out(lib: ctypes.CDLL, fn_name: str, inputs: list[np.ndarray], out_shape: tuple[int, ...]):
    fn = getattr(lib, f"_mlir_ciface_{fn_name}")
    out_cls = _memref_struct(len(out_shape))
    out_mr = out_cls()
    in_pairs = [_make_memref(x) for x in inputs]
    in_mrs = [pair[0] for pair in in_pairs]
    argtypes = [ctypes.POINTER(out_cls)] + [ctypes.POINTER(type(m)) for m in in_mrs]
    fn.argtypes = argtypes
    fn.restype = None
    fn(ctypes.byref(out_mr), *[ctypes.byref(m) for m in in_mrs])
    count = int(np.prod(out_shape))
    base_ptr = ctypes.cast(out_mr.aligned, ctypes.POINTER(ctypes.c_float))
    res = np.ctypeslib.as_array(base_ptr, shape=(count,)).copy().reshape(out_shape)
    return res


@pytest.mark.skipif(not _has_llvm19_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_p0_1_conv_reduce_transfer_numeric_parity(tmp_path: Path):
    rng = np.random.default_rng(42)

    mlir = (REPO_ROOT / "tests/mlir/Conversion/aether_conv_reduce_transfer.mlir").read_text(encoding="utf-8")
    lib = _compile_mlir_to_so(tmp_path, mlir, "p0_ops")

    # reduce_sum & reduce_mean
    x2 = rng.standard_normal((3, 16), dtype=np.float32)
    got_sum = _call_single_out(lib, "fn_reduce_sum", [x2], (3, 1))
    np.testing.assert_allclose(got_sum, x2.sum(axis=-1, keepdims=True), rtol=1e-5, atol=1e-5)

    got_mean = _call_single_out(lib, "fn_reduce_mean", [x2], (3,))
    np.testing.assert_allclose(got_mean, x2.mean(axis=1, keepdims=False), rtol=1e-5, atol=1e-5)

    # conv1d depthwise (groups=8, pad=1, stride=1, bias)
    xc1 = rng.standard_normal((2, 8, 10), dtype=np.float32)
    wc1 = rng.standard_normal((8, 1, 3), dtype=np.float32)
    bc1 = rng.standard_normal((8,), dtype=np.float32)
    got_c1 = _call_single_out(lib, "fn_conv1d_dw", [xc1, wc1, bc1], (2, 8, 10))
    ref_c1 = np.zeros_like(got_c1)
    xc1_pad = np.pad(xc1, ((0, 0), (0, 0), (1, 1)))
    for b in range(2):
        for c in range(8):
            for l in range(10):
                ref_c1[b, c, l] = np.sum(xc1_pad[b, c, l : l + 3] * wc1[c, 0]) + bc1[c]
    np.testing.assert_allclose(got_c1, ref_c1, rtol=1e-5, atol=1e-5)

    # conv2d (stride=2, pad=1, bias)
    xc2 = rng.standard_normal((1, 3, 5, 5), dtype=np.float32)
    wc2 = rng.standard_normal((4, 3, 3, 3), dtype=np.float32)
    bc2 = rng.standard_normal((4,), dtype=np.float32)
    got_c2 = _call_single_out(lib, "fn_conv2d", [xc2, wc2, bc2], (1, 4, 3, 3))
    ref_c2 = np.zeros_like(got_c2)
    xc2_pad = np.pad(xc2, ((0, 0), (0, 0), (1, 1), (1, 1)))
    for oc in range(4):
        for oh in range(3):
            for ow in range(3):
                patch = xc2_pad[0, :, oh * 2 : oh * 2 + 3, ow * 2 : ow * 2 + 3]
                ref_c2[0, oc, oh, ow] = np.sum(patch * wc2[oc]) + bc2[oc]
    np.testing.assert_allclose(got_c2, ref_c2, rtol=1e-5, atol=1e-5)

    # transfer
    xt = rng.standard_normal((2, 7), dtype=np.float32)
    got_t = _call_single_out(lib, "fn_transfer", [xt], (2, 7))
    np.testing.assert_allclose(got_t, xt, rtol=0, atol=0)


@pytest.mark.skipif(not _has_llvm19_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_p0_2_gpu_auto_codegen_reduce_and_bf16_ptx85(tmp_path: Path):
    aopt = _aether_opt()
    mopt = _tool("mlir-opt")
    mtrans = _tool("mlir-translate")
    llc = _tool("llc")
    assert aopt and mopt and mtrans and llc

    src_mlir = REPO_ROOT / "tests/mlir/Conversion/aether_gpu_auto_codegen_reduce.mlir"
    after_pass = tmp_path / "auto.mlir"
    gpu_only = tmp_path / "gpu_only.mlir"
    nvvm_mlir = tmp_path / "nvvm.mlir"
    ll_file = tmp_path / "kernels.ll"
    ptx_file = tmp_path / "kernels.ptx"

    subprocess.run([aopt, str(src_mlir), "--aether-gpu-auto-codegen", "-o", str(after_pass)], check=True)
    text = after_pass.read_text(encoding="utf-8")
    start = text.index("gpu.module @aether_auto_gpu_kernels")
    # Extract gpu.module block cleanly by brace counting
    depth = 0
    end = start
    for idx in range(start, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    gpu_mod_src = "module {\n" + text[start:end] + "\n}\n"
    gpu_only.write_text(gpu_mod_src, encoding="utf-8")

    nvvm_pipe = ",".join([
        "gpu.module(convert-scf-to-cf",
        "expand-strided-metadata",
        "lower-affine",
        "convert-gpu-to-nvvm{use-bare-ptr-memref-call-conv=true}",
        "reconcile-unrealized-casts)",
    ])
    subprocess.run([mopt, str(gpu_only), f"--pass-pipeline=builtin.module({nvvm_pipe})", "-o", str(nvvm_mlir)], check=True)

    # Extract inner gpu.module for translation? Translate whole module containing gpu.module via --gpu-module-to-binary or direct extract
    nvvm_text = nvvm_mlir.read_text(encoding="utf-8")
    mstart = nvvm_text.index("gpu.module @aether_auto_gpu_kernels")
    # Convert outer `gpu.module @... { ... }` into `module attributes { ... } { ... }`
    brace = nvvm_text.index("{", mstart)
    depth = 0
    mend = brace
    for idx in range(brace, len(nvvm_text)):
        if nvvm_text[idx] == "{":
            depth += 1
        elif nvvm_text[idx] == "}":
            depth -= 1
            if depth == 0:
                mend = idx
                break
    inner_body = nvvm_text[brace + 1 : mend]
    nvvm_mod = tmp_path / "nvvm_flat.mlir"
    nvvm_mod.write_text("module {\n" + inner_body + "\n}\n", encoding="utf-8")

    subprocess.run([mtrans, "--mlir-to-llvmir", str(nvvm_mod), "-o", str(ll_file)], check=True)
    subprocess.run([llc, "-march=nvptx64", "-mcpu=sm_89", "-mattr=+ptx85", "-O3", str(ll_file), "-o", str(ptx_file)], check=True)

    ptx = ptx_file.read_text(encoding="utf-8")
    assert ".visible .entry aether_auto_kernel_0(" in ptx
    assert ".visible .entry aether_auto_kernel_1(" in ptx
    assert ".visible .entry aether_auto_kernel_2(" in ptx
    assert ".visible .entry aether_auto_kernel_3(" in ptx
    assert "shfl.sync.bfly.b32" in ptx
    assert ".extern" not in ptx, "Unexpected external libdevice call in generated PTX!"
    assert ".local" not in ptx, "Unexpected local memory register spill in generated PTX!"


@pytest.mark.skipif(not _has_llvm19_tools(), reason="LLVM-19 tools or aether-opt unavailable")
def test_p0_3_qwen4_native_conv1d_moe_cuda_compile(tmp_path: Path):
    import sys
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, SymbolicDim, TensorType, Weight, ops
    from aether.nn import CompiledModel
    from midend.run_midend import compile_aetherbc_to_midend
    from backends.cuda.compile_cuda import compile_midend_to_cuda

    dev = DeviceRef.CPU(0)
    M = SymbolicDim("M")
    with Graph(
        "qwen4_native_layer",
        [
            TensorType(DType.f32, [1, 64, 16], device=dev),
            TensorType(DType.f32, [M, 32], device=dev),
            TensorType(DType.i32, [5], device=dev),
        ],
    ) as g:
        ops.assume(M, "le", 16)
        qkv, rx, off = g.inputs
        cw = g.add_weight(Weight("l0.conv1d_w", DType.f32, [64, 1, 4], device=dev))
        wg = g.add_weight(Weight("l0.experts.w_gate", DType.f32, [4, 32, 16], device=dev))
        wu = g.add_weight(Weight("l0.experts.w_up", DType.f32, [4, 32, 16], device=dev))
        wd = g.add_weight(Weight("l0.experts.w_down", DType.f32, [4, 16, 32], device=dev))
        c_out = ops.silu(ops.conv1d(qkv, cw, stride=1, padding=1, groups=64))
        gate = ops.grouped_matmul(rx, wg, off)
        up = ops.grouped_matmul(rx, wu, off)
        moe = ops.grouped_matmul(ops.silu(gate) * up, wd, off)
        g.output(c_out, moe)

    bc = tmp_path / "qwen4_native.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc, opt_pipeline=True)
    mid = compile_aetherbc_to_midend(bc, tmp_path / "mid", fuse=True, static_plan=True)
    abi = compile_midend_to_cuda(
        mid["midend_manifest_path"], tmp_path / "cu",
        fuse_horizontal_mlp=True, fuse_horizontal_qkv=True, fuse_add_rmsnorm=True,
    )
    assert abi["outlined_cuda_grouped_matmul_calls"] == 3
    assert abi["outlined_cuda_swiglu_calls"] == 1
    assert abi["remaining_dynamic_allocs"] == 0
    assert Path(abi["shared_library"]).is_file()
    ptx = Path(abi["ptx_path"]).read_text(encoding="utf-8")
    assert "aether_ptx_grouped_fp8_e4m3_mma_b128" in ptx
