"""Pluggable Backend: Contract #2 (`.mid.mlir`) -> AetherNPU-64 v1.0 Binary Firmware (`.aethernpu`).

Strictly isolated from frontend (`aether.models`, `aether.nn`, `aether.graph`, `aether.interpreter`).
Consumes ONLY Contract #2 (`midend_manifest.json` + `.mid.mlir`), emits 64-bit binary
instructions executed bit-accurately by the pure-C99 ISS (`build/bin/aether-npu-iss`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
ISS_BIN = REPO_ROOT / "build" / "bin" / "aether-npu-iss"

# Opcode constants matching `runtime/include/aether/npu_isa.h`
OP_NOP = 0x00
OP_SET_ADDR = 0x01
OP_SET_SHAPE = 0x02
OP_SET_IMM32 = 0x03
OP_HALT = 0x04
OP_DMA_LOAD = 0x10
OP_DMA_STORE = 0x11
OP_CUBE_GEMM_F32 = 0x20
OP_CUBE_GEMM_FP8 = 0x21
OP_VEC_ADD_F32 = 0x30
OP_VEC_MUL_F32 = 0x31
OP_VEC_SILU_F32 = 0x32
OP_VEC_SWIGLU_F32 = 0x33
OP_VEC_RMSNORM = 0x34
OP_VEC_SOFTMAX = 0x35
OP_VEC_ARGMAX = 0x36
OP_VEC_EMBED = 0x37
OP_SYNC_BARRIER = 0x40


def encode_insn(op: int, rd: int = 0, rs0: int = 0, rs1: int = 0, rs2: int = 0, imm40: int = 0) -> int:
    return (
        ((op & 0xFF) << 56)
        | ((rd & 0xF) << 52)
        | ((rs0 & 0xF) << 48)
        | ((rs1 & 0xF) << 44)
        | ((rs2 & 0xF) << 40)
        | (imm40 & 0xFFFFFFFFFF)
    )


def _dtype_bytes(dt: str) -> int:
    return 1 if dt in ("i8", "u8", "fp8_e4m3fn") else (8 if dt in ("f64", "i64") else 4)


def _align64(x: int) -> int:
    return (x + 63) & ~63


def _parse_memref_type(ty: str) -> tuple[list[int], str]:
    m = re.match(r"memref<([^>]+)>", ty.strip())
    if not m:
        return [], "f32"
    parts = m.group(1).split("x")
    dt = parts[-1]
    dims = [int(d) if d.isdigit() else -1 for d in parts[:-1]]
    return dims, dt


def _parse_func_args_and_views(mlir_text: str) -> tuple[dict[str, tuple[list[int], str]], dict[str, tuple[int, list[int], str]]]:
    """Extract `%argN` types and static workspace `memref.view` offsets from `.mid.mlir`."""
    arg_types: dict[str, tuple[list[int], str]] = {}
    m_fn = re.search(r"func\.func\s+@\w+\(([^)]*)\)", mlir_text)
    if m_fn:
        for item in m_fn.group(1).split(","):
            mm = re.search(r"(%arg\d+)\s*:\s*(memref<[^>]+>)", item)
            if mm:
                arg_types[mm.group(1)] = _parse_memref_type(mm.group(2))

    consts: dict[str, int] = {}
    for cm in re.finditer(r"(%[\w\d_]+)\s*=\s*arith\.constant\s+(\d+)\s*:\s*index", mlir_text):
        consts[cm.group(1)] = int(cm.group(2))

    views: dict[str, tuple[int, list[int], str]] = {}
    for vm in re.finditer(
        r"(%[\w\d_]+)\s*=\s*memref\.view\s+%arg\d+\[(%[\w\d_]+)\]\[\]\s*:\s*memref<[^>]+>\s+to\s+(memref<[^>]+>)",
        mlir_text,
    ):
        off = consts.get(vm.group(2), 0)
        dims, dt = _parse_memref_type(vm.group(3))
        views[vm.group(1)] = (off, dims, dt)
    return arg_types, views


def _emit_dma_staging(code: list[int], ddr_addr: int, nbytes: int, sram_off: int = 0) -> None:
    """Emit async DDR -> SRAM staging DMA load + barrier for hardware realism."""
    code.append(encode_insn(OP_SET_ADDR, rd=12, imm40=sram_off))
    code.append(encode_insn(OP_SET_ADDR, rd=13, imm40=ddr_addr))
    code.append(encode_insn(OP_SET_IMM32, rd=14, imm40=nbytes))
    code.append(encode_insn(OP_DMA_LOAD, rd=12, rs0=13, rs1=14))
    code.append(encode_insn(OP_SYNC_BARRIER, rd=1))


def compile_midend_to_npu_isa(
    midend_manifest_path: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Compile Contract #2 (`midend_manifest.json` + `.mid.mlir`) -> binary `.aethernpu` firmware."""
    manifest_p = Path(midend_manifest_path).resolve()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    mid_mlir_p = Path(manifest["mid_mlir_path"])
    mlir_text = mid_mlir_p.read_text(encoding="utf-8")

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = mid_mlir_p.name.replace(".mid.mlir", "")

    arg_types, views = _parse_func_args_and_views(mlir_text)
    abi = manifest.get("abi") or {"func_name": manifest.get("func_name", "main"), "num_user_inputs": manifest.get("num_user_inputs", 0), "user_inputs": [], "weight_args": [], "outputs": []}
    ws_bytes = int(manifest.get("memory_plan", {}).get("workspace_bytes", 0))

    # Build deterministic 64B-aligned DDR address map for all func args + workspace views
    ddr_map: dict[str, int] = {}
    tensor_layout: dict[str, dict[str, Any]] = {}
    cur_off = 0
    all_specs = (
        [("input", i, s) for i, s in enumerate(abi["user_inputs"])]
        + [("weight", i, s) for i, s in enumerate(abi["weight_args"])]
        + [("output", i, s) for i, s in enumerate(abi["outputs"])]
    )
    for arg_idx, (kind, local_i, spec) in enumerate(all_specs):
        sym = f"%arg{arg_idx}"
        dims = [int(d) for d in spec["dims"]]
        dt = spec["dtype"]
        nbytes = math.prod(dims) * _dtype_bytes(dt) if all(d > 0 for d in dims) else 64
        ddr_map[sym] = cur_off
        key = spec.get("name") or f"{kind}_{local_i}"
        tensor_layout[key] = {
            "kind": kind, "arg_index": arg_idx, "sym": sym,
            "offset": cur_off, "nbytes": nbytes, "dims": dims, "dtype": dt,
        }
        cur_off = _align64(cur_off + nbytes)

    ws_ddr_base = cur_off
    if ws_bytes > 0:
        cur_off = _align64(cur_off + ws_bytes)
    for vsym, (voff, vdims, vdt) in views.items():
        ddr_map[vsym] = ws_ddr_base + voff
        arg_types[vsym] = (vdims, vdt)

    # Track 2D `memref.subview %base[0, col_off] [R, C] [1, 1]` for horizontal Gate|Up SwiGLU
    subviews: dict[str, tuple[str, int, int, int]] = {}
    for sm in re.finditer(
        r"(%[\w\d_]+)\s*=\s*memref\.subview\s+(%[\w\d_]+)\[0,\s*(\d+)\]\s*\[(\d+),\s*(\d+)\]",
        mlir_text,
    ):
        subviews[sm.group(1)] = (sm.group(2), int(sm.group(3)), int(sm.group(4)), int(sm.group(5)))

    # Also allocate DDR backing for any direct `memref.alloc` buffers
    for am in re.finditer(r"(%[\w\d_]+)\s*=\s*memref\.alloc\(\)[^{]*:\s*(memref<[^>]+>)", mlir_text):
        asym = am.group(1)
        adims, adt = _parse_memref_type(am.group(2))
        nb = math.prod(adims) * _dtype_bytes(adt) if all(d > 0 for d in adims) else 64
        ddr_map[asym] = cur_off
        arg_types[asym] = (adims, adt)
        cur_off = _align64(cur_off + nb)

    # Emit 64-bit AetherNPU-64 instruction stream by walking MLIR ops in program order
    code: list[int] = []
    op_counts: dict[str, int] = {"gemm_f32": 0, "add": 0, "mul": 0, "silu": 0, "swiglu": 0, "rmsnorm": 0, "softmax": 0, "dma": 0}
    max_sram_needed = 4096

    lines = mlir_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()

        # 1. linalg.matmul ins(%A, %B) outs(%C)
        m_mm = re.match(
            r"linalg\.matmul\s+ins\((%[\w\d_]+),\s*(%[\w\d_]+)\s*:\s*memref<[^>]+>,\s*memref<[^>]+>\)\s+outs\((%[\w\d_]+)\s*:\s*memref<[^>]+>\)",
            ln,
        )
        if m_mm:
            a_s, b_s, c_s = m_mm.group(1), m_mm.group(2), m_mm.group(3)
            a_dims, _ = arg_types[a_s]
            b_dims, _ = arg_types[b_s]
            M, K, N = a_dims[0], a_dims[1], b_dims[1]
            # Stage B weights into SRAM (DMA modeling) + execute Cube FP32 GEMM
            w_bytes = K * N * 4
            max_sram_needed = max(max_sram_needed, _align64(w_bytes))
            _emit_dma_staging(code, ddr_map[b_s], w_bytes, 0)
            op_counts["dma"] += 1
            code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[c_s]))
            code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[a_s]))
            code.append(encode_insn(OP_SET_ADDR, rd=2, imm40=ddr_map[b_s]))
            code.append(encode_insn(OP_SET_SHAPE, rd=3, imm40=((M & 0xFFFFF) << 20) | (N & 0xFFFFF)))
            code.append(encode_insn(OP_CUBE_GEMM_F32, rd=0, rs0=1, rs1=2, rs2=3, imm40=(K & 0xFFFFFFFF)))
            code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
            op_counts["gemm_f32"] += 1
            i += 1
            continue

        # 2. linalg.generic (RMSNorm / Softmax / SiLU / SwiGLU / Add / Mul)
        if ln.startswith("linalg.generic"):
            block_lines = [ln]
            depth = ln.count("{") - ln.count("}")
            j = i + 1
            while j < len(lines) and depth > 0:
                bl = lines[j]
                block_lines.append(bl)
                depth += bl.count("{") - bl.count("}")
                j += 1
            blk = "\n".join(block_lines)
            ins_m = re.search(r"ins\(([^)]+)\)", blk)
            outs_m = re.search(r"outs\(([^)]+)\)", blk)
            ins_syms = re.findall(r"%[\w\d_]+", ins_m.group(1).split(":")[0]) if ins_m else []
            outs_syms = re.findall(r"%[\w\d_]+", outs_m.group(1).split(":")[0]) if outs_m else []

            if outs_syms and outs_syms[0] in ddr_map:
                out_s = outs_syms[0]
                odims, _ = arg_types[out_s]
                numel = math.prod(odims) if all(d > 0 for d in odims) else 0

                if 'aether.semantic_op = "rms_norm"' in blk and len(ins_syms) >= 3:
                    x_s, w_s = ins_syms[0], ins_syms[2]
                    eps_m = re.search(r"aether\.norm_eps\s*=\s*([0-9eE.+-]+)", blk)
                    eps_val = float(eps_m.group(1)) if eps_m else 1e-6
                    eps_bits = struct.unpack("<I", struct.pack("<f", eps_val))[0]
                    M, H = odims[0], odims[1]
                    code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                    code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[x_s]))
                    code.append(encode_insn(OP_SET_ADDR, rd=2, imm40=ddr_map[w_s]))
                    code.append(encode_insn(OP_SET_IMM32, rd=3, imm40=eps_bits))
                    code.append(encode_insn(OP_VEC_RMSNORM, rd=0, rs0=1, rs1=2, rs2=3, imm40=((M & 0xFFFFF) << 20) | (H & 0xFFFFF)))
                    code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
                    op_counts["rmsnorm"] += 1
                elif "math.exp" in blk and "arith.divf" in blk and len(ins_syms) == 2 and "arith.mulf" in blk:
                    g_s, u_s = ins_syms[0], ins_syms[1]
                    if g_s in subviews and u_s in subviews and subviews[g_s][0] == subviews[u_s][0]:
                        base_s, _, rows, cols = subviews[g_s]
                        code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                        code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[base_s]))
                        code.append(encode_insn(OP_VEC_SWIGLU_F32, rd=0, rs0=1, rs1=1, rs2=1, imm40=((rows & 0xFFFFF) << 20) | (cols & 0xFFFFF)))
                    else:
                        code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                        code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[g_s]))
                        code.append(encode_insn(OP_SET_ADDR, rd=2, imm40=ddr_map[u_s]))
                        code.append(encode_insn(OP_VEC_SWIGLU_F32, rd=0, rs0=1, rs1=2, imm40=numel))
                    code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
                    op_counts["swiglu"] += 1
                elif "math.exp" in blk and "arith.divf" in blk and len(ins_syms) == 1:
                    x_s = ins_syms[0]
                    code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                    code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[x_s]))
                    code.append(encode_insn(OP_VEC_SILU_F32, rd=0, rs0=1, imm40=numel))
                    code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
                    op_counts["silu"] += 1
                elif "arith.addf" in blk and len(ins_syms) == 2 and "reduction" not in blk:
                    code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                    code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[ins_syms[0]]))
                    code.append(encode_insn(OP_SET_ADDR, rd=2, imm40=ddr_map[ins_syms[1]]))
                    code.append(encode_insn(OP_VEC_ADD_F32, rd=0, rs0=1, rs1=2, imm40=numel))
                    code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
                    op_counts["add"] += 1
                elif "arith.mulf" in blk and len(ins_syms) == 2 and "reduction" not in blk:
                    code.append(encode_insn(OP_SET_ADDR, rd=0, imm40=ddr_map[out_s]))
                    code.append(encode_insn(OP_SET_ADDR, rd=1, imm40=ddr_map[ins_syms[0]]))
                    code.append(encode_insn(OP_SET_ADDR, rd=2, imm40=ddr_map[ins_syms[1]]))
                    code.append(encode_insn(OP_VEC_MUL_F32, rd=0, rs0=1, rs1=2, imm40=numel))
                    code.append(encode_insn(OP_SYNC_BARRIER, rd=7))
                    op_counts["mul"] += 1
            i = j
            continue

        # 3. memref.copy %src, %dst -> DMA roundtrip via SRAM (or direct DDR copy via SRAM)
        m_cp = re.match(r"memref\.copy\s+(%[\w\d_]+),\s*(%[\w\d_]+)\s*:", ln)
        if m_cp and m_cp.group(1) in ddr_map and m_cp.group(2) in ddr_map:
            s_sym, d_sym = m_cp.group(1), m_cp.group(2)
            dims, dt = arg_types[d_sym]
            nb = math.prod(dims) * _dtype_bytes(dt)
            max_sram_needed = max(max_sram_needed, _align64(nb))
            code.append(encode_insn(OP_SET_ADDR, rd=12, imm40=0))
            code.append(encode_insn(OP_SET_ADDR, rd=13, imm40=ddr_map[s_sym]))
            code.append(encode_insn(OP_SET_IMM32, rd=14, imm40=nb))
            code.append(encode_insn(OP_DMA_LOAD, rd=12, rs0=13, rs1=14))
            code.append(encode_insn(OP_SYNC_BARRIER, rd=1))
            code.append(encode_insn(OP_SET_ADDR, rd=15, imm40=ddr_map[d_sym]))
            code.append(encode_insn(OP_DMA_STORE, rd=15, rs0=12, rs1=14))
            code.append(encode_insn(OP_SYNC_BARRIER, rd=1))
            op_counts["dma"] += 2
        i += 1

    code.append(encode_insn(OP_HALT))

    # Serialize binary `.aethernpu` v1 firmware
    fw_path = out_root / f"{stem}.aethernpu"
    ddr_total = max(4096, cur_off)
    hdr = struct.pack("<8sIIQQ", b"AETHNPU1", 1, len(code), ddr_total, max_sram_needed)
    with open(fw_path, "wb") as f:
        f.write(hdr)
        for w in code:
            f.write(struct.pack("<Q", w))

    # Generate human-readable disassembly `.s` if ISS binary is present
    asm_path = out_root / f"{stem}.npu.s"
    if ISS_BIN.is_file():
        dis = subprocess.run([str(ISS_BIN), str(fw_path), "--disasm"], text=True, capture_output=True, check=True)
        asm_path.write_text(dis.stdout, encoding="utf-8")

    abi_out = {
        "backend": "npu_isa",
        "isa_version": "AetherNPU-64 v1.0",
        "firmware_path": str(fw_path),
        "asm_path": str(asm_path),
        "num_insns": len(code),
        "ddr_bytes": ddr_total,
        "sram_bytes": max_sram_needed,
        "op_counts": op_counts,
        "tensor_layout": tensor_layout,
        "abi": abi,
    }
    abi_path = out_root / f"{stem}.npu_isa.abi.json"
    abi_path.write_text(json.dumps(abi_out, indent=2), encoding="utf-8")
    mlir_txt = mid_mlir_p.read_text(encoding="utf-8")
    abi_out["custom_symbols"] = sorted(set(re.findall(r'aether\.custom_symbol\s*=\s*"([^"]+)"', mlir_txt)))
    abi_out["semantic_ops"] = sorted(set(re.findall(r'aether\.semantic_op\s*=\s*"([^"]+)"', mlir_txt)))
    abi_out["runtime_abi_path"] = str(abi_path)
    return abi_out


def execute_npu_isa_firmware(
    npu_abi_path: str | Path,
    inputs: list[np.ndarray],
    weights: dict[str, np.ndarray],
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run compiled `.aethernpu` firmware bit-accurately on pure-C99 `aether-npu-iss`."""
    meta = json.loads(Path(npu_abi_path).read_text(encoding="utf-8"))
    ddr = bytearray(meta["ddr_bytes"])
    layout = meta["tensor_layout"]

    for i, arr in enumerate(inputs):
        info = layout[f"input_{i}"]
        raw = np.ascontiguousarray(arr).tobytes()
        ddr[info["offset"] : info["offset"] + len(raw)] = raw

    for wname, arr in weights.items():
        if wname in layout:
            info = layout[wname]
            raw = np.ascontiguousarray(arr).tobytes()
            ddr[info["offset"] : info["offset"] + len(raw)] = raw

    with tempfile.TemporaryDirectory(prefix="aether_npu_iss_") as td:
        in_bin = Path(td) / "ddr_in.bin"
        out_bin = Path(td) / "ddr_out.bin"
        in_bin.write_bytes(ddr)
        res = subprocess.run(
            [str(ISS_BIN), meta["firmware_path"], "--ddr-in", str(in_bin), "--ddr-out", str(out_bin)],
            text=True, capture_output=True, check=True,
        )
        stats = json.loads(res.stdout.strip().splitlines()[-1])
        ddr_out = out_bin.read_bytes()

    outputs: list[np.ndarray] = []
    out_idx = 0
    while f"output_{out_idx}" in layout:
        info = layout[f"output_{out_idx}"]
        dt = np.int32 if info["dtype"] == "i32" else np.float32
        arr = np.frombuffer(ddr_out, dtype=dt, count=math.prod(info["dims"]), offset=info["offset"]).reshape(info["dims"]).copy()
        outputs.append(arr)
        out_idx += 1
    return outputs, stats
