"""Standalone RISC-V 64-bit QEMU Runner (Pure stdlib + NumPy, ZERO `aether` or `torch` imports)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np

_NP_DTYPE = {
    "f32": np.float32,
    "f64": np.float64,
    "i64": np.int64,
    "i32": np.int32,
    "i8": np.int8,
    "i1": np.uint8,
}


def apply_weight_plan_numpy(
    raw_weights: Mapping[str, np.ndarray],
    weight_plan: Sequence[Mapping[str, Any]],
    *,
    drop_consumed: bool = False,
) -> dict[str, np.ndarray]:
    packed: dict[str, np.ndarray] = {k: np.ascontiguousarray(v) for k, v in raw_weights.items()}
    consumed: set[str] = set()
    for entry in weight_plan:
        dst = str(entry["dst"])
        op = str(entry["op"])
        sources = [str(s) for s in entry["sources"]]
        if op == "transpose":
            perm = [int(p) for p in entry["perm"]]
            packed[dst] = np.ascontiguousarray(np.transpose(packed[sources[0]], axes=perm))
            consumed.add(sources[0])
        elif op == "concat":
            axis = int(entry["axis"])
            packed[dst] = np.ascontiguousarray(np.concatenate([packed[s] for s in sources], axis=axis))
            consumed.update(sources)
        else:
            raise NotImplementedError(f"Unsupported weight_plan op: {op}")
    if drop_consumed:
        produced = {str(e["dst"]) for e in weight_plan}
        for k in consumed - produced:
            packed.pop(k, None)
    return packed


def run_riscv_elf(
    runtime_abi_path: str | Path,
    user_inputs: Sequence[np.ndarray],
    raw_weights: Mapping[str, np.ndarray],
    output_shapes: Sequence[tuple[int, ...]],
    *,
    weights_plan_path: str | Path | None = None,
    qemu_bin: str | None = None,
) -> list[np.ndarray]:
    """Execute a compiled static RISC-V 64-bit ELF inside `qemu-riscv64` via binary stdin/stdout."""
    abi = json.loads(Path(runtime_abi_path).read_text(encoding="utf-8"))
    qemu = qemu_bin or shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")
    if not qemu:
        raise FileNotFoundError("qemu-riscv64 not found in PATH")

    if weights_plan_path is not None and Path(weights_plan_path).is_file():
        plan = json.loads(Path(weights_plan_path).read_text(encoding="utf-8"))
        weights = apply_weight_plan_numpy(raw_weights, plan, drop_consumed=True)
    else:
        weights = {k: np.ascontiguousarray(v) for k, v in raw_weights.items()}

    # Pack stdin stream: for each input & weight: int64[rank] shape + raw contiguous bytes;
    # then for each output: int64[rank] shape only.
    chunks: list[bytes] = []
    for arr, spec in zip(user_inputs, abi["user_inputs"]):
        np_dt = _NP_DTYPE[spec["dtype"]]
        a = np.ascontiguousarray(arr.view(np.int8) if (arr.dtype == np.uint8 and np_dt == np.int8) else np.asarray(arr, dtype=np_dt))
        if len(spec["dims"]) > 0:
            chunks.append(np.array(a.shape, dtype=np.int64).tobytes())
        chunks.append(a.tobytes())

    for wspec in abi["weight_args"]:
        w_raw = weights[wspec["name"]]
        np_dt = _NP_DTYPE[wspec["dtype"]]
        a = np.ascontiguousarray(w_raw.view(np.int8) if (w_raw.dtype == np.uint8 and np_dt == np.int8) else np.asarray(w_raw, dtype=np_dt))
        if len(wspec["dims"]) > 0:
            chunks.append(np.array(a.shape, dtype=np.int64).tobytes())
        chunks.append(a.tobytes())

    for shp in output_shapes:
        if len(shp) > 0:
            chunks.append(np.array(shp, dtype=np.int64).tobytes())

    cmd = [qemu]
    if abi.get("target_arch") == "rv64gcv":
        cmd.extend(["-cpu", f"rv64,v=true,vlen={abi.get('vlen_bits', 256)}"])
    cmd.append(abi["elf_path"])

    proc = subprocess.run(cmd, input=b"".join(chunks), capture_output=True, check=True)
    raw_out = proc.stdout

    outputs: list[np.ndarray] = []
    off = 0
    for shp, ospec in zip(output_shapes, abi["outputs"]):
        np_dt = _NP_DTYPE[ospec["dtype"]]
        nbytes = int(np.prod(shp)) * np.dtype(np_dt).itemsize
        arr = np.frombuffer(raw_out, dtype=np_dt, count=int(np.prod(shp)), offset=off).reshape(shp).copy()
        off += nbytes
        outputs.append(arr)
    assert off == len(raw_out), f"Output byte mismatch: consumed {off} vs got {len(raw_out)}"
    return outputs
