"""Standalone RISC-V 64-bit QEMU Runner (Pure stdlib + NumPy, ZERO `aether` or `torch` imports)."""
from __future__ import annotations

import json
import os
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


def _parse_mem_telemetry(stderr_bytes: bytes) -> dict[str, int]:
    import re
    text = stderr_bytes.decode("utf-8", errors="ignore")
    m = re.search(
        r"AETHER_RV_MEM\s+peak_bytes=(\d+)\s+total_alloc_bytes=(\d+)\s+arena_hwm_bytes=(\d+)\s+alloc_count=(\d+)\s+free_count=(\d+)\s+model_peak_bytes=(\d+)\s+model_alloc_count=(\d+)\s+model_free_count=(\d+)",
        text,
    )
    if not m:
        return {}
    return {
        "peak_bytes": int(m.group(1)),
        "total_alloc_bytes": int(m.group(2)),
        "arena_hwm_bytes": int(m.group(3)),
        "alloc_count": int(m.group(4)),
        "free_count": int(m.group(5)),
        "model_peak_bytes": int(m.group(6)),
        "model_alloc_count": int(m.group(7)),
        "model_free_count": int(m.group(8)),
        "threads": int(mt.group(1)) if (mt := re.search(r"threads=(\d+)", text)) else 1,
    }


def _find_qemu_riscv64() -> str:
    local_q = Path.home() / ".local" / "bin" / "qemu-riscv64"
    if local_q.is_file():
        return str(local_q)
    found = shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")
    if found:
        return found
    raise FileNotFoundError("qemu-riscv64 not found in PATH or ~/.local/bin")


def run_riscv_elf(
    runtime_abi_path: str | Path,
    user_inputs: Sequence[np.ndarray],
    raw_weights: Mapping[str, np.ndarray],
    output_shapes: Sequence[tuple[int, ...]],
    *,
    weights_plan_path: str | Path | None = None,
    qemu_bin: str | None = None,
    telemetry_out: dict[str, int] | None = None,
    num_threads: int | None = None,
) -> list[np.ndarray]:
    """Execute a compiled static RISC-V 64-bit ELF inside `qemu-riscv64` via binary stdin/stdout."""
    abi = json.loads(Path(runtime_abi_path).read_text(encoding="utf-8"))
    qemu = qemu_bin or _find_qemu_riscv64()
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

    run_env = None
    if num_threads is not None:
        run_env = os.environ.copy()
        run_env["AETHER_RV_THREADS"] = str(int(num_threads))
    proc = subprocess.run(cmd, input=b"".join(chunks), capture_output=True, check=True, env=run_env)
    if telemetry_out is not None:
        telemetry_out.clear()
        telemetry_out.update(_parse_mem_telemetry(proc.stderr))
    raw_out = proc.stdout

    outputs: list[np.ndarray] = []
    off = 0
    for shp, ospec in zip(output_shapes, abi["outputs"]):
        np_dt = _NP_DTYPE[ospec["dtype"]]
        cnt = int(np.prod(shp)) if len(shp) > 0 else 1
        nbytes = cnt * np.dtype(np_dt).itemsize
        arr = np.frombuffer(raw_out, dtype=np_dt, count=cnt, offset=off).reshape(shp).copy()
        off += nbytes
        outputs.append(arr)

    # Copy back any mutated in-place `!aether.buffer` (memref) arguments into caller's NumPy arrays!
    for i, spec in enumerate(abi["user_inputs"]):
        if spec.get("is_buffer", False):
            buf_arr = user_inputs[i]
            np_dt = _NP_DTYPE[spec["dtype"]]
            cnt = int(buf_arr.size)
            nbytes = cnt * np.dtype(np_dt).itemsize
            updated = np.frombuffer(raw_out, dtype=np_dt, count=cnt, offset=off).reshape(buf_arr.shape)
            buf_arr[...] = updated
            off += nbytes

    assert off == len(raw_out), f"Output byte mismatch: consumed {off} vs got {len(raw_out)}"
    return outputs
