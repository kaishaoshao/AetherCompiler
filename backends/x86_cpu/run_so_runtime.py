"""Standalone Native `.so` Runtime (Pure Python `ctypes` + `numpy`, ZERO `aether` or `torch` imports).

Demonstrates how a downstream NPU / CPU runtime consumes ONLY:
  1. `lib<name>.so` + `<name>.runtime_abi.json` (compiled from `.aetherbc`)
  2. `<name>.weights_plan.json` (L3 offline weight packing plan emitted by frontend)
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_DTYPE_MAP = {
    "f32": (np.float32, ctypes.c_float),
    "f64": (np.float64, ctypes.c_double),
    "i64": (np.int64, ctypes.c_int64),
    "i32": (np.int32, ctypes.c_int32),
    "i8": (np.int8, ctypes.c_int8),
    "u8": (np.uint8, ctypes.c_uint8),
}


def apply_weight_plan_numpy(
    raw_weights: Mapping[str, np.ndarray],
    weight_plan: Sequence[Mapping[str, Any]],
    *,
    drop_consumed: bool = False,
) -> dict[str, np.ndarray]:
    """Self-contained NumPy offline weight packer (zero dependency on `aether.weights`)."""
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


def _make_memref_descriptor(arr: np.ndarray, mlir_dtype: str):
    """Build standard MLIR C-interface `StridedMemRefType<T, Rank>` ctypes struct."""
    np_dt, c_elem = _DTYPE_MAP[mlir_dtype]
    # Keep raw bit pattern if uint8 -> i8 (e.g. UE8M0 exponents)
    if arr.dtype == np.uint8 and np_dt == np.int8:
        arr = np.ascontiguousarray(arr.view(np.int8))
    else:
        arr = np.ascontiguousarray(arr, dtype=np_dt)
    rank = arr.ndim
    elem_size = arr.dtype.itemsize
    strides_elems = [s // elem_size for s in arr.strides]

    class MemRefDescriptor(ctypes.Structure):
        _fields_ = [
            ("allocated", ctypes.POINTER(c_elem)),
            ("aligned", ctypes.POINTER(c_elem)),
            ("offset", ctypes.c_int64),
            ("sizes", ctypes.c_int64 * rank),
            ("strides", ctypes.c_int64 * rank),
        ]

    ptr = arr.ctypes.data_as(ctypes.POINTER(c_elem))
    desc = MemRefDescriptor(
        allocated=ptr,
        aligned=ptr,
        offset=0,
        sizes=(ctypes.c_int64 * rank)(*arr.shape),
        strides=(ctypes.c_int64 * rank)(*strides_elems),
    )
    return arr, desc


class StandaloneAetherSoRuntime:
    """Zero-frontend-dependency native `.so` executor for compiled `.aetherbc` graphs."""

    def __init__(
        self,
        runtime_abi_path: str | Path,
        raw_weights: Mapping[str, np.ndarray],
        *,
        weights_plan_path: str | Path | None = None,
    ):
        self.abi = json.loads(Path(runtime_abi_path).read_text(encoding="utf-8"))
        self.lib = ctypes.CDLL(self.abi["shared_library"])
        self.fn = getattr(self.lib, self.abi["c_symbol"])
        self.fn.restype = None

        if weights_plan_path is not None and Path(weights_plan_path).is_file():
            plan = json.loads(Path(weights_plan_path).read_text(encoding="utf-8"))
            self.weights = apply_weight_plan_numpy(raw_weights, plan, drop_consumed=True)
        else:
            self.weights = {k: np.ascontiguousarray(v) for k, v in raw_weights.items()}

        # Validate every required weight declared by the compiled .so ABI
        for wspec in self.abi["weight_args"]:
            if wspec["name"] not in self.weights:
                raise KeyError(
                    f"Missing compiled weight '{wspec['name']}' required by {self.abi['c_symbol']}"
                )

    def execute(
        self,
        user_inputs: Sequence[np.ndarray],
        output_shapes: Sequence[tuple[int, ...]],
    ) -> list[np.ndarray]:
        if len(user_inputs) != self.abi["num_user_inputs"]:
            raise ValueError(
                f"Expected {self.abi['num_user_inputs']} user inputs, got {len(user_inputs)}"
            )
        if len(output_shapes) != len(self.abi["outputs"]):
            raise ValueError(
                f"Expected {len(self.abi['outputs'])} output shapes, got {len(output_shapes)}"
            )

        keep_alive = []
        c_ptrs = []

        # 1. User inputs
        for arr, spec in zip(user_inputs, self.abi["user_inputs"]):
            a, desc = _make_memref_descriptor(arr, spec["dtype"])
            keep_alive.extend([a, desc])
            c_ptrs.append(ctypes.byref(desc))

        # 2. Hoisted external weights in exact compiled ABI order
        for wspec in self.abi["weight_args"]:
            a, desc = _make_memref_descriptor(self.weights[wspec["name"]], wspec["dtype"])
            keep_alive.extend([a, desc])
            c_ptrs.append(ctypes.byref(desc))

        # 3. Pre-allocated output buffers (--buffer-results-to-out-params)
        outputs: list[np.ndarray] = []
        for shp, ospec in zip(output_shapes, self.abi["outputs"]):
            np_dt = _DTYPE_MAP[ospec["dtype"]][0]
            out_arr = np.zeros(shp, dtype=np_dt)
            a, desc = _make_memref_descriptor(out_arr, ospec["dtype"])
            keep_alive.extend([a, desc])
            c_ptrs.append(ctypes.byref(desc))
            outputs.append(a)

        # 4. Optional static workspaces allocated by Midend `--aether-static-memory-plan`
        sram_ws_bytes = int(self.abi.get("sram_workspace_bytes", self.abi.get("workspace_bytes", 0)))
        ddr_ws_bytes = int(self.abi.get("ddr_workspace_bytes", 0))
        if sram_ws_bytes > 0:
            ws_sram = np.zeros((sram_ws_bytes,), dtype=np.int8)
            a, desc = _make_memref_descriptor(ws_sram, "i8")
            keep_alive.extend([a, desc])
            c_ptrs.append(ctypes.byref(desc))
        if ddr_ws_bytes > 0:
            ws_ddr = np.zeros((ddr_ws_bytes,), dtype=np.int8)
            a, desc = _make_memref_descriptor(ws_ddr, "i8")
            keep_alive.extend([a, desc])
            c_ptrs.append(ctypes.byref(desc))

        self.fn(*c_ptrs)
        return outputs
