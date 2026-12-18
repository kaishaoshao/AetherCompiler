#!/usr/bin/env python3
"""Pack HuggingFace Safetensors weights into a 64-byte-aligned zero-copy `.aetherw` v1 bundle
matching the exact tensor names, dtypes, and folded shapes required by a compiled `abi.json`.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

AETHER_DTYPE_CODE = {
    "f32": 0,
    "f64": 1,
    "i64": 2,
    "i32": 3,
    "i8": 4,
    "u8": 5,
    "fp8_e4m3fn": 4,
}


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _load_safetensors_index(model_dir: Path) -> tuple[dict[str, tuple[Path, dict]], dict[Path, int]]:
    index_json = model_dir / "model.safetensors.index.json"
    if index_json.is_file():
        wm = json.loads(index_json.read_text(encoding="utf-8"))["weight_map"]
        sf_files = sorted({model_dir / v for v in wm.values()})
    else:
        sf_files = sorted(model_dir.glob("*.safetensors"))
    tensors: dict[str, tuple[Path, dict]] = {}
    data_starts: dict[Path, int] = {}
    for sf in sf_files:
        with open(sf, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_starts[sf] = 8 + hlen
        for k, meta in hdr.items():
            if k != "__metadata__":
                tensors[k] = (sf, meta)
    return tensors, data_starts


def _read_tensor(sf: Path, data_start: int, meta: dict) -> np.ndarray:
    off0, off1 = meta["data_offsets"]
    shape = tuple(meta["shape"])
    dt = meta["dtype"]
    with open(sf, "rb") as f:
        f.seek(data_start + off0)
        raw = f.read(off1 - off0)
    if dt == "BF16":
        return _bf16_bytes_to_f32(raw, shape)
    if dt == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dt == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dt in ("F8_E4M3", "I8", "U8"):
        return np.frombuffer(raw, dtype=np.int8).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {dt}")


def pack_hf_to_aetherw(hf_dir: Path, abi_json_path: Path, out_path: Path) -> dict:
    abi = json.loads(abi_json_path.read_text(encoding="utf-8"))
    weight_args = abi["weight_args"]
    tensors, data_starts = _load_safetensors_index(hf_dir)

    records: list[tuple[str, int, tuple[int, ...], bytes]] = []
    for wa in weight_args:
        name = wa["name"]
        exp_shape = tuple(wa.get("dims", wa.get("shape")))
        exp_dtype = wa.get("dtype", wa.get("mlir_dtype"))
        src_name = name
        force_transpose = False
        if src_name.endswith("#transpose_1_0"):
            src_name = src_name[:-len("#transpose_1_0")]
            force_transpose = True
        if src_name not in tensors and src_name == "lm_head.weight" and "model.embed_tokens.weight" in tensors:
            src_name = "model.embed_tokens.weight"
        if src_name not in tensors:
            raise KeyError(f"Weight {name!r} (src={src_name!r}) not found in {hf_dir}")
        sf, meta = tensors[src_name]
        arr = _read_tensor(sf, data_starts[sf], meta)

        # Apply explicit `#transpose_1_0` from frontend `aether.weight_plan`, OR transpose [out, in] -> [in, out]
        if force_transpose or (arr.shape != exp_shape and arr.ndim == 2 and arr.T.shape == exp_shape):
            arr = np.ascontiguousarray(arr.T)
        if arr.shape != exp_shape:
            raise ValueError(f"Weight {name!r} shape mismatch: got {arr.shape}, expected {exp_shape}")

        if exp_dtype == "f32":
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        elif exp_dtype in ("i8", "fp8_e4m3fn"):
            arr = np.ascontiguousarray(arr.view(np.int8))
        elif exp_dtype == "i32":
            arr = np.ascontiguousarray(arr, dtype=np.int32)
        elif exp_dtype == "i64":
            arr = np.ascontiguousarray(arr, dtype=np.int64)
        else:
            raise ValueError(f"Unsupported ABI dtype {exp_dtype} for {name}")

        records.append((name, AETHER_DTYPE_CODE[exp_dtype], exp_shape, arr.tobytes()))

    return _write_aetherw_records(records, out_path)


def _write_aetherw_records(
    records: list[tuple[str, int, tuple[int, ...], bytes]], out_path: Path
) -> dict:
    hdr_fmt = "<8sIIQQ"
    entry_fmt = "<128sii8qQQ"
    hdr_sz = struct.calcsize(hdr_fmt)
    entry_sz = struct.calcsize(entry_fmt)
    toc_end = hdr_sz + len(records) * entry_sz
    data_offset = (toc_end + 63) & ~63

    offsets = []
    cur = data_offset
    for _, _, _, blob in records:
        offsets.append(cur)
        cur = (cur + len(blob) + 63) & ~63
    total_bytes = cur

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack(hdr_fmt, b"AETHERW1", 1, len(records), data_offset, total_bytes))
        for (name, dt_code, shape, blob), off in zip(records, offsets):
            nb = name.encode("utf-8")[:127]
            nb = nb + b"\x00" * (128 - len(nb))
            sh8 = list(shape) + [0] * (8 - len(shape))
            f.write(struct.pack(entry_fmt, nb, dt_code, len(shape), *sh8, off, len(blob)))
        pad = data_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        for (_, _, _, blob), off in zip(records, offsets):
            if f.tell() < off:
                f.write(b"\x00" * (off - f.tell()))
            f.write(blob)
        if f.tell() < total_bytes:
            f.write(b"\x00" * (total_bytes - f.tell()))

    return {"num_tensors": len(records), "total_bytes": total_bytes, "path": str(out_path)}


def pack_arrays_to_aetherw(
    arrays: dict[str, np.ndarray], abi_json_path: Path, out_path: Path
) -> dict:
    """Pack in-memory NumPy arrays matching an ABI manifest into a 64B-aligned `.aetherw` bundle."""
    abi = json.loads(abi_json_path.read_text(encoding="utf-8"))
    records: list[tuple[str, int, tuple[int, ...], bytes]] = []
    for wa in abi["weight_args"]:
        name = wa["name"]
        exp_shape = tuple(wa.get("dims", wa.get("shape")))
        exp_dtype = wa.get("dtype", wa.get("mlir_dtype"))
        arr = np.ascontiguousarray(arrays[name])
        if arr.shape != exp_shape:
            raise ValueError(f"Weight {name!r} shape mismatch: got {arr.shape}, expected {exp_shape}")
        if exp_dtype == "f32":
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        elif exp_dtype in ("i8", "fp8_e4m3fn"):
            arr = np.ascontiguousarray(arr.view(np.int8))
        elif exp_dtype == "i32":
            arr = np.ascontiguousarray(arr, dtype=np.int32)
        elif exp_dtype == "i64":
            arr = np.ascontiguousarray(arr, dtype=np.int64)
        else:
            raise ValueError(f"Unsupported ABI dtype {exp_dtype} for {name}")
        records.append((name, AETHER_DTYPE_CODE[exp_dtype], exp_shape, arr.tobytes()))
    return _write_aetherw_records(records, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack HF safetensors -> .aetherw zero-copy mmap bundle")
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--abi-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    info = pack_hf_to_aetherw(Path(args.hf_dir), Path(args.abi_json), Path(args.out))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
