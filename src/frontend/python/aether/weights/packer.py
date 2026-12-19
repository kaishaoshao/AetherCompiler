"""Offline & Runtime Weight Packing Plan Executor for L3 Fused `.aetherbc` Contracts.

打通「前端 L3 图优化（权重转置折叠 / QKV & Gate+Up 水平融合）-> 离线权重预打包 -> 真实 NPU Runtime 加载」闭环：
  1. `extract_weight_plan(bytecode_or_path)`: 直接从 `.aetherbc` 二进制契约中提取 `aether.weight_plan`；
  2. `apply_weight_plan(raw_weights, weight_plan)`: 按拓扑顺序执行 `transpose` / `concat`（兼容 PyTorch Tensor 与 NumPy ndarray），
     生成优化后 `.aetherbc` 所需的全部派生外部权重！
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def extract_weight_plan(bytecode_or_path: bytes | str | Path) -> list[dict[str, Any]]:
    """直接从 `.aetherbc` 字节流或文件路径提取 C++ MLIR-19 固化的 `aether.weight_plan`。"""
    from aether.graph.native_bridge import _load_native_core

    data = Path(bytecode_or_path).read_bytes() if isinstance(bytecode_or_path, (str, Path)) else bytecode_or_path
    core = _load_native_core()
    ctx = core.Context()
    return list(core.extract_weight_plan_from_bytecode(ctx, data))


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch")


def apply_weight_plan(
    raw_weights: Mapping[str, Any],
    weight_plan: Sequence[Mapping[str, Any]],
    *,
    drop_consumed: bool = False,
) -> dict[str, Any]:
    """按拓扑顺序执行 L3 编译器产出的权重派生计划（支持 chained transpose -> concat）。

    Args:
        raw_weights: 原始权重字典（如 SafeTensors / PyTorch state_dict / NumPy 字典）。
        weight_plan: 来自 `artifact.weight_plan`、`extract_weight_plan()` 或 `weights_plan.json` 的计划列表。
        drop_consumed: 若为 True，打包完成后删除仅被中间步骤消费掉的旧权重键以节省显存/磁盘占用。
    """
    packed: dict[str, Any] = dict(raw_weights)
    consumed: set[str] = set()

    for entry in weight_plan:
        dst = str(entry["dst"])
        op = str(entry["op"])
        sources = [str(s) for s in entry["sources"]]

        missing = [s for s in sources if s not in packed]
        if missing:
            raise KeyError(
                f"Weight packing step '{dst}' (op={op}) missing source weights: {missing}"
            )

        if op == "transpose":
            if len(sources) != 1:
                raise ValueError(f"transpose step '{dst}' expects 1 source, got {len(sources)}")
            perm = [int(p) for p in entry["perm"]]
            src_val = packed[sources[0]]
            if _is_torch_tensor(src_val):
                packed[dst] = src_val.permute(*perm).contiguous()
            else:
                import numpy as np

                packed[dst] = np.ascontiguousarray(np.transpose(src_val, axes=perm))
            consumed.add(sources[0])
        elif op == "concat":
            axis = int(entry["axis"])
            src_vals = [packed[s] for s in sources]
            if _is_torch_tensor(src_vals[0]):
                import torch

                packed[dst] = torch.cat(src_vals, dim=axis).contiguous()
            else:
                import numpy as np

                packed[dst] = np.ascontiguousarray(np.concatenate(src_vals, axis=axis))
            consumed.update(sources)
        else:
            raise NotImplementedError(f"Unsupported weight packing op '{op}' for '{dst}'")

    if drop_consumed:
        produced = {str(e["dst"]) for e in weight_plan}
        for old_k in consumed - produced:
            packed.pop(old_k, None)

    return packed
