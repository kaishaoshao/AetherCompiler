"""Zero-copy SafeTensors WeightRegistry with IR contract verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from aether.graph.ir import GraphModuleIR
from aether.graph.types import TensorType


class WeightRegistry:
    """商业级大模型外部权重注册表（与计算图严格解耦，对接 SafeTensors mmap）。"""

    def __init__(self, tensors: dict[str, Any]):
        self._tensors = tensors

    @classmethod
    def from_safetensors_dir(
        cls,
        model_dir: str | Path,
        *,
        dtype: Any = None,
        device: str = "cpu",
        key_transform: Callable[[str], str] | None = None,
        transpose_2d_pred: Callable[[str], bool] | None = None,
        aliases: dict[str, str] | None = None,
    ) -> WeightRegistry:
        """加载单文件或分片 HuggingFace SafeTensors 目录。

        Args:
            model_dir: 包含 model.safetensors 或 model.safetensors.index.json 的目录。
            dtype: 可选目标 torch.dtype（如 torch.float32 / torch.bfloat16）。
            device: 目标加载设备（默认 "cpu"）。
            key_transform: 可选权重名映射函数。
            transpose_2d_pred: 返回 True 时将 HF [out, in] 权重转置为 Aether Linear [in, out]。
            aliases: 共享权重别名（如 {"lm_head.weight": "model.embed_tokens.weight"}）。
        """
        from safetensors.torch import load_file

        root = Path(model_dir)
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            shard_files = sorted(set(index_data["weight_map"].values()))
            paths = [root / s for s in shard_files]
        else:
            single = root / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors found under {root}")
            paths = [single]

        raw: dict[str, Any] = {}
        for p in paths:
            shard = load_file(str(p), device=device)
            for k, t in shard.items():
                mapped = key_transform(k) if key_transform else k
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype=dtype)
                if transpose_2d_pred and transpose_2d_pred(mapped) and t.ndim == 2:
                    t = t.transpose(0, 1).contiguous()
                raw[mapped] = t

        if aliases:
            for alias_name, target_name in aliases.items():
                if alias_name not in raw and target_name in raw:
                    t = raw[target_name]
                    if transpose_2d_pred and transpose_2d_pred(alias_name) and t.ndim == 2:
                        t = t.transpose(0, 1).contiguous()
                    raw[alias_name] = t

        return cls(raw)

    def verify_against_ir(self, ir: GraphModuleIR) -> None:
        """执行前契约门禁：核对 IR 所需的全部 aether.constant.external 权重名与静态形状。"""
        missing: list[str] = []
        mismatched: list[str] = []
        for wname, expected_ty in ir.external_weights.items():
            if wname not in self._tensors:
                missing.append(wname)
                continue
            actual = self._tensors[wname]
            expected_shape = tuple(d.evaluate({}) for d in expected_ty.shape)
            if tuple(actual.shape) != expected_shape:
                mismatched.append(
                    f"{wname}: expected {expected_shape}, got {tuple(actual.shape)}"
                )
        if missing:
            raise KeyError(
                f"Missing {len(missing)} external weights required by IR (first 5: {missing[:5]})"
            )
        if mismatched:
            raise ValueError(
                f"Shape mismatch in {len(mismatched)} external weights (first 5: {mismatched[:5]})"
            )

    def keys(self) -> Iterable[str]:
        return self._tensors.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def __getitem__(self, name: str) -> Any:
        return self._tensors[name]

    def __len__(self) -> int:
        return len(self._tensors)

    def as_dict(self) -> dict[str, Any]:
        return self._tensors
