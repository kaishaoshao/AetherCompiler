"""Backward-compatible re-export of `whisper_mha_reference` (defined in `aether.nn.custom_ops`)."""

from __future__ import annotations

from aether.nn.custom_ops import _whisper_mha_handler, whisper_mha_reference

__all__ = ["whisper_mha_reference", "_whisper_mha_handler"]
