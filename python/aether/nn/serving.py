"""Production LLM Serving Modules (Paged KV-Cache, Continuous Batching, Ragged RoPE, Multi-Tenant LoRA).

核心工业特性：
  1. `PagedKVCacheBlockManager`：物理分页块分配器，支持混合 Prefill + Decode 连续批处理元数据生成
     （`positions` / `slot_mapping` / `block_tables` / `context_lens` / `cu_seqlens_q`）与投机解码
     未命中草稿 token 的零拷贝 KV 回滚（`rollback`）；
  2. `aether.ragged_neox_rope`：支持按每个 token 独立 `positions[num_tokens]` 施加 NeoX RoPE（双解释器实现）；
  3. `PagedGQAAttention`：基于一等 `aether.paged_kv_write` + `aether.paged_attention` 的 Ragged 连续批注意力模块
     （原生支持 QK-Norm 与 Ragged NeoX RoPE）；
  4. `MultiTenantLoRALinear`：基于一等 `aether.grouped_matmul` 的 Punica/S-LoRA 多租户动态适配器线性层。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorValue, Weight, ops
from aether.interpreter.array_ops import RefTensor
from aether.interpreter.engine import register_custom_ref
from aether.nn.blocks import Linear
from aether.nn.module import Module


@register_custom_ref("aether.ragged_neox_rope")
def _py_ragged_neox_rope(x: RefTensor, positions: RefTensor, *, rope_theta: float = 1000000.0) -> list[RefTensor]:
    """纯 Python 零依赖参考实现：按每 token 位置 `positions[num_tokens]` 施加 NeoX 旋转位置编码。"""
    num_tokens, n_heads, hd = x.shape
    half = hd // 2
    inv_freq = [1.0 / (float(rope_theta) ** ((2.0 * j) / hd)) for j in range(half)]
    out = [0.0] * len(x.data)
    for t in range(num_tokens):
        pos = float(positions.data[t])
        cos_t = [math.cos(pos * f) for f in inv_freq]
        sin_t = [math.sin(pos * f) for f in inv_freq]
        for h in range(n_heads):
            base = (t * n_heads + h) * hd
            for j in range(half):
                x1 = x.data[base + j]
                x2 = x.data[base + half + j]
                out[base + j] = x1 * cos_t[j] - x2 * sin_t[j]
                out[base + half + j] = x2 * cos_t[j] + x1 * sin_t[j]
    return [RefTensor(out, x.shape)]


def _register_torch_ragged_rope() -> None:
    try:
        import torch
    except ImportError:
        return

    from aether.interpreter.torch_backend import register_torch_custom_ref

    @register_torch_custom_ref("aether.ragged_neox_rope")
    def _torch_ragged_neox_rope(
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        rope_theta: float = 1000000.0,
    ) -> list[torch.Tensor]:
        # x: [num_tokens, n_heads, head_dim], positions: [num_tokens]
        hd = x.shape[-1]
        half = hd // 2
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
        )
        freqs = torch.outer(positions.float(), inv_freq)  # [num_tokens, half]
        cos = freqs.cos().unsqueeze(1)  # [num_tokens, 1, half]
        sin = freqs.sin().unsqueeze(1)
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return [out.to(x.dtype)]


_register_torch_ragged_rope()


@dataclass
class _SeqState:
    seq_id: int
    blocks: list[int] = field(default_factory=list)
    context_len: int = 0


class PagedKVCacheBlockManager:
    """轻量级物理分页 KV Block 管理器（供连续批处理 & 投机解码调度与对拍使用）。"""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self._free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self._seqs: dict[int, _SeqState] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    def _alloc_block(self) -> int:
        if not self._free_blocks:
            raise RuntimeError("PagedKVCacheBlockManager out of free KV blocks")
        return self._free_blocks.pop()

    def ensure_seq(self, seq_id: int) -> _SeqState:
        if seq_id not in self._seqs:
            self._seqs[seq_id] = _SeqState(seq_id=seq_id)
        return self._seqs[seq_id]

    def append_tokens(self, seq_id: int, num_new_tokens: int) -> tuple[list[int], list[int]]:
        """为指定序列追加 `num_new_tokens` 个 token，返回 `(slot_mapping, positions)`。"""
        st = self.ensure_seq(seq_id)
        slots: list[int] = []
        positions: list[int] = []
        for _ in range(num_new_tokens):
            pos = st.context_len
            blk_idx = pos // self.block_size
            blk_off = pos % self.block_size
            while blk_idx >= len(st.blocks):
                st.blocks.append(self._alloc_block())
            phys_blk = st.blocks[blk_idx]
            slots.append(phys_blk * self.block_size + blk_off)
            positions.append(pos)
            st.context_len += 1
        return slots, positions

    def rollback(self, seq_id: int, new_context_len: int) -> None:
        """投机解码回滚：将序列长度截断至 `new_context_len` 并回收多余物理 KV 块。"""
        st = self._seqs[seq_id]
        if new_context_len < 0 or new_context_len > st.context_len:
            raise ValueError(f"Invalid rollback length {new_context_len} for context_len={st.context_len}")
        st.context_len = new_context_len
        needed_blocks = math.ceil(new_context_len / self.block_size) if new_context_len > 0 else 0
        while len(st.blocks) > needed_blocks:
            self._free_blocks.append(st.blocks.pop())

    def free_seq(self, seq_id: int) -> None:
        st = self._seqs.pop(seq_id, None)
        if st is not None:
            self._free_blocks.extend(st.blocks)

    def build_batch_metadata(
        self,
        requests: Sequence[tuple[int, int]],
        *,
        max_blocks_per_seq: int | None = None,
    ) -> dict[str, list]:
        """一次性为混合 Prefill + Decode 连续批构建全部元数据（含每 token `positions`）。"""
        slot_mapping: list[int] = []
        positions: list[int] = []
        context_lens: list[int] = []
        cu_seqlens_q: list[int] = [0]
        raw_tables: list[list[int]] = []

        for seq_id, q_len in requests:
            slots, pos = self.append_tokens(seq_id, q_len)
            slot_mapping.extend(slots)
            positions.extend(pos)
            st = self._seqs[seq_id]
            context_lens.append(st.context_len)
            cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
            raw_tables.append(list(st.blocks))

        width = max_blocks_per_seq or max((len(tb) for tb in raw_tables), default=1)
        block_tables = [tb + [0] * (width - len(tb)) for tb in raw_tables]
        return {
            "positions": positions,
            "slot_mapping": slot_mapping,
            "block_tables": block_tables,
            "context_lens": context_lens,
            "cu_seqlens_q": cu_seqlens_q,
        }


class PagedGQAAttention(Module):
    """基于一等 `aether.paged_kv_write` + `aether.paged_attention` 的连续批处理 GQA 模块。

    原生支持：
      - 可选 QK-Norm（`q_norm_name` / `k_norm_name`，直接复用一等 `ops.rms_norm`，适配 Qwen3）；
      - 可选 Ragged NeoX RoPE（`rope_theta` + `positions[num_tokens]`）；
      - 混合 Prefill / Decode / 投机验证在同一 Ragged 批次 `[num_tokens, hidden_size]` 中执行。
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        prefix: str,
        *,
        has_qkv_bias: bool = False,
        q_norm_name: str | None = None,
        k_norm_name: str | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float | None = None,
        linear_factory=None,
        dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = float(head_dim) ** -0.5
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = rope_theta

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        def _make_lin(in_f: int, out_f: int, w_name: str, b_name: str | None) -> Module:
            if linear_factory is not None:
                return linear_factory(in_f, out_f, w_name, b_name)
            return Linear(in_f, out_f, w_name, b_name, dtype=dtype, device=dev)

        self.q_proj = _make_lin(
            hidden_size, q_dim, f"{prefix}.q_proj.weight", f"{prefix}.q_proj.bias" if has_qkv_bias else None
        )
        self.k_proj = _make_lin(
            hidden_size, kv_dim, f"{prefix}.k_proj.weight", f"{prefix}.k_proj.bias" if has_qkv_bias else None
        )
        self.v_proj = _make_lin(
            hidden_size, kv_dim, f"{prefix}.v_proj.weight", f"{prefix}.v_proj.bias" if has_qkv_bias else None
        )
        self.o_proj = _make_lin(q_dim, hidden_size, f"{prefix}.o_proj.weight", None)
        self.q_norm_w = Weight(q_norm_name, dtype, (head_dim,), device=dev) if q_norm_name else None
        self.k_norm_w = Weight(k_norm_name, dtype, (head_dim,), device=dev) if k_norm_name else None

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        slot_mapping: TensorValue,
        block_tables: TensorValue,
        context_lens: TensorValue,
        cu_seqlens_q: TensorValue,
        positions: TensorValue | None = None,
    ) -> TensorValue:
        num_tokens = x.type.shape[0]
        q = ops.reshape(self.q_proj(x), (num_tokens, self.num_heads, self.head_dim))
        k = ops.reshape(self.k_proj(x), (num_tokens, self.num_kv_heads, self.head_dim))
        v = ops.reshape(self.v_proj(x), (num_tokens, self.num_kv_heads, self.head_dim))

        if self.q_norm_w is not None:
            q = ops.rms_norm(q, ops.constant_external(self.q_norm_w), eps=self.rms_norm_eps)
        if self.k_norm_w is not None:
            k = ops.rms_norm(k, ops.constant_external(self.k_norm_w), eps=self.rms_norm_eps)

        if self.rope_theta is not None:
            if positions is None:
                raise ValueError("PagedGQAAttention requires `positions` when rope_theta is configured")
            (q,) = ops.custom(
                "aether.ragged_neox_rope",
                [q, positions],
                [q.type],
                parameters={"rope_theta": float(self.rope_theta)},
            )
            (k,) = ops.custom(
                "aether.ragged_neox_rope",
                [k, positions],
                [k.type],
                parameters={"rope_theta": float(self.rope_theta)},
            )

        ops.paged_kv_write(k, v, k_cache, v_cache, slot_mapping)
        attn_out = ops.paged_attention(
            q,
            k_cache,
            v_cache,
            block_tables,
            context_lens,
            cu_seqlens_q,
            scale=self.scale,
            causal=True,
        )
        flat = ops.reshape(attn_out, (num_tokens, self.num_heads * self.head_dim))
        return self.o_proj(flat)


class MultiTenantLoRALinear(Module):
    """Punica / S-LoRA 多租户动态 LoRA 线性层（100% 原生 Layer-1 `matmul + grouped_matmul`）。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_adapters: int,
        rank: int,
        base_weight_name: str,
        lora_a_name: str,
        lora_b_name: str,
        *,
        lora_alpha: float = 16.0,
        dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.base = Linear(in_features, out_features, base_weight_name, None, dtype=dtype, device=dev)
        self.lora_a = Weight(lora_a_name, dtype, (num_adapters, in_features, rank), device=dev)
        self.lora_b = Weight(lora_b_name, dtype, (num_adapters, rank, out_features), device=dev)
        self.lora_scale = float(lora_alpha) / float(rank)

    def forward(self, x: TensorValue, adapter_offsets: TensorValue) -> TensorValue:
        base_out = self.base(x)
        wa = ops.constant_external(self.lora_a)
        wb = ops.constant_external(self.lora_b)
        low_rank = ops.grouped_matmul(x, wa, adapter_offsets)
        delta = ops.grouped_matmul(low_rank, wb, adapter_offsets)
        return ops.add(base_out, ops.scale(delta, self.lora_scale))
