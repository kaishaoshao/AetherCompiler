"""Production LLM Serving Modules (Paged KV-Cache, Continuous Batching, Multi-Tenant LoRA, Speculative Rollback).

核心工业特性：
  1. `PagedKVCacheBlockManager`：物理分页块分配器，支持混合 Prefill + Decode 连续批处理元数据生成
     （`slot_mapping` / `block_tables` / `context_lens` / `cu_seqlens_q`）与投机解码（Speculative Decoding）
     未命中草稿 token 的零拷贝 KV 回滚（`rollback`）；
  2. `PagedGQAAttention`：基于一等 Layer-1 原语 `aether.paged_kv_write` + `aether.paged_attention` 的
     Ragged 连续批处理注意力模块；
  3. `MultiTenantLoRALinear`：基于一等 `aether.grouped_matmul` 的 Punica/S-LoRA 多租户动态适配器线性层，
     同一批次内不同请求可并发叠加各自独立的 LoRA 权重且零自定义算子开销！
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorValue, Weight, ops
from aether.nn.blocks import Linear
from aether.nn.module import Module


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

    def append_tokens(self, seq_id: int, num_new_tokens: int) -> list[int]:
        """为指定序列追加 `num_new_tokens` 个 token，返回其对应的物理 `slot_mapping` 列表。"""
        st = self.ensure_seq(seq_id)
        slots: list[int] = []
        for _ in range(num_new_tokens):
            blk_idx = st.context_len // self.block_size
            blk_off = st.context_len % self.block_size
            while blk_idx >= len(st.blocks):
                st.blocks.append(self._alloc_block())
            phys_blk = st.blocks[blk_idx]
            slots.append(phys_blk * self.block_size + blk_off)
            st.context_len += 1
        return slots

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
        """一次性为混合 Prefill + Decode 连续批构建全部元数据。

        Args:
            requests: `[(seq_id, num_new_tokens), ...]`，例如 `[(0, 12), (1, 1), (2, 4)]`
                      表示 seq 0 做 12-token Prefill、seq 1 做 1-token Decode、seq 2 做 4-token 投机验证！
        """
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        cu_seqlens_q: list[int] = [0]
        raw_tables: list[list[int]] = []

        for seq_id, q_len in requests:
            slots = self.append_tokens(seq_id, q_len)
            slot_mapping.extend(slots)
            st = self._seqs[seq_id]
            context_lens.append(st.context_len)
            cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
            raw_tables.append(list(st.blocks))

        width = max_blocks_per_seq or max((len(tb) for tb in raw_tables), default=1)
        block_tables = [tb + [0] * (width - len(tb)) for tb in raw_tables]
        return {
            "slot_mapping": slot_mapping,
            "block_tables": block_tables,
            "context_lens": context_lens,
            "cu_seqlens_q": cu_seqlens_q,
        }


class PagedGQAAttention(Module):
    """基于一等 `aether.paged_kv_write` + `aether.paged_attention` 的连续批处理 GQA 模块。

    输入为 Ragged 打包张量 `x: [num_tokens, hidden_size]`，无需 padding 即可将 Prefill、
    Decode 与 Speculative Verify 请求合并在同一次前向中执行！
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
        dtype: DType = DType.bf16,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = float(head_dim) ** -0.5

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        self.q_proj = Linear(
            hidden_size, q_dim, f"{prefix}.q_proj.weight",
            f"{prefix}.q_proj.bias" if has_qkv_bias else None, dtype=dtype, device=dev,
        )
        self.k_proj = Linear(
            hidden_size, kv_dim, f"{prefix}.k_proj.weight",
            f"{prefix}.k_proj.bias" if has_qkv_bias else None, dtype=dtype, device=dev,
        )
        self.v_proj = Linear(
            hidden_size, kv_dim, f"{prefix}.v_proj.weight",
            f"{prefix}.v_proj.bias" if has_qkv_bias else None, dtype=dtype, device=dev,
        )
        self.o_proj = Linear(q_dim, hidden_size, f"{prefix}.o_proj.weight", None, dtype=dtype, device=dev)

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        slot_mapping: TensorValue,
        block_tables: TensorValue,
        context_lens: TensorValue,
        cu_seqlens_q: TensorValue,
    ) -> TensorValue:
        num_tokens = x.type.shape[0]
        q = ops.reshape(self.q_proj(x), (num_tokens, self.num_heads, self.head_dim))
        k = ops.reshape(self.k_proj(x), (num_tokens, self.num_kv_heads, self.head_dim))
        v = ops.reshape(self.v_proj(x), (num_tokens, self.num_kv_heads, self.head_dim))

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
    """Punica / S-LoRA 多租户动态 LoRA 线性层（100% 原生 Layer-1 `matmul + grouped_matmul`）。

    公式：`y = x @ W_base + lora_scale * ((x @ A[adapter_id]) @ B[adapter_id])`
    其中 `adapter_offsets[num_adapters + 1]` 按 CSR 格式将同一批次的 token 路由到各自的 LoRA 适配器，
    无需任何 `aether.custom`，直接享受 L3 权重转置折叠与 `AetherToLinalg` LLVM 原生编译！
    """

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
