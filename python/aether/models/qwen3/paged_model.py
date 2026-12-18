"""Full 28-Layer Continuous-Batching Paged Qwen3 Causal LM (Dense & FP8 Block Quantization).

使用一等 `aether.paged_kv_write` + `aether.paged_attention` + 一等 QK-Norm (`aether.rms_norm`) +
每 token `positions[num_tokens]` Ragged NeoX RoPE，支持单图并发执行混合 Prefill + Decode + 投机回滚！
"""
from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorType, TensorValue, ops
from aether.models.qwen3.config import Qwen3Config
from aether.nn import Embedding, FP8BlockLinear, Linear, Module, PagedGQAAttention, RMSNorm, SwiGLUMLP


class PagedQwen3DecoderLayer(Module):
    def __init__(
        self,
        cfg: Qwen3Config,
        layer_idx: int,
        *,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        p = f"model.layers.{layer_idx}"
        self.cfg = cfg

        def make_lin(in_f: int, out_f: int, w_name: str, b_name: str | None = None) -> Module:
            if cfg.quant_method == "fp8":
                return FP8BlockLinear(
                    in_f,
                    out_f,
                    w_name,
                    f"{w_name}_scale_inv",
                    b_name,
                    block_size=cfg.weight_block_size,
                    act_dtype=dtype,
                    device=dev,
                )
            return Linear(in_f, out_f, w_name, b_name, dtype=dtype, device=dev)

        self.input_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.input_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.self_attn = PagedGQAAttention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            f"{p}.self_attn",
            has_qkv_bias=False,
            q_norm_name=f"{p}.self_attn.q_norm.weight",
            k_norm_name=f"{p}.self_attn.k_norm.weight",
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
            linear_factory=make_lin,
            dtype=dtype,
            device=dev,
        )
        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, f"{p}.post_attention_layernorm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev
        )
        self.mlp = SwiGLUMLP(
            gate_proj=make_lin(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.gate_proj.weight"),
            up_proj=make_lin(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.up_proj.weight"),
            down_proj=make_lin(cfg.intermediate_size, cfg.hidden_size, f"{p}.mlp.down_proj.weight"),
        )

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        slot_mapping: TensorValue,
        block_tables: TensorValue,
        context_lens: TensorValue,
        cu_seqlens_q: TensorValue,
        positions: TensorValue,
    ) -> TensorValue:
        attn_out = self.self_attn(
            self.input_layernorm(x),
            k_cache,
            v_cache,
            slot_mapping,
            block_tables,
            context_lens,
            cu_seqlens_q,
            positions=positions,
        )
        x = ops.add(x, attn_out)
        return ops.add(x, self.mlp(self.post_attention_layernorm(x)))


class PagedQwen3ForCausalLM(Module):
    """完整 28 层 Qwen3 Paged Continuous-Batching 推理图（Ragged 输入 `input_ids[num_tokens]`）。"""

    def __init__(
        self,
        cfg: Qwen3Config,
        *,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
        return_argmax: bool = False,
    ):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.return_argmax = return_argmax
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, "model.embed_tokens.weight", dtype=dtype, device=dev)
        self.layers = [
            PagedQwen3DecoderLayer(cfg, i, dtype=dtype, device=dev)
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(cfg.hidden_size, "model.norm.weight", cfg.rms_norm_eps, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev)

    def forward(
        self,
        input_ids: TensorValue,
        positions: TensorValue,
        slot_mapping: TensorValue,
        block_tables: TensorValue,
        context_lens: TensorValue,
        cu_seqlens_q: TensorValue,
        *kv_caches: BufferValue,
    ) -> TensorValue:
        x = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                kv_caches[2 * i],
                kv_caches[2 * i + 1],
                slot_mapping,
                block_tables,
                context_lens,
                cu_seqlens_q,
                positions,
            )
        logits = self.lm_head(self.norm(x))
        if self.return_argmax:
            return ops.custom(
                "aether.argmax_last_dim",
                values=[logits],
                out_types=[TensorType(DType.i32, [logits.type.shape[0]], device=logits.type.device)],
            )[0]
        return logits
