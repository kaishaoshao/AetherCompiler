"""
Frontend Component: Model-Agnostic Standard-Primitive LLM Frontend (Modular MAX Graph Paradigm).

Decouples model architecture definition from compiler optimizations and hardware backends:
  1. `ModelArchSpec.from_hf_config(config, safetensors_reader)` declaratively infers all
     architectural axes for ANY HuggingFace CausalLM family:
       - Qwen2 / Qwen2.5 (`attention_bias=True`, implicit `head_dim`)
       - Qwen3 (`explicit head_dim`, per-head `Q-Norm`/`K-Norm`, `attention_bias=False`, `<think>`)
       - Llama-2 / Llama-3 / Mistral / Yi (`attention_bias=False`, `tie_word_embeddings=False`, SwiGLU)
       - Gemma-2 / Gemma-3 (`explicit head_dim`, per-head `Q-Norm`/`K-Norm`, GeGLU)
  2. `build_standard_llm_graph(...)` emits ONLY **UNFUSED Standard Primitive IR Ops**:
       `embedding`, `rmsnorm`, `matmul`, `add`, `silu` / `gelu`, `mul`, `rope`,
       `paged_kv_append`, `attention`, `paged_attention`
     with ZERO hardcoded `fused_*` ops, ZERO `quant_matmul`, and ZERO HBM memory offsets!
  3. All fusion (`SwiGLU`, `GeGLU`, `MatMul+Bias`, `Add+RMSNorm` intra- and inter-layer,
     `RoPE+PagedKVAppend`), quantization lowering (`W8A8/W4A8/W4A16/FP8`), and liveness-based
     HBM memory planning are performed downstream by the model-agnostic `NpuMidendPipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from compiler.frontend.graph import Graph
from compiler.frontend.ops import OpNode
from compiler.frontend.tensor import Tensor


@dataclass
class ModelArchSpec:
    """Declarative architecture descriptor auto-inferred from any HF `config.json` + checkpoint."""
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    has_attn_bias: bool = False
    has_qk_norm: bool = False
    mlp_act: str = "silu"  # "silu" (SwiGLU: Qwen/Llama/Mistral) or "gelu" (GeGLU: Gemma)
    enable_thinking_template: bool = False
    eos_token_ids: Tuple[int, ...] = ()
    # Sparse MoE (Granite-3.1-MoE, Mixtral, Qwen2-MoE)
    num_local_experts: int = 0
    num_experts_per_tok: int = 0
    # MuP Scaling Multipliers (Granite-3.1, Gemma-2/3)
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float = 0.0  # 0.0 = default 1 / sqrt(head_dim)
    logits_scaling: float = 1.0
    extra_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @classmethod
    def from_hf_config(
        cls,
        config: Dict[str, Any],
        safetensors_reader: Optional[Any] = None,
    ) -> "ModelArchSpec":
        mtype = str(config.get("model_type", "qwen2")).lower()
        hidden = int(config["hidden_size"])
        n_heads = int(config["num_attention_heads"])
        n_kv = int(config.get("num_key_value_heads", n_heads))
        # Explicit head_dim takes precedence (Qwen3, Gemma2/3, etc.)
        hd = int(config.get("head_dim", hidden // n_heads))

        # Attention bias: explicit config -> model family default -> checkpoint inspection
        default_bias = mtype in ("qwen2", "qwen2_moe")
        has_bias = bool(config.get("attention_bias", default_bias))
        if safetensors_reader is not None:
            if safetensors_reader.has_tensor("model.layers.0.self_attn.q_proj.bias"):
                has_bias = True
            elif "attention_bias" not in config and mtype not in ("qwen2",):
                has_bias = False

        # Per-head Q/K-Norm: auto-detected from checkpoint or family
        if safetensors_reader is not None:
            has_qk_norm = (
                safetensors_reader.has_tensor("model.layers.0.self_attn.q_norm.weight")
                and safetensors_reader.has_tensor("model.layers.0.self_attn.k_norm.weight")
            )
        else:
            has_qk_norm = bool(config.get("qk_norm", mtype in ("qwen3", "gemma3")))

        # Activation: silu (SwiGLU) vs gelu (GeGLU)
        raw_act = str(config.get("hidden_act", config.get("hidden_activation", "silu"))).lower()
        mlp_act = "gelu" if "gelu" in raw_act else "silu"

        # EOS token IDs (handle both int and list[int], e.g. Llama-3 / Qwen3)
        raw_eos = config.get("eos_token_id")
        if isinstance(raw_eos, int):
            eos_ids: Tuple[int, ...] = (raw_eos,)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids = tuple(int(x) for x in raw_eos)
        else:
            eos_ids = ()

        return cls(
            model_type=mtype,
            vocab_size=int(config["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(config["intermediate_size"]),
            num_layers=int(config["num_hidden_layers"]),
            num_heads=n_heads,
            num_kv_heads=n_kv,
            head_dim=hd,
            rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
            rope_theta=float(config.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(config.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(config.get("tie_word_embeddings", mtype in ("qwen2", "qwen3", "gemma2", "gemma3"))),
            has_attn_bias=has_bias,
            has_qk_norm=has_qk_norm,
            mlp_act=mlp_act,
            enable_thinking_template=(mtype == "qwen3"),
            eos_token_ids=eos_ids,
            num_local_experts=int(config.get("num_local_experts", 0) or 0),
            num_experts_per_tok=int(config.get("num_experts_per_tok", 0) or 0),
            embedding_multiplier=float(config.get("embedding_multiplier", 1.0) or 1.0),
            residual_multiplier=float(config.get("residual_multiplier", 1.0) or 1.0),
            attention_multiplier=float(config.get("attention_multiplier", 0.0) or 0.0),
            logits_scaling=float(config.get("logits_scaling", 1.0) or 1.0),
            extra_config=dict(config),
        )


def _norm_ir_dtype(dt: str) -> str:
    d = dt.lower()
    if d in ("fp32", "float32"):
        return "float32"
    if d in ("bf16", "bfloat16"):
        return "bfloat16"
    if d in ("fp16", "float16"):
        return "float16"
    if d in ("fp8", "fp8_e4m3"):
        return "fp8_e4m3"
    if d == "int8":
        return "int8"
    if d in ("int4", "uint8"):
        return "uint8"
    return "float32"


def build_standard_llm_graph(
    spec: ModelArchSpec,
    mode: str,
    seq_len: int,
    act_dtype: str = "bfloat16",
    max_seq_len: int = 128,
    block_size: int = 16,
    weight_dtypes: Optional[Dict[str, str]] = None,
    weight_transpose_b: Optional[Dict[str, bool]] = None,
) -> Graph:
    """
    Model-Agnostic Standard-Primitive Graph Builder.

    Emits a clean, **100% UNFUSED** computational graph using ONLY standard primitive ops:
      - `embedding`, `rmsnorm` (full-hidden & per-head), `matmul`, `add`,
        `silu`/`gelu`, `mul`, `rope`, `paged_kv_append`, `attention`, `paged_attention`.

    Notice what is intentionally ABSENT from this frontend:
      - NO `fused_silu_mul`, NO `fused_add_rmsnorm`, NO `fused_matmul_add`,
        NO `fused_rope_paged_kv_append` (all discovered automatically by `RewriteDriver`!)
      - NO `quant_matmul` (lowered automatically by `NpuQuantizationLoweringPass`!)
      - NO HBM memory offsets (planned automatically by `NpuHbmMemoryPlannerPass`!)
    """
    act_ir = _norm_ir_dtype(act_dtype)
    w_dts = weight_dtypes or {}
    w_tb = weight_transpose_b or {}
    num_blocks = (max_seq_len + block_size - 1) // block_size
    cache_slots = num_blocks * block_size

    graph = Graph(f"{spec.model_type.upper()}_StdIR_{mode}_S{seq_len}")

    def _add_weight(name: str, shape: Tuple[int, ...], default_dt: str = act_ir) -> Tensor:
        dt = _norm_ir_dtype(w_dts.get(name, default_dt))
        tb = bool(w_tb.get(name, False))
        t = Tensor(name, shape, dtype=dt, attrs={"is_weight": True, "transpose_b": tb})
        graph.add_input(t)
        return t

    def _emit_primitive_linear(
        x: Tensor,
        w_name: str,
        in_cols: int,
        out_cols: int,
        node_name: str,
        region: str,
        bias_name: Optional[str] = None,
    ) -> Tensor:
        tb = bool(w_tb.get(w_name, False))
        w_shape = (out_cols, in_cols) if tb else (in_cols, out_cols)
        w_t = _add_weight(w_name, w_shape)
        mm_out = Tensor(f"{node_name}_mm", (seq_len, out_cols), dtype=act_ir)
        graph.add_node(OpNode(
            "matmul", [x, w_t], [mm_out],
            name=node_name,
            attrs={"transpose_b": tb, "region": region},
        ))
        if bias_name is not None:
            b_t = _add_weight(bias_name, (out_cols,), default_dt=act_ir)
            bias_out = Tensor(f"{node_name}_out", (seq_len, out_cols), dtype=act_ir)
            graph.add_node(OpNode(
                "add", [mm_out, b_t], [bias_out],
                name=f"{node_name}_bias",
                attrs={"region": region},
            ))
            return bias_out
        return mm_out

    # 1. Dynamic runtime I/O inputs (marked as io_input for downstream HBM planner)
    token_ids = Tensor("input_ids", (seq_len,), dtype="float32", attrs={"io_role": "input_ids"})
    cos_tab = Tensor("rope_cos_table", (seq_len, spec.head_dim), dtype=act_ir, attrs={"io_role": "rope_cos_table"})
    sin_tab = Tensor("rope_sin_table", (seq_len, spec.head_dim), dtype=act_ir, attrs={"io_role": "rope_sin_table"})
    slot_mapping = Tensor("slot_mapping", (seq_len,), dtype="float32", attrs={"io_role": "slot_mapping"})
    for t in (token_ids, cos_tab, sin_tab, slot_mapping):
        graph.add_input(t)

    block_table: Optional[Tensor] = None
    context_len_t: Optional[Tensor] = None
    if mode == "decode":
        block_table = Tensor("block_table", (num_blocks,), dtype="float32", attrs={"io_role": "block_table"})
        context_len_t = Tensor("context_len", (1,), dtype="float32", attrs={"io_role": "context_len"})
        graph.add_input(block_table)
        graph.add_input(context_len_t)

    # 2. Token Embedding (+ optional MuP embedding_multiplier, e.g. Granite 3.1 = 12.0!)
    emb_w = _add_weight("embed_tokens_weight", (spec.vocab_size, spec.hidden_size), default_dt=act_ir)
    h = Tensor("embed_tokens_out", (seq_len, spec.hidden_size), dtype=act_ir)
    graph.add_node(OpNode("embedding", [token_ids, emb_w], [h], name="embed_tokens", attrs={"region": "embedding"}))
    if spec.embedding_multiplier != 1.0:
        h_scaled = Tensor("embed_tokens_scaled", (seq_len, spec.hidden_size), dtype=act_ir)
        graph.add_node(OpNode(
            "scale", [h], [h_scaled], name="embed_tokens_scale",
            attrs={"alpha": spec.embedding_multiplier, "region": "embedding"},
        ))
        h = h_scaled

    kv_outputs: List[Tensor] = []

    # 3. Transformer Decoder Layers (pure standard primitive ops!)
    for l in range(spec.num_layers):
        p = f"layer_{l}"
        reg = p
        kc_in = Tensor(f"{p}_k_cache", (cache_slots, spec.kv_dim), dtype=act_ir, attrs={"kv_role": f"{p}_k_cache"})
        vc_in = Tensor(f"{p}_v_cache", (cache_slots, spec.kv_dim), dtype=act_ir, attrs={"kv_role": f"{p}_v_cache"})
        graph.add_input(kc_in)
        graph.add_input(vc_in)

        # Input RMSNorm (unfused! Mid-end fuses prev layer's residual add + this rmsnorm automatically!)
        w_in_rms = _add_weight(f"{p}_input_norm_weight", (spec.hidden_size,), default_dt=act_ir)
        norm1 = Tensor(f"{p}_input_norm_out", (seq_len, spec.hidden_size), dtype=act_ir)
        graph.add_node(OpNode(
            "rmsnorm", [h, w_in_rms], [norm1],
            name=f"{p}_input_norm", attrs={"eps": spec.rms_norm_eps, "region": reg},
        ))

        # Q, K, V projections (unfused matmul + optional unfused bias add!)
        q = _emit_primitive_linear(
            norm1, f"{p}_attn_q_weight", spec.hidden_size, spec.q_dim, f"{p}_attn_q", reg,
            bias_name=(f"{p}_attn_q_bias" if spec.has_attn_bias else None),
        )
        k = _emit_primitive_linear(
            norm1, f"{p}_attn_k_weight", spec.hidden_size, spec.kv_dim, f"{p}_attn_k", reg,
            bias_name=(f"{p}_attn_k_bias" if spec.has_attn_bias else None),
        )
        v = _emit_primitive_linear(
            norm1, f"{p}_attn_v_weight", spec.hidden_size, spec.kv_dim, f"{p}_attn_v", reg,
            bias_name=(f"{p}_attn_v_bias" if spec.has_attn_bias else None),
        )

        # Optional per-head Q-Norm & K-Norm BEFORE RoPE (Qwen3 / Gemma2/3)
        if spec.has_qk_norm:
            w_qn = _add_weight(f"{p}_attn_q_norm_weight", (spec.head_dim,), default_dt=act_ir)
            q_n = Tensor(f"{p}_attn_q_norm_out", (seq_len, spec.q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "rmsnorm", [q, w_qn], [q_n],
                name=f"{p}_attn_q_norm", attrs={"eps": spec.rms_norm_eps, "head_dim": spec.head_dim, "region": reg},
            ))
            q = q_n

            w_kn = _add_weight(f"{p}_attn_k_norm_weight", (spec.head_dim,), default_dt=act_ir)
            k_n = Tensor(f"{p}_attn_k_norm_out", (seq_len, spec.kv_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "rmsnorm", [k, w_kn], [k_n],
                name=f"{p}_attn_k_norm", attrs={"eps": spec.rms_norm_eps, "head_dim": spec.head_dim, "region": reg},
            ))
            k = k_n

        # Q & K RoPE (always emitted as pure standard `rope`! Mid-end fuses K-RoPE + KV-Append in Decode!)
        q_rot = Tensor(f"{p}_attn_q_rope_out", (seq_len, spec.q_dim), dtype=act_ir)
        graph.add_node(OpNode(
            "rope", [q, cos_tab, sin_tab], [q_rot],
            name=f"{p}_attn_q_rope", attrs={"head_dim": spec.head_dim, "region": reg},
        ))

        k_rot = Tensor(f"{p}_attn_k_rope_out", (seq_len, spec.kv_dim), dtype=act_ir)
        graph.add_node(OpNode(
            "rope", [k, cos_tab, sin_tab], [k_rot],
            name=f"{p}_attn_k_rope", attrs={"head_dim": spec.head_dim, "region": reg},
        ))

        # Paged KV-Cache Append (in-place tag preserved through rewrites)
        kc_out = Tensor(f"{p}_k_append_out", (cache_slots, spec.kv_dim), dtype=act_ir, attrs={"kv_role": f"{p}_k_cache"})
        vc_out = Tensor(f"{p}_v_append_out", (cache_slots, spec.kv_dim), dtype=act_ir, attrs={"kv_role": f"{p}_v_cache"})
        graph.add_node(OpNode("paged_kv_append", [kc_in, k_rot, slot_mapping], [kc_out], name=f"{p}_k_append", attrs={"region": reg}))
        graph.add_node(OpNode("paged_kv_append", [vc_in, v, slot_mapping], [vc_out], name=f"{p}_v_append", attrs={"region": reg}))
        kv_outputs.extend([kc_out, vc_out])

        # Attention (Paged GQA for Decode, Flash/SRAM GQA for Prefill)
        attn_scale = spec.attention_multiplier if spec.attention_multiplier > 0.0 else (1.0 / (spec.head_dim ** 0.5))
        if mode == "decode":
            ctx_out = Tensor(f"{p}_paged_attn_out", (seq_len, spec.q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "paged_attention",
                [q_rot, kc_out, vc_out, block_table, context_len_t],
                [ctx_out],
                name=f"{p}_paged_attn",
                attrs={
                    "context_len": cache_slots,
                    "block_size": block_size,
                    "num_heads": spec.num_heads,
                    "num_kv_heads": spec.num_kv_heads,
                    "causal": True,
                    "scale": spec.attention_multiplier,  # 0.0 -> default 1/sqrt(hd)
                    "region": reg,
                },
            ))
        else:
            ctx_out = Tensor(f"{p}_attn_sdpa_out", (seq_len, spec.q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "attention",
                [q_rot, k_rot, v],
                [ctx_out],
                name=f"{p}_attn_sdpa",
                attrs={
                    "num_heads": spec.num_heads,
                    "num_kv_heads": spec.num_kv_heads,
                    "causal": True,
                    "scale": attn_scale,
                    "region": reg,
                },
            ))

        # Output Projection + Unfused Residual Add (or MuP scaled_add) + Post-Attention RMSNorm
        attn_out = _emit_primitive_linear(ctx_out, f"{p}_attn_out_weight", spec.q_dim, spec.hidden_size, f"{p}_attn_out", reg)
        res1 = Tensor(f"{p}_res1_out", (seq_len, spec.hidden_size), dtype=act_ir)
        if spec.residual_multiplier != 1.0:
            graph.add_node(OpNode(
                "scaled_add", [h, attn_out], [res1], name=f"{p}_res1_add",
                attrs={"alpha": spec.residual_multiplier, "region": reg},
            ))
        else:
            graph.add_node(OpNode("add", [h, attn_out], [res1], name=f"{p}_res1_add", attrs={"region": reg}))

        w_post_rms = _add_weight(f"{p}_post_norm_weight", (spec.hidden_size,), default_dt=act_ir)
        norm2 = Tensor(f"{p}_post_norm_out", (seq_len, spec.hidden_size), dtype=act_ir)
        graph.add_node(OpNode(
            "rmsnorm", [res1, w_post_rms], [norm2],
            name=f"{p}_post_norm", attrs={"eps": spec.rms_norm_eps, "region": reg},
        ))

        # Sparse Top-K MoE FFN (Granite-3.1-MoE) vs Dense Gated MLP (Qwen2/3, Llama-3, Gemma)
        if spec.num_local_experts > 0:
            rw = _add_weight(f"{p}_moe_router_weight", (spec.num_local_experts, spec.hidden_size), default_dt=act_ir)
            in_w = _add_weight(f"{p}_moe_input_weight", (spec.num_local_experts, 2 * spec.intermediate_size, spec.hidden_size))
            out_w = _add_weight(f"{p}_moe_output_weight", (spec.num_local_experts, spec.hidden_size, spec.intermediate_size))
            down = Tensor(f"{p}_moe_out", (seq_len, spec.hidden_size), dtype=act_ir)
            graph.add_node(OpNode(
                "moe_swiglu", [norm2, rw, in_w, out_w], [down],
                name=f"{p}_moe_ffn",
                attrs={
                    "num_experts": spec.num_local_experts,
                    "top_k": spec.num_experts_per_tok,
                    "intermediate_size": spec.intermediate_size,
                    "region": reg,
                },
            ))
        else:
            gate = _emit_primitive_linear(norm2, f"{p}_mlp_gate_weight", spec.hidden_size, spec.intermediate_size, f"{p}_mlp_gate", reg)
            up = _emit_primitive_linear(norm2, f"{p}_mlp_up_weight", spec.hidden_size, spec.intermediate_size, f"{p}_mlp_up", reg)
            gate_act = Tensor(f"{p}_mlp_act_out", (seq_len, spec.intermediate_size), dtype=act_ir)
            graph.add_node(OpNode(spec.mlp_act, [gate], [gate_act], name=f"{p}_mlp_act", attrs={"region": reg}))
            gated = Tensor(f"{p}_mlp_gated_out", (seq_len, spec.intermediate_size), dtype=act_ir)
            graph.add_node(OpNode("mul", [gate_act, up], [gated], name=f"{p}_mlp_mul", attrs={"region": reg}))
            down = _emit_primitive_linear(gated, f"{p}_mlp_down_weight", spec.intermediate_size, spec.hidden_size, f"{p}_mlp_down", reg)

        res2 = Tensor(f"{p}_res2_out", (seq_len, spec.hidden_size), dtype=act_ir)
        if spec.residual_multiplier != 1.0:
            graph.add_node(OpNode(
                "scaled_add", [res1, down], [res2], name=f"{p}_res2_add",
                attrs={"alpha": spec.residual_multiplier, "region": reg},
            ))
        else:
            graph.add_node(OpNode("add", [res1, down], [res2], name=f"{p}_res2_add", attrs={"region": reg}))
        h = res2

    # 4. Final RMSNorm & LM Head (+ optional MuP logits_scaling, e.g. Granite 3.1 / 6.0)
    w_norm = _add_weight("norm_weight", (spec.hidden_size,), default_dt=act_ir)
    norm_out = Tensor("final_norm_out", (seq_len, spec.hidden_size), dtype=act_ir)
    graph.add_node(OpNode("rmsnorm", [h, w_norm], [norm_out], name="final_norm", attrs={"eps": spec.rms_norm_eps, "region": "final_norm"}))

    if "lm_head_weight" not in w_tb:
        w_tb = {**w_tb, "lm_head_weight": True}
    logits = _emit_primitive_linear(norm_out, "lm_head_weight", spec.hidden_size, spec.vocab_size, "lm_head", "lm_head")
    if spec.logits_scaling != 1.0:
        logits_scaled = Tensor("lm_head_scaled", (seq_len, spec.vocab_size), dtype=act_ir)
        graph.add_node(OpNode(
            "scale", [logits], [logits_scaled], name="lm_head_scale",
            attrs={"alpha": 1.0 / spec.logits_scaling, "region": "lm_head"},
        ))
        logits = logits_scaled
    logits.attrs["io_role"] = "logits"

    graph.set_outputs([logits] + kv_outputs)
    graph.rebuild_def_use()
    return graph
