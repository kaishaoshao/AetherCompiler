"""
Runtime: Cloud NPU Executable Packager (`.aether_npu`) & End-to-End LLM Serving Runtime (`CloudNpuLLMRuntime`).

Delivers the complete Milestone M3 deployment pipeline for real `Qwen2.5-0.5B` (and arbitrary Qwen2 sizes)
targeting the `64x64 MAC / 32MB SRAM / >=50GB HBM` Cloud NPU/DSA:
  1. Zero-Python-Float-List Compilation:
     - Streams `.safetensors` (or deterministic synthetic Qwen2.5-0.5B) directly into `weights.bin`
       via C99 offline quantizer (`npu_weight_packer.py`), supporting `tie_word_embeddings=True`.
     - Compiles Prefill buckets (`prefill_b{S}.bin`) + Decode (`decode.bin`) into Aether-NPU V1
       256-bit binary microcode sharing ONE unified HBM layout (Weights + In-Place Paged KV-Cache + I/O)
       with ZERO KV-Cache copy between Prefill and Decode!
  2. Standalone `.aether_npu` Executable Package Directory:
     - `manifest.json` (model config, CloudNpuProfile, HBM layout, PC-to-layer map)
     - `weights.bin`   (64B-aligned packed HBM weight image)
     - `prefill_b*.bin` & `decode.bin` (assembled binary microcode streams)
     - `tokenizer.json` (HuggingFace Byte-Level BPE tokenizer)
  3. Full Serving & Per-Layer Roofline Analytics:
     - Byte-Level BPE encode/decode (`runtime/bpe_tokenizer.py`)
     - Top-K / Top-P / Temperature / Repetition-Penalty sampling
     - Per-layer hardware cycle, DMA/Matrix/Vector occupancy, MAC utilization, HBM BW, and
       bottleneck breakdown + Chrome Trace (`trace.json`) export!
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from compiler.backend.npu_codegen import (
    CloudNpuCodegen,
    CloudNpuCompiledArtifact,
    pack_tensor_values_to_bytes,
    unpack_bytes_to_floats,
)
from compiler.backend.npu_isa import NpuEngine
from compiler.backend.npu_sram_planner import align_up
from compiler.backend.npu_weight_packer import (
    HbmWeightManifest,
    PackedWeightEntry,
    SafeTensorsStreamReader,
    pack_qwen2_weights_to_hbm_bin,
)
from compiler.frontend import Graph, OpNode, Tensor, ops
from compiler.frontend.nd_utils import flatten_nd
from compiler.ir.target_desc import CloudNpuProfile
from runtime.bpe_tokenizer import ByteLevelBPETokenizer
from runtime.npu_multicore_sim import MultiCoreExecutionReport, MultiCoreNpuSimulator
from runtime.npu_simulator import AetherNpuSimulator, NpuExecutionReport


# Official HuggingFace Qwen/Qwen2.5-0.5B-Instruct architecture geometry
QWEN2_5_0_5B_CONFIG: Dict[str, Any] = {
    "model_type": "qwen2",
    "vocab_size": 151936,
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 32768,
    "tie_word_embeddings": True,
}

# Official HuggingFace Qwen/Qwen3-0.6B architecture geometry
# Note: explicit `head_dim=128` decouples `q_dim = 16*128 = 2048` from `hidden_size = 1024`,
# adds per-head Q-Norm & K-Norm before RoPE, and disables attention biases (`attention_bias=False`).
QWEN3_0_6B_CONFIG: Dict[str, Any] = {
    "model_type": "qwen3",
    "vocab_size": 151936,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "attention_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 40960,
    "tie_word_embeddings": True,
}


def _dtype_to_ir_str(dt: str) -> str:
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


def _ir_tensor_bytes(shape: Tuple[int, ...], ir_dtype: str) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    if ir_dtype in ("uint8", "int8", "fp8_e4m3"):
        return n
    if ir_dtype in ("bfloat16", "float16"):
        return n * 2
    return n * 4


@dataclass
class UnifiedHbmLayout:
    """Shared HBM address layout across Prefill buckets and Decode (zero KV copy!)."""
    weights_bytes: int
    kv_cache_base: int
    kv_cache_bytes: int
    io_base: int
    scratch_base: int
    total_hbm_bytes: int
    kv_offsets: Dict[str, int]           # layer_{l}_{k|v}_cache -> HBM byte offset
    io_offsets: Dict[str, int]           # input_ids, rope_cos, ..., logits -> HBM byte offset
    act_dtype: str
    max_seq_len: int
    block_size: int
    max_prefill_bucket: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_cache_base": self.kv_cache_base,
            "kv_cache_bytes": self.kv_cache_bytes,
            "io_base": self.io_base,
            "scratch_base": self.scratch_base,
            "total_hbm_bytes": self.total_hbm_bytes,
            "kv_offsets": self.kv_offsets,
            "io_offsets": self.io_offsets,
            "act_dtype": self.act_dtype,
            "max_seq_len": self.max_seq_len,
            "block_size": self.block_size,
            "max_prefill_bucket": self.max_prefill_bucket,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UnifiedHbmLayout":
        return cls(
            weights_bytes=int(d["weights_bytes"]),
            kv_cache_base=int(d["kv_cache_base"]),
            kv_cache_bytes=int(d["kv_cache_bytes"]),
            io_base=int(d["io_base"]),
            scratch_base=int(d["scratch_base"]),
            total_hbm_bytes=int(d["total_hbm_bytes"]),
            kv_offsets={k: int(v) for k, v in d["kv_offsets"].items()},
            io_offsets={k: int(v) for k, v in d["io_offsets"].items()},
            act_dtype=str(d["act_dtype"]),
            max_seq_len=int(d["max_seq_len"]),
            block_size=int(d["block_size"]),
            max_prefill_bucket=int(d["max_prefill_bucket"]),
        )


def _plan_unified_hbm_layout(
    config: Dict[str, Any],
    weight_manifest: HbmWeightManifest,
    act_dtype: str,
    max_seq_len: int,
    block_size: int,
    max_prefill_bucket: int,
    alignment: int = 64,
) -> UnifiedHbmLayout:
    hidden = int(config["hidden_size"])
    inter = int(config["intermediate_size"])
    vocab = int(config["vocab_size"])
    num_layers = int(config["num_hidden_layers"])
    n_heads = int(config["num_attention_heads"])
    n_kv = int(config["num_key_value_heads"])
    hd = int(config.get("head_dim", hidden // n_heads))
    q_dim = n_heads * hd
    kv_dim = n_kv * hd
    num_blocks = (max_seq_len + block_size - 1) // block_size
    cache_slots = num_blocks * block_size
    act_ir = _dtype_to_ir_str(act_dtype)

    cursor = align_up(weight_manifest.total_weight_bytes, alignment)

    # Region 1: Persistent Paged KV-Cache for all layers (shared by Prefill & Decode!)
    kv_base = cursor
    kv_offsets: Dict[str, int] = {}
    kv_one_bytes = align_up(_ir_tensor_bytes((cache_slots, kv_dim), act_ir), alignment)
    for l in range(num_layers):
        kv_offsets[f"layer_{l}_k_cache"] = cursor
        cursor += kv_one_bytes
        kv_offsets[f"layer_{l}_v_cache"] = cursor
        cursor += kv_one_bytes
    kv_bytes = cursor - kv_base

    # Region 2: Dynamic Runtime I/O (sized for max_prefill_bucket so every bucket shares exact addresses!)
    io_base = cursor
    io_offsets: Dict[str, int] = {}
    io_specs = [
        ("input_ids", (max_prefill_bucket,), "float32"),
        ("rope_cos_table", (max_prefill_bucket, hd), act_ir),
        ("rope_sin_table", (max_prefill_bucket, hd), act_ir),
        ("slot_mapping", (max_prefill_bucket,), "float32"),
        ("block_table", (num_blocks,), "float32"),
        ("context_len", (1,), "float32"),
        ("logits", (max_prefill_bucket, vocab), act_ir),
    ]
    for name, shp, dt in io_specs:
        io_offsets[name] = cursor
        cursor += align_up(_ir_tensor_bytes(shp, dt), alignment)

    # Region 3: HBM Activation Scratchpad (16 slots guarantees zero liveness aliasing in multi-core mode!)
    scratch_base = cursor
    max_inter_bytes = align_up(_ir_tensor_bytes((max_prefill_bucket, max(hidden, q_dim, inter)), act_ir), alignment)
    scratch_bytes = max(128 * 1024, 16 * max_inter_bytes)
    total_hbm = align_up(scratch_base + scratch_bytes, 4096)

    return UnifiedHbmLayout(
        weights_bytes=weight_manifest.total_weight_bytes,
        kv_cache_base=kv_base,
        kv_cache_bytes=kv_bytes,
        io_base=io_base,
        scratch_base=scratch_base,
        total_hbm_bytes=total_hbm,
        kv_offsets=kv_offsets,
        io_offsets=io_offsets,
        act_dtype=act_ir,
        max_seq_len=max_seq_len,
        block_size=block_size,
        max_prefill_bucket=max_prefill_bucket,
    )


def _build_qwen2_npu_graph_and_assign_hbm(
    config: Dict[str, Any],
    mode: str,
    seq_len: int,
    precision: str,
    weight_manifest: HbmWeightManifest,
    hbm_layout: UnifiedHbmLayout,
) -> Tuple[Graph, Dict[str, Tuple[int, int]]]:
    """
    Builds a lightweight metadata-only Qwen2/Qwen2.5 Graph (ZERO Python float lists!),
    runs `RewriteDriver` fusion (`fused_add_rmsnorm`, `fused_silu_mul`, `fused_rope_paged_kv_append`),
    and assigns the exact unified HBM offsets (Weights + In-Place KV-Cache + I/O + Scratch).
    Returns `(fused_graph, layer_node_ranges)` for exact per-layer Roofline attribution.
    """
    vocab = int(config["vocab_size"])
    hidden = int(config["hidden_size"])
    inter = int(config["intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    n_heads = int(config["num_attention_heads"])
    n_kv = int(config["num_key_value_heads"])
    hd = int(config.get("head_dim", hidden // n_heads))
    q_dim = n_heads * hd
    kv_dim = n_kv * hd
    eps = float(config.get("rms_norm_eps", 1e-6))
    blk_sz = hbm_layout.block_size
    num_blocks = (hbm_layout.max_seq_len + blk_sz - 1) // blk_sz
    cache_slots = num_blocks * blk_sz
    act_ir = hbm_layout.act_dtype
    model_tag = str(config.get("model_type", "qwen2")).upper()

    graph = Graph(f"{model_tag}_NPU_{mode}_S{seq_len}_{precision}")

    def _make_weight_tensor(name: str) -> Tuple[Tensor, Optional[Tensor], PackedWeightEntry]:
        ent = weight_manifest.entries[name]
        ir_dt = _dtype_to_ir_str(ent.dtype)
        # For INT4 packed weights, shape in Graph is (K, N // 2) or flat packed bytes; keep logical (K, N)
        # for shape inference while storing exact byte offset & transpose_b flag in attrs!
        t = Tensor(name, ent.shape, dtype=ir_dt, attrs={"transpose_b": ent.transpose_b})
        t.allocated_offset = ent.hbm_offset
        graph.add_input(t)
        sc_t = None
        if ent.scale_hbm_offset is not None and ent.scale_bytes > 0:
            sc_t = Tensor(f"{name}_scales", (ent.scale_bytes // 4,), dtype="float32")
            sc_t.allocated_offset = ent.scale_hbm_offset
            graph.add_input(sc_t)
        return t, sc_t, ent

    def _emit_linear(x: Tensor, w_name: str, out_cols: int, node_name: str, bias_name: Optional[str] = None) -> Tensor:
        w_t, sc_t, ent = _make_weight_tensor(w_name)
        b_t = None
        if bias_name is not None and bias_name in weight_manifest.entries:
            b_t, _, _ = _make_weight_tensor(bias_name)

        M = int(x.shape[0])
        out_t = Tensor(f"{node_name}_out", (M, out_cols), dtype=act_ir)
        if sc_t is not None:
            # Quantized linear (W8A8 / W4A8 / W4A16) -> quant_matmul!
            inps = [x, w_t, sc_t] + ([b_t] if b_t is not None else [])
            ep = "bias" if b_t is not None else "none"
            node = OpNode(
                op_type="quant_matmul",
                inputs=inps,
                outputs=[out_t],
                name=node_name,
                attrs={
                    "quant_dtype": ent.dtype,
                    "group_size": ent.group_size,
                    "epilogue": ep,
                    "transpose_b": ent.transpose_b,
                },
            )
            graph.add_node(node)
        elif b_t is not None:
            node = OpNode(
                op_type="fused_matmul_add",
                inputs=[x, w_t, b_t],
                outputs=[out_t],
                name=node_name,
                attrs={"transpose_b": ent.transpose_b},
            )
            graph.add_node(node)
        else:
            node = OpNode(
                op_type="matmul",
                inputs=[x, w_t],
                outputs=[out_t],
                name=node_name,
                attrs={"transpose_b": ent.transpose_b},
            )
            graph.add_node(node)
        return out_t

    # Dynamic runtime inputs (bound to unified IO HBM offsets)
    token_ids = Tensor("input_ids", (seq_len,), dtype="float32")
    cos_tab = Tensor("rope_cos_table", (seq_len, hd), dtype=act_ir)
    sin_tab = Tensor("rope_sin_table", (seq_len, hd), dtype=act_ir)
    slot_mapping = Tensor("slot_mapping", (seq_len,), dtype="float32")
    for t in (token_ids, cos_tab, sin_tab, slot_mapping):
        t.allocated_offset = hbm_layout.io_offsets[t.name]
        graph.add_input(t)

    block_table = None
    context_len_t = None
    if mode == "decode":
        block_table = Tensor("block_table", (num_blocks,), dtype="float32")
        context_len_t = Tensor("context_len", (1,), dtype="float32")
        block_table.allocated_offset = hbm_layout.io_offsets["block_table"]
        context_len_t.allocated_offset = hbm_layout.io_offsets["context_len"]
        graph.add_input(block_table)
        graph.add_input(context_len_t)

    # 1. Embedding
    emb_w, _, _ = _make_weight_tensor("embed_tokens_weight")
    h = Tensor("embed_tokens_out", (seq_len, hidden), dtype=act_ir)
    graph.add_node(OpNode("embedding", [token_ids, emb_w], [h], name="embed_tokens", attrs={"region": "embedding"}))

    kv_outputs: List[Tensor] = []

    # 2. Transformer Decoder Layers (0 .. num_layers - 1)
    for l in range(num_layers):
        p = f"layer_{l}"
        reg = p
        kc_in = Tensor(f"{p}_k_cache", (cache_slots, kv_dim), dtype=act_ir)
        vc_in = Tensor(f"{p}_v_cache", (cache_slots, kv_dim), dtype=act_ir)
        kc_in.allocated_offset = hbm_layout.kv_offsets[kc_in.name]
        vc_in.allocated_offset = hbm_layout.kv_offsets[vc_in.name]
        graph.add_input(kc_in)
        graph.add_input(vc_in)

        # Input RMSNorm
        w_in_rms, _, _ = _make_weight_tensor(f"{p}_input_norm_weight")
        norm1 = Tensor(f"{p}_input_norm_out", (seq_len, hidden), dtype=act_ir)
        graph.add_node(OpNode("rmsnorm", [h, w_in_rms], [norm1], name=f"{p}_input_norm", attrs={"eps": eps, "region": reg}))

        # Q, K, V projections (`q_dim = n_heads * head_dim`, decoupled from `hidden` in Qwen3!)
        q = _emit_linear(norm1, f"{p}_attn_q_weight", q_dim, f"{p}_attn_q", bias_name=f"{p}_attn_q_bias")
        k = _emit_linear(norm1, f"{p}_attn_k_weight", kv_dim, f"{p}_attn_k", bias_name=f"{p}_attn_k_bias")
        v = _emit_linear(norm1, f"{p}_attn_v_weight", kv_dim, f"{p}_attn_v", bias_name=f"{p}_attn_v_bias")
        for n in graph.nodes[-3:]:
            n.attrs["region"] = reg

        # Optional per-head Q-Norm & K-Norm BEFORE RoPE (Qwen3 / Gemma2/3 architecture!)
        q_norm_key = f"{p}_attn_q_norm_weight"
        k_norm_key = f"{p}_attn_k_norm_weight"
        if q_norm_key in weight_manifest.entries:
            w_q_rms, _, _ = _make_weight_tensor(q_norm_key)
            q_normed = Tensor(f"{p}_attn_q_norm_out", (seq_len, q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "rmsnorm", [q, w_q_rms], [q_normed],
                name=f"{p}_attn_q_norm", attrs={"eps": eps, "head_dim": hd, "region": reg},
            ))
            q = q_normed
        if k_norm_key in weight_manifest.entries:
            w_k_rms, _, _ = _make_weight_tensor(k_norm_key)
            k_normed = Tensor(f"{p}_attn_k_norm_out", (seq_len, kv_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "rmsnorm", [k, w_k_rms], [k_normed],
                name=f"{p}_attn_k_norm", attrs={"eps": eps, "head_dim": hd, "region": reg},
            ))
            k = k_normed

        # Q RoPE
        q_rot = Tensor(f"{p}_attn_q_rope_out", (seq_len, q_dim), dtype=act_ir)
        graph.add_node(OpNode("rope", [q, cos_tab, sin_tab], [q_rot], name=f"{p}_attn_q_rope", attrs={"head_dim": hd, "region": reg}))

        # K RoPE + In-Place Paged KV Append
        kc_out = Tensor(f"{p}_k_append_out", (cache_slots, kv_dim), dtype=act_ir)
        kc_out.allocated_offset = kc_in.allocated_offset  # Strict In-Place HBM KV-Cache!
        vc_out = Tensor(f"{p}_v_append_out", (cache_slots, kv_dim), dtype=act_ir)
        vc_out.allocated_offset = vc_in.allocated_offset  # Strict In-Place HBM KV-Cache!

        if mode == "decode":
            # Directly emit fused_rope_paged_kv_append (eliminates intermediate k_rot!)
            graph.add_node(OpNode(
                "fused_rope_paged_kv_append",
                [kc_in, k, cos_tab, sin_tab, slot_mapping],
                [kc_out],
                name=f"{p}_k_rope_append",
                attrs={"head_dim": hd, "region": reg},
            ))
            graph.add_node(OpNode(
                "paged_kv_append",
                [vc_in, v, slot_mapping],
                [vc_out],
                name=f"{p}_v_append",
                attrs={"region": reg},
            ))
            ctx_out = Tensor(f"{p}_paged_attn_out", (seq_len, q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "paged_attention",
                [q_rot, kc_out, vc_out, block_table, context_len_t],
                [ctx_out],
                name=f"{p}_paged_attn",
                attrs={
                    "context_len": cache_slots,
                    "block_size": blk_sz,
                    "num_heads": n_heads,
                    "num_kv_heads": n_kv,
                    "causal": True,
                    "region": reg,
                },
            ))
        else:
            k_rot = Tensor(f"{p}_attn_k_rope_out", (seq_len, kv_dim), dtype=act_ir)
            graph.add_node(OpNode("rope", [k, cos_tab, sin_tab], [k_rot], name=f"{p}_attn_k_rope", attrs={"head_dim": hd, "region": reg}))
            graph.add_node(OpNode("paged_kv_append", [kc_in, k_rot, slot_mapping], [kc_out], name=f"{p}_k_append", attrs={"region": reg}))
            graph.add_node(OpNode("paged_kv_append", [vc_in, v, slot_mapping], [vc_out], name=f"{p}_v_append", attrs={"region": reg}))
            ctx_out = Tensor(f"{p}_attn_sdpa_out", (seq_len, q_dim), dtype=act_ir)
            graph.add_node(OpNode(
                "attention",
                [q_rot, k_rot, v],
                [ctx_out],
                name=f"{p}_attn_sdpa",
                attrs={"num_heads": n_heads, "num_kv_heads": n_kv, "causal": True, "region": reg},
            ))

        kv_outputs.extend([kc_out, vc_out])

        # Output projection + Fused Residual Add & Post-Attention RMSNorm
        attn_out = _emit_linear(ctx_out, f"{p}_attn_out_weight", hidden, f"{p}_attn_out")
        graph.nodes[-1].attrs["region"] = reg
        w_post_rms, _, _ = _make_weight_tensor(f"{p}_post_norm_weight")
        res1 = Tensor(f"{p}_res1_out", (seq_len, hidden), dtype=act_ir)
        norm2 = Tensor(f"{p}_post_norm_out", (seq_len, hidden), dtype=act_ir)
        graph.add_node(OpNode(
            "fused_add_rmsnorm",
            [h, attn_out, w_post_rms],
            [res1, norm2],
            name=f"{p}_res1_post_norm",
            attrs={"eps": eps, "region": reg},
        ))

        # SwiGLU MLP: Gate + Up -> Fused SiLU*Mul -> Down + Residual
        gate = _emit_linear(norm2, f"{p}_mlp_gate_weight", inter, f"{p}_mlp_gate")
        graph.nodes[-1].attrs["region"] = reg
        up = _emit_linear(norm2, f"{p}_mlp_up_weight", inter, f"{p}_mlp_up")
        graph.nodes[-1].attrs["region"] = reg
        swi = Tensor(f"{p}_mlp_swiglu_out", (seq_len, inter), dtype=act_ir)
        graph.add_node(OpNode("fused_silu_mul", [gate, up], [swi], name=f"{p}_mlp_swiglu", attrs={"region": reg}))
        down = _emit_linear(swi, f"{p}_mlp_down_weight", hidden, f"{p}_mlp_down")
        graph.nodes[-1].attrs["region"] = reg
        res2 = Tensor(f"{p}_res2_out", (seq_len, hidden), dtype=act_ir)
        graph.add_node(OpNode("add", [res1, down], [res2], name=f"{p}_res2", attrs={"region": reg}))
        h = res2

    # 3. Final RMSNorm & LM Head
    w_norm, _, _ = _make_weight_tensor("norm_weight")
    norm_out = Tensor("final_norm_out", (seq_len, hidden), dtype=act_ir)
    graph.add_node(OpNode("rmsnorm", [h, w_norm], [norm_out], name="final_norm", attrs={"eps": eps, "region": "final_norm"}))

    logits = _emit_linear(norm_out, "lm_head_weight", vocab, "lm_head")
    graph.nodes[-1].attrs["region"] = "lm_head"
    logits.allocated_offset = hbm_layout.io_offsets["logits"]

    graph.set_outputs([logits] + kv_outputs)

    # Assign rotating 16-slot HBM scratch offsets (zero liveness conflict across all Qwen2/Qwen3 layers!)
    slot_stride = align_up(_ir_tensor_bytes((hbm_layout.max_prefill_bucket, max(hidden, q_dim, inter)), act_ir), 64)
    scratch_idx = 0
    for t in graph.get_all_tensors():
        if getattr(t, "allocated_offset", None) is None:
            t.allocated_offset = hbm_layout.scratch_base + (scratch_idx % 16) * slot_stride
            scratch_idx += 1

    # Record node index ranges per semantic region (embedding, layer_0..N-1, final_norm, lm_head)
    region_nodes: Dict[str, Tuple[int, int]] = {}
    for ni, node in enumerate(graph.nodes):
        reg = str(node.attrs.get("region", "other"))
        if reg not in region_nodes:
            region_nodes[reg] = (ni, ni + 1)
        else:
            st, _ = region_nodes[reg]
            region_nodes[reg] = (st, ni + 1)

    graph.rebuild_def_use()
    return graph, region_nodes


def _compile_graph_with_pc_regions(
    graph: Graph,
    profile: CloudNpuProfile,
    enable_double_buffering: bool = True,
    enable_sram_fusion: bool = True,
    quant_activation_mode: str = "w4a8",
) -> Tuple[CloudNpuCompiledArtifact, Dict[str, Tuple[int, int]]]:
    """
    Compiles `graph` via `CloudNpuCodegen` while capturing exact `[pc_start, pc_end)` microcode
    ranges per semantic region (`embedding`, `layer_0`..`layer_N`, `final_norm`, `lm_head`).
    """
    cg = CloudNpuCodegen(
        profile=profile,
        enable_double_buffering=enable_double_buffering,
        enable_sram_fusion=enable_sram_fusion,
        quant_activation_mode=quant_activation_mode,
    )
    # Build region mapping by tracking instruction count around each node via a thin subclass hook
    pc_regions: Dict[str, Tuple[int, int]] = {}
    orig_emit = cg.emit_graph

    # Use lightweight per-region PC tagging from instruction comments (every node tags its comments with node.name)
    artifact = orig_emit(graph)
    node_to_region = {n.name: str(n.attrs.get("region", "other")) for n in graph.nodes}
    cur_region = "embedding"
    for pc, ins in enumerate(artifact.program.instructions):
        cmt = ins.comment or ""
        for nname, reg in node_to_region.items():
            if nname in cmt:
                cur_region = reg
                break
        if cur_region not in pc_regions:
            pc_regions[cur_region] = (pc, pc + 1)
        else:
            st, _ = pc_regions[cur_region]
            pc_regions[cur_region] = (st, pc + 1)

    return artifact, pc_regions


def _build_rope_tables(max_seq_len: int, head_dim: int, theta: float = 1000000.0) -> Tuple[List[List[float]], List[List[float]]]:
    inv_freq = [1.0 / (theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    cos_tab, sin_tab = [], []
    for pos in range(max_seq_len):
        freqs = [pos * f for f in inv_freq]
        emb = freqs + freqs
        cos_tab.append([math.cos(v) for v in emb])
        sin_tab.append([math.sin(v) for v in emb])
    return cos_tab, sin_tab


def sample_next_token(
    logits: Sequence[float],
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seen_tokens: Optional[Sequence[int]] = None,
    rng: Optional[random.Random] = None,
) -> int:
    """Production LLM sampler supporting Greedy, Temperature, Top-K, Top-P (nucleus), and Repetition Penalty."""
    scores = list(logits)
    if repetition_penalty != 1.0 and seen_tokens:
        for tid in set(seen_tokens):
            if 0 <= tid < len(scores):
                if scores[tid] > 0:
                    scores[tid] /= repetition_penalty
                else:
                    scores[tid] *= repetition_penalty

    if temperature <= 0.0:
        best_i = 0
        best_v = scores[0]
        for i in range(1, len(scores)):
            if scores[i] > best_v:
                best_v = scores[i]
                best_i = i
        return best_i

    inv_t = 1.0 / max(temperature, 1e-6)
    scaled = [(v * inv_t, i) for i, v in enumerate(scores)]
    if top_k > 0 and top_k < len(scaled):
        scaled.sort(key=lambda x: x[0], reverse=True)
        scaled = scaled[:top_k]
    elif top_p < 1.0:
        scaled.sort(key=lambda x: x[0], reverse=True)

    mx = max(v for v, _ in scaled)
    exps = [(math.exp(v - mx), i) for v, i in scaled]
    total = sum(e for e, _ in exps)
    probs = [(e / total, i) for e, i in exps]

    if top_p < 1.0:
        cum = 0.0
        kept = []
        for p, i in probs:
            kept.append((p, i))
            cum += p
            if cum >= top_p:
                break
        sub_sum = sum(p for p, _ in kept)
        probs = [(p / sub_sum, i) for p, i in kept]

    r = (rng or random).random()
    acc = 0.0
    for p, i in probs:
        acc += p
        if r <= acc:
            return i
    return probs[-1][1]


@dataclass
class LayerRooflineRow:
    region: str
    cycles: int
    dma_cycles: int
    matrix_cycles: int
    vector_cycles: int
    macs: int
    hbm_bytes: int
    mac_util_pct: float
    eff_bw_gbs: float
    bottleneck: str


@dataclass
class CloudNpuGenerationResult:
    prompt: str
    prompt_token_ids: List[int]
    generated_token_ids: List[int]
    generated_text: str
    prefill_bucket: int
    prefill_report: NpuExecutionReport
    decode_reports: List[NpuExecutionReport]
    host_prefill_ms: float
    host_decode_ms: float
    layer_roofline_decode: List[LayerRooflineRow] = field(default_factory=list)

    @property
    def sim_ttft_ms(self) -> float:
        return self.prefill_report.estimated_time_us / 1000.0

    @property
    def sim_avg_tpot_ms(self) -> float:
        if not self.decode_reports:
            return 0.0
        return sum(r.estimated_time_us for r in self.decode_reports) / (len(self.decode_reports) * 1000.0)

    @property
    def sim_decode_tok_s(self) -> float:
        tpot = self.sim_avg_tpot_ms
        return (1000.0 / tpot) if tpot > 0 else 0.0

    def format_roofline_table(self, max_layers_shown: int = 6) -> str:
        pre = self.prefill_report
        mac_u = pre.aggregate_mac_util_pct if isinstance(pre, MultiCoreExecutionReport) else pre.mac_utilization_pct
        extra_pre = (
            f"Cores={pre.num_cores}, Barriers={pre.barrier_count}, LoadBal={pre.load_balance_efficiency_pct:.1f}%"
            if isinstance(pre, MultiCoreExecutionReport)
            else f"Overlap={pre.overlap_speedup:.2f}x"
        )
        lines = [
            f"=== Cloud NPU Roofline & Performance Report ({pre.profile.name}, {pre.profile.num_cores}-Core) ===",
            f"  * Prefill (Bucket S={self.prefill_bucket}, {len(self.prompt_token_ids)} toks): "
            f"TTFT={self.sim_ttft_ms:.3f} ms ({pre.total_cycles:,} cyc, MAC Util={mac_u:.1f}%, {extra_pre})",
            f"  * Decode  ({len(self.decode_reports)} steps): "
            f"TPOT={self.sim_avg_tpot_ms:.3f} ms/tok -> {self.sim_decode_tok_s:.1f} tok/s "
            f"(Host Sim Time: prefill={self.host_prefill_ms:.0f}ms, decode={self.host_decode_ms:.0f}ms)",
        ]
        if self.layer_roofline_decode:
            lines.append("  * Per-Region Decode Breakdown (Last Step):")
            lines.append(f"    {'Region':<14} {'Cycles':>10} {'DMA':>8} {'MAT':>8} {'VEC':>7} {'HBM(MB)':>8} {'BW(GB/s)':>9} {'Bottleneck'}")
            rows = self.layer_roofline_decode
            if len(rows) > max_layers_shown + 4:
                shown = rows[:3] + [None] + rows[-3:]
            else:
                shown = rows
            for r in shown:
                if r is None:
                    lines.append(f"    {'...':<14} {'...':>10}")
                    continue
                lines.append(
                    f"    {r.region:<14} {r.cycles:>10,} {r.dma_cycles:>8,} {r.matrix_cycles:>8,} "
                    f"{r.vector_cycles:>7,} {r.hbm_bytes / 1e6:>8.2f} {r.eff_bw_gbs:>9.1f} {r.bottleneck}"
                )
        return "\n".join(lines)


class CloudNpuLLMRuntime:
    """
    End-to-End Compiled Cloud NPU LLM Serving Runtime operating purely on `.aether_npu`
    binary packages (microcode `.bin` + C99-packed `weights.bin` + Byte-Level BPE tokenizer).
    """

    def __init__(
        self,
        package_dir: str,
        manifest: Dict[str, Any],
        profile: CloudNpuProfile,
        hbm_layout: UnifiedHbmLayout,
        tokenizer: ByteLevelBPETokenizer,
        prefill_binaries: Dict[int, Any],
        decode_binary: Any,
    ):
        self.package_dir = package_dir
        self.manifest = manifest
        self.config = manifest["model_config"]
        self.precision = manifest["precision"]
        self.profile = profile
        self.num_cores = max(1, int(profile.num_cores))
        self.hbm_layout = hbm_layout
        self.tokenizer = tokenizer
        self.prefill_binaries = prefill_binaries
        self.decode_binary = decode_binary
        self.decode_pc_regions: Dict[str, Tuple[int, int]] = {
            k: (int(v[0]), int(v[1])) for k, v in manifest.get("decode_pc_regions", {}).items()
        }

        head_dim = int(self.config.get("head_dim", int(self.config["hidden_size"]) // int(self.config["num_attention_heads"])))
        theta = float(self.config.get("rope_theta", 1000000.0))
        self._cos_tab, self._sin_tab = _build_rope_tables(hbm_layout.max_seq_len, head_dim, theta=theta)

        # Allocate persistent simulated HBM & zero-copy stream `weights.bin` directly into HBM!
        if self.num_cores > 1:
            self.sim = MultiCoreNpuSimulator(profile=profile, hbm_sim_bytes=hbm_layout.total_hbm_bytes)
        else:
            self.sim = AetherNpuSimulator(profile=profile, hbm_sim_bytes=hbm_layout.total_hbm_bytes)
        weights_path = os.path.join(package_dir, "weights.bin")
        self.weights_loaded_bytes = self.sim.load_hbm_from_file(0, weights_path)

    @classmethod
    def compile_and_package(
        cls,
        output_package_dir: str,
        config: Dict[str, Any],
        precision: str = "w4a8",
        group_size: int = 32,
        prefill_buckets: Sequence[int] = (8,),
        max_seq_len: int = 128,
        block_size: int = 16,
        checkpoint_dir: Optional[str] = None,
        profile: Optional[CloudNpuProfile] = None,
        enable_double_buffering: bool = True,
        enable_sram_fusion: bool = True,
        synthetic_seed: int = 2026,
    ) -> "CloudNpuLLMRuntime":
        """
        Compiles a Qwen2/Qwen2.5 model (real HuggingFace checkpoint dir OR synthetic config)
        into a standalone `.aether_npu` executable package directory and loads it immediately!
        """
        os.makedirs(output_package_dir, exist_ok=True)
        prof = profile or CloudNpuProfile()
        buckets = sorted(set(int(b) for b in prefill_buckets))
        max_bucket = max(buckets)
        prec = precision.lower()
        act_dtype = "fp32" if prec == "fp32" else ("fp16" if prec == "fp16" else "bf16")
        quant_act_mode = "w4a16" if prec == "w4a16" else "w4a8"

        # 1. Stream weights directly into HBM binary image `weights.bin` via C99!
        reader = SafeTensorsStreamReader(checkpoint_dir) if checkpoint_dir else None
        weights_bin_path = os.path.join(output_package_dir, "weights.bin")
        w_manifest = pack_qwen2_weights_to_hbm_bin(
            config=config,
            output_bin_path=weights_bin_path,
            precision=prec,
            group_size=group_size,
            safetensors_reader=reader,
            synthetic_seed=synthetic_seed,
        )

        # 2. Plan unified HBM layout (Weights + Shared In-Place KV-Cache + I/O + Scratch)
        hbm_layout = _plan_unified_hbm_layout(
            config=config,
            weight_manifest=w_manifest,
            act_dtype=act_dtype,
            max_seq_len=max_seq_len,
            block_size=block_size,
            max_prefill_bucket=max_bucket,
        )

        # 3. Compile Prefill buckets -> `prefill_b{S}.bin` (or `prefill_b{S}_c{c}.bin` for multi-core!)
        prefill_bins: Dict[int, Any] = {}
        prefill_meta: Dict[str, Any] = {}
        num_cores = max(1, int(prof.num_cores))
        if num_cores > 1:
            from compiler.backend.npu_multicore_codegen import MultiCoreNpuCodegen
            mc_cg = MultiCoreNpuCodegen(
                profile=prof, enable_double_buffering=enable_double_buffering, quant_activation_mode=quant_act_mode
            )
            for S in buckets:
                g_pre, _ = _build_qwen2_npu_graph_and_assign_hbm(config, "prefill", S, prec, w_manifest, hbm_layout)
                mc_pre = mc_cg.emit_graph(g_pre)
                files = []
                for c, cb in enumerate(mc_pre.core_binaries):
                    fn = f"prefill_b{S}_c{c}.bin"
                    with open(os.path.join(output_package_dir, fn), "wb") as f:
                        f.write(cb)
                    files.append(fn)
                prefill_bins[S] = mc_pre.core_binaries
                prefill_meta[str(S)] = {
                    "files": files,
                    "num_insns": sum(len(p) for p in mc_pre.core_programs),
                    "binary_bytes": sum(len(b) for b in mc_pre.core_binaries),
                    "peak_sram_bytes": mc_pre.peak_sram_bytes_per_core,
                    "barriers": mc_pre.total_barriers,
                }
            g_dec, _ = _build_qwen2_npu_graph_and_assign_hbm(config, "decode", 1, prec, w_manifest, hbm_layout)
            mc_dec = mc_cg.emit_graph(g_dec)
            dec_files = []
            for c, cb in enumerate(mc_dec.core_binaries):
                fn = f"decode_c{c}.bin"
                with open(os.path.join(output_package_dir, fn), "wb") as f:
                    f.write(cb)
                dec_files.append(fn)
            decode_bin_obj: Any = mc_dec.core_binaries
            decode_meta = {
                "files": dec_files,
                "num_insns": sum(len(p) for p in mc_dec.core_programs),
                "binary_bytes": sum(len(b) for b in mc_dec.core_binaries),
                "peak_sram_bytes": mc_dec.peak_sram_bytes_per_core,
                "barriers": mc_dec.total_barriers,
            }
            dec_pc_regs: Dict[str, Tuple[int, int]] = {}
        else:
            for S in buckets:
                g_pre, _ = _build_qwen2_npu_graph_and_assign_hbm(config, "prefill", S, prec, w_manifest, hbm_layout)
                art_pre, pre_pc_regs = _compile_graph_with_pc_regions(
                    g_pre, prof, enable_double_buffering, enable_sram_fusion, quant_act_mode
                )
                bin_name = f"prefill_b{S}.bin"
                with open(os.path.join(output_package_dir, bin_name), "wb") as f:
                    f.write(art_pre.binary)
                prefill_bins[S] = art_pre.binary
                prefill_meta[str(S)] = {
                    "file": bin_name,
                    "num_insns": len(art_pre.program),
                    "binary_bytes": len(art_pre.binary),
                    "peak_sram_bytes": art_pre.peak_sram_bytes,
                    "sram_resident_hits": art_pre.sram_resident_hits,
                    "double_buffered_gemms": art_pre.double_buffered_gemms,
                }

            # 4. Compile Decode (`S=1`) -> `decode.bin`
            g_dec, _ = _build_qwen2_npu_graph_and_assign_hbm(config, "decode", 1, prec, w_manifest, hbm_layout)
            art_dec, dec_pc_regs = _compile_graph_with_pc_regions(
                g_dec, prof, enable_double_buffering, enable_sram_fusion, quant_act_mode
            )
            with open(os.path.join(output_package_dir, "decode.bin"), "wb") as f:
                f.write(art_dec.binary)
            decode_bin_obj = art_dec.binary
            decode_meta = {
                "file": "decode.bin",
                "num_insns": len(art_dec.program),
                "binary_bytes": len(art_dec.binary),
                "peak_sram_bytes": art_dec.peak_sram_bytes,
                "sram_resident_hits": art_dec.sram_resident_hits,
                "double_buffered_gemms": art_dec.double_buffered_gemms,
            }

        # 5. Bundle Byte-Level BPE tokenizer
        tok_dst = os.path.join(output_package_dir, "tokenizer.json")
        if checkpoint_dir and os.path.exists(os.path.join(checkpoint_dir, "tokenizer.json")):
            shutil.copyfile(os.path.join(checkpoint_dir, "tokenizer.json"), tok_dst)
            tokenizer = ByteLevelBPETokenizer.from_tokenizer_json(tok_dst)
        else:
            tokenizer = ByteLevelBPETokenizer.create_byte_fallback(vocab_size=int(config["vocab_size"]))
            tokenizer.save_tokenizer_json(tok_dst)

        # 6. Write self-contained `manifest.json`
        manifest = {
            "format": "aether_npu_package_v1",
            "model_config": dict(config),
            "precision": prec,
            "group_size": group_size,
            "profile": {
                "name": prof.name,
                "num_cores": num_cores,
                "num_cards": int(prof.num_cards),
                "mac_rows": prof.mac_rows,
                "mac_cols": prof.mac_cols,
                "sram_bytes_per_core": prof.sram_bytes_per_core,
                "hbm_bytes": prof.hbm_bytes,
                "clock_ghz": prof.clock_ghz,
                "hbm_bw_gbs": prof.hbm_bw_gbs,
                "dma_bw_gbs_per_core": prof.dma_bw_gbs_per_core,
            },
            "hbm_layout": hbm_layout.to_dict(),
            "weight_manifest": w_manifest.to_dict(),
            "prefill_buckets": prefill_meta,
            "decode": decode_meta,
            "decode_pc_regions": {k: [v[0], v[1]] for k, v in dec_pc_regs.items()},
        }
        with open(os.path.join(output_package_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return cls(
            package_dir=output_package_dir,
            manifest=manifest,
            profile=prof,
            hbm_layout=hbm_layout,
            tokenizer=tokenizer,
            prefill_binaries=prefill_bins,
            decode_binary=decode_bin_obj,
        )

    @classmethod
    def load_package(cls, package_dir: str) -> "CloudNpuLLMRuntime":
        """Reloads a pre-compiled `.aether_npu` package directly (zero recompilation!)."""
        with open(os.path.join(package_dir, "manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        p_cfg = manifest["profile"]
        num_cores = int(p_cfg.get("num_cores", 1))
        profile = CloudNpuProfile(
            name=p_cfg["name"],
            num_cores=num_cores,
            num_cards=int(p_cfg.get("num_cards", 1)),
            mac_rows=int(p_cfg["mac_rows"]),
            mac_cols=int(p_cfg["mac_cols"]),
            sram_bytes_per_core=int(p_cfg["sram_bytes_per_core"]),
            hbm_bytes=int(p_cfg["hbm_bytes"]),
            clock_ghz=float(p_cfg["clock_ghz"]),
            hbm_bw_gbs=float(p_cfg["hbm_bw_gbs"]),
            dma_bw_gbs_per_core=float(p_cfg["dma_bw_gbs_per_core"]),
        )
        hbm_layout = UnifiedHbmLayout.from_dict(manifest["hbm_layout"])
        tokenizer = ByteLevelBPETokenizer.from_pretrained(
            package_dir, fallback_vocab_size=int(manifest["model_config"]["vocab_size"])
        )
        prefill_bins: Dict[int, Any] = {}
        for s_str, meta in manifest["prefill_buckets"].items():
            if "files" in meta:
                prefill_bins[int(s_str)] = [open(os.path.join(package_dir, fn), "rb").read() for fn in meta["files"]]
            else:
                with open(os.path.join(package_dir, meta["file"]), "rb") as f:
                    prefill_bins[int(s_str)] = f.read()
        if "files" in manifest["decode"]:
            decode_bin: Any = [open(os.path.join(package_dir, fn), "rb").read() for fn in manifest["decode"]["files"]]
        else:
            with open(os.path.join(package_dir, manifest["decode"]["file"]), "rb") as f:
                decode_bin = f.read()

        return cls(
            package_dir=package_dir,
            manifest=manifest,
            profile=profile,
            hbm_layout=hbm_layout,
            tokenizer=tokenizer,
            prefill_binaries=prefill_bins,
            decode_binary=decode_bin,
        )

    def _select_prefill_bucket(self, prompt_len: int) -> int:
        for b in sorted(self.prefill_binaries.keys()):
            if b >= prompt_len:
                return b
        return max(self.prefill_binaries.keys())

    def analyze_decode_layer_roofline(self, report: NpuExecutionReport) -> List[LayerRooflineRow]:
        """Computes exact per-layer cycles, MAC utilization, HBM BW, and bottleneck from trace."""
        if not report.trace or not self.decode_pc_regions:
            return []
        ordered_regions = sorted(self.decode_pc_regions.items(), key=lambda kv: kv[1][0])
        rows: List[LayerRooflineRow] = []
        for reg_name, (pc_lo, pc_hi) in ordered_regions:
            evs = [e for e in report.trace if pc_lo <= e.pc < pc_hi]
            if not evs:
                continue
            min_s = min(e.start_cycle for e in evs)
            max_e = max(e.end_cycle for e in evs)
            cyc = max(1, max_e - min_s)
            dma_c = sum(e.end_cycle - e.start_cycle for e in evs if e.engine == NpuEngine.DMA)
            mat_c = sum(e.end_cycle - e.start_cycle for e in evs if e.engine == NpuEngine.MATRIX)
            vec_c = sum(e.end_cycle - e.start_cycle for e in evs if e.engine == NpuEngine.VECTOR)
            macs = sum(e.macs for e in evs)
            hbm_b = sum(e.bytes_moved for e in evs if e.opcode.name in ("DMA_LOAD_2D", "DMA_STORE_2D", "VEC_EMBEDDING", "VEC_PAGED_KV_APPEND", "VEC_PAGED_ATTN"))
            mac_util = 100.0 * macs / (cyc * self.profile.macs_per_cycle)
            eff_bw = (hbm_b / cyc) * self.profile.clock_ghz
            mx = max(dma_c, mat_c, vec_c)
            bn = "Matrix-Bound" if mat_c == mx else ("DMA/HBM-Bound" if dma_c == mx else "Vector-Bound")
            rows.append(LayerRooflineRow(
                region=reg_name, cycles=cyc, dma_cycles=dma_c, matrix_cycles=mat_c,
                vector_cycles=vec_c, macs=macs, hbm_bytes=hbm_b,
                mac_util_pct=mac_util, eff_bw_gbs=eff_bw, bottleneck=bn,
            ))
        return rows

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        stop_on_eos: bool = True,
        save_decode_trace_path: Optional[str] = None,
        prompt_token_ids: Optional[List[int]] = None,
    ) -> CloudNpuGenerationResult:
        """Executes end-to-end Prefill + In-Place Paged-KV Autoregressive Decode on the NPU simulator."""
        rng = random.Random(seed)
        vocab = int(self.config["vocab_size"])
        act_ir = self.hbm_layout.act_dtype
        act_bpe = 4 if act_ir == "float32" else 2
        blk_sz = self.hbm_layout.block_size
        num_blocks = (self.hbm_layout.max_seq_len + blk_sz - 1) // blk_sz

        prompt_ids = list(prompt_token_ids) if prompt_token_ids is not None else self.tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]
        bucket = self._select_prefill_bucket(len(prompt_ids))
        prompt_ids = prompt_ids[:bucket]
        n_prompt = len(prompt_ids)

        # Pad prompt inputs to bucket size with slot_mapping = -1 (guards Paged KV-Cache!)
        padded_ids = [float(t) for t in prompt_ids] + [0.0] * (bucket - n_prompt)
        padded_slots = [float(i) for i in range(n_prompt)] + [-1.0] * (bucket - n_prompt)
        cos_rows = [self._cos_tab[i] for i in range(n_prompt)] + [self._cos_tab[0]] * (bucket - n_prompt)
        sin_rows = [self._sin_tab[i] for i in range(n_prompt)] + [self._sin_tab[0]] * (bucket - n_prompt)

        io = self.hbm_layout.io_offsets
        self.sim.write_hbm_f32(io["input_ids"], padded_ids)
        self.sim.write_hbm_f32(io["slot_mapping"], padded_slots)
        self.sim.write_hbm_bytes(io["rope_cos_table"], pack_tensor_values_to_bytes(flatten_nd(cos_rows), act_ir))
        self.sim.write_hbm_bytes(io["rope_sin_table"], pack_tensor_values_to_bytes(flatten_nd(sin_rows), act_ir))

        # --- Phase 1: Prefill ---
        t0 = time.perf_counter()
        if self.num_cores > 1:
            pre_rep = self.sim.run_binaries(self.prefill_binaries[bucket], max_trace_per_core=16384)
        else:
            pre_rep = self.sim.run_binary(self.prefill_binaries[bucket], max_trace_events=32768)
        host_pre_ms = (time.perf_counter() - t0) * 1000.0

        # Read logits for the LAST valid prompt token: row (n_prompt - 1)
        last_row_off = io["logits"] + (n_prompt - 1) * vocab * act_bpe
        last_logits = unpack_bytes_to_floats(self.sim.read_hbm_bytes(last_row_off, vocab * act_bpe), vocab, act_ir)
        next_tok = sample_next_token(
            last_logits, temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, seen_tokens=prompt_ids, rng=rng,
        )

        generated: List[int] = [next_tok]
        decode_reports: List[NpuExecutionReport] = []

        # Write static identity block table once for Decode
        self.sim.write_hbm_f32(io["block_table"], [float(b) for b in range(num_blocks)])

        stop_ids = {self.tokenizer.eos_id}
        cfg_eos = self.config.get("eos_token_id")
        if isinstance(cfg_eos, int):
            stop_ids.add(cfg_eos)
        elif isinstance(cfg_eos, list):
            for eid in cfg_eos:
                stop_ids.add(int(eid))
        for sp_eos in ("<|im_end|>", "<|endoftext|>", "</s>"):
            if sp_eos in self.tokenizer.vocab:
                stop_ids.add(int(self.tokenizer.vocab[sp_eos]))

        # --- Phase 2: Autoregressive Paged-KV Decode (ZERO KV-Cache copy, ZERO recompile!) ---
        t1 = time.perf_counter()
        cur_tok = next_tok
        for step in range(max(0, max_new_tokens - 1)):
            if stop_on_eos and cur_tok in stop_ids:
                break
            pos = n_prompt + step
            if pos >= self.hbm_layout.max_seq_len:
                break
            self.sim.write_hbm_f32(io["input_ids"], [float(cur_tok)])
            self.sim.write_hbm_f32(io["slot_mapping"], [float(pos)])
            self.sim.write_hbm_f32(io["context_len"], [float(pos + 1)])
            self.sim.write_hbm_bytes(io["rope_cos_table"], pack_tensor_values_to_bytes(self._cos_tab[pos], act_ir))
            self.sim.write_hbm_bytes(io["rope_sin_table"], pack_tensor_values_to_bytes(self._sin_tab[pos], act_ir))

            if self.num_cores > 1:
                dec_rep = self.sim.run_binaries(self.decode_binary, max_trace_per_core=16384)
            else:
                dec_rep = self.sim.run_binary(self.decode_binary, max_trace_events=32768)
            decode_reports.append(dec_rep)

            dec_logits = unpack_bytes_to_floats(self.sim.read_hbm_bytes(io["logits"], vocab * act_bpe), vocab, act_ir)
            cur_tok = sample_next_token(
                dec_logits, temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, seen_tokens=prompt_ids + generated, rng=rng,
            )
            generated.append(cur_tok)
        host_dec_ms = (time.perf_counter() - t1) * 1000.0

        if save_decode_trace_path and decode_reports:
            decode_reports[-1].save_chrome_trace(save_decode_trace_path)

        layer_rows = (
            self.analyze_decode_layer_roofline(decode_reports[-1])
            if (decode_reports and isinstance(decode_reports[-1], NpuExecutionReport))
            else []
        )
        gen_text = self.tokenizer.decode(generated, skip_special_tokens=True)

        return CloudNpuGenerationResult(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            generated_token_ids=generated,
            generated_text=gen_text,
            prefill_bucket=bucket,
            prefill_report=pre_rep,
            decode_reports=decode_reports,
            host_prefill_ms=host_pre_ms,
            host_decode_ms=host_dec_ms,
            layer_roofline_decode=layer_rows,
        )
