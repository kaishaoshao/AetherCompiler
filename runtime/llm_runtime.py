"""
Runtime: End-to-End Compiled Native LLM Serving Runtime (NativeLLMRuntime).

Delivers the complete Scheme A LLM Chip-Deployment Loop on AetherCompiler:
  1. Real HuggingFace Checkpoint Ingestion (`config.json` + `.safetensors` + optional `tokenizer.json`),
     supporting genuine PyTorch `[out_features, in_features]` linear weight layout!
  2. Dual-Phase Native Compilation through the SINGLE unified `AetherPipeline(use_loop_ir_codegen=True)`:
     - Prefill: Dynamic-Shape Bucketing (`ShapeBucketedCompiler` with `buckets=(1, 4, 8, 16, 32, ...)`)
       so arbitrary prompt lengths compile ONCE per bucket without corrupting KV-Cache (`slot=-1`).
     - Decode : Single compiled `S=1` Paged-KV Decode binary with fused `fused_rope_paged_kv_append`,
       In-Place resident DRAM Paged KV-Cache, and runtime dynamic `context_len` — ZERO recompilation
       across all generated tokens!
  3. Real Low-Precision Weight Deployment:
     - `precision="fp32"` (baseline)
     - `precision="bf16"` / `"fp16"` (real 2B packed `uint16_t*` weights, compile-time folded!)
     - `precision="int8"` (W8A32 1B/w packed `quant_matmul`!)
     - `precision="int4"` (W4A32 0.5B/w nibble-packed `quant_matmul`!)
  4. Persistent Resident-DRAM Execution (`PersistentNativeSession`) with true TTFT, TPOT, and `tokens/s`.
"""

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from compiler.frontend.nd_utils import flatten_nd
from compiler.frontend.safetensors_loader import SafeTensorsFile
from compiler.runtime_dispatch import ShapeBucketedCompiler
from models.qwen import build_qwen2_kv_graph
from models.weight_adapter import WeightAdapter
from runtime.inference_engine import GenerationResult, SimpleTokenizer


class HFCheckpointTokenizer:
    """
    Lightweight zero-dependency tokenizer that loads vocab from a HuggingFace
    `tokenizer.json` (if present in checkpoint dir) or falls back cleanly to `SimpleTokenizer`.
    """

    def __init__(self, vocab_map: Dict[str, int], eos_id: int = 2, bos_id: int = 1):
        self.word2id = dict(vocab_map)
        self.id2word = {i: w for w, i in self.word2id.items()}
        self.eos_id = eos_id
        self.bos_id = bos_id
        self.unk_id = self.word2id.get("<unk>", 0)

    @property
    def vocab_size(self) -> int:
        return len(self.word2id)

    @classmethod
    def from_pretrained(cls, model_dir: str, fallback_vocab_size: int = 32) -> "HFCheckpointTokenizer":
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tok_path):
            with open(tok_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            vocab = data.get("model", {}).get("vocab", {})
            if vocab:
                eos_id = vocab.get("<|endoftext|>", vocab.get("</s>", vocab.get("<eos>", 2)))
                bos_id = vocab.get("<|im_start|>", vocab.get("<s>", vocab.get("<bos>", 1)))
                return cls(vocab, eos_id=int(eos_id), bos_id=int(bos_id))
        st = SimpleTokenizer()
        vocab = dict(st.word2id)
        for i in range(len(vocab), fallback_vocab_size):
            vocab[f"tok_{i}"] = i
        return cls(vocab, eos_id=st.eos_id, bos_id=st.bos_id)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in text.strip().split():
            if piece in self.word2id:
                ids.append(self.word2id[piece])
            elif piece.lower() in self.word2id:
                ids.append(self.word2id[piece.lower()])
            elif ("Ġ" + piece) in self.word2id:
                ids.append(self.word2id["Ġ" + piece])
            else:
                ids.append(self.unk_id)
        return ids or [self.bos_id]

    def decode(self, token_ids: List[int]) -> str:
        pieces: List[str] = []
        for tid in token_ids:
            if tid in (self.bos_id, self.eos_id):
                continue
            w = self.id2word.get(tid, f"<{tid}>")
            pieces.append(w.replace("Ġ", " ").strip())
        return " ".join(p for p in pieces if p)


def _build_rope_tables(max_seq_len: int, head_dim: int, theta: float = 1000000.0) -> Tuple[List[List[float]], List[List[float]]]:
    """Precomputes HF-exact RoPE cos/sin tables [max_seq_len, head_dim]."""
    inv_freq = [1.0 / (theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    cos_tab: List[List[float]] = []
    sin_tab: List[List[float]] = []
    for pos in range(max_seq_len):
        freqs = [pos * f for f in inv_freq]
        emb = freqs + freqs
        cos_tab.append([math.cos(v) for v in emb])
        sin_tab.append([math.sin(v) for v in emb])
    return cos_tab, sin_tab


def _transpose_flat_2d(flat_vals: List[float], rows: int, cols: int) -> List[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            out[c * rows + r] = flat_vals[base + c]
    return out


def _sample_logits(logits: List[float], temperature: float = 0.0) -> int:
    if temperature <= 0.0:
        best_id = 0
        best_val = logits[0]
        for i, v in enumerate(logits[1:], start=1):
            if v > best_val:
                best_val = v
                best_id = i
        return best_id
    mx = max(logits)
    exps = [math.exp((v - mx) / temperature) for v in logits]
    tot = sum(exps)
    r = random.random() * tot
    acc = 0.0
    for i, e in enumerate(exps):
        acc += e
        if r <= acc:
            return i
    return len(logits) - 1


@dataclass
class NativeLLMConfig:
    vocab_size: int = 64
    hidden_size: int = 64
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_seq_len: int = 64
    block_size: int = 8


class NativeLLMRuntime:
    """
    Production Native Compiled LLM Runtime backed by AetherPipeline + LoopIRCCodegen +
    PersistentNativeSession (resident weights + in-place Paged KV-Cache + Shape Bucketing).
    """

    def __init__(
        self,
        config: NativeLLMConfig,
        weights: Dict[str, List[float]],
        precision: str = "fp32",
        quant_group_size: int = 32,
        prefill_buckets: Tuple[int, ...] = (1, 4, 8, 16, 32, 64),
        tokenizer: Optional[Any] = None,
        extra_cflags: Optional[List[str]] = None,
        device: str = "cpu",
        use_cuda_graph: bool = True,
    ):
        self.config = config
        self.weights = weights
        self.precision = precision.lower()
        self.quant_group_size = quant_group_size
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.extra_cflags = extra_cflags if extra_cflags is not None else ["-march=native", "-ffast-math"]
        self.device = device.lower()
        self.use_cuda_graph = use_cuda_graph

        self.head_dim = config.hidden_size // config.num_attention_heads
        self.kv_dim = config.num_key_value_heads * self.head_dim
        self.num_blocks = (config.max_seq_len + config.block_size - 1) // config.block_size
        self.cache_slots = self.num_blocks * config.block_size
        self.cos_table, self.sin_table = _build_rope_tables(
            config.max_seq_len, self.head_dim, config.rope_theta
        )

        # Build unified AetherPipeline kwargs based on precision
        pipe_kw: Dict[str, Any] = {
            "enable_horizontal_fusion": False,
            "enable_global_layout": False,
            "enable_dma_routing": False,
            "enable_inplace": True,
            "enable_flow_dispatch": False,
            "enable_loop_lowering": True,
            "use_loop_ir_codegen": (self.device != "cuda"),
            "codegen_target": "cuda" if self.device == "cuda" else "loop_ir_c99",
        }
        if self.precision in ("bf16", "bfloat16"):
            pipe_kw["enable_amp"] = True
            pipe_kw["amp_dtype"] = "bfloat16"
        elif self.precision in ("fp16", "float16"):
            pipe_kw["enable_amp"] = True
            pipe_kw["amp_dtype"] = "float16"
        elif self.precision in ("int8", "w8a32"):
            pipe_kw["enable_weight_quant"] = True
            pipe_kw["quant_dtype"] = "int8"
            pipe_kw["quant_group_size"] = quant_group_size
        elif self.precision in ("int4", "w4a32"):
            pipe_kw["enable_weight_quant"] = True
            pipe_kw["quant_dtype"] = "int4"
            pipe_kw["quant_group_size"] = quant_group_size

        # 1. Dynamic-Shape Bucketed Prefill Compiler
        self.prefill_compiler = ShapeBucketedCompiler(
            graph_builder=lambda bucket_s: build_qwen2_kv_graph(
                mode="prefill",
                seq_len=bucket_s,
                vocab_size=config.vocab_size,
                dim=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                intermediate_dim=config.intermediate_size,
                num_layers=config.num_hidden_layers,
                max_seq_len=config.max_seq_len,
                block_size=config.block_size,
                eps=config.rms_norm_eps,
                weights=self.weights,
            ),
            buckets=prefill_buckets,
            pipeline_kwargs=pipe_kw,
            extra_cflags=self.extra_cflags,
            num_cores=1,
            device=self.device,
        )

        # 2. Single Persistent Decode Compiler (S=1, compiled ONCE, reused for ALL tokens!)
        # For FP32 M=1 Decode GEMV (zero B-matrix reuse across M), use unit-stride vectorized ikj!
        decode_pipe_kw = dict(pipe_kw)
        if self.precision == "fp32" and self.device != "cuda":
            from compiler.midend.loop_schedule import GemmLoopSchedule
            decode_pipe_kw["loop_schedule"] = GemmLoopSchedule(
                mode="reordered_ikj", vector_width=8, pack_b=False, software_pipeline_stages=1
            )
        self.decode_compiler = ShapeBucketedCompiler(
            graph_builder=lambda _s: build_qwen2_kv_graph(
                mode="decode",
                seq_len=1,
                vocab_size=config.vocab_size,
                dim=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                intermediate_dim=config.intermediate_size,
                num_layers=config.num_hidden_layers,
                max_seq_len=config.max_seq_len,
                block_size=config.block_size,
                eps=config.rms_norm_eps,
                weights=self.weights,
            ),
            buckets=(1,),
            pipeline_kwargs=decode_pipe_kw,
            extra_cflags=self.extra_cflags,
            num_cores=1,
            device=self.device,
        )

        # Pre-compile the single persistent Decode session at initialization
        self.decode_entry = self.decode_compiler.get_or_compile(1)
        self._decode_logits_name = self.decode_entry.compile_result.graph.outputs[0].name
        self._decode_kv_pairs: List[Tuple[str, str]] = []
        dec_outs = self.decode_entry.compile_result.graph.outputs[1:]
        for l_idx in range(config.num_hidden_layers):
            self._decode_kv_pairs.append((f"layer_{l_idx}_k_cache", dec_outs[2 * l_idx].name))
            self._decode_kv_pairs.append((f"layer_{l_idx}_v_cache", dec_outs[2 * l_idx + 1].name))

        # Capture the entire Decode pass into a single static CUDA Graph when running on GPU!
        if self.device == "cuda" and self.use_cuda_graph and hasattr(self.decode_entry.session, "enable_cuda_graph"):
            # Initialize valid safe scalar inputs in VRAM before warmup & capture
            self.decode_entry.session.write_tensor("input_ids", [0.0])
            self.decode_entry.session.write_tensor("slot_mapping", [0.0])
            self.decode_entry.session.write_tensor("block_table", [float(b) for b in range(self.num_blocks)])
            self.decode_entry.session.write_tensor("context_len", [1.0])
            self.decode_entry.session.enable_cuda_graph()

    @classmethod
    def from_huggingface(
        cls,
        model_dir: str,
        precision: str = "fp32",
        quant_group_size: int = 32,
        max_seq_len: int = 64,
        block_size: int = 8,
        prefill_buckets: Tuple[int, ...] = (1, 4, 8, 16, 32, 64),
        transpose_linear_weights: bool = True,
        extra_cflags: Optional[List[str]] = None,
        device: str = "cpu",
        use_cuda_graph: bool = True,
    ) -> "NativeLLMRuntime":
        """Loads a genuine HuggingFace Qwen2 checkpoint directory (`config.json` + `.safetensors`)."""
        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            hf_cfg = json.load(f)

        cfg = NativeLLMConfig(
            vocab_size=int(hf_cfg["vocab_size"]),
            hidden_size=int(hf_cfg["hidden_size"]),
            num_attention_heads=int(hf_cfg["num_attention_heads"]),
            num_key_value_heads=int(hf_cfg.get("num_key_value_heads", hf_cfg["num_attention_heads"])),
            intermediate_size=int(hf_cfg["intermediate_size"]),
            num_hidden_layers=int(hf_cfg.get("num_hidden_layers", 1)),
            rms_norm_eps=float(hf_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(hf_cfg.get("rope_theta", 1000000.0)),
            max_seq_len=max_seq_len,
            block_size=block_size,
        )

        st_files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        raw_weights: Dict[str, List[float]] = {}
        for st_name in st_files:
            st = SafeTensorsFile.load(os.path.join(model_dir, st_name))
            for name in st.tensors:
                data = st.get_tensor_data(name)
                shape = tuple(st.tensors[name]["shape"])
                if (
                    transpose_linear_weights
                    and len(shape) == 2
                    and name.endswith(".weight")
                    and "embed_tokens" not in name
                ):
                    data = _transpose_flat_2d(data, shape[0], shape[1])
                raw_weights[name] = data

        adapted = WeightAdapter.adapt(raw_weights, hf_cfg.get("model_type", "qwen2"))
        # Handle tied word embeddings (`tie_word_embeddings: true` in Qwen2.5-0.5B!)
        if "lm_head_weight" not in adapted and "embed_tokens_weight" in adapted:
            adapted["lm_head_weight"] = _transpose_flat_2d(
                adapted["embed_tokens_weight"], cfg.vocab_size, cfg.hidden_size
            )

        tokenizer = HFCheckpointTokenizer.from_pretrained(model_dir, fallback_vocab_size=cfg.vocab_size)
        return cls(
            config=cfg,
            weights=adapted,
            precision=precision,
            quant_group_size=quant_group_size,
            prefill_buckets=prefill_buckets,
            tokenizer=tokenizer,
            extra_cflags=extra_cflags,
            device=device,
            use_cuda_graph=use_cuda_graph,
        )

    @property
    def decode_dram_bytes(self) -> int:
        return self.decode_entry.compile_result.planned_memory_bytes

    def prefill_tokens(self, prompt_ids: List[int]) -> Tuple[List[float], int]:
        """
        Runs shape-bucketed Native C99 Prefill on `prompt_ids`, populates resident Paged KV-Cache
        in `self.decode_entry.session`, and returns `(last_token_logits, current_context_len)`.
        """
        P = len(prompt_ids)
        if P < 1 or P > self.config.max_seq_len:
            raise ValueError(f"Prompt length {P} out of bounds [1, {self.config.max_seq_len}]")

        entry = self.prefill_compiler.get_or_compile(P)
        bucket_s = entry.bucket_size
        sess = entry.session
        kv_bytes = self.cache_slots * self.kv_dim * 4

        # Pad prompt inputs to bucket_s; padded positions get slot = -1 (skipped in KV append!)
        padded_ids = [float(t) for t in prompt_ids] + [0.0] * (bucket_s - P)
        cos_flat: List[float] = []
        sin_flat: List[float] = []
        for pos in range(bucket_s):
            idx = pos if pos < P else 0
            cos_flat.extend(self.cos_table[idx])
            sin_flat.extend(self.sin_table[idx])
        slots = [float(pos) for pos in range(P)] + [-1.0] * (bucket_s - P)

        # Clear KV cache inputs for clean sequence start
        for l_idx in range(self.config.num_hidden_layers):
            sess.zero_tensor(f"layer_{l_idx}_k_cache", kv_bytes)
            sess.zero_tensor(f"layer_{l_idx}_v_cache", kv_bytes)

        sess.write_tensor("input_ids", padded_ids)
        sess.write_tensor("rope_cos_table", cos_flat)
        sess.write_tensor("rope_sin_table", sin_flat)
        sess.write_tensor("slot_mapping", slots)
        sess.run(num_cores=1)

        # Transfer populated Paged KV-Cache bytes from Prefill session -> resident Decode session ONCE
        prefill_outs = entry.compile_result.graph.outputs
        logits_name = prefill_outs[0].name
        all_logits = sess.read_tensor(logits_name, bucket_s * self.config.vocab_size)
        last_logits = all_logits[(P - 1) * self.config.vocab_size : P * self.config.vocab_size]

        dec_sess = self.decode_entry.session
        for l_idx in range(self.config.num_hidden_layers):
            k_out_name = prefill_outs[1 + 2 * l_idx].name
            v_out_name = prefill_outs[1 + 2 * l_idx + 1].name
            if hasattr(dec_sess, "copy_from_gpu_session"):
                dec_sess.copy_from_gpu_session(f"layer_{l_idx}_k_cache", sess, k_out_name, kv_bytes)
                dec_sess.copy_from_gpu_session(f"layer_{l_idx}_v_cache", sess, v_out_name, kv_bytes)
            else:
                dec_sess.write_raw_bytes(f"layer_{l_idx}_k_cache", sess.read_raw_bytes(k_out_name, kv_bytes))
                dec_sess.write_raw_bytes(f"layer_{l_idx}_v_cache", sess.read_raw_bytes(v_out_name, kv_bytes))

        # Initialize linear block table [0, 1, ..., num_blocks-1] in Decode session ONCE
        if hasattr(dec_sess, "sync_device"):
            # Ensure default-stream D2D KV copies are visible to the non-blocking CUDA Graph stream!
            dec_sess.sync_device()
        dec_sess.write_tensor("block_table", [float(b) for b in range(self.num_blocks)])
        return last_logits, P

    def decode_next(self, token_id: int, position: int) -> List[float]:
        """
        Executes ONE autoregressive Decode step (`S=1`) on resident DRAM with ZERO recompilation.
        Updates only 1 token ID, 1 RoPE row, 1 slot index, and 1 dynamic `context_len` scalar!
        """
        dec_sess = self.decode_entry.session
        kv_bytes = self.cache_slots * self.kv_dim * 4

        dec_sess.write_tensor("input_ids", [float(token_id)])
        dec_sess.write_tensor("rope_cos_table", self.cos_table[position])
        dec_sess.write_tensor("rope_sin_table", self.sin_table[position])
        dec_sess.write_tensor("slot_mapping", [float(position)])
        dec_sess.write_tensor("context_len", [float(position + 1)])
        dec_sess.run(num_cores=1)

        # If InPlaceBufferPass did not alias k_cache_out -> k_cache_in, sync raw bytes
        for in_name, out_name in self._decode_kv_pairs:
            if dec_sess.tensor_offsets[in_name] != dec_sess.tensor_offsets[out_name]:
                dec_sess.write_raw_bytes(in_name, dec_sess.read_raw_bytes(out_name, kv_bytes))

        return dec_sess.read_tensor(self._decode_logits_name, self.config.vocab_size)

    def generate_from_ids(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> GenerationResult:
        """Runs full Native C99 Prefill + Paged-KV Decode autoregressive generation."""
        t_total_0 = time.perf_counter()

        # Phase 1: Prefill (compile bucket once if needed, then execute)
        # Ensure bucket is warmed/compiled cleanly inside TTFT or measure pure execution
        t_pf_0 = time.perf_counter()
        logits, cur_pos = self.prefill_tokens(prompt_ids)
        first_tok = _sample_logits(logits, temperature=temperature)
        ttft_ms = (time.perf_counter() - t_pf_0) * 1000.0

        generated = [first_tok]
        if on_token:
            on_token(first_tok)

        # Phase 2: Persistent Native C99 Decode Loop (ZERO recompilation!)
        decode_ms_list: List[float] = []
        curr_tok = first_tok
        eos_id = getattr(self.tokenizer, "eos_id", -1)

        for _ in range(max_new_tokens - 1):
            if stop_on_eos and curr_tok == eos_id:
                break
            if cur_pos >= self.config.max_seq_len:
                break
            t_d0 = time.perf_counter()
            logits = self.decode_next(curr_tok, cur_pos)
            next_tok = _sample_logits(logits, temperature=temperature)
            decode_ms_list.append((time.perf_counter() - t_d0) * 1000.0)
            generated.append(next_tok)
            if on_token:
                on_token(next_tok)
            curr_tok = next_tok
            cur_pos += 1

        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        tpot_ms = (sum(decode_ms_list) / len(decode_ms_list)) if decode_ms_list else 0.0
        decode_tps = (1000.0 / tpot_ms) if tpot_ms > 0 else (len(generated) / max(1e-6, total_ms / 1000.0))

        used_blocks = (cur_pos + self.config.block_size - 1) // self.config.block_size
        kv_stats = {
            "total_blocks": self.num_blocks,
            "used_blocks": used_blocks,
            "utilization_pct": (used_blocks / max(1, self.num_blocks)) * 100.0,
            "block_size": self.config.block_size,
            "precision": self.precision,
            "decode_dram_bytes": self.decode_dram_bytes,
            "inplace_kv_aliases": self.decode_entry.compile_result.inplace_aliases,
            "cuda_graph_captured": getattr(self.decode_entry.session, "cuda_graph_enabled", False),
            "prefill_bucket_stats": self.prefill_compiler.stats(),
        }

        text = self.tokenizer.decode(generated) if hasattr(self.tokenizer, "decode") else ""
        return GenerationResult(
            generated_token_ids=generated,
            prompt_token_ids=list(prompt_ids),
            generated_text=text,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_time_ms=total_ms,
            tokens_per_sec=decode_tps,
            kv_cache_stats=kv_stats,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> GenerationResult:
        prompt_ids = self.tokenizer.encode(prompt)
        return self.generate_from_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
            on_token=on_token,
        )
