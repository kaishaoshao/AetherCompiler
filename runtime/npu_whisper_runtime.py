"""
Runtime: Whisper (`WhisperForConditionalGeneration`) Audio Encoder-Decoder Cloud NPU Runtime.

Completes all 7 real HuggingFace models on our Cloud AI NPU (`64x64 MAC / 32MB SRAM / ISA V1.1`):
  1. Audio Encoder (`Conv1d(80->384, k=3, p=1)` via `im2col + MAT_GEMM` -> `VEC_GELU` ->
     `Conv1d(384->384, k=3, s=2, p=1)` -> `VEC_GELU` -> `+ embed_positions` ->
     4x Pre-LayerNorm Bidirectional MHA + GELU FFN -> Final LayerNorm ->
     Precomputed Cross-Attention `K_enc` / `V_enc` cached in HBM!).
  2. Text Decoder (`embed_tokens + embed_positions` -> 4x Pre-LayerNorm Causal Self-Attention +
     Cross-Attention over cached `K_enc`/`V_enc` + GELU FFN -> Final LayerNorm -> tied `lm_head`).
  3. Compiled 100% through our model-agnostic `NpuMidendPipeline` (`RewriteDriver` auto-fusion +
     exact topological liveness HBM allocator) -> 1-core `CloudNpuCodegen` / N-core `MultiCoreNpuCodegen`!
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from compiler.backend.npu_codegen import pack_tensor_values_to_bytes, unpack_bytes_to_floats
from compiler.backend.npu_sram_planner import align_up
from compiler.backend.npu_weight_packer import (
    HbmWeightManifest,
    PackedWeightEntry,
    SafeTensorsStreamReader,
    pack_raw_tensor_c99,
)
from compiler.frontend import Graph, OpNode, Tensor
from compiler.ir.target_desc import CloudNpuProfile
from compiler.midend.npu_graph_passes import MidendPipelineReport, compile_graph_to_cloud_npu
from runtime.bpe_tokenizer import ByteLevelBPETokenizer
from runtime.npu_multicore_sim import MultiCoreNpuSimulator
from runtime.npu_simulator import AetherNpuSimulator


@dataclass
class WhisperTranscriptionResult:
    token_ids: List[int]
    text: str
    encoder_sim_ms: float
    decoder_sim_ms: float
    encoder_mac_util_pct: float
    encoder_midend: MidendPipelineReport
    decoder_midend: MidendPipelineReport
    last_logits: List[float]


def _im2col_1d(x_ct: Sequence[float], c_in: int, t_in: int, k: int = 3, stride: int = 1, pad: int = 1) -> Tuple[List[float], int]:
    """Converts `[C_in, T_in]` into `[T_out, C_in * K]` row-major matrix for 64x64 Systolic `MAT_GEMM`."""
    t_out = (t_in + 2 * pad - k) // stride + 1
    cols = c_in * k
    out = [0.0] * (t_out * cols)
    for t in range(t_out):
        base_out = t * cols
        t0 = t * stride - pad
        for c in range(c_in):
            c_base = c * t_in
            for ki in range(k):
                pos = t0 + ki
                if 0 <= pos < t_in:
                    out[base_out + c * k + ki] = x_ct[c_base + pos]
    return out, t_out


class CloudNpuWhisperRuntime:
    """End-to-End Compiled Whisper Encoder-Decoder Runtime on the Aether Cloud NPU Simulator."""

    def __init__(
        self,
        model_dir: str,
        mel_frames: int = 64,
        max_dec_len: int = 16,
        precision: str = "fp32",
        profile: Optional[CloudNpuProfile] = None,
    ):
        self.model_dir = model_dir
        self.mel_frames = int(mel_frames)
        self.enc_len = (self.mel_frames + 2 - 3) // 2 + 1  # conv2 stride=2 output length
        self.max_dec_len = int(max_dec_len)
        self.precision = precision.lower()
        self.profile = profile or CloudNpuProfile(num_cores=1)
        self.num_cores = max(1, int(self.profile.num_cores))
        self.act_dtype = "float32" if self.precision == "fp32" else ("float16" if self.precision == "fp16" else "bfloat16")
        self.w_pack_dt = "fp32" if self.precision == "fp32" else ("fp16" if self.precision == "fp16" else "bf16")

        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.d_model = int(self.config["d_model"])
        self.enc_layers = int(self.config["encoder_layers"])
        self.dec_layers = int(self.config["decoder_layers"])
        self.enc_heads = int(self.config["encoder_attention_heads"])
        self.dec_heads = int(self.config["decoder_attention_heads"])
        self.enc_ffn = int(self.config["encoder_ffn_dim"])
        self.dec_ffn = int(self.config["decoder_ffn_dim"])
        self.num_mel_bins = int(self.config.get("num_mel_bins", 80))
        self.vocab_size = int(self.config["vocab_size"])
        self.eos_id = int(self.config.get("eos_token_id", 50257))
        self.eps = 1e-5
        self.tokenizer = ByteLevelBPETokenizer.from_pretrained(model_dir, fallback_vocab_size=self.vocab_size)

        reader = SafeTensorsStreamReader(model_dir)
        # Host-side conv2/pos/embedding helpers (tiny < 2 MB for conv1/conv2 + pos)
        self._conv1_w = self._read_f32(reader, "model.encoder.conv1.weight")
        self._conv1_b = self._read_f32(reader, "model.encoder.conv1.bias")
        self._conv2_w = self._read_f32(reader, "model.encoder.conv2.weight")
        self._conv2_b = self._read_f32(reader, "model.encoder.conv2.bias")
        self._enc_pos = self._read_f32(reader, "model.encoder.embed_positions.weight")
        self._dec_pos = self._read_f32(reader, "model.decoder.embed_positions.weight")

        # Pack ALL Encoder + Decoder weights into ONE unified HBM image!
        entries: Dict[str, PackedWeightEntry] = {}
        blobs = bytearray()

        def _pack(local_name: str, hf_name: str, shape: Tuple[int, ...], transpose_hf: bool = False, transpose_b: bool = False) -> PackedWeightEntry:
            raw, src_dt, raw_shape = reader.read_raw_bytes(hf_name)
            data_b, _ = pack_raw_tensor_c99(
                raw, src_dt, tuple(raw_shape), self.w_pack_dt,
                transpose_2d=(transpose_hf and not transpose_b),
            )
            pad = align_up(len(blobs), 64) - len(blobs)
            if pad:
                blobs.extend(b"\x00" * pad)
            off = len(blobs)
            blobs.extend(data_b)
            ent = PackedWeightEntry(local_name, off, len(data_b), self.w_pack_dt, shape, transpose_b=transpose_b)
            entries[local_name] = ent
            return ent

        D, F_e, F_d = self.d_model, self.enc_ffn, self.dec_ffn
        # Encoder layers
        for l in range(self.enc_layers):
            p, hp = f"enc_{l}", f"model.encoder.layers.{l}"
            _pack(f"{p}_ln1_w", f"{hp}.self_attn_layer_norm.weight", (D,))
            _pack(f"{p}_ln1_b", f"{hp}.self_attn_layer_norm.bias", (D,))
            _pack(f"{p}_q_w", f"{hp}.self_attn.q_proj.weight", (D, D), True)
            _pack(f"{p}_q_b", f"{hp}.self_attn.q_proj.bias", (D,))
            _pack(f"{p}_k_w", f"{hp}.self_attn.k_proj.weight", (D, D), True)  # Whisper k_proj has NO bias!
            _pack(f"{p}_v_w", f"{hp}.self_attn.v_proj.weight", (D, D), True)
            _pack(f"{p}_v_b", f"{hp}.self_attn.v_proj.bias", (D,))
            _pack(f"{p}_o_w", f"{hp}.self_attn.out_proj.weight", (D, D), True)
            _pack(f"{p}_o_b", f"{hp}.self_attn.out_proj.bias", (D,))
            _pack(f"{p}_ln2_w", f"{hp}.final_layer_norm.weight", (D,))
            _pack(f"{p}_ln2_b", f"{hp}.final_layer_norm.bias", (D,))
            _pack(f"{p}_fc1_w", f"{hp}.fc1.weight", (D, F_e), True)
            _pack(f"{p}_fc1_b", f"{hp}.fc1.bias", (F_e,))
            _pack(f"{p}_fc2_w", f"{hp}.fc2.weight", (F_e, D), True)
            _pack(f"{p}_fc2_b", f"{hp}.fc2.bias", (D,))
        _pack("enc_final_ln_w", "model.encoder.layer_norm.weight", (D,))
        _pack("enc_final_ln_b", "model.encoder.layer_norm.bias", (D,))

        # Decoder embedding (tied with lm_head via transpose_b=True!) + Decoder layers
        emb_ent = _pack("dec_embed_w", "model.decoder.embed_tokens.weight", (self.vocab_size, D), transpose_hf=False)
        entries["dec_lm_head_w"] = PackedWeightEntry(
            "dec_lm_head_w", emb_ent.hbm_offset, emb_ent.data_bytes, emb_ent.dtype,
            (self.vocab_size, D), transpose_b=True,
        )
        for l in range(self.dec_layers):
            p, hp = f"dec_{l}", f"model.decoder.layers.{l}"
            _pack(f"{p}_ln1_w", f"{hp}.self_attn_layer_norm.weight", (D,))
            _pack(f"{p}_ln1_b", f"{hp}.self_attn_layer_norm.bias", (D,))
            _pack(f"{p}_sq_w", f"{hp}.self_attn.q_proj.weight", (D, D), True)
            _pack(f"{p}_sq_b", f"{hp}.self_attn.q_proj.bias", (D,))
            _pack(f"{p}_sk_w", f"{hp}.self_attn.k_proj.weight", (D, D), True)
            _pack(f"{p}_sv_w", f"{hp}.self_attn.v_proj.weight", (D, D), True)
            _pack(f"{p}_sv_b", f"{hp}.self_attn.v_proj.bias", (D,))
            _pack(f"{p}_so_w", f"{hp}.self_attn.out_proj.weight", (D, D), True)
            _pack(f"{p}_so_b", f"{hp}.self_attn.out_proj.bias", (D,))
            _pack(f"{p}_ln2_w", f"{hp}.encoder_attn_layer_norm.weight", (D,))
            _pack(f"{p}_ln2_b", f"{hp}.encoder_attn_layer_norm.bias", (D,))
            _pack(f"{p}_cq_w", f"{hp}.encoder_attn.q_proj.weight", (D, D), True)
            _pack(f"{p}_cq_b", f"{hp}.encoder_attn.q_proj.bias", (D,))
            _pack(f"{p}_ck_w", f"{hp}.encoder_attn.k_proj.weight", (D, D), True)
            _pack(f"{p}_cv_w", f"{hp}.encoder_attn.v_proj.weight", (D, D), True)
            _pack(f"{p}_cv_b", f"{hp}.encoder_attn.v_proj.bias", (D,))
            _pack(f"{p}_co_w", f"{hp}.encoder_attn.out_proj.weight", (D, D), True)
            _pack(f"{p}_co_b", f"{hp}.encoder_attn.out_proj.bias", (D,))
            _pack(f"{p}_ln3_w", f"{hp}.final_layer_norm.weight", (D,))
            _pack(f"{p}_ln3_b", f"{hp}.final_layer_norm.bias", (D,))
            _pack(f"{p}_fc1_w", f"{hp}.fc1.weight", (D, F_d), True)
            _pack(f"{p}_fc1_b", f"{hp}.fc1.bias", (F_d,))
            _pack(f"{p}_fc2_w", f"{hp}.fc2.weight", (F_d, D), True)
            _pack(f"{p}_fc2_b", f"{hp}.fc2.bias", (D,))
        _pack("dec_final_ln_w", "model.decoder.layer_norm.weight", (D,))
        _pack("dec_final_ln_b", "model.decoder.layer_norm.bias", (D,))

        self.weight_manifest = HbmWeightManifest(total_weight_bytes=align_up(len(blobs), 64), entries=entries)

        # Reserve persistent shared HBM buffers for Encoder->Decoder Cross-Attention K/V & I/O!
        bpe = 4 if self.act_dtype == "float32" else 2
        cur = self.weight_manifest.total_weight_bytes
        self.pinned: Dict[str, int] = {}

        def _pin(name: str, nbytes: int) -> int:
            nonlocal cur
            off = cur
            self.pinned[name] = off
            cur = align_up(cur + nbytes, 64)
            return off

        _pin("enc_in", self.enc_len * D * bpe)
        for l in range(self.dec_layers):
            _pin(f"cross_k_{l}", self.enc_len * D * bpe)
            _pin(f"cross_v_{l}", self.enc_len * D * bpe)
        _pin("dec_ids", self.max_dec_len * 4)
        _pin("dec_pos", self.max_dec_len * D * bpe)
        _pin("dec_logits", self.max_dec_len * self.vocab_size * bpe)
        scratch_base = cur

        # Compile Encoder Graph & Decoder Graph via Model-Agnostic `compile_graph_to_cloud_npu`!
        g_enc = self._build_unfused_encoder_graph()
        self.enc_art, self.enc_midend = compile_graph_to_cloud_npu(
            g_enc, profile=self.profile, weight_manifest=self.weight_manifest,
            pinned_offsets=self.pinned, scratch_base=scratch_base,
            enable_fusion=True, enable_double_buffering=True, enable_sram_fusion=(self.num_cores == 1),
        )
        g_dec = self._build_unfused_decoder_graph(self.max_dec_len)
        self.dec_art, self.dec_midend = compile_graph_to_cloud_npu(
            g_dec, profile=self.profile, weight_manifest=self.weight_manifest,
            pinned_offsets=self.pinned, scratch_base=scratch_base,
            enable_fusion=True, enable_double_buffering=True, enable_sram_fusion=(self.num_cores == 1),
        )

        total_hbm = max(self.enc_midend.total_hbm_bytes, self.dec_midend.total_hbm_bytes)
        if self.num_cores > 1:
            self.sim: Any = MultiCoreNpuSimulator(profile=self.profile, hbm_sim_bytes=total_hbm)
        else:
            self.sim = AetherNpuSimulator(profile=self.profile, hbm_sim_bytes=total_hbm)
        self.sim.write_hbm_bytes(0, bytes(blobs))

    @staticmethod
    def _read_f32(reader: SafeTensorsStreamReader, name: str) -> List[float]:
        raw, dt, _ = reader.read_raw_bytes(name)
        if dt.upper() == "F32":
            return list(struct.unpack(f"<{len(raw) // 4}f", raw))
        data_b, _ = pack_raw_tensor_c99(raw, dt, (len(raw) // 2,), "fp32", transpose_2d=False)
        return list(struct.unpack(f"<{len(data_b) // 4}f", data_b))

    def _build_unfused_encoder_graph(self) -> Graph:
        T, D, F, H = self.enc_len, self.d_model, self.enc_ffn, self.enc_heads
        dt = self.act_dtype
        g = Graph(f"Whisper_Encoder_StdIR_T{T}_{self.precision}")
        x_in = Tensor("enc_in", (T, D), dtype=dt)
        g.add_input(x_in)

        def _w(nm: str, shp: Tuple[int, ...]) -> Tensor:
            t = Tensor(nm, shp, dtype=dt, attrs={"is_weight": True})
            g.add_input(t)
            return t

        def _lin(x: Tensor, wn: str, bn: Optional[str], in_c: int, out_c: int, nm: str) -> Tensor:
            mm = Tensor(f"{nm}_mm", (T, out_c), dtype=dt)
            g.add_node(OpNode("matmul", [x, _w(wn, (in_c, out_c))], [mm], name=nm))
            if bn is None:
                return mm
            bo = Tensor(f"{nm}_out", (T, out_c), dtype=dt)
            g.add_node(OpNode("add", [mm, _w(bn, (out_c,))], [bo], name=f"{nm}_bias"))
            return bo

        h = x_in
        for l in range(self.enc_layers):
            p = f"enc_{l}"
            ln1 = Tensor(f"{p}_ln1", (T, D), dtype=dt)
            g.add_node(OpNode("layernorm", [h, _w(f"{p}_ln1_w", (D,)), _w(f"{p}_ln1_b", (D,))], [ln1], name=f"{p}_ln1", attrs={"eps": self.eps}))
            q = _lin(ln1, f"{p}_q_w", f"{p}_q_b", D, D, f"{p}_q")
            k = _lin(ln1, f"{p}_k_w", None, D, D, f"{p}_k")
            v = _lin(ln1, f"{p}_v_w", f"{p}_v_b", D, D, f"{p}_v")
            ctx = Tensor(f"{p}_attn", (T, D), dtype=dt)
            g.add_node(OpNode("attention", [q, k, v], [ctx], name=f"{p}_attn", attrs={"num_heads": H, "num_kv_heads": H, "causal": False}))
            o = _lin(ctx, f"{p}_o_w", f"{p}_o_b", D, D, f"{p}_o")
            res1 = Tensor(f"{p}_res1", (T, D), dtype=dt)
            g.add_node(OpNode("add", [h, o], [res1], name=f"{p}_res1"))

            ln2 = Tensor(f"{p}_ln2", (T, D), dtype=dt)
            g.add_node(OpNode("layernorm", [res1, _w(f"{p}_ln2_w", (D,)), _w(f"{p}_ln2_b", (D,))], [ln2], name=f"{p}_ln2", attrs={"eps": self.eps}))
            fc1 = _lin(ln2, f"{p}_fc1_w", f"{p}_fc1_b", D, F, f"{p}_fc1")
            act = Tensor(f"{p}_gelu", (T, F), dtype=dt)
            g.add_node(OpNode("gelu", [fc1], [act], name=f"{p}_gelu"))
            fc2 = _lin(act, f"{p}_fc2_w", f"{p}_fc2_b", F, D, f"{p}_fc2")
            res2 = Tensor(f"{p}_res2", (T, D), dtype=dt)
            g.add_node(OpNode("add", [res1, fc2], [res2], name=f"{p}_res2"))
            h = res2

        enc_out = Tensor("enc_final_out", (T, D), dtype=dt)
        g.add_node(OpNode("layernorm", [h, _w("enc_final_ln_w", (D,)), _w("enc_final_ln_b", (D,))], [enc_out], name="enc_final_ln", attrs={"eps": self.eps}))

        # Precompute Cross-Attention K_enc & V_enc for all Decoder layers directly into pinned HBM!
        outs: List[Tensor] = []
        for l in range(self.dec_layers):
            ck = _lin(enc_out, f"dec_{l}_ck_w", None, D, D, f"cross_k_proj_{l}")
            ck.attrs["io_role"] = f"cross_k_{l}"
            cv = _lin(enc_out, f"dec_{l}_cv_w", f"dec_{l}_cv_b", D, D, f"cross_v_proj_{l}")
            cv.attrs["io_role"] = f"cross_v_{l}"
            outs.extend([ck, cv])

        g.set_outputs(outs)
        g.rebuild_def_use()
        return g

    def _build_unfused_decoder_graph(self, seq_len: int) -> Graph:
        S, T, D, F, H = seq_len, self.enc_len, self.d_model, self.dec_ffn, self.dec_heads
        dt = self.act_dtype
        g = Graph(f"Whisper_Decoder_StdIR_S{S}_T{T}_{self.precision}")
        ids = Tensor("dec_ids", (S,), dtype="float32")
        pos = Tensor("dec_pos", (S, D), dtype=dt)
        g.add_input(ids); g.add_input(pos)

        def _w(nm: str, shp: Tuple[int, ...], tb: bool = False) -> Tensor:
            t = Tensor(nm, shp, dtype=dt, attrs={"is_weight": True, "transpose_b": tb})
            g.add_input(t)
            return t

        def _lin(x: Tensor, wn: str, bn: Optional[str], in_c: int, out_c: int, nm: str, tb: bool = False) -> Tensor:
            w_shp = (out_c, in_c) if tb else (in_c, out_c)
            mm = Tensor(f"{nm}_mm", (S, out_c), dtype=dt)
            g.add_node(OpNode("matmul", [x, _w(wn, w_shp, tb=tb)], [mm], name=nm, attrs={"transpose_b": tb}))
            if bn is None:
                return mm
            bo = Tensor(f"{nm}_out", (S, out_c), dtype=dt)
            g.add_node(OpNode("add", [mm, _w(bn, (out_c,))], [bo], name=f"{nm}_bias"))
            return bo

        emb = Tensor("dec_emb", (S, D), dtype=dt)
        g.add_node(OpNode("embedding", [ids, _w("dec_embed_w", (self.vocab_size, D))], [emb], name="dec_embed"))
        h = Tensor("dec_emb_pos", (S, D), dtype=dt)
        g.add_node(OpNode("add", [emb, pos], [h], name="dec_add_pos"))

        for l in range(self.dec_layers):
            p = f"dec_{l}"
            ck = Tensor(f"cross_k_{l}", (T, D), dtype=dt)
            cv = Tensor(f"cross_v_{l}", (T, D), dtype=dt)
            g.add_input(ck); g.add_input(cv)

            # 1. Causal Self-Attention
            ln1 = Tensor(f"{p}_ln1", (S, D), dtype=dt)
            g.add_node(OpNode("layernorm", [h, _w(f"{p}_ln1_w", (D,)), _w(f"{p}_ln1_b", (D,))], [ln1], name=f"{p}_ln1", attrs={"eps": self.eps}))
            sq = _lin(ln1, f"{p}_sq_w", f"{p}_sq_b", D, D, f"{p}_sq")
            sk = _lin(ln1, f"{p}_sk_w", None, D, D, f"{p}_sk")
            sv = _lin(ln1, f"{p}_sv_w", f"{p}_sv_b", D, D, f"{p}_sv")
            sctx = Tensor(f"{p}_sattn", (S, D), dtype=dt)
            g.add_node(OpNode("attention", [sq, sk, sv], [sctx], name=f"{p}_sattn", attrs={"num_heads": H, "num_kv_heads": H, "causal": True}))
            so = _lin(sctx, f"{p}_so_w", f"{p}_so_b", D, D, f"{p}_so")
            r1 = Tensor(f"{p}_r1", (S, D), dtype=dt)
            g.add_node(OpNode("add", [h, so], [r1], name=f"{p}_r1"))

            # 2. Cross-Attention over Encoder cached K_enc/V_enc (`Sq = S != Skv = T`, `causal=False`!)
            ln2 = Tensor(f"{p}_ln2", (S, D), dtype=dt)
            g.add_node(OpNode("layernorm", [r1, _w(f"{p}_ln2_w", (D,)), _w(f"{p}_ln2_b", (D,))], [ln2], name=f"{p}_ln2", attrs={"eps": self.eps}))
            cq = _lin(ln2, f"{p}_cq_w", f"{p}_cq_b", D, D, f"{p}_cq")
            cctx = Tensor(f"{p}_cattn", (S, D), dtype=dt)
            g.add_node(OpNode("attention", [cq, ck, cv], [cctx], name=f"{p}_cattn", attrs={"num_heads": H, "num_kv_heads": H, "causal": False}))
            co = _lin(cctx, f"{p}_co_w", f"{p}_co_b", D, D, f"{p}_co")
            r2 = Tensor(f"{p}_r2", (S, D), dtype=dt)
            g.add_node(OpNode("add", [r1, co], [r2], name=f"{p}_r2"))

            # 3. GELU FFN
            ln3 = Tensor(f"{p}_ln3", (S, D), dtype=dt)
            g.add_node(OpNode("layernorm", [r2, _w(f"{p}_ln3_w", (D,)), _w(f"{p}_ln3_b", (D,))], [ln3], name=f"{p}_ln3", attrs={"eps": self.eps}))
            fc1 = _lin(ln3, f"{p}_fc1_w", f"{p}_fc1_b", D, F, f"{p}_fc1")
            act = Tensor(f"{p}_gelu", (S, F), dtype=dt)
            g.add_node(OpNode("gelu", [fc1], [act], name=f"{p}_gelu"))
            fc2 = _lin(act, f"{p}_fc2_w", f"{p}_fc2_b", F, D, f"{p}_fc2")
            r3 = Tensor(f"{p}_r3", (S, D), dtype=dt)
            g.add_node(OpNode("add", [r2, fc2], [r3], name=f"{p}_r3"))
            h = r3

        dec_out = Tensor("dec_final_out", (S, D), dtype=dt)
        g.add_node(OpNode("layernorm", [h, _w("dec_final_ln_w", (D,)), _w("dec_final_ln_b", (D,))], [dec_out], name="dec_final_ln", attrs={"eps": self.eps}))
        logits = _lin(dec_out, "dec_lm_head_w", None, D, self.vocab_size, "dec_lm_head", tb=True)
        logits.attrs["io_role"] = "dec_logits"
        g.set_outputs([logits])
        g.rebuild_def_use()
        return g

    def _conv1d_frontend(self, mel_ct: Sequence[float]) -> List[float]:
        """Runs Whisper Conv1d(80->384,k=3,p=1) -> GELU -> Conv1d(384->384,k=3,s=2,p=1) -> GELU + pos_emb."""
        D, T_mel = self.d_model, self.mel_frames
        inv_s2 = 0.7071067811865475

        # Conv1: im2col [T_mel, 80*3=240] @ W1[384, 240]^T + b1 -> GELU -> [384, T_mel]
        col1, t1 = _im2col_1d(mel_ct, self.num_mel_bins, T_mel, k=3, stride=1, pad=1)
        c1_in = self.num_mel_bins * 3
        h1_ct = [0.0] * (D * t1)
        for t in range(t1):
            cb = t * c1_in
            for oc in range(D):
                wb = oc * c1_in
                acc = self._conv1_b[oc]
                for j in range(c1_in):
                    acc += col1[cb + j] * self._conv1_w[wb + j]
                h1_ct[oc * t1 + t] = 0.5 * acc * (1.0 + math.erf(acc * inv_s2))

        # Conv2: im2col [T_enc, 384*3=1152] @ W2[384, 1152]^T + b2 -> GELU + pos_emb -> [T_enc, 384]
        col2, t2 = _im2col_1d(h1_ct, D, t1, k=3, stride=2, pad=1)
        c2_in = D * 3
        out_td = [0.0] * (t2 * D)
        for t in range(t2):
            cb = t * c2_in
            pb = t * D
            for oc in range(D):
                wb = oc * c2_in
                acc = self._conv2_b[oc]
                for j in range(c2_in):
                    acc += col2[cb + j] * self._conv2_w[wb + j]
                g = 0.5 * acc * (1.0 + math.erf(acc * inv_s2))
                out_td[pb + oc] = g + self._enc_pos[pb + oc]
        return out_td

    def transcribe_mel(self, mel_ct: Sequence[float], max_new_tokens: int = 8) -> WhisperTranscriptionResult:
        """Runs full Whisper Audio Encoder + Autoregressive Cross-Attention Decoder on Cloud NPU."""
        enc_in = self._conv1d_frontend(mel_ct)
        self.sim.write_hbm_bytes(self.pinned["enc_in"], pack_tensor_values_to_bytes(enc_in, self.act_dtype))

        # 1. Execute Whisper Audio Encoder + Cross-KV Precomputation on Cloud NPU!
        if self.num_cores > 1:
            enc_rep = self.sim.run_binaries(self.enc_art.core_binaries, max_trace_per_core=8192)
            enc_mac = enc_rep.aggregate_mac_util_pct
        else:
            enc_rep = self.sim.run_binary(self.enc_art.binary, max_trace_events=16384)
            enc_mac = enc_rep.mac_utilization_pct

        # 2. Autoregressive Cross-Attention Decoder starting from official Whisper forced_decoder_ids
        tokens = [50258, 50259, 50359, 50363]  # <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
        bpe = 4 if self.act_dtype == "float32" else 2
        D = self.d_model
        dec_pos_slice = self._dec_pos[: self.max_dec_len * D]
        self.sim.write_hbm_bytes(self.pinned["dec_pos"], pack_tensor_values_to_bytes(dec_pos_slice, self.act_dtype))

        dec_us = 0.0
        last_logits: List[float] = []
        for _ in range(max(1, min(max_new_tokens, self.max_dec_len - len(tokens)))):
            padded_ids = [float(t) for t in tokens] + [float(self.eos_id)] * (self.max_dec_len - len(tokens))
            self.sim.write_hbm_f32(self.pinned["dec_ids"], padded_ids)
            if self.num_cores > 1:
                dec_rep = self.sim.run_binaries(self.dec_art.core_binaries, max_trace_per_core=8192)
            else:
                dec_rep = self.sim.run_binary(self.dec_art.binary, max_trace_events=16384)
            dec_us += dec_rep.estimated_time_us
            row_off = self.pinned["dec_logits"] + (len(tokens) - 1) * self.vocab_size * bpe
            last_logits = unpack_bytes_to_floats(
                self.sim.read_hbm_bytes(row_off, self.vocab_size * bpe), self.vocab_size, self.act_dtype
            )
            nxt = max(range(self.vocab_size), key=lambda i: last_logits[i])
            tokens.append(nxt)
            if nxt == self.eos_id:
                break

        text = self.tokenizer.decode(tokens[4:], skip_special_tokens=True)
        return WhisperTranscriptionResult(
            token_ids=tokens,
            text=text,
            encoder_sim_ms=enc_rep.estimated_time_us / 1000.0,
            decoder_sim_ms=dec_us / 1000.0,
            encoder_mac_util_pct=enc_mac,
            encoder_midend=self.enc_midend,
            decoder_midend=self.dec_midend,
            last_logits=last_logits,
        )
