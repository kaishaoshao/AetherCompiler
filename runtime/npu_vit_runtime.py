"""
Runtime: Vision Transformer (`ViTForImageClassification`) Cloud NPU Compiler & Runtime.

Proves our model-agnostic Cloud NPU stack (`NpuMidendPipeline` + `CloudNpuCodegen` /
`MultiCoreNpuCodegen` + Aether-NPU ISA V1.1 `VEC_LAYERNORM` / `VEC_GELU`) compiles and
executes non-LLM Vision Transformers (e.g. `WinKawaks/vit-tiny-patch16-224`) end-to-end:
  1. Patchify `[3, H, W]` image -> `[N_patches, 3*P*P]` -> Linear patch projection + CLS token
     + learned positional embeddings `[197, D]`.
  2. Builds a 100% UNFUSED standard-primitive ViT Encoder Graph (`layernorm`, `matmul`, `add`,
     bidirectional `attention(causal=False)`, `gelu`) and compiles it via `compile_graph_to_cloud_npu`.
  3. Runs on `AetherNpuSimulator` (1-core) or `MultiCoreNpuSimulator` (N-core), takes CLS token
     row 0, and classifies into ImageNet-1000 labels (`id2label`).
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
from runtime.npu_multicore_sim import MultiCoreNpuSimulator
from runtime.npu_simulator import AetherNpuSimulator


@dataclass
class ViTClassificationResult:
    top5: List[Tuple[int, str, float]]
    logits: List[float]
    sim_latency_ms: float
    total_cycles: int
    mac_util_pct: float
    host_ms: float
    midend_report: MidendPipelineReport


class CloudNpuViTRuntime:
    """Compiles and executes any HuggingFace `ViTForImageClassification` on the Cloud NPU Simulator."""

    def __init__(
        self,
        model_dir: str,
        precision: str = "fp32",
        profile: Optional[CloudNpuProfile] = None,
    ):
        self.model_dir = model_dir
        self.precision = precision.lower()
        self.profile = profile or CloudNpuProfile(num_cores=1)
        self.num_cores = max(1, int(self.profile.num_cores))
        self.act_dtype = "float32" if self.precision == "fp32" else ("float16" if self.precision == "fp16" else "bfloat16")
        self.w_pack_dt = "fp32" if self.precision == "fp32" else ("fp16" if self.precision == "fp16" else "bf16")

        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.hidden = int(self.config["hidden_size"])
        self.inter = int(self.config["intermediate_size"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.num_heads = int(self.config["num_attention_heads"])
        self.head_dim = self.hidden // self.num_heads
        self.image_size = int(self.config.get("image_size", 224))
        self.patch_size = int(self.config.get("patch_size", 16))
        self.num_channels = int(self.config.get("num_channels", 3))
        self.eps = float(self.config.get("layer_norm_eps", 1e-12))
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.seq_len = self.num_patches + 1  # +1 CLS token (197 for 224/16)
        self.id2label: Dict[int, str] = {int(k): str(v) for k, v in self.config.get("id2label", {}).items()}

        reader = SafeTensorsStreamReader(model_dir)
        # Load host-side patchify/CLS/position/classifier weights (tiny: < 1 MB)
        self._cls_token = self._read_f32(reader, "vit.embeddings.cls_token")
        self._pos_emb = self._read_f32(reader, "vit.embeddings.position_embeddings")
        self._patch_w = self._read_f32(reader, "vit.embeddings.patch_embeddings.projection.weight")
        self._patch_b = self._read_f32(reader, "vit.embeddings.patch_embeddings.projection.bias")
        self._clf_w = self._read_f32(reader, "classifier.weight")
        self._clf_b = self._read_f32(reader, "classifier.bias")
        self.num_classes = len(self._clf_b)

        # Pack all 12 encoder layer weights + final layernorm directly into HBM image
        entries: Dict[str, PackedWeightEntry] = {}
        blobs = bytearray()

        def _pack(local_name: str, hf_name: str, shape: Tuple[int, ...], transpose_hf: bool = False) -> None:
            raw, src_dt, raw_shape = reader.read_raw_bytes(hf_name)
            data_b, _ = pack_raw_tensor_c99(raw, src_dt, tuple(raw_shape), self.w_pack_dt, transpose_2d=transpose_hf)
            pad = align_up(len(blobs), 64) - len(blobs)
            if pad:
                blobs.extend(b"\x00" * pad)
            off = len(blobs)
            blobs.extend(data_b)
            entries[local_name] = PackedWeightEntry(local_name, off, len(data_b), self.w_pack_dt, shape)

        for l in range(self.num_layers):
            p, hp = f"l{l}", f"vit.encoder.layer.{l}"
            _pack(f"{p}_ln1_w", f"{hp}.layernorm_before.weight", (self.hidden,))
            _pack(f"{p}_ln1_b", f"{hp}.layernorm_before.bias", (self.hidden,))
            _pack(f"{p}_q_w", f"{hp}.attention.attention.query.weight", (self.hidden, self.hidden), True)
            _pack(f"{p}_q_b", f"{hp}.attention.attention.query.bias", (self.hidden,))
            _pack(f"{p}_k_w", f"{hp}.attention.attention.key.weight", (self.hidden, self.hidden), True)
            _pack(f"{p}_k_b", f"{hp}.attention.attention.key.bias", (self.hidden,))
            _pack(f"{p}_v_w", f"{hp}.attention.attention.value.weight", (self.hidden, self.hidden), True)
            _pack(f"{p}_v_b", f"{hp}.attention.attention.value.bias", (self.hidden,))
            _pack(f"{p}_o_w", f"{hp}.attention.output.dense.weight", (self.hidden, self.hidden), True)
            _pack(f"{p}_o_b", f"{hp}.attention.output.dense.bias", (self.hidden,))
            _pack(f"{p}_ln2_w", f"{hp}.layernorm_after.weight", (self.hidden,))
            _pack(f"{p}_ln2_b", f"{hp}.layernorm_after.bias", (self.hidden,))
            _pack(f"{p}_fc1_w", f"{hp}.intermediate.dense.weight", (self.hidden, self.inter), True)
            _pack(f"{p}_fc1_b", f"{hp}.intermediate.dense.bias", (self.inter,))
            _pack(f"{p}_fc2_w", f"{hp}.output.dense.weight", (self.inter, self.hidden), True)
            _pack(f"{p}_fc2_b", f"{hp}.output.dense.bias", (self.hidden,))
        _pack("final_ln_w", "vit.layernorm.weight", (self.hidden,))
        _pack("final_ln_b", "vit.layernorm.bias", (self.hidden,))
        self.weight_manifest = HbmWeightManifest(total_weight_bytes=align_up(len(blobs), 64), entries=entries)

        # Build 100% UNFUSED standard-primitive ViT Encoder Graph & compile via NpuMidendPipeline!
        graph = self._build_unfused_vit_graph()
        self.artifact, self.midend_report = compile_graph_to_cloud_npu(
            graph,
            profile=self.profile,
            weight_manifest=self.weight_manifest,
            enable_fusion=True,
            enable_double_buffering=True,
            enable_sram_fusion=(self.num_cores == 1),
        )
        t_by_name = {t.name: t for t in graph.get_all_tensors()}
        self._in_off = int(t_by_name["vit_tokens_in"].allocated_offset)
        self._out_off = int(t_by_name["vit_final_norm_out"].allocated_offset)

        if self.num_cores > 1:
            self.sim: Any = MultiCoreNpuSimulator(profile=self.profile, hbm_sim_bytes=self.midend_report.total_hbm_bytes)
        else:
            self.sim = AetherNpuSimulator(profile=self.profile, hbm_sim_bytes=self.midend_report.total_hbm_bytes)
        self.sim.write_hbm_bytes(0, bytes(blobs))

    @staticmethod
    def _read_f32(reader: SafeTensorsStreamReader, name: str) -> List[float]:
        raw, dt, _ = reader.read_raw_bytes(name)
        if dt.upper() == "F32":
            return list(struct.unpack(f"<{len(raw) // 4}f", raw))
        data_b, _ = pack_raw_tensor_c99(raw, dt, (len(raw) // 2,), "fp32", transpose_2d=False)
        return list(struct.unpack(f"<{len(data_b) // 4}f", data_b))

    def _build_unfused_vit_graph(self) -> Graph:
        S, D, I, H = self.seq_len, self.hidden, self.inter, self.num_heads
        dt = self.act_dtype
        g = Graph(f"ViT_StdIR_S{S}_D{D}_{self.precision}")
        x_in = Tensor("vit_tokens_in", (S, D), dtype=dt)
        g.add_input(x_in)

        def _w(name: str, shape: Tuple[int, ...]) -> Tensor:
            t = Tensor(name, shape, dtype=dt, attrs={"is_weight": True})
            g.add_input(t)
            return t

        def _lin(x: Tensor, wn: str, bn: str, in_c: int, out_c: int, nm: str) -> Tensor:
            mm = Tensor(f"{nm}_mm", (S, out_c), dtype=dt)
            g.add_node(OpNode("matmul", [x, _w(wn, (in_c, out_c))], [mm], name=nm))
            bo = Tensor(f"{nm}_out", (S, out_c), dtype=dt)
            g.add_node(OpNode("add", [mm, _w(bn, (out_c,))], [bo], name=f"{nm}_bias"))
            return bo

        h = x_in
        for l in range(self.num_layers):
            p = f"l{l}"
            ln1 = Tensor(f"{p}_ln1", (S, D), dtype=dt)
            g.add_node(OpNode("layernorm", [h, _w(f"{p}_ln1_w", (D,)), _w(f"{p}_ln1_b", (D,))], [ln1], name=f"{p}_ln1", attrs={"eps": self.eps}))
            q = _lin(ln1, f"{p}_q_w", f"{p}_q_b", D, D, f"{p}_q")
            k = _lin(ln1, f"{p}_k_w", f"{p}_k_b", D, D, f"{p}_k")
            v = _lin(ln1, f"{p}_v_w", f"{p}_v_b", D, D, f"{p}_v")
            ctx = Tensor(f"{p}_attn", (S, D), dtype=dt)
            g.add_node(OpNode("attention", [q, k, v], [ctx], name=f"{p}_attn", attrs={"num_heads": H, "num_kv_heads": H, "causal": False}))
            o = _lin(ctx, f"{p}_o_w", f"{p}_o_b", D, D, f"{p}_o")
            res1 = Tensor(f"{p}_res1", (S, D), dtype=dt)
            g.add_node(OpNode("add", [h, o], [res1], name=f"{p}_res1"))

            ln2 = Tensor(f"{p}_ln2", (S, D), dtype=dt)
            g.add_node(OpNode("layernorm", [res1, _w(f"{p}_ln2_w", (D,)), _w(f"{p}_ln2_b", (D,))], [ln2], name=f"{p}_ln2", attrs={"eps": self.eps}))
            fc1 = _lin(ln2, f"{p}_fc1_w", f"{p}_fc1_b", D, I, f"{p}_fc1")
            act = Tensor(f"{p}_gelu", (S, I), dtype=dt)
            g.add_node(OpNode("gelu", [fc1], [act], name=f"{p}_gelu"))
            fc2 = _lin(act, f"{p}_fc2_w", f"{p}_fc2_b", I, D, f"{p}_fc2")
            res2 = Tensor(f"{p}_res2", (S, D), dtype=dt)
            g.add_node(OpNode("add", [res1, fc2], [res2], name=f"{p}_res2"))
            h = res2

        out = Tensor("vit_final_norm_out", (S, D), dtype=dt)
        g.add_node(OpNode("layernorm", [h, _w("final_ln_w", (D,)), _w("final_ln_b", (D,))], [out], name="final_ln", attrs={"eps": self.eps}))
        g.set_outputs([out])
        g.rebuild_def_use()
        return g

    def _embed_image_chw(self, img_chw: Sequence[float]) -> List[float]:
        """Patchify [3, 224, 224] normalized image + prepend CLS + add positional embeddings -> [197, D]."""
        P, H_img, D = self.patch_size, self.image_size, self.hidden
        grid = H_img // P
        patch_dim = self.num_channels * P * P  # 768
        tokens = [0.0] * (self.seq_len * D)
        # Row 0: CLS token + pos_emb[0]
        for d in range(D):
            tokens[d] = self._cls_token[d] + self._pos_emb[d]
        # Rows 1..196: Conv2d(k=16, s=16) patch projection + pos_emb[idx]
        p_idx = 1
        for gy in range(grid):
            for gx in range(grid):
                patch = [0.0] * patch_dim
                pi = 0
                for c in range(self.num_channels):
                    c_base = c * H_img * H_img
                    for dy in range(P):
                        row_base = c_base + (gy * P + dy) * H_img + gx * P
                        for dx in range(P):
                            patch[pi] = img_chw[row_base + dx]
                            pi += 1
                base_out = p_idx * D
                for d in range(D):
                    w_base = d * patch_dim
                    acc = self._patch_b[d]
                    for j in range(patch_dim):
                        acc += patch[j] * self._patch_w[w_base + j]
                    tokens[base_out + d] = acc + self._pos_emb[base_out + d]
                p_idx += 1
        return tokens

    def classify_chw(self, img_chw: Sequence[float]) -> ViTClassificationResult:
        """Runs full ViT inference on the Cloud NPU simulator and returns ImageNet Top-5 predictions."""
        tokens = self._embed_image_chw(img_chw)
        self.sim.write_hbm_bytes(self._in_off, pack_tensor_values_to_bytes(tokens, self.act_dtype))

        t0 = time.perf_counter()
        if self.num_cores > 1:
            rep = self.sim.run_binaries(self.artifact.core_binaries, max_trace_per_core=8192)
            mac_u = rep.aggregate_mac_util_pct
        else:
            rep = self.sim.run_binary(self.artifact.binary, max_trace_events=16384)
            mac_u = rep.mac_utilization_pct
        host_ms = (time.perf_counter() - t0) * 1000.0

        bpe = 4 if self.act_dtype == "float32" else 2
        cls_hidden = unpack_bytes_to_floats(self.sim.read_hbm_bytes(self._out_off, self.hidden * bpe), self.hidden, self.act_dtype)
        logits = [
            self._clf_b[c] + sum(cls_hidden[d] * self._clf_w[c * self.hidden + d] for d in range(self.hidden))
            for c in range(self.num_classes)
        ]
        mx = max(logits)
        exps = [math.exp(v - mx) for v in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        top5_ids = sorted(range(self.num_classes), key=lambda i: -probs[i])[:5]
        top5 = [(i, self.id2label.get(i, str(i)), probs[i]) for i in top5_ids]

        return ViTClassificationResult(
            top5=top5,
            logits=logits,
            sim_latency_ms=rep.estimated_time_us / 1000.0,
            total_cycles=rep.total_cycles,
            mac_util_pct=mac_u,
            host_ms=host_ms,
            midend_report=self.midend_report,
        )
