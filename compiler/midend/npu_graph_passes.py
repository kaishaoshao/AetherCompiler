"""
Mid-End Component: Model-Agnostic Cloud NPU Optimization, Quantization & Liveness HBM Pipeline.

Implements the Modular MAX / MLIR-style decoupled mid-end so ANY computational graph —
whether produced by `build_standard_llm_graph` (Qwen2/2.5, Qwen3, Llama-3, Mistral, Gemma),
imported from binary `.onnx` (`ONNXImporter`), or imported from PyTorch FX (`FXImporter`) —
compiles cleanly to our Cloud AI NPU (`CloudNpuCodegen` / `MultiCoreNpuCodegen`) with ZERO
model-specific backend logic:

  Pass 1 — `NpuFusionPass` (powered by SSA `RewriteDriver`):
    Automatically discovers and fuses standard primitive patterns to a fixed point:
      * `silu(gate) * up`               -> `fused_silu_mul`
      * `gelu(gate) * up`               -> `fused_gelu_mul`
      * `add(x, branch) -> rmsnorm`     -> `fused_add_rmsnorm` (both intra- AND inter-layer!)
      * `rope(k) -> paged_kv_append`    -> `fused_rope_paged_kv_append` (auto-guarded by `len(users)==1`!)
      * `matmul(x, w) + bias1d`         -> `fused_matmul_add`
      * `transpose(transpose(x))`       -> `x`

  Pass 2 — `NpuQuantizationLoweringPass`:
    Scans any graph for `matmul` / `fused_matmul_add` whose weight entry in `HbmWeightManifest`
    carries quantization scales (`W8A8 / W4A8 / W4A16`), injects the scale tensor, and lowers
    uniformly to `quant_matmul` (preserving fused 1D bias as `epilogue="bias"`).

  Pass 3 — `NpuHbmMemoryPlannerPass`:
    Graph-agnostic exact topological liveness (`[first_def, last_use]`) interval-coloring HBM
    allocator with free-block coalescing. Works for ANY arbitrary graph topology without
    hardcoded slot counts or shape heuristics, while preserving pinned weights, I/O, and
    in-place Paged KV-Cache aliases!
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from compiler.backend.npu_codegen import CloudNpuCodegen, CloudNpuCompiledArtifact
from compiler.backend.npu_sram_planner import align_up
from compiler.backend.npu_weight_packer import HbmWeightManifest, PackedWeightEntry
from compiler.frontend.graph import Graph
from compiler.frontend.ops import OpNode
from compiler.frontend.tensor import Tensor
from compiler.ir.target_desc import CloudNpuProfile
from compiler.rewriter import (
    DoubleTransposeRewritePattern,
    FusedAddRMSNormRewritePattern,
    GeGLURewritePattern,
    MatMulAddReLURewritePattern,
    MatMulAddRewritePattern,
    PagedKVAppendRewritePattern,
    RewriteDriver,
    SwiGLURewritePattern,
)


def _tensor_nbytes(t: Tensor) -> int:
    n = 1
    for d in t.shape:
        n *= int(d)
    dt = str(t.dtype).lower()
    if dt in ("uint8", "int8", "fp8_e4m3", "fp8_e5m2"):
        return n
    if dt in ("bfloat16", "bf16", "float16", "fp16"):
        return n * 2
    return n * 4


def _ir_dtype_str(dt: str) -> str:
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


@dataclass
class MidendPipelineReport:
    nodes_before_fusion: int
    nodes_after_fusion: int
    total_rewrites: int
    rewrites_by_pattern: Dict[str, int] = field(default_factory=dict)
    quantized_linears: int = 0
    liveness_peak_scratch_bytes: int = 0
    liveness_unpooled_scratch_bytes: int = 0
    total_hbm_bytes: int = 0

    @property
    def scratch_compression_ratio(self) -> float:
        if self.liveness_peak_scratch_bytes <= 0:
            return 1.0
        return self.liveness_unpooled_scratch_bytes / self.liveness_peak_scratch_bytes


class NpuFusionPass:
    """Pass 1: Model-agnostic SSA Def-Use pattern-matching fusion via `RewriteDriver`."""

    def __init__(self, max_iterations: int = 16):
        self.driver = RewriteDriver(
            patterns=[
                MatMulAddReLURewritePattern(),
                DoubleTransposeRewritePattern(),
                PagedKVAppendRewritePattern(),
                FusedAddRMSNormRewritePattern(),
                SwiGLURewritePattern(),
                GeGLURewritePattern(),
                MatMulAddRewritePattern(),
            ],
            max_iterations=max_iterations,
        )
        self.last_counts: Dict[str, int] = {}

    def run(self, graph: Graph) -> Graph:
        self.driver.run(graph)
        self.last_counts = dict(Counter(self.driver.applied_pattern_names))
        return graph


class NpuQuantizationLoweringPass:
    """
    Pass 2: Model-agnostic Quantization Lowering.
    Rewrites any `matmul` / `fused_matmul_add` whose weight tensor has quantized scales in
    `weight_manifest` into `quant_matmul` (preserving fused 1D bias as `epilogue="bias"`).
    """

    def __init__(self, weight_manifest: Optional[HbmWeightManifest] = None):
        self.weight_manifest = weight_manifest
        self.quantized_count: int = 0

    def run(self, graph: Graph) -> Graph:
        self.quantized_count = 0
        if self.weight_manifest is None:
            return graph

        entries = self.weight_manifest.entries
        scale_tensors_cache: Dict[str, Tensor] = {}

        # Bind weight tensor dtypes & transpose_b from manifest first
        for t in graph.inputs:
            ent = entries.get(t.name)
            if ent is not None:
                t.dtype = _ir_dtype_str(ent.dtype)
                t.attrs["transpose_b"] = ent.transpose_b
                t.allocated_offset = ent.hbm_offset

        for node in graph.nodes:
            if node.op_type == "moe_swiglu":
                in_w, out_w = node.inputs[2], node.inputs[3]
                in_ent = entries.get(in_w.name)
                out_ent = entries.get(out_w.name)
                if (
                    in_ent is not None and out_ent is not None
                    and in_ent.scale_hbm_offset is not None and in_ent.scale_bytes > 0
                    and out_ent.scale_hbm_offset is not None and out_ent.scale_bytes > 0
                ):
                    def _get_sc(wn: str, ent: PackedWeightEntry) -> Tensor:
                        sn = f"{wn}_scales"
                        st = scale_tensors_cache.get(sn)
                        if st is None:
                            st = Tensor(sn, (ent.scale_bytes // 4,), dtype="float32", attrs={"is_weight": True})
                            st.allocated_offset = ent.scale_hbm_offset
                            graph.add_input(st)
                            scale_tensors_cache[sn] = st
                        return st

                    node.inputs = [node.inputs[0], node.inputs[1], in_w, out_w, _get_sc(in_w.name, in_ent), _get_sc(out_w.name, out_ent)]
                    node.attrs["quant_dtype"] = in_ent.dtype
                    node.attrs["group_size"] = in_ent.group_size
                    self.quantized_count += 2
                continue

            if node.op_type not in ("matmul", "fused_matmul_add"):
                continue
            w_t = node.inputs[1]
            ent: Optional[PackedWeightEntry] = entries.get(w_t.name)
            if ent is None or ent.scale_hbm_offset is None or ent.scale_bytes <= 0:
                continue

            sc_name = f"{w_t.name}_scales"
            sc_t = scale_tensors_cache.get(sc_name)
            if sc_t is None:
                sc_t = Tensor(sc_name, (ent.scale_bytes // 4,), dtype="float32", attrs={"is_weight": True})
                sc_t.allocated_offset = ent.scale_hbm_offset
                graph.add_input(sc_t)
                scale_tensors_cache[sc_name] = sc_t

            x_t = node.inputs[0]
            bias_t = node.inputs[2] if (node.op_type == "fused_matmul_add" and len(node.inputs) >= 3) else None
            node.op_type = "quant_matmul"
            node.inputs = [x_t, w_t, sc_t] + ([bias_t] if bias_t is not None else [])
            node.attrs["quant_dtype"] = ent.dtype
            node.attrs["group_size"] = ent.group_size
            node.attrs["epilogue"] = "bias" if bias_t is not None else "none"
            node.attrs["transpose_b"] = ent.transpose_b
            self.quantized_count += 1

        graph.rebuild_def_use()
        return graph


class NpuHbmMemoryPlannerPass:
    """
    Pass 3: Graph-Agnostic Exact Topological Liveness Interval-Coloring HBM Allocator.

    Works on ANY graph (standard LLM frontend, ONNX-imported, FX-imported):
      - Respects all pinned offsets (`weight_manifest`, `pinned_offsets`, or pre-set `allocated_offset`).
      - Automatically aliases in-place Paged KV-Cache outputs (`paged_kv_append` / `fused_rope_paged_kv_append`)
        to their input cache buffers.
      - Computes exact `[first_def, last_use]` for every unpinned activation tensor and packs them
        via coalesced best-fit free-block reuse starting at `scratch_base` (64B-aligned).
    """

    def __init__(
        self,
        weight_manifest: Optional[HbmWeightManifest] = None,
        pinned_offsets: Optional[Dict[str, int]] = None,
        scratch_base: Optional[int] = None,
        alignment: int = 64,
    ):
        self.weight_manifest = weight_manifest
        self.pinned_offsets = dict(pinned_offsets or {})
        self.scratch_base = scratch_base
        self.alignment = alignment
        self.peak_scratch_bytes: int = 0
        self.unpooled_scratch_bytes: int = 0
        self.total_hbm_bytes: int = 0

    def run(self, graph: Graph) -> Graph:
        graph.rebuild_def_use()
        entries = self.weight_manifest.entries if self.weight_manifest is not None else {}

        # 1. Bind pinned weights, IO tensors, and KV-cache tensors by name or semantic role attr
        for t in graph.get_all_tensors():
            if getattr(t, "allocated_offset", None) is not None:
                continue
            if t.name in entries:
                t.allocated_offset = entries[t.name].hbm_offset
                continue
            if t.name in self.pinned_offsets:
                t.allocated_offset = self.pinned_offsets[t.name]
                continue
            io_role = t.attrs.get("io_role")
            if io_role and io_role in self.pinned_offsets:
                t.allocated_offset = self.pinned_offsets[io_role]
                continue
            kv_role = t.attrs.get("kv_role")
            if kv_role and kv_role in self.pinned_offsets:
                t.allocated_offset = self.pinned_offsets[kv_role]
                continue

        # 2. Allocate any remaining unpinned graph inputs (e.g. standalone ONNX inputs/initializers)
        cursor = self.scratch_base
        if cursor is None:
            max_pinned_end = self.weight_manifest.total_weight_bytes if self.weight_manifest else 0
            for t in graph.get_all_tensors():
                off = getattr(t, "allocated_offset", None)
                if off is not None:
                    max_pinned_end = max(max_pinned_end, int(off) + _tensor_nbytes(t))
            cursor = align_up(max_pinned_end, self.alignment)

        for inp in graph.inputs:
            if getattr(inp, "allocated_offset", None) is None:
                inp.allocated_offset = cursor
                cursor = align_up(cursor + _tensor_nbytes(inp), self.alignment)

        # 3. Auto-alias in-place Paged KV-Cache outputs to their cache inputs
        for node in graph.nodes:
            if node.op_type in ("paged_kv_append", "fused_rope_paged_kv_append"):
                c_in = node.inputs[0]
                c_out = node.outputs[0]
                if getattr(c_out, "allocated_offset", None) is None and getattr(c_in, "allocated_offset", None) is not None:
                    c_out.allocated_offset = int(c_in.allocated_offset)

        # 4. Compute exact topological last_use for all tensors
        last_use: Dict[str, int] = {}
        for idx, node in enumerate(graph.nodes):
            for inp in node.inputs:
                last_use[inp.name] = idx
        output_names: Set[str] = {t.name for t in graph.outputs}
        for out_t in graph.outputs:
            last_use[out_t.name] = len(graph.nodes)

        # 5. Greedy best-fit interval coloring with free-block coalescing!
        scratch_origin = align_up(cursor, self.alignment)
        bump = 0  # relative to scratch_origin
        free_blocks: List[Tuple[int, int]] = []  # (rel_offset, size) sorted by rel_offset
        live_allocs: Dict[str, Tuple[int, int]] = {}  # tensor_name -> (rel_offset, size)
        unpooled = 0

        def _alloc_block(sz: int) -> int:
            nonlocal bump
            # Best-fit search in free_blocks
            best_i = -1
            best_sz = 1 << 60
            for fi, (foff, fsz) in enumerate(free_blocks):
                if fsz >= sz and fsz < best_sz:
                    best_i = fi
                    best_sz = fsz
            if best_i >= 0:
                foff, fsz = free_blocks.pop(best_i)
                rem = fsz - sz
                if rem > 0:
                    free_blocks.append((foff + sz, rem))
                    free_blocks.sort()
                return foff
            off = bump
            bump += sz
            return off

        def _free_block(off: int, sz: int) -> None:
            free_blocks.append((off, sz))
            free_blocks.sort()
            merged: List[Tuple[int, int]] = []
            for bo, bs in free_blocks:
                if merged and merged[-1][0] + merged[-1][1] == bo:
                    merged[-1] = (merged[-1][0], merged[-1][1] + bs)
                else:
                    merged.append((bo, bs))
            free_blocks[:] = merged

        for idx, node in enumerate(graph.nodes):
            # Allocate outputs FIRST so no output ever aliases an input of the SAME node!
            for out_t in node.outputs:
                if getattr(out_t, "allocated_offset", None) is not None:
                    continue
                sz = align_up(max(self.alignment, _tensor_nbytes(out_t)), self.alignment)
                unpooled += sz
                rel_off = _alloc_block(sz)
                out_t.allocated_offset = scratch_origin + rel_off
                if out_t.name not in output_names:
                    live_allocs[out_t.name] = (rel_off, sz)

            # Release inputs whose lifetime ended at this node
            for inp in node.inputs:
                if inp.name in live_allocs and last_use.get(inp.name, -1) <= idx:
                    rel_off, sz = live_allocs.pop(inp.name)
                    _free_block(rel_off, sz)

        self.peak_scratch_bytes = bump
        self.unpooled_scratch_bytes = unpooled
        max_end = scratch_origin + bump
        for t in graph.get_all_tensors():
            off = getattr(t, "allocated_offset", None)
            if off is not None:
                max_end = max(max_end, int(off) + _tensor_nbytes(t))
        self.total_hbm_bytes = align_up(max(4096, max_end), 4096)
        return graph


class NpuMidendPipeline:
    """
    Unified Model-Agnostic Mid-End Pipeline:
      Standard Primitive Graph -> RewriteDriver Auto-Fusion -> Quantization Lowering -> Liveness HBM Planner.
    """

    def __init__(
        self,
        weight_manifest: Optional[HbmWeightManifest] = None,
        pinned_offsets: Optional[Dict[str, int]] = None,
        scratch_base: Optional[int] = None,
        enable_fusion: bool = True,
        alignment: int = 64,
    ):
        self.weight_manifest = weight_manifest
        self.pinned_offsets = pinned_offsets
        self.scratch_base = scratch_base
        self.enable_fusion = enable_fusion
        self.alignment = alignment

    def run(self, graph: Graph) -> Tuple[Graph, MidendPipelineReport]:
        nodes_before = len(graph.nodes)
        rewrites_by_pat: Dict[str, int] = {}
        total_rewrites = 0

        if self.enable_fusion:
            fus = NpuFusionPass()
            fus.run(graph)
            rewrites_by_pat = fus.last_counts
            total_rewrites = sum(rewrites_by_pat.values())

        nodes_after = len(graph.nodes)

        qpass = NpuQuantizationLoweringPass(self.weight_manifest)
        qpass.run(graph)

        mpass = NpuHbmMemoryPlannerPass(
            weight_manifest=self.weight_manifest,
            pinned_offsets=self.pinned_offsets,
            scratch_base=self.scratch_base,
            alignment=self.alignment,
        )
        mpass.run(graph)

        report = MidendPipelineReport(
            nodes_before_fusion=nodes_before,
            nodes_after_fusion=nodes_after,
            total_rewrites=total_rewrites,
            rewrites_by_pattern=rewrites_by_pat,
            quantized_linears=qpass.quantized_count,
            liveness_peak_scratch_bytes=mpass.peak_scratch_bytes,
            liveness_unpooled_scratch_bytes=mpass.unpooled_scratch_bytes,
            total_hbm_bytes=mpass.total_hbm_bytes,
        )
        return graph, report


def compile_graph_to_cloud_npu(
    graph: Graph,
    profile: Optional[CloudNpuProfile] = None,
    weight_manifest: Optional[HbmWeightManifest] = None,
    pinned_offsets: Optional[Dict[str, int]] = None,
    scratch_base: Optional[int] = None,
    enable_fusion: bool = True,
    enable_double_buffering: bool = True,
    enable_sram_fusion: bool = True,
    quant_activation_mode: str = "w4a8",
) -> Tuple[Any, MidendPipelineReport]:
    """
    One-call Model-Agnostic Compiler Entry Point (ONNX / FX / Standard IR -> Cloud NPU Binary Microcode).
    Automatically dispatches to 1-core `CloudNpuCodegen` or N-core `MultiCoreNpuCodegen`.
    """
    prof = profile or CloudNpuProfile()
    mid = NpuMidendPipeline(
        weight_manifest=weight_manifest,
        pinned_offsets=pinned_offsets,
        scratch_base=scratch_base,
        enable_fusion=enable_fusion,
    )
    lowered_graph, report = mid.run(graph)

    if int(prof.num_cores) > 1:
        from compiler.backend.npu_multicore_codegen import MultiCoreNpuCodegen
        cg = MultiCoreNpuCodegen(
            profile=prof,
            enable_double_buffering=enable_double_buffering,
            quant_activation_mode=quant_activation_mode,
        )
        artifact = cg.emit_graph(lowered_graph)
    else:
        cg1 = CloudNpuCodegen(
            profile=prof,
            enable_double_buffering=enable_double_buffering,
            enable_sram_fusion=enable_sram_fusion,
            quant_activation_mode=quant_activation_mode,
        )
        artifact = cg1.emit_graph(lowered_graph)

    return artifact, report
