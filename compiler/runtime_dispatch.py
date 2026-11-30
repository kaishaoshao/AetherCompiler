"""
Compiler Runtime Dispatch: Dynamic-Shape Bucketing & Persistent Session Cache.

Production NPU / AI compilers (XLA, AWS Neuron, TensorRT-LLM, IREE) bridge dynamic
symbolic sequence lengths (`SymInt("S")`) to static high-performance compiled kernels via:
  1. Shape Bucketing (`buckets = (1, 4, 8, 16, 32, 64, ...)`):
     Maps any arbitrary runtime `seq_len` to the smallest `bucket >= seq_len`.
  2. Compile-Once Resident Cache:
     Compiles each bucket ONCE through `AetherPipeline(use_loop_ir_codegen=True)` ->
     `NativeCJitExecutor` -> `PersistentNativeSession` (uploading model weights ONCE),
     achieving zero recompilation across varied prompt lengths!
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from compiler.context import CompileContext
from compiler.frontend import Graph
from compiler.frontend.nd_utils import flatten_nd
from compiler.pipeline import AetherPipeline, UnifiedCompileResult
from runtime.native_jit import NativeCJitExecutor, PersistentNativeSession


@dataclass
class CompiledBucketEntry:
    bucket_size: int
    compile_result: UnifiedCompileResult
    jit: NativeCJitExecutor
    session: PersistentNativeSession
    compile_time_ms: float
    tensor_offsets: Dict[str, int]
    tensor_dtypes: Dict[str, str]


class ShapeBucketedCompiler:
    """
    Dynamic-shape bucketed compiler & persistent resident-DRAM session cache.
    Accepts either:
      - `graph_builder(bucket_seq_len: int) -> Graph`, OR
      - a symbolic `Graph` with `SymInt` dimension `sym_dim_name` (e.g. "S") resolved via `resolve_shapes`.
    """

    def __init__(
        self,
        graph_builder: Optional[Callable[[int], Graph]] = None,
        symbolic_graph: Optional[Graph] = None,
        sym_dim_name: str = "S",
        buckets: Tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128),
        pipeline_kwargs: Optional[Dict[str, Any]] = None,
        extra_cflags: Optional[List[str]] = None,
        num_cores: int = 1,
        device: str = "cpu",
    ):
        if graph_builder is None and symbolic_graph is None:
            raise ValueError("Provide either `graph_builder` or `symbolic_graph`.")
        self.graph_builder = graph_builder
        self.symbolic_graph = symbolic_graph
        self.sym_dim_name = sym_dim_name
        self.buckets = tuple(sorted(set(buckets)))
        self.pipeline_kwargs = dict(pipeline_kwargs or {})
        self.extra_cflags = extra_cflags if extra_cflags is not None else ["-march=native", "-ffast-math"]
        self.num_cores = num_cores
        self.device = device.lower()

        self._cache: Dict[int, CompiledBucketEntry] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def select_bucket(self, actual_seq_len: int) -> int:
        """Selects the smallest configured bucket >= `actual_seq_len` (or exact length if larger)."""
        for b in self.buckets:
            if b >= actual_seq_len:
                return b
        return actual_seq_len

    def get_or_compile(self, actual_seq_len: int) -> CompiledBucketEntry:
        """Returns the cached `CompiledBucketEntry` for `actual_seq_len`, compiling ONCE on miss."""
        bucket = self.select_bucket(actual_seq_len)
        if bucket in self._cache:
            self.cache_hits += 1
            return self._cache[bucket]

        self.cache_misses += 1
        t0 = time.perf_counter()
        if self.graph_builder is not None:
            g = self.graph_builder(bucket)
        else:
            g = self.symbolic_graph.resolve_shapes({self.sym_dim_name: bucket})

        ctx = CompileContext(num_cores=self.num_cores, sram_budget_bytes=64 * 1024, verify_after_each=False)
        pipe_kw = {
            "enable_dma_routing": False,
            "enable_inplace": True,
            "enable_flow_dispatch": False,
            "enable_loop_lowering": True,
            "use_loop_ir_codegen": (self.device != "cuda"),
            "codegen_target": "cuda" if self.device == "cuda" else "loop_ir_c99",
        }
        pipe_kw.update(self.pipeline_kwargs)
        res = AetherPipeline(context=ctx, **pipe_kw).compile(g)

        if self.device == "cuda":
            from runtime.cuda_jit import CudaJitExecutor
            jit = CudaJitExecutor(res.cuda_source, max(64, res.planned_memory_bytes))
            if not jit.is_available:
                raise RuntimeError(f"Bucket S={bucket} CUDA GPU JIT compile failed: {jit.compile_error}")
        else:
            jit = NativeCJitExecutor(
                res.c_source,
                max(64, res.planned_memory_bytes),
                extra_cflags=self.extra_cflags,
            )
            if not jit.is_available:
                raise RuntimeError(f"Bucket S={bucket} Native JIT compile failed: {jit.compile_error}")

        all_tensors = res.graph.get_all_tensors()
        offsets = {t.name: getattr(t, "allocated_offset", 0) or 0 for t in all_tensors}
        dtypes = {t.name: t.dtype for t in all_tensors}
        produced = {t.name for n in res.graph.nodes for t in n.outputs}
        static_weights: Dict[str, List[float]] = {}
        for t in all_tensors:
            if t.initial_value is not None and t.name not in produced:
                static_weights[t.name] = [float(v) for v in flatten_nd(t.initial_value)]

        session = jit.create_session(offsets, dtypes, static_inputs=static_weights)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        entry = CompiledBucketEntry(
            bucket_size=bucket,
            compile_result=res,
            jit=jit,
            session=session,
            compile_time_ms=compile_ms,
            tensor_offsets=offsets,
            tensor_dtypes=dtypes,
        )
        self._cache[bucket] = entry
        return entry

    def stats(self) -> Dict[str, Any]:
        return {
            "compiled_buckets": sorted(self._cache.keys()),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "total_compile_ms": sum(e.compile_time_ms for e in self._cache.values()),
        }
