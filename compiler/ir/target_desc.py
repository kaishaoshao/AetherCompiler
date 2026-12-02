"""
IR Subsystem: Declarative Heterogeneous Target Architecture Description.

Models heterogeneous SoC chips combining:
1. General-purpose Scalar CPU Cores (control flow, scalar fallback).
2. Programmable Systolic NPU Cores (dense 2D GEMM / Conv).
3. Dedicated Fixed-Function ASICs (Hardwired Softmax, RMSNorm, Dequantization).
4. Near-Memory Processing Engines (PIM banks inside 3D DRAM).
5. Multi-tier memory hierarchy (3D DRAM, HBF Flash, LPDDR5X, CXL, L2 SRAM, Local Scratchpad).
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

from .memory_space import MemoryHierarchy, MemoryTier, MemorySpace, DataMoverType


class EngineKind(Enum):
    """Categorization of hardware compute engines."""
    SCALAR_CPU = "scalar_cpu"         # General-purpose scalar core (RV64, ARM, x86)
    SYSTOLIC_NPU = "systolic_npu"     # Programmable 2D matrix multiplication systolic array
    SIMD_VECTOR = "simd_vector"       # Vector SIMD ALU for elementwise/activations
    FIXED_ASIC = "fixed_asic"         # Hardwired dedicated accelerator (RMSNorm, Softmax, etc.)
    PIM_ENGINE = "pim_engine"         # Near-memory processing unit within 3D DRAM/HBM banks


@dataclass
class ComputeEngine:
    """Hardware compute engine profile within a heterogeneous SoC."""
    id: str
    kind: EngineKind
    count: int = 1
    supported_ops: List[str] = field(default_factory=list)
    throughput_cycles_per_elem: float = 1.0
    local_memory_tier: str = "Local_SRAM"
    queue_name: str = "main_compute_queue"

    def can_execute(self, op_type: str) -> bool:
        """Checks if this engine has hardware support for op_type."""
        if "all_fallback" in self.supported_ops:
            return True
        return op_type in self.supported_ops


@dataclass
class TargetArchitecture:
    """
    Complete target device architectural specification.
    Drives heterogeneous operator dispatch, memory planning, and code generation.
    """
    name: str
    memory_hierarchy: MemoryHierarchy
    engines: Dict[str, ComputeEngine] = field(default_factory=dict)
    supported_movers: List[DataMoverType] = field(default_factory=list)
    clock_frequency_ghz: float = 1.0

    def add_engine(self, engine: ComputeEngine) -> 'TargetArchitecture':
        self.engines[engine.id] = engine
        return self

    def get_engine(self, engine_id: str) -> ComputeEngine:
        if engine_id not in self.engines:
            raise KeyError(f"Compute engine '{engine_id}' not found! Available: {list(self.engines.keys())}")
        return self.engines[engine_id]

    def find_best_engine_for_op(self, op_type: str, preferred_tier: Optional[str] = None) -> ComputeEngine:
        """
        Capability-driven dispatch router:
        1. Check if preferred_tier is PIM and PIM engine supports op_type -> PIM_ENGINE.
        2. Priority 1: Check for Dedicated Fixed-Function ASIC (zero overhead hardware).
        3. Priority 2: Tensor Systolic NPU (for GEMM, Conv, FlashAttention).
        4. Priority 3: SIMD Vector Engine (for Activations, Elementwise).
        5. Priority 4: Scalar CPU Fallback.
        """
        # 0. Check PIM In-Memory Execution
        if preferred_tier and "PIM" in preferred_tier:
            for eng in self.engines.values():
                if eng.kind == EngineKind.PIM_ENGINE and eng.can_execute(op_type):
                    return eng

        # 1. Search Fixed-Function ASICs
        for eng in self.engines.values():
            if eng.kind == EngineKind.FIXED_ASIC and eng.can_execute(op_type):
                return eng

        # 2. Search Systolic NPU (explicit supported_ops match first)
        for eng in self.engines.values():
            if eng.kind == EngineKind.SYSTOLIC_NPU and eng.can_execute(op_type):
                return eng

        # 3. Search SIMD Vector Engine
        for eng in self.engines.values():
            if eng.kind == EngineKind.SIMD_VECTOR and eng.can_execute(op_type):
                return eng

        # 3b. Heuristic fallback to Systolic NPU for MatMul-like ops not explicitly claimed
        if any(term in op_type for term in ("matmul", "gemm", "attention", "qkv")):
            for eng in self.engines.values():
                if eng.kind == EngineKind.SYSTOLIC_NPU:
                    return eng

        # 4. Fallback to Scalar CPU
        for eng in self.engines.values():
            if eng.kind == EngineKind.SCALAR_CPU:
                return eng

        # Default to first available engine
        return next(iter(self.engines.values()))

    def summary(self) -> str:
        lines = [
            f"=== Target Architecture: {self.name} ({self.clock_frequency_ghz:.1f} GHz) ===",
            "  * Storage Hierarchy:"
        ]
        for t in self.memory_hierarchy.tiers.values():
            lines.append(f"    - {t}")
        lines.append("  * Heterogeneous Compute Engines:")
        for e in self.engines.values():
            ops_preview = ", ".join(e.supported_ops[:4]) + ("..." if len(e.supported_ops) > 4 else "")
            lines.append(f"    - [{e.kind.value.upper()}] id='{e.id}' x{e.count} cores, queue='{e.queue_name}', ops=[{ops_preview}]")
        lines.append(f"  * Hardware Data Movers: {[m.value for m in self.supported_movers]}")
        return "\n".join(lines)

    @classmethod
    def create_zen_homogeneous(cls) -> 'TargetArchitecture':
        """Standard 4-core programmable Zen-NPU target."""
        mem = MemoryHierarchy.create_default()
        target = cls(
            name="Zen_NPU_Homogeneous_4Core",
            memory_hierarchy=mem,
            supported_movers=[DataMoverType.DMA_1D, DataMoverType.DMA_2D_STRIDED],
            clock_frequency_ghz=1.0
        )
        target.add_engine(ComputeEngine(
            id="npu_core_cluster",
            kind=EngineKind.SYSTOLIC_NPU,
            count=4,
            supported_ops=["matmul", "fused_matmul_add_relu", "fused_matmul_add", "fused_flash_attention", "fused_horizontal_qkv_matmul"],
            throughput_cycles_per_elem=0.5,
            queue_name="npu_compute_queue"
        ))
        target.add_engine(ComputeEngine(
            id="scalar_cpu_host",
            kind=EngineKind.SCALAR_CPU,
            count=1,
            supported_ops=["all_fallback"],
            throughput_cycles_per_elem=4.0,
            queue_name="cpu_control_queue"
        ))
        return target

    @classmethod
    def create_zen_heterogeneous_v2(cls) -> 'TargetArchitecture':
        """
        Advanced Heterogeneous AI SoC:
        - 1x RV64 Host Scalar Core (Control & Unaligned fallback)
        - 4x Systolic NPU Cores (16x16 Systolic Matrix Units)
        - 1x Fixed-Function RMSNorm ASIC (16-cycle dedicated pipeline)
        - 1x Fixed-Function Softmax ASIC (32-cycle dedicated exponential tree)
        - Multi-tier memory (HBM -> L2 SRAM -> Scratchpad) with NoC Multicast
        """
        mem = MemoryHierarchy.create_default()
        target = cls(
            name="Zen_Hetero_SoC_V2",
            memory_hierarchy=mem,
            supported_movers=[
                DataMoverType.DMA_1D,
                DataMoverType.DMA_2D_STRIDED,
                DataMoverType.NOC_MULTICAST,
                DataMoverType.GATHER_SCATTER
            ],
            clock_frequency_ghz=1.0
        )
        target.add_engine(ComputeEngine(
            id="systolic_npu_cluster",
            kind=EngineKind.SYSTOLIC_NPU,
            count=4,
            supported_ops=[
                "matmul", "fused_matmul_add_relu", "fused_matmul_add",
                "fused_flash_attention", "fused_horizontal_qkv_matmul",
                "swiglu", "geglu"
            ],
            throughput_cycles_per_elem=0.25,
            local_memory_tier="Local_SRAM",
            queue_name="npu_matrix_queue"
        ))
        target.add_engine(ComputeEngine(
            id="fixed_rmsnorm_asic",
            kind=EngineKind.FIXED_ASIC,
            count=1,
            supported_ops=["rmsnorm", "fused_add_rmsnorm"],
            throughput_cycles_per_elem=0.1,
            local_memory_tier="Local_SRAM",
            queue_name="asic_norm_queue"
        ))
        target.add_engine(ComputeEngine(
            id="fixed_softmax_asic",
            kind=EngineKind.FIXED_ASIC,
            count=1,
            supported_ops=["softmax"],
            throughput_cycles_per_elem=0.2,
            local_memory_tier="Local_SRAM",
            queue_name="asic_softmax_queue"
        ))
        target.add_engine(ComputeEngine(
            id="scalar_cpu_host",
            kind=EngineKind.SCALAR_CPU,
            count=1,
            supported_ops=["all_fallback"],
            throughput_cycles_per_elem=4.0,
            local_memory_tier="L2_Cluster_SRAM",
            queue_name="cpu_control_queue"
        ))
        return target

    @classmethod
    def create_zen_ultra_heterogeneous(cls) -> 'TargetArchitecture':
        """
        Next-Gen Ultra Heterogeneous AI Superchip:
        - Storage: 512GB HBF Flash + 32GB 3D DRAM + 128GB LPDDR5X + 16GB PIM + 2MB L2 + 64KB Scratchpad
        - Engines: 1x RV64 CPU + 8x Systolic NPU + 1x Fixed RMSNorm ASIC + 1x Fixed Softmax ASIC + PIM Engine
        """
        mem = MemoryHierarchy.create_ultra_heterogeneous()
        target = cls(
            name="Zen_Ultra_Hetero_Superchip",
            memory_hierarchy=mem,
            supported_movers=[
                DataMoverType.DMA_1D,
                DataMoverType.DMA_2D_STRIDED,
                DataMoverType.NOC_MULTICAST,
                DataMoverType.GATHER_SCATTER,
                DataMoverType.STREAMING_FIFO,
                DataMoverType.PIM_DIRECT_REDUCE
            ],
            clock_frequency_ghz=1.2
        )
        target.add_engine(ComputeEngine(
            id="systolic_npu_cluster",
            kind=EngineKind.SYSTOLIC_NPU,
            count=8,
            supported_ops=[
                "matmul", "fused_matmul_add_relu", "fused_matmul_add",
                "fused_flash_attention", "fused_horizontal_qkv_matmul",
                "swiglu", "geglu"
            ],
            throughput_cycles_per_elem=0.125,
            local_memory_tier="Local_Scratchpad_SRAM",
            queue_name="npu_matrix_queue"
        ))
        target.add_engine(ComputeEngine(
            id="fixed_rmsnorm_asic",
            kind=EngineKind.FIXED_ASIC,
            count=2,
            supported_ops=["rmsnorm", "fused_add_rmsnorm"],
            throughput_cycles_per_elem=0.05,
            local_memory_tier="Local_Scratchpad_SRAM",
            queue_name="asic_norm_queue"
        ))
        target.add_engine(ComputeEngine(
            id="fixed_softmax_asic",
            kind=EngineKind.FIXED_ASIC,
            count=2,
            supported_ops=["softmax"],
            throughput_cycles_per_elem=0.1,
            local_memory_tier="Local_Scratchpad_SRAM",
            queue_name="asic_softmax_queue"
        ))
        target.add_engine(ComputeEngine(
            id="pim_near_memory_engine",
            kind=EngineKind.PIM_ENGINE,
            count=16,
            supported_ops=["add", "mul", "scale", "reduce_sum"],
            throughput_cycles_per_elem=0.08,
            local_memory_tier="PIM_Near_Memory_Banks",
            queue_name="pim_bank_queue"
        ))
        target.add_engine(ComputeEngine(
            id="scalar_cpu_host",
            kind=EngineKind.SCALAR_CPU,
            count=4,
            supported_ops=["all_fallback"],
            throughput_cycles_per_elem=2.0,
            local_memory_tier="L2_Cluster_SRAM",
            queue_name="cpu_control_queue"
        ))
        return target

    @classmethod
    def create_cloud_npu_64x64(
        cls,
        profile: Optional['CloudNpuProfile'] = None,
    ) -> 'TargetArchitecture':
        """
        Factory for the Cloud AI NPU/DSA Target (64x64 Systolic MAC + 32MB Core SRAM + >=50GB HBM).
        Supports native W4A16 / W4A8 / W8A8 / BF16 / FP16 / FP8 matrix ops and full on-chip
        nonlinear LLM ops (RMSNorm / RoPE / Softmax / SiLU / PagedAttention) with explicit
        2D DMA double buffering and PCIe multi-card expansion.
        """
        cfg = profile or CloudNpuProfile()
        return cfg.to_target_architecture()


@dataclass
class CloudNpuProfile:
    """
    Hardware specification contract for the Cloud NPU/DSA chip (Aether-NPU V1):
      - Matrix Engine : 64x64 MAC Systolic Array (4,096 MACs/cycle/core)
      - Vector Engine : 64-lane SIMD Vector ALU (RMSNorm, RoPE, Softmax, SiLU, DynamicQuant, Attention)
      - On-Chip SRAM  : 32 MB explicit Scratchpad per core (compiler-managed Tiling + DMA double buffering)
      - External HBM  : 64 GB (>= 50 GB) off-chip HBM
      - Precisions    : W4A16, W4A8, W8A8, BF16, FP16, FP8 (E4M3), FP32 accumulators
      - Scale Path    : Phase-1 single-core/single-chip -> Phase-2 multi-core & PCIe multi-card
    """
    name: str = "Aether_Cloud_NPU_64x64_V1"
    mac_rows: int = 64
    mac_cols: int = 64
    sram_bytes_per_core: int = 32 * 1024 * 1024          # 32 MB per core
    hbm_bytes: int = 64 * 1024 * 1024 * 1024             # 64 GB HBM (>= 50 GB)
    num_cores: int = 1
    num_cards: int = 1
    clock_ghz: float = 1.0
    hbm_bw_gbs: float = 1024.0                           # 1.0 TB/s chip-level HBM
    dma_bw_gbs_per_core: float = 256.0                   # 256 GB/s per-core DMA engine
    sram_bw_gbs_per_core: float = 4096.0                 # 4 TB/s on-chip SRAM
    pcie_bw_gbs: float = 32.0                            # PCIe Gen4 x16 unidirectional
    dma_alignment_bytes: int = 64
    dma_startup_cycles: int = 40
    matrix_pipeline_latency_cycles: int = 64             # 64-stage systolic drain latency
    vector_lanes: int = 64
    vector_startup_cycles: int = 16
    num_sync_events: int = 16                            # Hardware scoreboard event IDs
    supported_precisions: Tuple[str, ...] = (
        "bf16", "fp16", "fp8_e4m3", "w8a8", "w4a8", "w4a16", "fp32"
    )

    @property
    def macs_per_cycle(self) -> int:
        return self.mac_rows * self.mac_cols

    @property
    def peak_tflops_fp16(self) -> float:
        """Peak FP16/BF16 TFLOPS per core (2 FLOPs per MAC)."""
        return (2.0 * self.macs_per_cycle * self.clock_ghz) / 1e3

    @property
    def peak_tops_int8(self) -> float:
        """Peak INT8/FP8/W4A8 TOPS per core (2x dense MAC rate vs FP16)."""
        return 2.0 * self.peak_tflops_fp16

    @property
    def dma_bytes_per_cycle(self) -> float:
        """Effective per-core DMA throughput in bytes/cycle."""
        return self.dma_bw_gbs_per_core / max(self.clock_ghz, 1e-6)

    @property
    def hbm_bytes_per_cycle(self) -> float:
        return self.hbm_bw_gbs / max(self.clock_ghz, 1e-6)

    @property
    def pcie_bytes_per_cycle(self) -> float:
        return self.pcie_bw_gbs / max(self.clock_ghz, 1e-6)

    def to_target_architecture(self) -> TargetArchitecture:
        mem = MemoryHierarchy(name=f"{self.name}_MemHierarchy")
        mem.add_tier(MemoryTier(
            name="HBM",
            space=MemorySpace.THREE_D_DRAM,
            capacity_bytes=self.hbm_bytes,
            read_bandwidth_bytes_cycle=self.hbm_bytes_per_cycle,
            write_bandwidth_bytes_cycle=self.hbm_bytes_per_cycle,
            read_latency_cycles=120,
            write_latency_cycles=80,
            is_scratchpad=False,
            alignment_bytes=self.dma_alignment_bytes,
        ))
        mem.add_tier(MemoryTier(
            name="Core_Local_SRAM",
            space=MemorySpace.CORE_LOCAL_SRAM,
            capacity_bytes=self.sram_bytes_per_core,
            read_bandwidth_bytes_cycle=self.sram_bw_gbs_per_core / max(self.clock_ghz, 1e-6),
            write_bandwidth_bytes_cycle=self.sram_bw_gbs_per_core / max(self.clock_ghz, 1e-6),
            read_latency_cycles=2,
            write_latency_cycles=2,
            is_scratchpad=True,
            alignment_bytes=self.dma_alignment_bytes,
        ))

        target = TargetArchitecture(
            name=self.name,
            memory_hierarchy=mem,
            supported_movers=[
                DataMoverType.DMA_1D,
                DataMoverType.DMA_2D_STRIDED,
                DataMoverType.GATHER_SCATTER,
            ],
            clock_frequency_ghz=self.clock_ghz,
        )
        target.add_engine(ComputeEngine(
            id="systolic_matrix_64x64",
            kind=EngineKind.SYSTOLIC_NPU,
            count=self.num_cores,
            supported_ops=[
                "matmul", "gemm", "quant_matmul",
                "fused_matmul_add", "fused_matmul_add_relu",
                "fused_horizontal_qkv_matmul",
            ],
            throughput_cycles_per_elem=1.0 / float(self.macs_per_cycle),
            local_memory_tier="Core_Local_SRAM",
            queue_name="matrix_queue",
        ))
        target.add_engine(ComputeEngine(
            id="vector_llm_unit",
            kind=EngineKind.SIMD_VECTOR,
            count=self.num_cores,
            supported_ops=[
                "rmsnorm", "fused_add_rmsnorm", "rope", "softmax",
                "silu", "gelu", "fused_silu_mul", "fused_gelu_mul",
                "add", "mul", "sub", "relu", "cast", "dynamic_quant",
                "embedding", "paged_kv_append", "fused_rope_paged_kv_append",
                "paged_attention", "attention", "transpose",
            ],
            throughput_cycles_per_elem=1.0 / float(self.vector_lanes),
            local_memory_tier="Core_Local_SRAM",
            queue_name="vector_queue",
        ))
        return target

    def summary(self) -> str:
        return (
            f"{self.name}: {self.num_cores}x({self.mac_rows}x{self.mac_cols} MAC "
            f"@ {self.clock_ghz:.2f}GHz = {self.peak_tflops_fp16:.2f} TFLOPS FP16 / "
            f"{self.peak_tops_int8:.2f} TOPS INT8), "
            f"SRAM={self.sram_bytes_per_core // (1024 * 1024)}MB/core, "
            f"HBM={self.hbm_bytes // (1024 ** 3)}GB @ {self.hbm_bw_gbs:.0f}GB/s, "
            f"DMA={self.dma_bw_gbs_per_core:.0f}GB/s/core, "
            f"PCIe={self.pcie_bw_gbs:.0f}GB/s ({self.num_cards} card(s))"
        )
