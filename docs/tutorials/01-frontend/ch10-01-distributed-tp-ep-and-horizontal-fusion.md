# 第 10 章 · 小节 01：分布式多卡切分（TP / EP）与 L3 水平 GEMM 融合优化

> **状态标记**：`[已验证]`（已实测通过 C++ MLIR-19 `CTest 15/15` + 2 卡 TP SwiGLU `CosSim=1.000000 (Diff=5.36e-07)` + 2 卡 EP 32 专家 MoE `CosSim=1.000000 (Diff=3.73e-08)` + L3 3D 水平 GEMM 融合 `.aetherbc`）
> **本节源码文件**：
> - `src/frontend/include/aether/Dialect/Aether/AetherOps.td`（`aether.collective.{all_reduce, all_gather, all_to_all}`）
> - `src/frontend/lib/Transforms/ValidateDevices.cpp`（放行显式集合通信跨卡边界）
> - `src/frontend/lib/Transforms/FrontendOptPasses.cpp`（`FoldExternalWeightTranspose` + `FuseHorizontalMatmul`）
> - `src/frontend/python/aether/distributed/sharding.py`（`DeviceMesh` / `TensorParallelSwiGLUMLP` / `ExpertParallelGraniteMoE`）
> - `benchmarks/examples/frontend/run_distributed_tp_ep_and_fusion.py`

---

## 本节学习目标

1. **Modular MAX 风格显式多卡集合通信契约**：
   - 不做隐式黑盒 SPMD，而是每张逻辑卡保留各自的 `#aether.device<"npu", rank>`，所有跨卡交互必须显式通过 `aether.collective.{all_reduce, all_gather, all_to_all}` 表达；
   - `ValidateDevicesPass` 继续拦截一切非法跨卡直连，只放行 `aether.transfer` 与 `aether.collective.*`；
   - 无需物理多卡即可在单机 CPU 解释器上精确模拟 2/4/8 卡张量并行（TP）与专家并行（EP），并与单卡 Golden 做数值零误差对拍！
2. **L3 硬件无关高收益图融合 Pass（`--aether-opt-pipeline`）**：
   - `FoldExternalWeightTransposePass`：把 ONNX `Gemm(transB=1)` 中的静态权重转置在编译期折进外部权重契约，消除运行时转置；
   - `FuseHorizontalMatmulPass`：把共享同一输入 `x` 的 `gate_proj + up_proj`（或 `q/k/v_proj`）合并为单次大 GEMM + 零拷贝 `aether.slice`。

---

## 工程避坑实录（两个真实 MLIR-19 深坑！）

1. **大坑一：`OpBuilder` 插入点失效导致 Segfault！**
   - 在 `FuseHorizontalMatmulPass` 中，若把 `OpBuilder b(matmuls.front())` 锚定在第一个待融合的 `matmul` 上，紧接着在循环中 `matmuls[0].erase()`，会立刻让 `b` 的内部 `Block::iterator` 变成悬垂指针，下一轮 `b.create<SliceOp>` 直接段错误崩溃！
   - **解法**：先在 `matmuls.front()` 前创建 `fusedMM`，随后立刻调用 **`b.setInsertionPointAfter(fusedMM.getDefiningOp())`**，并在所有 `SliceOp` 建完后再统一擦除旧 `matmuls`。
2. **大坑二：3D Transformer 的 2D 权重外包了一层 `aether.broadcast_to`！**
   - 真实 LLM 激活是 3D `[batch, seq, H]`，权重是 2D `[H, N]`，经 `LegalizeRelaxedOps` 后 `matmul` 的右操作数实际是 `aether.broadcast_to(aether.constant.external)`！
   - **解法**：编写 `unwrapExternalWeight(Value v)` 穿透可选 `BroadcastToOp`，并在构造融合权重 `[K, sum(N_i)]` 后按需自动补齐单次 `aether.broadcast_to`——让融合 Pass 在真实 3D Transformer 上 100% 生效！

---

## Step 1：分布式多卡切分核心模块（`src/frontend/python/aether/distributed/sharding.py`）

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops


@dataclass(frozen=True)
class DeviceMesh:
    """硬件无关多卡逻辑拓扑网格。"""
    devices: tuple[DeviceRef, ...]

    @classmethod
    def NPU(cls, world_size: int) -> DeviceMesh:
        if world_size < 2:
            raise ValueError("DeviceMesh requires world_size >= 2")
        return cls(tuple(DeviceRef.NPU(i) for i in range(world_size)))

    @property
    def world_size(self) -> int:
        return len(self.devices)


class ColumnParallelLinear:
    """Megatron-LM 列并行 Linear：权重 [in, out] 按列切分到 W 张卡 [in, out/W]，零通信。"""

    def __init__(self, in_features: int, out_features: int, weight_prefix: str, mesh: DeviceMesh, dtype: DType = DType.f32):
        if out_features % mesh.world_size != 0:
            raise ValueError(f"out_features={out_features} not divisible by world_size={mesh.world_size}")
        self.local_out = out_features // mesh.world_size
        self.weights = [
            Weight(f"{weight_prefix}.tp{r}", dtype, (in_features, self.local_out), device=dev)
            for r, dev in enumerate(mesh.devices)
        ]

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        return [ops.matmul(x, ops.constant_external(w)) for x, w in zip(xs, self.weights)]


class RowParallelLinear:
    """Megatron-LM 行并行 Linear：权重 [in, out] 按行切分到 W 张卡 [in/W, out]，末尾执行 1 次 AllReduce(sum)。"""

    def __init__(self, in_features: int, out_features: int, weight_prefix: str, mesh: DeviceMesh, dtype: DType = DType.f32):
        if in_features % mesh.world_size != 0:
            raise ValueError(f"in_features={in_features} not divisible by world_size={mesh.world_size}")
        self.local_in = in_features // mesh.world_size
        self.weights = [
            Weight(f"{weight_prefix}.tp{r}", dtype, (self.local_in, out_features), device=dev)
            for r, dev in enumerate(mesh.devices)
        ]

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        partials = [ops.matmul(x, ops.constant_external(w)) for x, w in zip(xs, self.weights)]
        return ops.all_reduce(partials, reduce_op="sum")


class TensorParallelSwiGLUMLP:
    """多卡 TP SwiGLU：仅在 down_proj 出口触发一次 AllReduce！"""

    def __init__(self, hidden_size: int, intermediate_size: int, prefix: str, mesh: DeviceMesh, dtype: DType = DType.f32):
        self.gate_proj = ColumnParallelLinear(hidden_size, intermediate_size, f"{prefix}.gate_proj.weight", mesh, dtype)
        self.up_proj = ColumnParallelLinear(hidden_size, intermediate_size, f"{prefix}.up_proj.weight", mesh, dtype)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, f"{prefix}.down_proj.weight", mesh, dtype)

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        gs = self.gate_proj(xs)
        us = self.up_proj(xs)
        return self.down_proj([ops.silu(g) * u for g, u in zip(gs, us)])
```

---

## Step 2：运行实测验证

```bash
# 1. C++ FileCheck 验证 AllReduce、权重转置折叠与水平 GEMM 融合
ctest --test-dir build -R "collective_all_reduce|opt_fold_weight|opt_fuse_horizontal" --output-on-failure

# 2. 运行 2 卡 TP + 2 卡 EP 32-Expert MoE + L3 水平融合端到端对拍
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  .venv/bin/python3 -B benchmarks/examples/frontend/ch10-distributed-and-fusion/run_distributed_tp_ep_and_fusion.py
```

实测输出：
```text
[TP-2 NPU SwiGLU] .aetherbc=1402B | NPU0 CosSim=1.000000 Diff=5.36e-07 | NPU1 CosSim=1.000000 Diff=5.36e-07
[EP-2 NPU 32-Expert MoE] .aetherbc=2098B | CosSim=1.000000 Diff=3.73e-08
[L3 Horizontal GEMM Fusion] 2 matmuls -> 1 fused GEMM + 2 slices, .aetherbc=1088B
```
