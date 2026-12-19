"""Hardware-agnostic Distributed Multi-NPU Frontend (DeviceMesh, Tensor Parallel & Expert Parallel).

参考 Modular MAX 显式多设备 Lane 设计：
  - 每个逻辑卡张量携带清晰的 `#aether.device<"npu", rank>`；
  - 跨卡同步只能通过显式 `aether.collective.{all_reduce, all_gather, all_to_all}` 完成；
  - ValidateDevicesPass 严格放行集合通信边界，同时拦截任意非法的隐式跨卡连边；
  - `AetherTorchInterpreter` 可直接在单机 CPU 上精确模拟 2/4/8 卡 TP & EP 执行并与单卡 Golden 对拍！
"""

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
    """Megatron-LM 风格列并行 Linear：将权重 [in, out] 按列均分到 W 张卡 [in, out/W]，无集合通信。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_prefix: str,
        mesh: DeviceMesh,
        dtype: DType = DType.f32,
    ):
        if out_features % mesh.world_size != 0:
            raise ValueError(f"out_features={out_features} not divisible by world_size={mesh.world_size}")
        self.mesh = mesh
        self.local_out = out_features // mesh.world_size
        self.weights = [
            Weight(f"{weight_prefix}.tp{r}", dtype, (in_features, self.local_out), device=dev)
            for r, dev in enumerate(mesh.devices)
        ]

    def forward(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        return [ops.matmul(x, ops.constant_external(w)) for x, w in zip(xs, self.weights)]

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        return self.forward(xs)


class RowParallelLinear:
    """Megatron-LM 风格行并行 Linear：将权重 [in, out] 按行均分到 W 张卡 [in/W, out]，末尾执行一次 AllReduce(sum)。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_prefix: str,
        mesh: DeviceMesh,
        dtype: DType = DType.f32,
    ):
        if in_features % mesh.world_size != 0:
            raise ValueError(f"in_features={in_features} not divisible by world_size={mesh.world_size}")
        self.mesh = mesh
        self.local_in = in_features // mesh.world_size
        self.weights = [
            Weight(f"{weight_prefix}.tp{r}", dtype, (self.local_in, out_features), device=dev)
            for r, dev in enumerate(mesh.devices)
        ]

    def forward(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        partials = [ops.matmul(x, ops.constant_external(w)) for x, w in zip(xs, self.weights)]
        return ops.all_reduce(partials, reduce_op="sum")

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        return self.forward(xs)


class TensorParallelSwiGLUMLP:
    """多卡张量并行 SwiGLU FFN（ColumnParallel gate/up -> 本地 silu*up -> RowParallel down + 1 次 AllReduce）。"""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str,
        mesh: DeviceMesh,
        dtype: DType = DType.f32,
    ):
        self.gate_proj = ColumnParallelLinear(hidden_size, intermediate_size, f"{prefix}.gate_proj.weight", mesh, dtype)
        self.up_proj = ColumnParallelLinear(hidden_size, intermediate_size, f"{prefix}.up_proj.weight", mesh, dtype)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, f"{prefix}.down_proj.weight", mesh, dtype)

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        gs = self.gate_proj(xs)
        us = self.up_proj(xs)
        acts = [ops.silu(g) * u for g, u in zip(gs, us)]
        return self.down_proj(acts)


def shard_tp_mlp_weights(
    single_weights: Mapping[str, Any],
    prefix: str,
    world_size: int,
) -> dict[str, Any]:
    """将单卡 [in, out] SwiGLU 权重自动切分为 world_size 份列/行并行权重。"""
    sharded: dict[str, Any] = {}
    for name, axis in (
        (f"{prefix}.gate_proj.weight", 1),
        (f"{prefix}.up_proj.weight", 1),
        (f"{prefix}.down_proj.weight", 0),
    ):
        w = single_weights[name]
        chunks = w.chunk(world_size, dim=axis)
        for r, c in enumerate(chunks):
            sharded[f"{name}.tp{r}"] = c.contiguous()
    return sharded


def _register_ep_moe_custom() -> None:
    from aether.interpreter.torch_backend import register_torch_custom_ref

    @register_torch_custom_ref("aether.granite_moe_ep_local_swiglu")
    def _ep_local_handler(
        hidden: Any,
        router_logits: Any,
        local_in_w: Any,
        local_out_w: Any,
        *,
        top_k: int,
        expert_start: int,
    ) -> list[Any]:
        """仅计算落在当前卡 [expert_start, expert_start + local_E) 范围内的活跃专家贡献。"""
        import torch
        import torch.nn.functional as F

        orig_shape = hidden.shape
        hidden_size = orig_shape[-1]
        flat_x = hidden.reshape(-1, hidden_size)
        flat_logits = router_logits.reshape(-1, router_logits.shape[-1])

        top_logits, top_indices = torch.topk(flat_logits, k=top_k, dim=-1)
        top_gates = F.softmax(top_logits.float(), dim=-1).to(flat_x.dtype)

        out = torch.zeros_like(flat_x)
        local_num = local_in_w.shape[0]
        for local_e in range(local_num):
            global_e = expert_start + local_e
            token_idx, slot_idx = torch.where(top_indices == global_e)
            if token_idx.numel() == 0:
                continue
            x_e = flat_x[token_idx]
            proj = F.linear(x_e, local_in_w[local_e])
            gate, up = proj.chunk(2, dim=-1)
            y_e = F.linear(F.silu(gate) * up, local_out_w[local_e])
            w_e = top_gates[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, y_e * w_e)
        return [out.reshape(orig_shape)]


_register_ep_moe_custom()


class ExpertParallelGraniteMoE:
    """多卡专家并行（EP）Granite 32-Expert MoE：每张 NPU 仅驻留 E/W 个专家，通过一次 AllReduce(sum) 精确汇总。"""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        prefix: str,
        mesh: DeviceMesh,
        dtype: DType = DType.f32,
    ):
        if num_experts % mesh.world_size != 0:
            raise ValueError("num_experts must be divisible by world_size")
        self.mesh = mesh
        self.top_k = top_k
        self.local_experts = num_experts // mesh.world_size
        self.routers = [
            Weight(f"{prefix}.router.layer.weight.ep{r}", dtype, (hidden_size, num_experts), device=dev)
            for r, dev in enumerate(mesh.devices)
        ]
        self.in_ws = [
            Weight(
                f"{prefix}.input_linear.weight.ep{r}",
                dtype,
                (self.local_experts, 2 * intermediate_size, hidden_size),
                device=dev,
            )
            for r, dev in enumerate(mesh.devices)
        ]
        self.out_ws = [
            Weight(
                f"{prefix}.output_linear.weight.ep{r}",
                dtype,
                (self.local_experts, hidden_size, intermediate_size),
                device=dev,
            )
            for r, dev in enumerate(mesh.devices)
        ]

    def __call__(self, xs: Sequence[TensorValue]) -> list[TensorValue]:
        partials: list[TensorValue] = []
        for r, x in enumerate(xs):
            router_logits = ops.matmul(x, ops.constant_external(self.routers[r]))
            in_w = ops.constant_external(self.in_ws[r])
            out_w = ops.constant_external(self.out_ws[r])
            part = ops.custom(
                "aether.granite_moe_ep_local_swiglu",
                values=[x, router_logits, in_w, out_w],
                out_types=[x.type],
                parameters={"top_k": self.top_k, "expert_start": r * self.local_experts},
            )[0]
            partials.append(part)
        return ops.all_reduce(partials, reduce_op="sum")


def shard_ep_granite_moe_weights(
    single_weights: Mapping[str, Any],
    prefix: str,
    world_size: int,
) -> dict[str, Any]:
    """将单卡 32 专家权重沿专家维 0 切分为 world_size 份（router 权重复制）。"""
    sharded: dict[str, Any] = {}
    rw = single_weights[f"{prefix}.router.layer.weight"]
    in_chunks = single_weights[f"{prefix}.input_linear.weight"].chunk(world_size, dim=0)
    out_chunks = single_weights[f"{prefix}.output_linear.weight"].chunk(world_size, dim=0)
    for r in range(world_size):
        sharded[f"{prefix}.router.layer.weight.ep{r}"] = rw
        sharded[f"{prefix}.input_linear.weight.ep{r}"] = in_chunks[r].contiguous()
        sharded[f"{prefix}.output_linear.weight.ep{r}"] = out_chunks[r].contiguous()
    return sharded
