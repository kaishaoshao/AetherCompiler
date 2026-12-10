"""Chapter 10 实战：2 卡张量并行 (TP) SwiGLU、2 卡专家并行 (EP) 32-Expert MoE & L3 水平 GEMM 融合。"""

from __future__ import annotations

import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

from aether.distributed import (
    DeviceMesh,
    ExpertParallelGraniteMoE,
    TensorParallelSwiGLUMLP,
    shard_ep_granite_moe_weights,
    shard_tp_mlp_weights,
)
from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, lower_ir_to_native_mlir, ops
from aether.interpreter import AetherTorchInterpreter, torch_compare
from aether.models.granite_moe.custom_ops import granite_moe_topk_swiglu_reference


def run_tp_swiglu_demo() -> tuple[float, int]:
    mesh = DeviceMesh.NPU(2)
    h, inter = 64, 128
    tp_mlp = TensorParallelSwiGLUMLP(h, inter, "mlp", mesh)

    with Graph("tp2_swiglu", [
        TensorType(DType.f32, ["batch", "seq", h], device=mesh.devices[0]),
        TensorType(DType.f32, ["batch", "seq", h], device=mesh.devices[1]),
    ]) as g:
        outs = tp_mlp(list(g.inputs))  # type: ignore[arg-type]
        g.output(*outs)
    ir = g.build_ir(run_pipeline=True)

    # 经由原生 C++ MLIR-19 编译、ValidateDevices 放行集体通信、无损 .aetherbc 往返校验！
    nat = lower_ir_to_native_mlir(ir, run_pipeline=True, verify_roundtrip=True)
    assert "aether.collective.all_reduce" in nat.mlir_text
    assert '#aether.device<"npu", 0>' in nat.mlir_text or '<"npu", 0>' in nat.mlir_text
    assert '#aether.device<"npu", 1>' in nat.mlir_text or '<"npu", 1>' in nat.mlir_text

    # 切分单卡权重 -> 2 卡并在多卡模拟解释器上与单卡 Golden 精确对拍
    torch.manual_seed(0)
    single_w = {
        "mlp.gate_proj.weight": torch.randn(h, inter) * 0.1,
        "mlp.up_proj.weight": torch.randn(h, inter) * 0.1,
        "mlp.down_proj.weight": torch.randn(inter, h) * 0.1,
    }
    sharded_w = shard_tp_mlp_weights(single_w, "mlp", world_size=2)

    x = torch.randn(2, 5, h)
    interp = AetherTorchInterpreter(ir, sharded_w)
    y0, y1 = interp.execute(x, x)

    golden = (F.silu(x @ single_w["mlp.gate_proj.weight"]) * (x @ single_w["mlp.up_proj.weight"])) @ single_w["mlp.down_proj.weight"]
    cos0, diff0 = torch_compare(y0, golden)
    cos1, diff1 = torch_compare(y1, golden)
    print(f"[TP-2 NPU SwiGLU] .aetherbc={len(nat.bytecode)}B | NPU0 CosSim={cos0:.6f} Diff={diff0:.2e} | NPU1 CosSim={cos1:.6f} Diff={diff1:.2e}")
    assert cos0 > 0.999999 and diff0 < 1e-5
    assert cos1 > 0.999999 and diff1 < 1e-5
    return cos0, len(nat.bytecode)


def run_ep_granite_moe_demo() -> tuple[float, int]:
    mesh = DeviceMesh.NPU(2)
    h, inter, num_experts, top_k = 64, 32, 32, 8
    ep_moe = ExpertParallelGraniteMoE(h, inter, num_experts, top_k, "moe", mesh)

    with Graph("ep2_granite_32_experts", [
        TensorType(DType.f32, ["batch", "seq", h], device=mesh.devices[0]),
        TensorType(DType.f32, ["batch", "seq", h], device=mesh.devices[1]),
    ]) as g:
        outs = ep_moe(list(g.inputs))  # type: ignore[arg-type]
        g.output(*outs)
    ir = g.build_ir(run_pipeline=True)

    nat = lower_ir_to_native_mlir(ir, run_pipeline=True, verify_roundtrip=True)
    assert "aether.collective.all_reduce" in nat.mlir_text

    torch.manual_seed(7)
    single_w = {
        "moe.router.layer.weight": torch.randn(h, num_experts) * 0.2,
        "moe.input_linear.weight": torch.randn(num_experts, 2 * inter, h) * 0.1,
        "moe.output_linear.weight": torch.randn(num_experts, h, inter) * 0.1,
    }
    sharded_w = shard_ep_granite_moe_weights(single_w, "moe", world_size=2)

    x = torch.randn(2, 4, h)
    interp = AetherTorchInterpreter(ir, sharded_w)
    y0, y1 = interp.execute(x, x)

    golden = granite_moe_topk_swiglu_reference(
        x,
        x @ single_w["moe.router.layer.weight"],
        single_w["moe.input_linear.weight"],
        single_w["moe.output_linear.weight"],
        top_k=top_k,
    )
    cos0, diff0 = torch_compare(y0, golden)
    print(f"[EP-2 NPU 32-Expert MoE] .aetherbc={len(nat.bytecode)}B | CosSim={cos0:.6f} Diff={diff0:.2e}")
    assert cos0 > 0.999999 and diff0 < 1e-5
    assert torch.allclose(y0, y1)
    return cos0, len(nat.bytecode)


def run_l3_horizontal_fusion_demo() -> str:
    dev = DeviceRef.NPU(0)
    with Graph("swiglu_before_fusion", [TensorType(DType.f32, ["batch", "seq", 64], device=dev)]) as g:
        x = g.inputs[0]
        wg = ops.constant_external(Weight("mlp.gate_proj.weight", DType.f32, (64, 128), device=dev))
        wu = ops.constant_external(Weight("mlp.up_proj.weight", DType.f32, (64, 128), device=dev))
        y = ops.silu(ops.matmul(x, wg)) * ops.matmul(x, wu)  # type: ignore[arg-type]
        g.output(y)
    ir = g.build_ir(run_pipeline=True)

    # 通过原生 C++ --aether-opt-pipeline 自动执行水平 GEMM 融合！
    opt_nat = lower_ir_to_native_mlir(ir, run_pipeline=True, opt_pipeline=True, verify_roundtrip=True)
    assert "fused::mlp.gate_proj.weight|mlp.up_proj.weight" in opt_nat.mlir_text
    assert opt_nat.mlir_text.count("aether.matmul") == 1
    assert opt_nat.mlir_text.count("aether.slice") == 2
    print(f"[L3 Horizontal GEMM Fusion] 2 matmuls -> 1 fused GEMM + 2 slices, .aetherbc={len(opt_nat.bytecode)}B")
    return opt_nat.mlir_text


if __name__ == "__main__":
    run_tp_swiglu_demo()
    run_ep_granite_moe_demo()
    run_l3_horizontal_fusion_demo()
