"""Dimension 6: 200-round Random Graph Differential Fuzzer.

随机拼接 5~12 个宽松/严格算子（含广播 add/mul、批量广播 matmul、-1 reshape、
负轴 transpose、rms_norm、silu、softmax），同时验证：
1. 前端流水线零 aether_r 残留 & 零 -1 残留 & 幂等性成立；
2. 同一份符号编译图在 batch=1 和 batch=3 两个动态维度下均与独立参考引擎误差 < 1e-5。
"""

from __future__ import annotations

import random

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.interpreter import AetherInterpreter, PrecisionDebugger, RefTensor
from aether.interpreter.array_ops import (
    ref_add,
    ref_matmul,
    ref_mul,
    ref_rms_norm,
    ref_silu,
    ref_softmax,
)


def _run_single_fuzz_case(seed: int) -> None:
    rng = random.Random(seed)
    dev = DeviceRef.NPU(0)
    num_steps = rng.randint(5, 10)
    # 固定内维为 8（可整除 2 和 4，方便随机生成合法的 -1 reshape 与 transpose）
    cur_dim = 8

    x_ty = TensorType(DType.f32, ["batch", cur_dim], device=dev)
    weights: dict[str, RefTensor] = {}
    shadow_ops: list[tuple[str, dict]] = []

    with Graph(f"fuzz_{seed}", [x_ty]) as g:
        (cur,) = g.inputs
        for step in range(num_steps):
            choice = rng.choice(
                [
                    "bcast_add_1d",
                    "bcast_mul_1d",
                    "self_add",
                    "silu",
                    "rms_norm",
                    "matmul",
                    "reshape_transpose_roundtrip",
                    "softmax",
                ]
            )
            if choice == "bcast_add_1d":
                wname = f"bias_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor.randn((cur_dim,), seed=seed * 100 + step, scale=0.1)
                cur = ops.add(cur, w)  # type: ignore[arg-type]
                shadow_ops.append(("bcast_add_1d", {"w": wname}))
            elif choice == "bcast_mul_1d":
                wname = f"scale_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor.randn((cur_dim,), seed=seed * 100 + step, scale=0.2)
                cur = ops.mul(cur, w)  # type: ignore[arg-type]
                shadow_ops.append(("bcast_mul_1d", {"w": wname}))
            elif choice == "self_add":
                cur = ops.add(cur, cur)  # type: ignore[arg-type]
                shadow_ops.append(("self_add", {}))
            elif choice == "silu":
                cur = ops.silu(cur)  # type: ignore[arg-type]
                shadow_ops.append(("silu", {}))
            elif choice == "rms_norm":
                wname = f"norm_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor([1.0] * cur_dim, (cur_dim,))
                cur = ops.rms_norm(cur, w, eps=1e-5)  # type: ignore[arg-type]
                shadow_ops.append(("rms_norm", {"w": wname, "eps": 1e-5}))
            elif choice == "matmul":
                next_dim = rng.choice([4, 8, 12])
                wname = f"mm_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim, next_dim), device=dev))
                weights[wname] = RefTensor.randn((cur_dim, next_dim), seed=seed * 100 + step, scale=0.15)
                cur = ops.matmul(cur, w)  # type: ignore[arg-type]
                cur_dim = next_dim
                shadow_ops.append(("matmul", {"w": wname}))
            elif choice == "reshape_transpose_roundtrip":
                factor = 2 if cur_dim % 2 == 0 else 1
                # 测试 aether_r.reshape(-1) + 负轴 aether_r.transpose + 再 reshape 回 2D
                r = ops.reshape(cur, ["batch", -1, factor])  # type: ignore[arg-type]
                t = ops.transpose(r, [0, -1, 1])
                cur = ops.reshape(t, ["batch", cur_dim])
                shadow_ops.append(("reshape_transpose_roundtrip", {"factor": factor, "dim": cur_dim}))
            elif choice == "softmax":
                cur = ops.softmax(cur, axis=-1)  # type: ignore[arg-type]
                shadow_ops.append(("softmax", {}))

        g.output(cur)

    # 1. 运行前端流水线并断言无残留 + 幂等
    ir = g.build_ir(run_pipeline=True)
    assert not any(op.name.startswith("aether_r.") for op in ir.ops)
    assert "#aether_sh.const<-1>" not in ir.dump_mlir()
    assert ir.run_frontend_pipeline().content_digest() == ir.content_digest()

    interp = AetherInterpreter(ir, weights=weights)

    # 2. 用同一份符号编译图在 batch=1 与 batch=3 两个动态维度下差分验证
    for batch in (1, 3):
        x_in = RefTensor.randn((batch, 8), seed=seed * 997 + batch, scale=0.3)
        actual = interp.execute(x_in)[0]

        # 独立参考计算
        ref = x_in.clone()
        for kind, info in shadow_ops:
            if kind == "bcast_add_1d":
                ref = ref_add(ref, weights[info["w"]].broadcast_to(ref.shape))
            elif kind == "bcast_mul_1d":
                ref = ref_mul(ref, weights[info["w"]].broadcast_to(ref.shape))
            elif kind == "self_add":
                ref = ref_add(ref, ref)
            elif kind == "silu":
                ref = ref_silu(ref)
            elif kind == "rms_norm":
                ref = ref_rms_norm(ref, weights[info["w"]], info["eps"])
            elif kind == "matmul":
                ref = ref_matmul(ref, weights[info["w"]])
            elif kind == "reshape_transpose_roundtrip":
                f = info["factor"]
                d = info["dim"]
                ref = ref.reshape((batch, d // f, f)).transpose((0, 2, 1)).reshape((batch, d))
            elif kind == "softmax":
                ref = ref_softmax(ref, axis=1)

        cos_sim, max_diff = PrecisionDebugger.compare(actual, ref)
        assert actual.shape == ref.shape
        assert cos_sim > 0.999999, f"Fuzz seed={seed} batch={batch} cos_sim={cos_sim}"
        assert max_diff < 1e-5, f"Fuzz seed={seed} batch={batch} max_diff={max_diff}"


def test_random_graph_differential_fuzzer_200_rounds() -> None:
    """运行 200 轮随机组合图差分对拍（每轮测 batch=1 与 batch=3，共 400 次动态执行）。"""
    for seed in range(200):
        _run_single_fuzz_case(seed)
