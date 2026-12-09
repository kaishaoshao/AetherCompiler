"""Layer 6 Importer: PyTorch `torch.export` (Core ATen FX) -> `aether_r` -> `aether`."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.nn import CompiledModel


def _torch_dtype_to_aether(tdtype: Any) -> DType:
    import torch

    mapping = {
        torch.float32: DType.f32,
        torch.float16: DType.f16,
        torch.bfloat16: DType.bf16,
        torch.int64: DType.i64,
        torch.int32: DType.i32,
        torch.int8: DType.i8,
        torch.bool: DType.bool,
    }
    if tdtype not in mapping:
        raise TypeError(f"Unsupported torch dtype for Aether import: {tdtype}")
    return mapping[tdtype]


def _fx_shape_to_dims(shape: Sequence[Any]) -> list[int | str]:
    dims: list[int | str] = []
    for s in shape:
        if isinstance(s, int):
            dims.append(s)
        else:
            # PyTorch SymInt（来自 torch.export.Dim）直接保留其符号名映射为 aether_sh.sym！
            dims.append(str(s))
    return dims


def from_torch_export(
    module: Any,
    example_args: tuple[Any, ...],
    *,
    dynamic_shapes: Any = None,
    name: str | None = None,
    device: DeviceRef | None = None,
) -> tuple[CompiledModel, dict[str, Any]]:
    """通过 torch.export 将任意 PyTorch nn.Module 统一下降到 Layer 1 `aether` IR。

    Returns:
        (compiled_model, weights_dict):
        - compiled_model: 经过完整 FrontendPipeline 验证的 Layer 1 CompiledModel；
        - weights_dict: 与 IR 中 aether.constant.external 精确绑定的外部权重字典。
    """
    import torch

    dev = device or DeviceRef.NPU(0)
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    graph_sig = ep.graph_signature
    state_dict = ep.state_dict

    param_and_buf_inputs: dict[str, str] = {}
    param_and_buf_inputs.update(graph_sig.inputs_to_parameters)
    param_and_buf_inputs.update(graph_sig.inputs_to_buffers)

    # 1. 识别真实用户输入 Placeholder（排除已提升为外部权重的参数与 Buffer）
    user_input_nodes = []
    input_types: list[TensorType] = []
    for node in ep.graph.nodes:
        if node.op != "placeholder":
            continue
        if node.name in param_and_buf_inputs:
            continue
        val_meta = node.meta["val"]
        user_input_nodes.append(node)
        input_types.append(
            TensorType(
                _torch_dtype_to_aether(val_meta.dtype),
                _fx_shape_to_dims(val_meta.shape),
                device=dev,
            )
        )

    weights: dict[str, Any] = {}
    graph_name = name or module.__class__.__name__.lower()

    with Graph(graph_name, input_types) as g:
        env: dict[Any, Any] = {}
        user_in_iter = iter(g.inputs)

        for node in ep.graph.nodes:
            if node.op == "placeholder":
                if node.name in param_and_buf_inputs:
                    wname = param_and_buf_inputs[node.name]
                    wt = state_dict[wname].detach()
                    weights[wname] = wt
                    env[node] = ops.constant_external(
                        Weight(wname, _torch_dtype_to_aether(wt.dtype), tuple(wt.shape), device=dev)
                    )
                else:
                    env[node] = next(user_in_iter)
                continue

            if node.op == "output":
                outs = node.args[0]
                if not isinstance(outs, (tuple, list)):
                    outs = (outs,)
                g.output(*(env[o] for o in outs))
                continue

            if node.op != "call_function":
                raise NotImplementedError(f"Unsupported FX node op: {node.op}")

            target_name = str(node.target)
            a = node.args

            if target_name in ("aten.linear.default",):
                # PyTorch aten.linear(x, weight[out, in], bias=None) -> matmul(x, transpose(weight)) + bias
                x = env[a[0]]
                w = env[a[1]]
                wt = ops.transpose(w, [1, 0])
                y = ops.matmul(x, wt)
                if len(a) > 2 and a[2] is not None:
                    y = ops.add(y, env[a[2]])
                env[node] = y
            elif target_name in ("aten.mm.default", "aten.bmm.default", "aten.matmul.default"):
                env[node] = ops.matmul(env[a[0]], env[a[1]])
            elif target_name in ("aten.add.Tensor",):
                env[node] = ops.add(env[a[0]], env[a[1]])
            elif target_name in ("aten.mul.Tensor",):
                env[node] = ops.mul(env[a[0]], env[a[1]])
            elif target_name in ("aten.silu.default",):
                env[node] = ops.silu(env[a[0]])
            elif target_name in ("aten.reshape.default", "aten.view.default"):
                dims = [int(d) if isinstance(d, int) else str(d) for d in a[1]]
                env[node] = ops.reshape(env[a[0]], dims)
            elif target_name in ("aten.permute.default",):
                env[node] = ops.transpose(env[a[0]], list(a[1]))
            elif target_name in ("aten.transpose.int",):
                x = env[a[0]]
                rank = x.type.rank
                d0 = a[1] + rank if a[1] < 0 else a[1]
                d1 = a[2] + rank if a[2] < 0 else a[2]
                perm = list(range(rank))
                perm[d0], perm[d1] = perm[d1], perm[d0]
                env[node] = ops.transpose(x, perm)
            elif target_name in ("aten._softmax.default", "aten.softmax.int"):
                env[node] = ops.softmax(env[a[0]], axis=int(a[1]))
            elif target_name in ("aten.embedding.default",):
                # aten.embedding(weight, indices) -> Aether ops.embedding(indices, weight)
                env[node] = ops.embedding(env[a[1]], env[a[0]])
            else:
                raise NotImplementedError(
                    f"ATen op '{target_name}' is not yet lowered by Aether torch_export importer"
                )

    compiled = CompiledModel(g.build_ir(run_pipeline=True))
    return compiled, weights
