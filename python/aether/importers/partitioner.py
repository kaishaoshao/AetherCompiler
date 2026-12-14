"""Commercial Black-Box Importer Automatic Graph Partitioning & CPU Fallback (`HybridPartitionedModel`).

当外部客户的 PyTorch (`torch.export`) 或 ONNX 模型包含前端暂未下沉的少数控制/稀疏/后处理算子
（例如 `aten.topk`、`aten.argsort`、`ONNX TopK`、`ONNX ArgMax`）时，不再整图报错退出，而是：
  1. 自动按拓扑序将整图切分为多个**极大连续 Aether 子图**与**宿主 CPU Fallback 节点**；
  2. 每个 Aether 子图独立编译并通过原生 C++ MLIR-19 产出 `.aetherbc` 二进制契约；
  3. 产出 `HybridPartitionedModel`，支持一键端到端混合执行（Compiled `.aetherbc` Subgraph <-> Host CPU Fallback）
     并输出 `PartitionReport`（卸载率 `offload_ratio`、子图数量、Fallback 算子清单与字节码总大小）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.graph.native_bridge import try_load_native_core
from aether.importers.onnx_importer import SUPPORTED_ONNX_OPS, _load_onnx_proto, from_onnx
from aether.importers.torch_export import (
    SUPPORTED_ATEN_OPS,
    _fx_shape_to_dims,
    _torch_dtype_to_aether,
)
from aether.nn import CompiledModel


@dataclass
class AetherSubgraphStage:
    name: str
    input_keys: list[str]
    output_keys: list[str]
    compiled: CompiledModel
    weights: dict[str, Any]
    bytecode: bytes
    op_count: int


@dataclass
class HostFallbackStage:
    name: str
    op_name: str
    input_keys: list[str]
    output_keys: list[str]
    fn: Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class PartitionReport:
    model_name: str
    total_nodes: int
    aether_nodes: int
    fallback_nodes: int
    aether_subgraphs: int
    offload_ratio: float
    fallback_ops: list[str]
    total_bytecode_bytes: int


class HybridPartitionedModel:
    """混合执行计划：在已编译的 Aether 子图（`.aetherbc`）与宿主 CPU Fallback 节点间无缝接力。"""

    def __init__(
        self,
        name: str,
        input_keys: list[str],
        output_keys: list[str],
        stages: list[AetherSubgraphStage | HostFallbackStage],
        static_env: dict[str, Any] | None = None,
    ):
        self.name = name
        self.input_keys = input_keys
        self.output_keys = output_keys
        self.stages = stages
        self.static_env = dict(static_env) if static_env else {}

    def report(self) -> PartitionReport:
        aether_nodes = sum(s.op_count for s in self.stages if isinstance(s, AetherSubgraphStage))
        fb_stages = [s for s in self.stages if isinstance(s, HostFallbackStage)]
        fb_nodes = len(fb_stages)
        total = aether_nodes + fb_nodes
        return PartitionReport(
            model_name=self.name,
            total_nodes=total,
            aether_nodes=aether_nodes,
            fallback_nodes=fb_nodes,
            aether_subgraphs=sum(1 for s in self.stages if isinstance(s, AetherSubgraphStage)),
            offload_ratio=(aether_nodes / total) if total > 0 else 1.0,
            fallback_ops=[s.op_name for s in fb_stages],
            total_bytecode_bytes=sum(len(s.bytecode) for s in self.stages if isinstance(s, AetherSubgraphStage)),
        )

    def execute(self, *runtime_inputs: Any) -> list[Any]:
        from aether.interpreter.torch_backend import AetherTorchInterpreter

        if len(runtime_inputs) != len(self.input_keys):
            raise ValueError(
                f"HybridPartitionedModel '{self.name}' expects {len(self.input_keys)} inputs, got {len(runtime_inputs)}"
            )
        env: dict[str, Any] = dict(self.static_env)
        for k, v in zip(self.input_keys, runtime_inputs):
            env[k] = v

        for stage in self.stages:
            if isinstance(stage, AetherSubgraphStage):
                ins = [env[k] for k in stage.input_keys]
                outs = AetherTorchInterpreter(stage.compiled.ir, weights=stage.weights).execute(*ins)
                for k, v in zip(stage.output_keys, outs):
                    env[k] = v
            else:
                res = stage.fn(env)
                if len(stage.output_keys) == 1:
                    env[stage.output_keys[0]] = res
                else:
                    for k, v in zip(stage.output_keys, res):
                        env[k] = v

        return [env[k] for k in self.output_keys]


def _lower_single_aten_node(node: Any, env: dict[Any, Any]) -> Any:
    """复用单节点 Core ATen -> Aether IR 降级逻辑（供子图切分编译器逐段调用）。"""
    target_name = str(node.target)
    a = node.args
    kw = node.kwargs

    if target_name == "aten.linear.default":
        x, w = env[a[0]], env[a[1]]
        y = ops.matmul(x, ops.transpose(w, [1, 0]))
        if len(a) > 2 and a[2] is not None:
            y = ops.add(y, env[a[2]])
        return y
    if target_name == "aten.addmm.default":
        return ops.add(ops.matmul(env[a[1]], env[a[2]]), env[a[0]])
    if target_name in ("aten.mm.default", "aten.bmm.default", "aten.matmul.default"):
        return ops.matmul(env[a[0]], env[a[1]])
    if target_name == "aten.add.Tensor":
        return ops.add(env[a[0]], env[a[1]])
    if target_name == "aten.sub.Tensor":
        return ops.sub(env[a[0]], env[a[1]])
    if target_name == "aten.mul.Tensor":
        return ops.mul(env[a[0]], env[a[1]])
    if target_name == "aten.mul.Scalar":
        return ops.scale(env[a[0]], float(a[1]))
    if target_name == "aten.div.Tensor":
        return ops.div(env[a[0]], env[a[1]])
    if target_name == "aten.div.Scalar":
        return ops.scale(env[a[0]], 1.0 / float(a[1]))
    if target_name == "aten.silu.default":
        return ops.silu(env[a[0]])
    if target_name == "aten.relu.default":
        return ops.relu(env[a[0]])
    if target_name == "aten.gelu.default":
        return ops.gelu(env[a[0]], approximate=str(kw.get("approximate", "none")))
    if target_name == "aten.sigmoid.default":
        return ops.sigmoid(env[a[0]])
    if target_name == "aten.tanh.default":
        return ops.tanh(env[a[0]])
    if target_name == "aten.exp.default":
        return ops.exp(env[a[0]])
    if target_name == "aten.sqrt.default":
        return ops.sqrt(env[a[0]])
    if target_name == "aten.neg.default":
        return ops.neg(env[a[0]])
    if target_name in ("aten.layer_norm.default", "aten.native_layer_norm.default"):
        x = env[a[0]]
        w = env[a[2]]
        b = env[a[3]] if len(a) > 3 and a[3] is not None else None
        eps = float(a[4]) if len(a) > 4 else 1e-5
        res = ops.layer_norm(x, w, b, eps=eps)
        return (res,) if target_name == "aten.native_layer_norm.default" else res
    if target_name in ("aten._softmax.default", "aten.softmax.int"):
        return ops.softmax(env[a[0]], axis=int(a[1]))
    if target_name == "aten.mean.dim":
        cur = env[a[0]]
        dims_arg = list(a[1]) if isinstance(a[1], (list, tuple)) else [int(a[1])]
        keepdim = bool(a[2]) if len(a) > 2 else False
        for ax in sorted([int(d) if int(d) >= 0 else int(d) + cur.type.rank for d in dims_arg], reverse=True):
            cur = ops.reduce_mean(cur, axis=ax, keepdims=keepdim)
        return cur
    if target_name == "aten.sum.dim_IntList":
        cur = env[a[0]]
        dims_arg = list(a[1]) if isinstance(a[1], (list, tuple)) else [int(a[1])]
        keepdim = bool(a[2]) if len(a) > 2 else False
        for ax in sorted([int(d) if int(d) >= 0 else int(d) + cur.type.rank for d in dims_arg], reverse=True):
            cur = ops.reduce_sum(cur, axis=ax, keepdims=keepdim)
        return cur
    if target_name in ("aten.reshape.default", "aten.view.default"):
        dims = _fx_shape_to_dims(node.meta["val"].shape)
        return ops.reshape(env[a[0]], dims)
    if target_name == "aten.permute.default":
        return ops.transpose(env[a[0]], [int(p) for p in a[1]])
    if target_name == "aten.transpose.int":
        x = env[a[0]]
        rank = x.type.rank
        d0 = int(a[1]) + rank if int(a[1]) < 0 else int(a[1])
        d1 = int(a[2]) + rank if int(a[2]) < 0 else int(a[2])
        perm = list(range(rank))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        return ops.transpose(x, perm)
    if target_name == "aten.cat.default":
        return ops.concat([env[t] for t in a[0]], axis=int(a[1]) if len(a) > 1 else 0)
    if target_name == "aten.embedding.default":
        return ops.embedding(env[a[1]], env[a[0]])
    raise NotImplementedError(f"ATen op '{target_name}' not supported in Aether subgraph")


def _collect_fx_node_refs(obj: Any, out: list[Any]) -> None:
    import torch.fx as fx

    if isinstance(obj, fx.Node):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            _collect_fx_node_refs(elem, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_fx_node_refs(v, out)


def _replace_fx_refs(obj: Any, runtime_env: dict[str, Any]) -> Any:
    import torch.fx as fx

    if isinstance(obj, fx.Node):
        return runtime_env[obj.name]
    if isinstance(obj, list):
        return [_replace_fx_refs(e, runtime_env) for e in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_fx_refs(e, runtime_env) for e in obj)
    if isinstance(obj, dict):
        return {k: _replace_fx_refs(v, runtime_env) for k, v in obj.items()}
    return obj


def from_torch_export_hybrid(
    module: Any,
    example_args: tuple[Any, ...],
    *,
    dynamic_shapes: Any = None,
    name: str | None = None,
    device: DeviceRef | None = None,
) -> HybridPartitionedModel:
    """自动切分包含未支持算子的 PyTorch `torch.export` 模型为「多段 `.aetherbc` 编译子图 + Host CPU Fallback」。"""
    import torch

    dev = device or DeviceRef.NPU(0)
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    graph_sig = ep.graph_signature
    state_dict = ep.state_dict

    param_and_buf: dict[str, str] = {}
    param_and_buf.update(graph_sig.inputs_to_parameters)
    param_and_buf.update(graph_sig.inputs_to_buffers)

    static_env: dict[str, Any] = {}
    user_input_keys: list[str] = []
    output_keys: list[str] = []
    compute_nodes: list[Any] = []

    for node in ep.graph.nodes:
        if node.op == "placeholder":
            if node.name in param_and_buf:
                static_env[node.name] = state_dict[param_and_buf[node.name]].detach()
            else:
                user_input_keys.append(node.name)
        elif node.op == "output":
            outs = node.args[0]
            if not isinstance(outs, (tuple, list)):
                outs = (outs,)
            output_keys = [o.name for o in outs]
        elif node.op == "call_function":
            tname = str(node.target)
            if tname in ("aten.sym_size.int", "aten.sym_numel.default"):
                continue
            if "val" in node.meta and isinstance(node.meta["val"], (int, torch.SymInt)):
                continue
            compute_nodes.append(node)

    # 1. 按连续可编译性切分出段列表（注意：依赖 fallback 节点的 _operator.getitem 归属 fallback）
    fallback_node_set: set[str] = set()
    segments: list[tuple[str, list[Any]]] = []  # ("aether" | "fallback", [fx.Node, ...])
    for node in compute_nodes:
        tname = str(node.target)
        is_supported = tname in SUPPORTED_ATEN_OPS
        if tname == "_operator.getitem":
            parent_ref = node.args[0]
            is_supported = parent_ref.name not in fallback_node_set
        if not is_supported:
            fallback_node_set.add(node.name)
            segments.append(("fallback", [node]))
        else:
            if segments and segments[-1][0] == "aether":
                segments[-1][1].append(node)
            else:
                segments.append(("aether", [node]))

    # 预先统计每个节点被哪些后续段（或图输出）消费，用于精准确定每段子图的边界输出
    node_to_seg_idx: dict[str, int] = {}
    for seg_i, (_, nodes) in enumerate(segments):
        for n in nodes:
            node_to_seg_idx[n.name] = seg_i

    external_consumers: set[str] = set(output_keys)
    for seg_i, (_, nodes) in enumerate(segments):
        for n in nodes:
            refs: list[Any] = []
            _collect_fx_node_refs(n.args, refs)
            _collect_fx_node_refs(n.kwargs, refs)
            for r in refs:
                if node_to_seg_idx.get(r.name, -1) != seg_i:
                    external_consumers.add(r.name)

    # 2. 逐段编译 Aether 子图（生成原生 .aetherbc）或构建 HostFallbackStage
    has_core = try_load_native_core() is not None
    stages: list[AetherSubgraphStage | HostFallbackStage] = []
    model_name = name or module.__class__.__name__.lower()
    sub_idx = 0

    for kind, seg_nodes in segments:
        if kind == "fallback":
            fb_node = seg_nodes[0]
            refs = []
            _collect_fx_node_refs(fb_node.args, refs)
            _collect_fx_node_refs(fb_node.kwargs, refs)
            in_keys = list(dict.fromkeys(r.name for r in refs))

            def _make_fb_fn(target_fn: Any, raw_args: Any, raw_kwargs: Any):
                def _run(runtime_env: dict[str, Any]) -> Any:
                    r_args = _replace_fx_refs(raw_args, runtime_env)
                    r_kwargs = _replace_fx_refs(raw_kwargs, runtime_env)
                    return target_fn(*r_args, **r_kwargs)

                return _run

            stages.append(
                HostFallbackStage(
                    name=f"{model_name}_fallback_{fb_node.name}",
                    op_name=str(fb_node.target),
                    input_keys=in_keys,
                    output_keys=[fb_node.name],
                    fn=_make_fb_fn(fb_node.target, fb_node.args, fb_node.kwargs),
                )
            )
            continue

        # 收集本 Aether 子图的边界输入（排除权重占位符，权重直接以 constant_external 引用）与边界输出
        seg_node_set = {n.name for n in seg_nodes}
        boundary_in_nodes: list[Any] = []
        seen_in: set[str] = set()
        used_param_nodes: dict[str, Any] = {}
        for n in seg_nodes:
            refs = []
            _collect_fx_node_refs(n.args, refs)
            _collect_fx_node_refs(n.kwargs, refs)
            for r in refs:
                if r.name in seg_node_set:
                    continue
                if r.name in param_and_buf:
                    used_param_nodes[r.name] = r
                elif r.name not in seen_in:
                    seen_in.add(r.name)
                    boundary_in_nodes.append(r)

        boundary_out_nodes = [n for n in seg_nodes if n.name in external_consumers]
        if not boundary_out_nodes:
            boundary_out_nodes = [seg_nodes[-1]]

        in_types = [
            TensorType(
                _torch_dtype_to_aether(n.meta["val"].dtype),
                _fx_shape_to_dims(n.meta["val"].shape),
                device=dev,
            )
            for n in boundary_in_nodes
        ]
        sub_name = f"{model_name}_aether_sub{sub_idx}"
        sub_idx += 1
        sub_weights: dict[str, Any] = {}

        with Graph(sub_name, in_types) as g:
            sub_env: dict[Any, Any] = dict(zip(boundary_in_nodes, g.inputs))
            for pname, pnode in used_param_nodes.items():
                wname = param_and_buf[pname]
                wt = state_dict[wname].detach()
                sub_weights[wname] = wt
                sub_env[pnode] = ops.constant_external(
                    Weight(wname, _torch_dtype_to_aether(wt.dtype), tuple(wt.shape), device=dev)
                )

            for n in seg_nodes:
                tname = str(n.target)
                if tname == "_operator.getitem":
                    sub_env[n] = sub_env[n.args[0]][int(n.args[1])]
                else:
                    sub_env[n] = _lower_single_aten_node(n, sub_env)

            g.output(*(sub_env[o] for o in boundary_out_nodes))

        compiled = CompiledModel(g.build_ir(run_pipeline=True))
        bc = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True).bytecode if has_core else b""
        stages.append(
            AetherSubgraphStage(
                name=sub_name,
                input_keys=[n.name for n in boundary_in_nodes],
                output_keys=[n.name for n in boundary_out_nodes],
                compiled=compiled,
                weights=sub_weights,
                bytecode=bc,
                op_count=len(seg_nodes),
            )
        )

    return HybridPartitionedModel(model_name, user_input_keys, output_keys, stages, static_env=static_env)


def _onnx_host_fallback_exec(node: Any, env: dict[str, Any]) -> Any:
    """内置常见 ONNX 非编译器后处理算子的 Host CPU Fallback 执行（支持 TopK / ArgMax / CumSum）。"""
    import onnx.helper as helper
    import torch

    def get_attr(nm: str, default: Any = None) -> Any:
        for attr in node.attribute:
            if attr.name == nm:
                return helper.get_attribute_value(attr)
        return default

    op_t = node.op_type
    ins = [env[i] for i in node.input if i]
    if op_t == "TopK":
        x = ins[0]
        k = int(ins[1].reshape(-1)[0].item())
        axis = int(get_attr("axis", -1))
        largest = bool(int(get_attr("largest", 1)))
        sorted_flag = bool(int(get_attr("sorted", 1)))
        vals, idxs = torch.topk(x, k=k, dim=axis, largest=largest, sorted=sorted_flag)
        return (vals, idxs) if len(node.output) == 2 else vals
    if op_t == "ArgMax":
        x = ins[0]
        axis = int(get_attr("axis", 0))
        keepdims = bool(int(get_attr("keepdims", 1)))
        return torch.argmax(x, dim=axis, keepdim=keepdims)
    if op_t == "CumSum":
        x = ins[0]
        axis = int(ins[1].reshape(-1)[0].item())
        return torch.cumsum(x, dim=axis)
    raise NotImplementedError(f"No built-in ONNX host fallback registered for '{op_t}'")


def from_onnx_hybrid(
    model_or_path: Any,
    *,
    name: str | None = None,
    device: DeviceRef | None = None,
    custom_host_ops: Mapping[str, Callable[[Any, dict[str, Any]], Any]] | None = None,
) -> HybridPartitionedModel:
    """自动切分包含未支持算子的 ONNX 模型为「多段 `.aetherbc` 编译子图 + Host CPU Fallback」。"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import torch

    dev = device or DeviceRef.NPU(0)
    model = _load_onnx_proto(model_or_path)
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:
        pass
    gp = model.graph
    model_name = name or (gp.name or "onnx_hybrid")

    init_map = {i.name: i for i in gp.initializer}
    static_env: dict[str, Any] = {
        k: torch.from_numpy(np.array(numpy_helper.to_array(v), copy=True))
        for k, v in init_map.items()
    }
    vi_map = {vi.name: vi for vi in list(gp.input) + list(gp.value_info) + list(gp.output)}
    user_inputs = [vi.name for vi in gp.input if vi.name not in init_map]
    graph_outputs = [vo.name for vo in gp.output]

    segments: list[tuple[str, list[Any]]] = []
    for node in gp.node:
        kind = "aether" if node.op_type in SUPPORTED_ONNX_OPS else "fallback"
        if kind == "aether" and segments and segments[-1][0] == "aether":
            segments[-1][1].append(node)
        else:
            segments.append((kind, [node]))

    # 计算跨段边界输出集合
    val_producer_seg: dict[str, int] = {}
    for seg_i, (_, nodes) in enumerate(segments):
        for n in nodes:
            for o in n.output:
                val_producer_seg[o] = seg_i

    external_outputs: set[str] = set(graph_outputs)
    for seg_i, (_, nodes) in enumerate(segments):
        for n in nodes:
            for inp in n.input:
                if inp and val_producer_seg.get(inp, -1) != seg_i:
                    external_outputs.add(inp)

    has_core = try_load_native_core() is not None
    stages: list[AetherSubgraphStage | HostFallbackStage] = []
    sub_idx = 0

    for kind, seg_nodes in segments:
        if kind == "fallback":
            fb_node = seg_nodes[0]
            handler = (custom_host_ops or {}).get(fb_node.op_type, _onnx_host_fallback_exec)
            stages.append(
                HostFallbackStage(
                    name=f"{model_name}_fallback_{fb_node.op_type}_{len(stages)}",
                    op_name=fb_node.op_type,
                    input_keys=[i for i in fb_node.input if i],
                    output_keys=[o for o in fb_node.output if o],
                    fn=lambda env, _n=fb_node, _h=handler: _h(_n, env),
                )
            )
            continue

        produced_in_seg = {o for n in seg_nodes for o in n.output if o}
        sub_in_names: list[str] = []
        sub_inits = []
        seen_in: set[str] = set()
        for n in seg_nodes:
            for inp in n.input:
                if not inp or inp in produced_in_seg:
                    continue
                if inp in init_map:
                    if inp not in seen_in:
                        seen_in.add(inp)
                        sub_inits.append(init_map[inp])
                elif inp not in seen_in:
                    seen_in.add(inp)
                    sub_in_names.append(inp)

        sub_out_names = [o for n in seg_nodes for o in n.output if o in external_outputs]
        if not sub_out_names:
            sub_out_names = [o for o in seg_nodes[-1].output if o]

        def _make_vi(vname: str):
            if vname in vi_map:
                return vi_map[vname]
            return helper.make_tensor_value_info(vname, TensorProto.FLOAT, None)

        sub_name = f"{model_name}_aether_sub{sub_idx}"
        sub_idx += 1
        sub_graph = helper.make_graph(
            seg_nodes,
            sub_name,
            [_make_vi(i) for i in sub_in_names],
            [_make_vi(o) for o in sub_out_names],
            initializer=sub_inits,
        )
        sub_model = helper.make_model(sub_graph, opset_imports=list(model.opset_import))
        compiled, sub_weights = from_onnx(sub_model, name=sub_name, device=dev)
        bc = compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True).bytecode if has_core else b""
        stages.append(
            AetherSubgraphStage(
                name=sub_name,
                input_keys=sub_in_names,
                output_keys=sub_out_names,
                compiled=compiled,
                weights=sub_weights,
                bytecode=bc,
                op_count=len(seg_nodes),
            )
        )

    return HybridPartitionedModel(model_name, user_inputs, graph_outputs, stages, static_env=static_env)
