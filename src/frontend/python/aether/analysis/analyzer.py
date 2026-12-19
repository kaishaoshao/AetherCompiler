"""Direct `.aetherbc` Architecture Co-Design Static Analyzer (`aether-analyze`).

无需 Python 模型源码或 PyTorch，直接反序列化 `.aetherbc` 二进制契约并输出芯片选型核心指标：
  1. 全算子 FLOPs 分项统计（Matmul / Conv1d / Conv2d / Attention / Mamba SSM / MoE / Norm / Softmax / Elementwise / Dequant）
  2. SSA 拓扑活跃性分析（Liveness）：精确估算 **Peak Activation 峰值显存** 及是否可装入目标片上 SRAM (`fits_in_sram`)
  3. 权重显存 + 持久化状态 Buffer 显存（KV Cache / Mamba O(1) State）分解
  4. 多卡互联集合通信流量（AllReduce / AllGather / AllToAll / Transfer）与计算/访存/通信三维度瓶颈分类
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

from aether.analysis.spec import TARGET_PRESETS, VIRTUAL_NPU_V0, TargetSpec

_DTYPE_BYTES: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8e4m3fn": 1.0,
    "f8e5m2": 1.0,
    "fp8_e8m0fnu": 1.0,
    "fp4_e2m1fn": 0.5,
    "i64": 8.0,
    "i32": 4.0,
    "i8": 1.0,
    "u8": 1.0,
    "i4": 0.5,
    "bool": 1.0,
}


def eval_dim_expr(expr: str, bindings: Mapping[str, int]) -> int:
    """递归求值 C++ `inspect_bytecode` 导出的符号维度表达式（如 'mul(batch, 2)'）。"""
    s = expr.strip()
    try:
        return int(s)
    except ValueError:
        pass
    if "(" in s and s.endswith(")"):
        open_idx = s.index("(")
        op = s[:open_idx].strip()
        inner = s[open_idx + 1 : -1]
        depth = 0
        split_idx = -1
        for i, ch in enumerate(inner):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                split_idx = i
                break
        if split_idx != -1:
            a = eval_dim_expr(inner[:split_idx], bindings)
            b = eval_dim_expr(inner[split_idx + 1 :], bindings)
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "floordiv":
                return a // b
            if op == "ceildiv":
                return (a + b - 1) // b
            if op == "mod":
                return a % b
            if op == "min":
                return min(a, b)
            if op == "max":
                return max(a, b)
    if s in bindings:
        return int(bindings[s])
    raise KeyError(f"Unbound symbolic dimension '{s}' in .aetherbc; pass --bind {s}=<int>")


def _eval_shape(val_info: Mapping[str, Any], bindings: Mapping[str, int]) -> list[int]:
    return [eval_dim_expr(str(d), bindings) for d in val_info.get("dims", [])]


def _nbytes(val_info: Mapping[str, Any], bindings: Mapping[str, int]) -> int:
    if val_info.get("kind") not in ("tensor", "buffer"):
        return 0
    shape = _eval_shape(val_info, bindings)
    elems = math.prod(shape) if shape else 1
    return int(elems * _DTYPE_BYTES.get(str(val_info.get("dtype", "f32")), 4))


@dataclass(frozen=True)
class CoDesignReport:
    graph_name: str
    target_name: str
    sym_bindings: dict[str, int]
    bytecode_bytes: int
    total_ops: int
    total_flops: int
    flops_by_category: dict[str, int]
    total_weight_bytes: int
    total_state_buffer_bytes: int
    peak_activation_bytes: int
    peak_activation_desc: str
    fits_in_sram: bool
    hbm_traffic_bytes: int
    comm_bytes: int
    arithmetic_intensity: float
    est_compute_ms: float
    est_hbm_ms: float
    est_comm_ms: float
    est_total_ms: float
    bottleneck: str
    weight_plan_entries: int
    op_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        w_mb = self.total_weight_bytes / (1024**2)
        s_mb = self.total_state_buffer_bytes / (1024**2)
        act_mb = self.peak_activation_bytes / (1024**2)
        gflops = self.total_flops / 1e9
        comm_mb = self.comm_bytes / (1024**2)
        sram_tag = "FITS" if self.fits_in_sram else "SPILL"
        return (
            f"[{self.graph_name} @ {self.target_name}] "
            f"FLOPs={gflops:.3f}G | Weights={w_mb:.2f}MB | StateBuf={s_mb:.2f}MB | "
            f"PeakAct={act_mb:.2f}MB ({sram_tag}) | Comm={comm_mb:.2f}MB | "
            f"AI={self.arithmetic_intensity:.1f} FLOP/B | "
            f"Est={self.est_total_ms:.3f}ms ({self.bottleneck})"
        )


def _analyze_graph_desc(
    graph_desc: Mapping[str, Any],
    subgraphs_by_name: Mapping[str, Mapping[str, Any]],
    sym_bindings: Mapping[str, int],
    target: TargetSpec,
    *,
    bytecode_bytes: int,
    weight_plan_entries: int,
    kv_cache_len: int | None = None,
) -> CoDesignReport:
    bindings = {str(k): int(v) for k, v in sym_bindings.items()}
    val_info: dict[int, Mapping[str, Any]] = {}
    is_weight_val: set[int] = set()
    is_buffer_val: set[int] = set()

    total_state_buffer_bytes = 0
    for inp in graph_desc["inputs"]:
        vid = int(inp["id"])
        val_info[vid] = inp
        if inp.get("kind") == "buffer":
            is_buffer_val.add(vid)
            total_state_buffer_bytes += _nbytes(inp, bindings)

    ops_list = list(graph_desc["ops"])
    # 预先登记每个 Op 的结果类型与最后一次使用位置（用于精确 SSA Liveness 峰值显存分析）
    last_use: dict[int, int] = {}
    for idx, op in enumerate(ops_list):
        for oid in op["operands"]:
            last_use[int(oid)] = idx
        for r in op["results"]:
            val_info[int(r["id"])] = r
    for out_id in graph_desc["outputs"]:
        last_use[int(out_id)] = len(ops_list)

    flops_cat: dict[str, int] = {
        "matmul": 0,
        "conv": 0,
        "attention_or_ssm": 0,
        "moe": 0,
        "norm_softmax": 0,
        "elementwise": 0,
        "dequantize": 0,
    }
    op_counts: dict[str, int] = {}
    seen_weights: set[str] = set()
    total_weight_bytes = 0
    activation_rw_bytes = 0
    comm_bytes = 0

    live_act_bytes = 0
    live_vals: dict[int, int] = {}
    peak_act_bytes = 0
    peak_act_desc = "none"

    # 入口 Tensor 激活纳入初始活跃集合
    for inp in graph_desc["inputs"]:
        vid = int(inp["id"])
        if inp.get("kind") == "tensor" and vid in last_use:
            nb = _nbytes(inp, bindings)
            live_vals[vid] = nb
            live_act_bytes += nb
            if live_act_bytes > peak_act_bytes:
                peak_act_bytes = live_act_bytes
                peak_act_desc = f"input#{vid}({_eval_shape(inp, bindings)}, {inp.get('dtype')})"

    for idx, op in enumerate(ops_list):
        name = str(op["name"])
        op_counts[name] = op_counts.get(name, 0) + 1
        operands = [int(o) for o in op["operands"]]
        results = list(op["results"])
        attrs = op.get("attrs", {})

        # 1. 权重 / 算力 / 访存 / 通信建模
        if name == "aether.constant.external":
            wname = str(attrs.get("weight_name", f"w_{idx}"))
            rid = int(results[0]["id"])
            is_weight_val.add(rid)
            if wname not in seen_weights:
                seen_weights.add(wname)
                total_weight_bytes += _nbytes(results[0], bindings)
        elif name == "aether.matmul":
            l_shp = _eval_shape(val_info[operands[0]], bindings)
            r_shp = _eval_shape(val_info[operands[1]], bindings)
            batch = math.prod(l_shp[:-2]) if len(l_shp) > 2 else 1
            m, k, n = l_shp[-2], l_shp[-1], r_shp[-1]
            flops_cat["matmul"] += 2 * batch * m * k * n
            activation_rw_bytes += _nbytes(val_info[operands[0]], bindings) + _nbytes(results[0], bindings)
        elif name == "aether.grouped_matmul":
            l_shp = _eval_shape(val_info[operands[0]], bindings)
            r_shp = _eval_shape(val_info[operands[1]], bindings)
            m, k, n = l_shp[0], l_shp[1], r_shp[2]
            flops_cat["moe"] = flops_cat.get("moe", 0) + 2 * m * k * n
            activation_rw_bytes += (
                _nbytes(val_info[operands[0]], bindings)
                + _nbytes(val_info[operands[2]], bindings)
                + _nbytes(results[0], bindings)
            )
        elif name == "aether.paged_kv_write":
            # Key + Value written into paged KV block pool (2x read + 2x write)
            activation_rw_bytes += 2 * (
                _nbytes(val_info[operands[0]], bindings)
                + _nbytes(val_info[operands[1]], bindings)
            )
        elif name == "aether.paged_attention":
            q_shp = _eval_shape(val_info[operands[0]], bindings)
            kc_shp = _eval_shape(val_info[operands[1]], bindings)
            num_toks, n_heads, hd = q_shp[0], q_shp[1], q_shp[2]
            n_kv = kc_shp[2]
            avg_ctx = int(kv_cache_len or bindings.get("ctx_len", bindings.get("seq_len", 128)))
            flops_cat["attention"] = flops_cat.get("attention", 0) + 4 * num_toks * avg_ctx * n_heads * hd
            elem_b = _DTYPE_BYTES.get(str(val_info[operands[1]].get("dtype", "bf16")), 2.0)
            num_seqs = _eval_shape(val_info[operands[4]], bindings)[0]
            kv_read_bytes = int(2 * num_seqs * avg_ctx * n_kv * hd * elem_b)
            activation_rw_bytes += _nbytes(val_info[operands[0]], bindings) + _nbytes(results[0], bindings) + kv_read_bytes
        elif name == "aether.conv1d":
            x_shp = _eval_shape(val_info[operands[0]], bindings)
            w_shp = _eval_shape(val_info[operands[1]], bindings)
            o_shp = _eval_shape(results[0], bindings)
            # w: [C_out, C_in/G, K], o: [B, C_out, L_out]
            flops_cat["conv"] += 2 * o_shp[0] * o_shp[1] * o_shp[2] * w_shp[1] * w_shp[2]
            activation_rw_bytes += _nbytes(val_info[operands[0]], bindings) + _nbytes(results[0], bindings)
        elif name == "aether.conv2d":
            w_shp = _eval_shape(val_info[operands[1]], bindings)
            o_shp = _eval_shape(results[0], bindings)
            # w: [C_out, C_in/G, Kh, Kw], o: [B, C_out, H_out, W_out]
            flops_cat["conv"] += 2 * o_shp[0] * o_shp[1] * o_shp[2] * o_shp[3] * w_shp[1] * w_shp[2] * w_shp[3]
            activation_rw_bytes += _nbytes(val_info[operands[0]], bindings) + _nbytes(results[0], bindings)
        elif name in ("aether.rms_norm", "aether.layer_norm", "aether.softmax"):
            elems = math.prod(_eval_shape(results[0], bindings)) if results else 0
            flops_cat["norm_softmax"] += 5 * elems
            activation_rw_bytes += 2 * _nbytes(results[0], bindings)
        elif name == "aether.quant.dequantize":
            elems = math.prod(_eval_shape(results[0], bindings)) if results else 0
            flops_cat["dequantize"] += 2 * elems
        elif name in (
            "aether.add", "aether.sub", "aether.mul", "aether.div", "aether.scale",
            "aether.silu", "aether.relu", "aether.gelu", "aether.sigmoid",
            "aether.tanh", "aether.exp", "aether.sqrt", "aether.neg",
            "aether.cast", "aether.reduce_mean", "aether.reduce_sum",
        ):
            elems = math.prod(_eval_shape(val_info[operands[0]], bindings)) if operands else 0
            cost = 4 if name in ("aether.silu", "aether.gelu", "aether.sigmoid", "aether.tanh", "aether.exp") else 1
            flops_cat["elementwise"] += cost * elems
            if results:
                activation_rw_bytes += _nbytes(results[0], bindings)
        elif name == "aether.collective.all_reduce":
            p = len(operands)
            lane_bytes = _nbytes(val_info[operands[0]], bindings)
            # Ring AllReduce per-rank traffic: 2 * (P - 1) / P * B
            comm_bytes += int(round(2.0 * (p - 1) / max(p, 1) * lane_bytes))
        elif name in ("aether.collective.all_gather", "aether.collective.all_to_all"):
            p = len(operands)
            out_bytes = _nbytes(results[0], bindings) if results else 0
            comm_bytes += int(round((p - 1) / max(p, 1) * out_bytes))
        elif name == "aether.transfer":
            comm_bytes += _nbytes(results[0], bindings) if results else 0
        elif name == "aether.call":
            callee_name = str(attrs.get("callee", ""))
            if callee_name in subgraphs_by_name:
                sub_rep = _analyze_graph_desc(
                    subgraphs_by_name[callee_name],
                    subgraphs_by_name,
                    bindings,
                    target,
                    bytecode_bytes=0,
                    weight_plan_entries=0,
                    kv_cache_len=kv_cache_len,
                )
                for k, v in sub_rep.flops_by_category.items():
                    flops_cat[k] += v
                comm_bytes += sub_rep.comm_bytes
                activation_rw_bytes += sub_rep.hbm_traffic_bytes
                if sub_rep.peak_activation_bytes > peak_act_bytes:
                    peak_act_bytes = sub_rep.peak_activation_bytes
                    peak_act_desc = f"call@{callee_name}:{sub_rep.peak_activation_desc}"
        elif name == "aether.custom":
            sym = str(attrs.get("symbol", ""))
            params = attrs.get("parameters", {}) or {}
            sym_l = sym.lower()
            if "gqa" in sym_l or "attention" in sym_l or "mha" in sym_l:
                out_shp = _eval_shape(results[0], bindings) if results else [1, 1, 1]
                b = out_shp[0]
                sq = out_shp[1] if len(out_shp) >= 3 else 1
                hd_total = out_shp[-1]
                sk = int(kv_cache_len) if kv_cache_len is not None else max(sq, int(bindings.get("seq_len", sq)))
                # Q@K^T + Softmax@V: 4 * B * Sq * Sk * (H_q * D_h)
                flops_cat["attention_or_ssm"] += 4 * b * sq * sk * hd_total
                # KV cache read traffic for active context length sk
                n_kv = int(params.get("num_kv_heads", params.get("num_key_value_heads", 4)))
                d_h = int(params.get("head_dim", 64))
                activation_rw_bytes += 2 * b * sk * n_kv * d_h * 4
            elif "mamba" in sym_l or "ssm" in sym_l:
                x_shp = _eval_shape(val_info[operands[0]], bindings)
                b, seq_l, d_model = x_shp[0], x_shp[1], x_shp[-1]
                d_inner = int(params.get("intermediate_size", d_model * 2))
                d_state = int(params.get("state_size", 16))
                k_conv = int(params.get("conv_kernel", 4))
                # in_proj (2*d_inner) + conv1d + x_proj + dt_proj + selective_scan + out_proj
                flops_cat["attention_or_ssm"] += (
                    2 * b * seq_l * d_model * (2 * d_inner)
                    + 2 * b * seq_l * d_inner * k_conv
                    + 6 * b * seq_l * d_inner * d_state
                    + 2 * b * seq_l * d_inner * d_model
                )
            elif "moe" in sym_l:
                x_shp = _eval_shape(val_info[operands[0]], bindings)
                b = x_shp[0]
                seq_l = x_shp[1] if len(x_shp) >= 3 else 1
                h_dim = x_shp[-1]
                top_k = int(params.get("top_k", params.get("num_experts_per_tok", 2)))
                inter = int(params.get("intermediate_size", h_dim))
                # SwiGLU/GLU active top-k experts: 3 GEMMs (gate/up/down)
                flops_cat["moe"] += 6 * b * seq_l * top_k * h_dim * inter

        # 传播权重视图/反量化标记：broadcast_to/transpose/reshape/dequantize(weight) 属于权重通路而非动态激活
        if name in (
            "aether.broadcast_to",
            "aether.transpose",
            "aether.reshape",
            "aether.quant.dequantize",
        ) and operands and operands[0] in is_weight_val:
            for r in results:
                is_weight_val.add(int(r["id"]))

        # 2. 更新 SSA Liveness 峰值激活显存（仅追踪动态 Tensor 激活，排除外部权重/权重视图与持久 Buffer）
        for r in results:
            rid = int(r["id"])
            if r.get("kind") == "tensor" and rid not in is_weight_val:
                nb = _nbytes(r, bindings)
                live_vals[rid] = nb
                live_act_bytes += nb
                if live_act_bytes > peak_act_bytes:
                    peak_act_bytes = live_act_bytes
                    peak_act_desc = f"{name}#{rid}({_eval_shape(r, bindings)}, {r.get('dtype')})"

        # 释放最后一次使用点恰为当前 Op 的死亡激活张量
        for oid in set(operands):
            if oid in live_vals and last_use.get(oid, -1) <= idx:
                live_act_bytes -= live_vals.pop(oid)

    total_flops = sum(flops_cat.values())
    sram_bytes = int(target.sram_capacity_mb * 1024 * 1024)
    fits_in_sram = peak_act_bytes <= sram_bytes

    # 若峰值激活超出片上 SRAM，估算溢出激活的 HBM 访存流量；总 HBM 流量至少覆盖全部权重加载
    spill_traffic = activation_rw_bytes if not fits_in_sram else int(activation_rw_bytes * 0.25)
    hbm_traffic_bytes = total_weight_bytes + spill_traffic
    ai = (total_flops / hbm_traffic_bytes) if hbm_traffic_bytes > 0 else 0.0

    est_compute_ms = (total_flops / (target.peak_tflops * 1e12)) * 1000.0 if target.peak_tflops > 0 else 0.0
    est_hbm_ms = (hbm_traffic_bytes / (target.hbm_bandwidth_gbps * 1e9)) * 1000.0 if target.hbm_bandwidth_gbps > 0 else 0.0
    est_comm_ms = (
        (comm_bytes / (target.interconnect_bandwidth_gbps * 1e9)) * 1000.0
        if target.interconnect_bandwidth_gbps > 0 and comm_bytes > 0
        else 0.0
    )
    est_total_ms = max(est_compute_ms, est_hbm_ms) + est_comm_ms

    if est_comm_ms > 0.35 * est_total_ms and est_comm_ms >= max(est_compute_ms, est_hbm_ms):
        bottleneck = "Interconnect-Bound"
    elif est_compute_ms >= est_hbm_ms:
        bottleneck = "Compute-Bound"
    else:
        bottleneck = "HBM-Bandwidth-Bound"

    return CoDesignReport(
        graph_name=str(graph_desc["name"]),
        target_name=target.name,
        sym_bindings=bindings,
        bytecode_bytes=bytecode_bytes,
        total_ops=len(ops_list),
        total_flops=total_flops,
        flops_by_category=flops_cat,
        total_weight_bytes=total_weight_bytes,
        total_state_buffer_bytes=total_state_buffer_bytes,
        peak_activation_bytes=peak_act_bytes,
        peak_activation_desc=peak_act_desc,
        fits_in_sram=fits_in_sram,
        hbm_traffic_bytes=hbm_traffic_bytes,
        comm_bytes=comm_bytes,
        arithmetic_intensity=round(ai, 2),
        est_compute_ms=round(est_compute_ms, 4),
        est_hbm_ms=round(est_hbm_ms, 4),
        est_comm_ms=round(est_comm_ms, 4),
        est_total_ms=round(est_total_ms, 4),
        bottleneck=bottleneck,
        weight_plan_entries=weight_plan_entries,
        op_counts=op_counts,
    )


def analyze_aetherbc(
    bytecode_or_path: bytes | str | Path,
    sym_bindings: Mapping[str, int] | None = None,
    target: TargetSpec = VIRTUAL_NPU_V0,
    *,
    graph_name: str | None = None,
    kv_cache_len: int | None = None,
) -> CoDesignReport:
    """直接消费 `.aetherbc` 二进制契约进行架构选型静态分析（零源码依赖）。"""
    from aether.graph.native_bridge import _load_native_core

    bc_bytes = (
        Path(bytecode_or_path).read_bytes()
        if isinstance(bytecode_or_path, (str, Path))
        else bytecode_or_path
    )
    core = _load_native_core()
    ctx = core.Context()
    inspected = core.inspect_bytecode(ctx, bc_bytes)
    graphs = list(inspected["graphs"])
    if not graphs:
        raise ValueError("No aether.graph found in .aetherbc module")

    subgraphs_by_name = {str(g["name"]): g for g in graphs}
    if graph_name is not None:
        if graph_name not in subgraphs_by_name:
            raise KeyError(f"Graph '@{graph_name}' not found in .aetherbc; available: {list(subgraphs_by_name)}")
        entry_graph = subgraphs_by_name[graph_name]
    else:
        # 默认取最后一个 graph（主入口图总在子图定义之后）
        entry_graph = graphs[-1]

    return _analyze_graph_desc(
        entry_graph,
        subgraphs_by_name,
        sym_bindings or {},
        target,
        bytecode_bytes=int(inspected["bytecode_bytes"]),
        weight_plan_entries=len(inspected["weight_plan"]),
        kv_cache_len=kv_cache_len,
    )


def _parse_bindings(spec: str | None) -> dict[str, int]:
    if not spec:
        return {}
    out: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AetherCompiler Co-Design Static Analyzer: analyze `.aetherbc` for FLOPs, Peak SRAM Activation, KV/SSM State & Multi-NPU Comm"
    )
    parser.add_argument("--bytecode", required=True, help="Path to .aetherbc file")
    parser.add_argument("--bind", default="", help="Symbolic shape bindings, e.g. batch=1,seq_len=128")
    parser.add_argument("--kv-len", type=int, default=None, help="Active KV cache length for decode attention modeling")
    parser.add_argument("--target", default="v0", choices=list(TARGET_PRESETS.keys()))
    parser.add_argument("--graph", default=None, help="Optional target graph symbol name inside .aetherbc")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON report")
    args = parser.parse_args()

    rep = analyze_aetherbc(
        args.bytecode,
        sym_bindings=_parse_bindings(args.bind),
        target=TARGET_PRESETS[args.target],
        graph_name=args.graph,
        kv_cache_len=args.kv_len,
    )
    if args.as_json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.format_summary())


if __name__ == "__main__":
    main()
