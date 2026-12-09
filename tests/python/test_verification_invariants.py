"""Verification suite covering Dimensions 1, 2, 3, and 5:
- Pipeline idempotency: Pipeline(Pipeline(G)) == Pipeline(G)
- Compilation determinism: repeated compiles yield identical SHA-256 digests
- 1 Compile x N Runtime Shapes symbolic generalization (including odd/prime lengths)
- Negative contract tests (symbol conflict, static mismatch, unlegalized IR, illegal reshape/matmul)
- Source location propagation (FileLineColLoc points to user script, not framework internals)
- Side-effect Chain linear ordering integrity
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import (
    BufferType,
    ChainType,
    Graph,
    GraphModuleIR,
    OpRecord,
    TensorType,
    Weight,
    ops,
)
from aether.interpreter import AetherInterpreter, PrecisionDebugger, RefTensor


def _load_mini_llama_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "tutorials"
        / "ch04-interpreter-and-llm"
        / "run_mini_llama.py"
    )
    spec = importlib.util.spec_from_file_location("run_mini_llama_verify", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_mixed_relaxed_graph() -> GraphModuleIR:
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, ["batch", 8], device=dev)
    bias_ty = TensorType(DType.f32, [8], device=dev)
    w_desc = Weight("proj.weight", DType.f32, (8, 6), device=dev)

    with Graph("idempotent_demo", [x_ty, bias_ty]) as g:
        x, bias = g.inputs
        h = ops.add(x, bias)  # type: ignore[arg-type]
        r = ops.reshape(h, ["batch", -1, 2])
        t = ops.transpose(r, [0, -1, 1])
        flat = ops.reshape(t, ["batch", 8])
        w = ops.constant_external(w_desc)
        out = ops.silu(ops.matmul(flat, w))
        g.output(out)
    return g.build_ir(run_pipeline=True)


def test_pipeline_idempotency_basic_and_llm() -> None:
    """维度 2：对已合法化 IR 再次运行前端流水线，输出 IR 与指纹必须 100% 一致。"""
    ir_once = _build_mixed_relaxed_graph()
    ir_twice = ir_once.run_frontend_pipeline()
    assert ir_once.dump_mlir() == ir_twice.dump_mlir()
    assert ir_once.content_digest() == ir_twice.content_digest()

    # 对完整 Mini-Llama 图验证幂等性
    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig()
    dev = DeviceRef.NPU(0)
    model = mod.MiniLlamaForCausalLM(cfg, device=dev)
    compiled = model.compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[
            BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
            for _ in range(cfg.num_layers * 2)
        ],
        name="mini_llama_idem",
    )
    ir_second = compiled.ir.run_frontend_pipeline()
    assert compiled.dump_ir() == ir_second.dump_mlir()
    assert compiled.content_digest() == ir_second.content_digest()


def test_compilation_determinism_ten_runs() -> None:
    """维度 5：同一模型连续独立编译 10 次，SHA-256 内容指纹必须完全一致。"""
    digests = [_build_mixed_relaxed_graph().content_digest() for _ in range(10)]
    assert len(set(digests)) == 1


@pytest.mark.parametrize(
    "batch,seq_len",
    [
        (1, 1),   # Decode 单 token
        (1, 7),   # 奇数/质数序列长度（易抓广播/分头边界 Bug）
        (2, 5),   # 多 Batch + 奇数长度
        (3, 3),   # 奇数 Batch + 奇数长度
    ],
)
def test_one_compile_many_shapes_mini_llama(batch: int, seq_len: int) -> None:
    """维度 3：只编译一次符号图，验证在多组 (batch, seq_len) 下与 Golden 完全一致。"""
    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig()
    dev = DeviceRef.NPU(0)
    weights = mod.init_deterministic_weights(cfg)

    model = mod.MiniLlamaForCausalLM(cfg, device=dev)
    compiled = model.compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[
            BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
            for _ in range(cfg.num_layers * 2)
        ],
        name="mini_llama_matrix",
    )
    interp = compiled.load_interpreter(weights)

    tokens = [(i * 7 + 3) % cfg.vocab_size for i in range(batch * seq_len)]
    prompt = RefTensor(tokens, (batch, seq_len))
    pos0 = RefTensor([0], (1,))
    kv_aether = [
        RefTensor.zeros((batch, cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim))
        for _ in range(cfg.num_layers * 2)
    ]
    kv_golden = [t.clone() for t in kv_aether]

    out = interp.execute(prompt, pos0, *kv_aether)[0]
    golden = mod.run_golden_reference(cfg, weights, prompt, pos0, kv_golden)
    cos_sim, max_diff = PrecisionDebugger.compare(out, golden)

    assert out.shape == (batch, seq_len, cfg.vocab_size)
    assert cos_sim > 0.999999
    assert max_diff < 1e-6


def test_negative_symbol_conflict_and_static_mismatch() -> None:
    """维度 3 负向：共享符号绑定冲突、静态维度错配必须在解释器入口立刻报错。"""
    dev = DeviceRef.NPU(0)
    a_ty = TensorType(DType.f32, ["batch", 4], device=dev)
    b_ty = TensorType(DType.f32, ["batch", 4], device=dev)

    with Graph("sym_check", [a_ty, b_ty]) as g:
        a, b = g.inputs
        g.output(ops.add(a, b))  # type: ignore[arg-type]

    interp = AetherInterpreter(g.build_ir(run_pipeline=True), weights={})

    # 冲突绑定：a 的 batch=2，b 的 batch=3
    with pytest.raises(ValueError, match="Conflicting binding for symbol 'batch'"):
        interp.execute(RefTensor.zeros((2, 4)), RefTensor.zeros((3, 4)))

    # 静态维度错配：期望 4，实际传 5
    with pytest.raises(ValueError, match="Static dim mismatch"):
        interp.execute(RefTensor.zeros((2, 5)), RefTensor.zeros((2, 5)))


def test_negative_contract_violations_are_rejected() -> None:
    """维度 1 负向：未合法化 IR、双 -1 reshape、K 维错配 matmul、非法严格 add 均必须被拦截。"""
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, [2, 8], device=dev)
    y_ty = TensorType(DType.f32, [8], device=dev)

    # 1. 未过流水线的 aether_r 图禁止进入解释器
    with Graph("unlegalized", [x_ty, y_ty]) as g:
        x, y = g.inputs
        g.output(ops.add(x, y))  # type: ignore[arg-type]
    raw_ir = g.build_ir(run_pipeline=False)
    with pytest.raises(ValueError, match="only executes legalized"):
        AetherInterpreter(raw_ir, weights={})

    # 2. 双 -1 reshape 必须被 LegalizeRelaxedOps 拦截
    with Graph("two_neg1", [x_ty]) as g2:
        (x,) = g2.inputs
        g2.output(ops.reshape(x, [-1, -1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most one -1"):
        g2.build_ir(run_pipeline=True)

    # 3. K 维不匹配的 matmul 必须在构图期被拦截
    with Graph("bad_matmul", [x_ty, TensorType(DType.f32, [4, 3], device=dev)]) as g3:
        a, b = g3.inputs
        with pytest.raises(ValueError, match="contraction dim mismatch"):
            ops.matmul(a, b)  # type: ignore[arg-type]

    # 4. 手工构造违反无广播契约的严格 aether.add，verify_contract 必须拒绝
    bad_ir = GraphModuleIR(
        name="bad_strict_add",
        sym_params=[],
        arg_names=["%arg0", "%arg1"],
        arg_types=[x_ty, y_ty],
        ops=[
            OpRecord(
                name="aether.add",
                operands=["%arg0", "%arg1"],
                operand_types=[x_ty, y_ty],
                results=["%v1"],
                result_types=[x_ty],
            )
        ],
        output_names=["%v1"],
        output_types=[x_ty],
        is_legalized=True,
    )
    with pytest.raises(ValueError, match="Strict aether.add type mismatch"):
        bad_ir.verify_contract()


def test_source_location_propagation_points_to_user_file() -> None:
    """维度 5：MLIR Location 必须指向用户测试文件，而不是 aether 框架内部文件。"""
    ir = _build_mixed_relaxed_graph()
    assert len(ir.ops) > 0
    for op in ir.ops:
        filename, lineno = op.loc
        assert filename.endswith("test_verification_invariants.py"), f"Bad loc: {op.loc}"
        assert lineno > 0


def test_side_effect_chain_is_strictly_linear_in_llm() -> None:
    """维度 2：验证多层 LLM 中有副作用的 custom Op 通过 !aether.chain 形成完整严格串行链。"""
    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig(num_layers=3)
    dev = DeviceRef.NPU(0)
    model = mod.MiniLlamaForCausalLM(cfg, device=dev)
    compiled = model.compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[
            BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
            for _ in range(cfg.num_layers * 2)
        ],
        name="chain_check",
    )

    custom_ops = [op for op in compiled.ir.ops if op.name == "aether.custom"]
    assert len(custom_ops) == 3

    expected_in_chain = "%in_chain"
    for op in custom_ops:
        assert isinstance(op.operand_types[-1], ChainType)
        assert isinstance(op.result_types[-1], ChainType)
        assert op.operands[-1] == expected_in_chain
        expected_in_chain = op.results[-1]

    # 最终输出链必须等于最后一个有副作用算子产出的链
    assert compiled.ir.output_names[-1] == expected_in_chain
