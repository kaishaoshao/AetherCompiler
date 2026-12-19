# 4.3 节：手把手搭建前端正确性六维验证门禁（零省略完整代码 + 踩坑复盘）

## 1. 这节课做什么

在没有芯片后端的情况下，按 **Step 1 → Step 4** 亲手搭建商业级 AI 编译器前端的**六维自动化验证体系**：

```text
Step 1: tests/python/test_verification_invariants.py  ──▶ 幂等性 / 确定性 / 1编译×多Shape / 负向契约 / 行号 / Chain
Step 2: tests/python/test_differential_fuzzer.py      ──▶ 200 轮随机组合图差分 Fuzz (共 400 次动态执行)
Step 3: src/frontend/tools/aether-contract-test/*.cpp     ──▶ C++ 侧 .aetherbc 字节码无损往返 + 幂等校验
Step 4: tests/CMakeLists.txt                          ──▶ 将 C++ 往返 + 8 份 MLIR FileCheck 接入 ctest
```

---

## Step 1：编写不变量、动态矩阵与负向契约测试（`tests/python/test_verification_invariants.py`）

新建 `tests/python/test_verification_invariants.py`，完整写入以下代码：

```python
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import (
    BufferType, ChainType, Graph, GraphModuleIR, OpRecord, TensorType, Weight, ops,
)
from aether.interpreter import AetherInterpreter, PrecisionDebugger, RefTensor


def _load_mini_llama_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "tutorials" / "ch04-interpreter-and-llm" / "run_mini_llama.py"
    )
    spec = importlib.util.spec_from_file_location("run_mini_llama_verify", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # 【Python 3.10 必踩坑点】动态加载含 @dataclass + from __future__ import annotations
    # 的脚本时，必须先注册进 sys.modules，否则 dataclasses 内部查模块命名空间会抛 AttributeError！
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
        h = ops.add(x, bias)                  # aether_r.add (隐式广播 2D + 1D)
        r = ops.reshape(h, ["batch", -1, 2])  # aether_r.reshape (-1 消元)
        t = ops.transpose(r, [0, -1, 1])      # aether_r.transpose (负轴归一化)
        flat = ops.reshape(t, ["batch", 8])
        w = ops.constant_external(w_desc)
        out = ops.silu(ops.matmul(flat, w))
        g.output(out)
    return g.build_ir(run_pipeline=True)


def test_pipeline_idempotency_basic_and_llm() -> None:
    """维度 2：验证 Pipeline(Pipeline(G)) == Pipeline(G)，杜绝 Pass 震荡。"""
    ir_once = _build_mixed_relaxed_graph()
    ir_twice = ir_once.run_frontend_pipeline()
    assert ir_once.dump_mlir() == ir_twice.dump_mlir()
    assert ir_once.content_digest() == ir_twice.content_digest()

    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig()
    dev = DeviceRef.NPU(0)
    compiled = mod.MiniLlamaForCausalLM(cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
          for _ in range(cfg.num_layers * 2)],
        name="mini_llama_idem",
    )
    ir_second = compiled.ir.run_frontend_pipeline()
    assert compiled.dump_ir() == ir_second.dump_mlir()
    assert compiled.content_digest() == ir_second.content_digest()


def test_compilation_determinism_ten_runs() -> None:
    """维度 5：连续独立编译 10 次，SHA-256 指纹必须完全一致。"""
    digests = [_build_mixed_relaxed_graph().content_digest() for _ in range(10)]
    assert len(set(digests)) == 1


@pytest.mark.parametrize("batch,seq_len", [(1, 1), (1, 7), (2, 5), (3, 3)])
def test_one_compile_many_shapes_mini_llama(batch: int, seq_len: int) -> None:
    """维度 3：只编译一次符号图，刻意选取质数/奇数维度 (7, 5, 3) 校验多 Shape 泛化。"""
    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig()
    dev = DeviceRef.NPU(0)
    weights = mod.init_deterministic_weights(cfg)

    compiled = mod.MiniLlamaForCausalLM(cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
          for _ in range(cfg.num_layers * 2)],
        name="mini_llama_matrix",
    )
    interp = compiled.load_interpreter(weights)

    tokens = [(i * 7 + 3) % cfg.vocab_size for i in range(batch * seq_len)]
    prompt = RefTensor(tokens, (batch, seq_len))
    pos0 = RefTensor([0], (1,))
    kv_aether = [RefTensor.zeros((batch, cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim))
                 for _ in range(cfg.num_layers * 2)]
    kv_golden = [t.clone() for t in kv_aether]

    out = interp.execute(prompt, pos0, *kv_aether)[0]
    golden = mod.run_golden_reference(cfg, weights, prompt, pos0, kv_golden)
    cos_sim, max_diff = PrecisionDebugger.compare(out, golden)

    assert out.shape == (batch, seq_len, cfg.vocab_size)
    assert cos_sim > 0.999999 and max_diff < 1e-6


def test_negative_symbol_conflict_and_static_mismatch() -> None:
    """维度 3 负向：共享符号绑定冲突与静态维度错配必须在解释器入口立刻拦截。"""
    dev = DeviceRef.NPU(0)
    a_ty = TensorType(DType.f32, ["batch", 4], device=dev)
    b_ty = TensorType(DType.f32, ["batch", 4], device=dev)
    with Graph("sym_check", [a_ty, b_ty]) as g:
        a, b = g.inputs
        g.output(ops.add(a, b))

    interp = AetherInterpreter(g.build_ir(run_pipeline=True), weights={})
    with pytest.raises(ValueError, match="Conflicting binding for symbol 'batch'"):
        interp.execute(RefTensor.zeros((2, 4)), RefTensor.zeros((3, 4)))
    with pytest.raises(ValueError, match="Static dim mismatch"):
        interp.execute(RefTensor.zeros((2, 5)), RefTensor.zeros((2, 5)))


def test_negative_contract_violations_are_rejected() -> None:
    """维度 1 负向：未合法化 IR、双 -1 Reshape、K 错配 Matmul、违约严格 add 全部必报错。"""
    dev = DeviceRef.NPU(0)
    x_ty = TensorType(DType.f32, [2, 8], device=dev)
    y_ty = TensorType(DType.f32, [8], device=dev)

    with Graph("unlegalized", [x_ty, y_ty]) as g:
        x, y = g.inputs
        g.output(ops.add(x, y))
    with pytest.raises(ValueError, match="only executes legalized"):
        AetherInterpreter(g.build_ir(run_pipeline=False), weights={})

    with Graph("two_neg1", [x_ty]) as g2:
        (x,) = g2.inputs
        g2.output(ops.reshape(x, [-1, -1]))
    with pytest.raises(ValueError, match="at most one -1"):
        g2.build_ir(run_pipeline=True)

    with Graph("bad_matmul", [x_ty, TensorType(DType.f32, [4, 3], device=dev)]) as g3:
        a, b = g3.inputs
        with pytest.raises(ValueError, match="contraction dim mismatch"):
            ops.matmul(a, b)

    bad_ir = GraphModuleIR(
        name="bad_strict_add", sym_params=[], arg_names=["%arg0", "%arg1"],
        arg_types=[x_ty, y_ty],
        ops=[OpRecord("aether.add", ["%arg0", "%arg1"], [x_ty, y_ty], ["%v1"], [x_ty])],
        output_names=["%v1"], output_types=[x_ty], is_legalized=True,
    )
    with pytest.raises(ValueError, match="Strict aether.add type mismatch"):
        bad_ir.verify_contract()


def test_source_location_propagation_points_to_user_file() -> None:
    """维度 5：MLIR Location 必须指向用户文件而不是 aether 框架内部。"""
    ir = _build_mixed_relaxed_graph()
    for op in ir.ops:
        filename, lineno = op.loc
        assert filename.endswith("test_verification_invariants.py") and lineno > 0


def test_side_effect_chain_is_strictly_linear_in_llm() -> None:
    """维度 2：3 层 LLM 的有副作用 custom Op 必须构成严格串行链 %in_chain -> %ch1 -> %ch2 -> %ch3。"""
    mod = _load_mini_llama_module()
    cfg = mod.MiniLlamaConfig(num_layers=3)
    dev = DeviceRef.NPU(0)
    compiled = mod.MiniLlamaForCausalLM(cfg, device=dev).compile(
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [1], device=dev),
        *[BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=dev)
          for _ in range(cfg.num_layers * 2)],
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
    assert compiled.ir.output_names[-1] == expected_in_chain
```

---

## Step 2：编写 200 轮随机组合图差分 Fuzzer（`tests/python/test_differential_fuzzer.py`）

新建 `tests/python/test_differential_fuzzer.py`，完整写入以下代码：

```python
from __future__ import annotations

import random

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.interpreter import AetherInterpreter, PrecisionDebugger, RefTensor
from aether.interpreter.array_ops import (
    ref_add, ref_matmul, ref_mul, ref_rms_norm, ref_silu, ref_softmax,
)


def _run_single_fuzz_case(seed: int) -> None:
    # 确定性种子：既覆盖 200 种高多样性拓扑，又能用单个 seed 秒级 100% 稳定复现任何失败。
    rng = random.Random(seed)
    dev = DeviceRef.NPU(0)
    num_steps = rng.randint(5, 10)
    cur_dim = 8

    x_ty = TensorType(DType.f32, ["batch", cur_dim], device=dev)
    weights: dict[str, RefTensor] = {}
    shadow_ops: list[tuple[str, dict]] = []

    with Graph(f"fuzz_{seed}", [x_ty]) as g:
        (cur,) = g.inputs
        for step in range(num_steps):
            choice = rng.choice([
                "bcast_add_1d", "bcast_mul_1d", "self_add", "silu",
                "rms_norm", "matmul", "reshape_transpose_roundtrip", "softmax",
            ])
            if choice == "bcast_add_1d":
                wname = f"bias_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor.randn((cur_dim,), seed=seed * 100 + step, scale=0.1)
                cur = ops.add(cur, w)
                shadow_ops.append(("bcast_add_1d", {"w": wname}))
            elif choice == "bcast_mul_1d":
                wname = f"scale_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor.randn((cur_dim,), seed=seed * 100 + step, scale=0.2)
                cur = ops.mul(cur, w)
                shadow_ops.append(("bcast_mul_1d", {"w": wname}))
            elif choice == "self_add":
                cur = ops.add(cur, cur)
                shadow_ops.append(("self_add", {}))
            elif choice == "silu":
                cur = ops.silu(cur)
                shadow_ops.append(("silu", {}))
            elif choice == "rms_norm":
                wname = f"norm_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim,), device=dev))
                weights[wname] = RefTensor([1.0] * cur_dim, (cur_dim,))
                cur = ops.rms_norm(cur, w, eps=1e-5)
                shadow_ops.append(("rms_norm", {"w": wname, "eps": 1e-5}))
            elif choice == "matmul":
                next_dim = rng.choice([4, 8, 12])
                wname = f"mm_{step}"
                w = ops.constant_external(Weight(wname, DType.f32, (cur_dim, next_dim), device=dev))
                weights[wname] = RefTensor.randn((cur_dim, next_dim), seed=seed * 100 + step, scale=0.15)
                cur = ops.matmul(cur, w)
                cur_dim = next_dim
                shadow_ops.append(("matmul", {"w": wname}))
            elif choice == "reshape_transpose_roundtrip":
                factor = 2 if cur_dim % 2 == 0 else 1
                # 专门压测 aether_r.reshape(-1) 紧跟负轴 aether_r.transpose 的 SSA 类型传播！
                r = ops.reshape(cur, ["batch", -1, factor])
                t = ops.transpose(r, [0, -1, 1])
                cur = ops.reshape(t, ["batch", cur_dim])
                shadow_ops.append(("reshape_transpose_roundtrip", {"factor": factor, "dim": cur_dim}))
            elif choice == "softmax":
                cur = ops.softmax(cur, axis=-1)
                shadow_ops.append(("softmax", {}))
        g.output(cur)

    # 1. 前端流水线门禁：零 aether_r 残留、零 -1 残留、严格幂等
    ir = g.build_ir(run_pipeline=True)
    assert not any(op.name.startswith("aether_r.") for op in ir.ops)
    assert "#aether_sh.const<-1>" not in ir.dump_mlir()
    assert ir.run_frontend_pipeline().content_digest() == ir.content_digest()

    # 2. 用同一份符号编译图在 batch=1 与 batch=3 下双动态差分对拍
    interp = AetherInterpreter(ir, weights=weights)
    for batch in (1, 3):
        x_in = RefTensor.randn((batch, 8), seed=seed * 997 + batch, scale=0.3)
        actual = interp.execute(x_in)[0]

        ref = x_in.clone()
        for kind, info in shadow_ops:
            if kind == "bcast_add_1d": ref = ref_add(ref, weights[info["w"]].broadcast_to(ref.shape))
            elif kind == "bcast_mul_1d": ref = ref_mul(ref, weights[info["w"]].broadcast_to(ref.shape))
            elif kind == "self_add": ref = ref_add(ref, ref)
            elif kind == "silu": ref = ref_silu(ref)
            elif kind == "rms_norm": ref = ref_rms_norm(ref, weights[info["w"]], info["eps"])
            elif kind == "matmul": ref = ref_matmul(ref, weights[info["w"]])
            elif kind == "reshape_transpose_roundtrip":
                f, d = info["factor"], info["dim"]
                ref = ref.reshape((batch, d // f, f)).transpose((0, 2, 1)).reshape((batch, d))
            elif kind == "softmax": ref = ref_softmax(ref, axis=1)

        cos_sim, max_diff = PrecisionDebugger.compare(actual, ref)
        assert actual.shape == ref.shape
        assert cos_sim > 0.999999 and max_diff < 1e-5


def test_random_graph_differential_fuzzer_200_rounds() -> None:
    for seed in range(200):
        _run_single_fuzz_case(seed)
```

---

## Step 3：编写 C++ Bytecode 往返校验工具与 `tests/CMakeLists.txt`

### 3.1 `src/frontend/tools/aether-contract-test/aether_contract_test.cpp`

```cpp
#include "aether/Contract/Bytecode.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

#include <iostream>
#include <string>

using namespace mlir;

static std::string printModule(ModuleOp mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  os.flush();
  return out;
}

static OwningOpRef<ModuleOp> buildSampleModule(MLIRContext *ctx) {
  OpBuilder b(ctx);
  Location loc = b.getUnknownLoc();
  auto mod = ModuleOp::create(loc);
  b.setInsertionPointToEnd(mod.getBody());

  auto dev = aether::DeviceRefAttr::get(ctx, "npu", 0);
  auto symBatch = aether::sh::SymDimAttr::get(ctx, "batch");
  auto c16 = aether::sh::ConstDimAttr::get(ctx, 16);
  auto xTy = aether::TensorType::get(ctx, aether::sh::ShapeAttr::get(ctx, {symBatch, c16}), b.getF32Type(), dev);
  auto biasTy = aether::TensorType::get(ctx, aether::sh::ShapeAttr::get(ctx, {c16}), b.getF32Type(), dev);

  auto fnTy = b.getFunctionType({xTy, biasTy}, {xTy});
  auto graphOp = b.create<aether::GraphOp>(
      loc, b.getStringAttr("contract_roundtrip"), TypeAttr::get(fnTy),
      b.getArrayAttr({b.getStringAttr("batch")}));
  Block *entry = new Block();
  graphOp.getBody().push_back(entry);
  Value argX = entry->addArgument(xTy, loc);
  Value argBias = entry->addArgument(biasTy, loc);
  b.setInsertionPointToEnd(entry);
  auto addOp = b.create<aether::r::AddOp>(loc, xTy, argX, argBias);
  b.create<aether::OutputOp>(loc, ValueRange{addOp.getResult()});
  return mod;
}

int main() {
  MLIRContext ctx;
  ctx.getOrLoadDialect<aether::sh::AetherSHDialect>();
  ctx.getOrLoadDialect<aether::AetherDialect>();
  ctx.getOrLoadDialect<aether::r::AetherRDialect>();

  auto mod = buildSampleModule(&ctx);
  PassManager pm(&ctx);
  aether::buildFrontendPipeline(pm);

  // 1. 首次编译 + 摘要
  if (failed(pm.run(*mod)) || failed(verify(*mod))) return 1;
  std::string irOnce = printModule(*mod);
  auto digestOnce = aether::contract::computeContentDigest(*mod);
  if (failed(digestOnce)) return 1;

  // 2. 二次编译幂等性校验
  if (failed(pm.run(*mod)) || failed(verify(*mod))) return 1;
  auto digestTwice = aether::contract::computeContentDigest(*mod);
  if (irOnce != printModule(*mod) || failed(digestTwice) || *digestOnce != *digestTwice) return 1;

  // 3. .aetherbc 无损往返校验 (write -> read -> verify -> digest)
  std::string bcBytes;
  llvm::raw_string_ostream bcOs(bcBytes);
  if (failed(aether::contract::writeAetherBytecode(*mod, bcOs))) return 1;
  bcOs.flush();

  auto reloaded = aether::contract::readAetherBytecode(&ctx, bcBytes);
  if (!reloaded || failed(verify(*reloaded))) return 1;
  auto digestReloaded = aether::contract::computeContentDigest(*reloaded);
  if (irOnce != printModule(*reloaded) || failed(digestReloaded) || *digestOnce != *digestReloaded)
    return 1;

  std::cout << "[PASS] Aether C++ Contract Test (digest=" << digestOnce->substr(0, 16) << "...)\n";
  return 0;
}
```

### 3.2 `tests/CMakeLists.txt`（注意负向测试的 Bash 管道退出码避坑！）

```cmake
add_test(NAME aether_cpp_contract_roundtrip COMMAND $<TARGET_FILE:aether-contract-test>)

find_program(FILECHECK_BIN NAMES FileCheck-19 FileCheck HINTS "/usr/lib/llvm-19/bin")
if(FILECHECK_BIN)
  foreach(_t legalize_broadcast_add legalize_reshape_transpose idempotent_pipeline)
    add_test(
      NAME mlir_pos_${_t}
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir --aether-frontend-pipeline | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir"
    )
  endforeach()

  # 【经典坑点】不能写成 `! aether-opt bad.mlir | FileCheck`（`!` 会取反 FileCheck 的成功退出码 0）！
  # 必须先用 `set +e; out=$(...); rc=$?` 捕获 aether-opt 非零退出码，再把 stderr 喂给 FileCheck。
  foreach(_t validate_device_mismatch verify_invalid_matmul_k verify_invalid_reshape_neg1 verify_invalid_softmax_axis verify_invalid_transpose_perm)
    if(_t STREQUAL "validate_device_mismatch")
      set(_flag "--aether-validate-devices")
    else()
      set(_flag "")
    endif()
    add_test(
      NAME mlir_neg_${_t}
      COMMAND bash -c "set +e; out=\$($<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir ${_flag} 2>&1); rc=\$?; if [ \$rc -eq 0 ]; then echo 'Expected non-zero exit code'; exit 1; fi; printf '%s\n' \"\$out\" | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir"
    )
  endforeach()
endif()
```

---

## Step 4：运行全部验证门禁（Checkpoint）

```bash
PYTHONPATH=python python3 -m pytest -v tests/python/test_verification_invariants.py tests/python/test_differential_fuzzer.py
# 预期：11 passed (含 200 轮随机组合图 = 400 次动态执行)
```
