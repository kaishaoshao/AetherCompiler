# 4.3 节：前端正确性六维验证体系与自动化测试（完整代码 + 踩坑精讲）

## 1. 这节课做什么

在没有 NPU 芯片后端的情况下，用代码把前端正确性固化为 **6 个正交自动化门禁**（共 17 项 `pytest` + 9 项 C++ `ctest`），彻底杜绝“Demo 能跑、真实模型一换 Shape 就炸”的脆弱原型问题：

```text
维度 1: 正/负向 Verifier 门禁   ──▶ 非法 IR (跨设备/K错配/-1/重复轴) 100% 拦截
维度 2: Pass 幂等性与副作用保序 ──▶ Pipeline(Pipeline(G)) == Pipeline(G)，Chain 严密串行
维度 3: 1 编译 × N 形状泛化     ──▶ 单份符号图通吃 (1,1)/(1,7)/(2,5)/(3,3) + 符号冲突必报
维度 4: 三级数值精度对拍        ──▶ Prefill + 多步 Decode 误差 < 1e-6 (CosSim > 0.999999)
维度 5: 确定性与 Bytecode 往返  ──▶ 10 次编译指纹一致 + .aetherbc 读写无损 + Python 行号透传
维度 6: 200 轮随机图差分 Fuzz   ──▶ 随机组合 5~10 算子 × 2 动态 batch = 400 次自动差分对拍
```

---

## 2. 核心测试代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `tests/python/test_verification_invariants.py` | 幂等性、确定性、1 编译×多 Shape 矩阵、负向契约、源码行号与 Chain 串行校验。 |
| `tests/python/test_differential_fuzzer.py` | 200 轮随机组合图差分 Fuzzing（抓算子串联组合边界 Bug）。 |
| `compiler/tools/aether-contract-test/aether_contract_test.cpp` | C++ 侧验证前端流水线幂等性、`.aetherbc` 无损往返与 SHA-256 指纹。 |
| `tests/CMakeLists.txt` | 将 C++ 往返测试 + 8 份正/负向 MLIR `FileCheck` 用例注册进 `ctest`。 |

### A. 幂等性、确定性与 Chain 串行校验：`tests/python/test_verification_invariants.py`

```python
def test_pipeline_idempotency_basic_and_llm() -> None:
    """维度 2：对已合法化 IR 再次运行前端流水线，输出 IR 与指纹必须 100% 一致。"""
    ir_once = _build_mixed_relaxed_graph()
    ir_twice = ir_once.run_frontend_pipeline()
    # 同时校验文本 IR 与 SHA-256 指纹，防止 Pass 反复改写导致收敛震荡。
    assert ir_once.dump_mlir() == ir_twice.dump_mlir()
    assert ir_once.content_digest() == ir_twice.content_digest()


def test_compilation_determinism_ten_runs() -> None:
    """维度 5：同一模型独立编译 10 次，SHA-256 缓存键必须完全一致。"""
    digests = [_build_mixed_relaxed_graph().content_digest() for _ in range(10)]
    assert len(set(digests)) == 1


@pytest.mark.parametrize("batch,seq_len", [(1, 1), (1, 7), (2, 5), (3, 3)])
def test_one_compile_many_shapes_mini_llama(batch: int, seq_len: int) -> None:
    """维度 3：只编译一次符号图，刻意选取奇数/质数长度 (7, 5, 3) 校验泛化正确性。"""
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
    # 省略输入构造... 断言每组 (batch, seq_len) 均满足 cos_sim > 0.999999 且 max_diff < 1e-6


def test_side_effect_chain_is_strictly_linear_in_llm() -> None:
    """维度 2：验证 3 层 LLM 的有副作用 custom Op 形成严格串行链 %in_chain -> %ch1 -> %ch2 -> %ch3。"""
    # ... 编译 3 层 MiniLlamaForCausalLM ...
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

### B. 200 轮随机组合图差分 Fuzzer：`tests/python/test_differential_fuzzer.py`

```python
def _run_single_fuzz_case(seed: int) -> None:
    rng = random.Random(seed)  # 固定确定性种子，任何一轮失败都能用同一个 seed 秒级复现！
    dev = DeviceRef.NPU(0)
    num_steps = rng.randint(5, 10)
    cur_dim = 8

    x_ty = TensorType(DType.f32, ["batch", cur_dim], device=dev)
    weights, shadow_ops = {}, []

    with Graph(f"fuzz_{seed}", [x_ty]) as g:
        (cur,) = g.inputs
        for step in range(num_steps):
            # 随机串联 8 类高频算子，重点测试 reshape(-1) + 负轴 transpose + 广播的组合交互！
            choice = rng.choice([
                "bcast_add_1d", "bcast_mul_1d", "self_add", "silu",
                "rms_norm", "matmul", "reshape_transpose_roundtrip", "softmax",
            ])
            if choice == "reshape_transpose_roundtrip":
                factor = 2 if cur_dim % 2 == 0 else 1
                r = ops.reshape(cur, ["batch", -1, factor])
                t = ops.transpose(r, [0, -1, 1])
                cur = ops.reshape(t, ["batch", cur_dim])
                shadow_ops.append(("reshape_transpose_roundtrip", {"factor": factor, "dim": cur_dim}))
            # ... 其余算子分支同步记录到 shadow_ops ...
        g.output(cur)

    # 1. 断言零 aether_r 残留、零 -1 残留、流水线幂等
    ir = g.build_ir(run_pipeline=True)
    assert not any(op.name.startswith("aether_r.") for op in ir.ops)
    assert "#aether_sh.const<-1>" not in ir.dump_mlir()
    assert ir.run_frontend_pipeline().content_digest() == ir.content_digest()

    # 2. 用同一份符号编译图分别在 batch=1 与 batch=3 两个动态维度下与独立 shadow 参考引擎对拍！
    interp = AetherInterpreter(ir, weights=weights)
    for batch in (1, 3):
        x_in = RefTensor.randn((batch, 8), seed=seed * 997 + batch, scale=0.3)
        actual = interp.execute(x_in)[0]
        ref = _eval_shadow_ops(x_in, shadow_ops, weights, batch)
        cos_sim, max_diff = PrecisionDebugger.compare(actual, ref)
        assert cos_sim > 0.999999 and max_diff < 1e-5
```

### C. C++ Bytecode 往返与幂等性校验：`compiler/tools/aether-contract-test/aether_contract_test.cpp`

```cpp
// 1. 首次运行前端流水线 -> 导出文本 IR 与 SHA-256 指纹
if (failed(pm.run(*mod)) || failed(verify(*mod))) return 1;
std::string irOnce = printModule(*mod);
auto digestOnce = aether::contract::computeContentDigest(*mod);

// 2. 二次运行前端流水线 -> 验证 C++ 侧同样严格幂等
if (failed(pm.run(*mod)) || failed(verify(*mod))) return 1;
if (irOnce != printModule(*mod) || *digestOnce != *aether::contract::computeContentDigest(*mod))
  return 1;

// 3. .aetherbc 二进制无损往返验证 (write -> read -> verify -> 文本与指纹全等)
std::string bcBytes;
llvm::raw_string_ostream bcOs(bcBytes);
if (failed(aether::contract::writeAetherBytecode(*mod, bcOs))) return 1;
bcOs.flush();

auto reloaded = aether::contract::readAetherBytecode(&ctx, bcBytes);
if (!reloaded || failed(verify(*reloaded))) return 1;
if (irOnce != printModule(*reloaded) || *digestOnce != *aether::contract::computeContentDigest(*reloaded))
  return 1;
```

---

## 3. 难点与工程注意事项（真实测试踩坑总结）

1. **Bash 管道测负向 `aether-opt` 时的经典大坑（`tests/CMakeLists.txt`）**：
   - 千万不要写成 `! aether-opt bad.mlir 2>&1 | FileCheck bad.mlir`！在 Bash 里，`!` 取反的是**整条管道最后一个命令（`FileCheck`）的退出码**——结果 `FileCheck` 匹配成功返回 `0`，被 `!` 一取反反而让 `ctest` 误报失败！
   - 正确写法是先捕获 `aether-opt` 的输出与退出码 `rc`：
     ```bash
     set +e
     out=$(aether-opt bad.mlir 2>&1)
     rc=$?
     if [ $rc -eq 0 ]; then echo 'Expected non-zero exit code'; exit 1; fi
     printf '%s\n' "$out" | FileCheck-19 bad.mlir
     ```
2. **Python 3.10 动态导入含 `@dataclass` + `from __future__ import annotations` 的脚本坑**：
   - 用 `importlib.util.module_from_spec(spec)` 动态加载教程脚本时，必须在 `spec.loader.exec_module(mod)` **之前**执行 `sys.modules[spec.name] = mod`，否则 Python 3.10 的 `dataclasses._is_type` 查 `sys.modules.get(cls.__module__)` 会拿到 `None` 并抛出 `AttributeError`。
3. **为什么 Fuzzer 必须用固定种子 `seed = 0..199` 而不是 `random.seed()` 随机时间？**
   - 商业 CI 最怕“偶发红灯（Flaky Test）”。确定性种子序列既覆盖 200 种高多样性拓扑组合，又能保证一旦某轮失败，任何同事在本地直接调用 `_run_single_fuzz_case(42)` 就能 100% 稳定复现调试。

---

## 4. 一键运行验证（本机已全部跑通）

```bash
# 1. Python 全量 17 项门禁（含 200 轮随机图 Fuzz = 400 次动态执行，实测 1.21s 全绿）
PYTHONPATH=python python3 -m pytest -v tests/python/

# 2. C++ MLIR 与 Bytecode 往返门禁（安装 libmlir-19-dev 并 cmake --build build 后执行）
ctest --test-dir build --output-on-failure
```
