# 4.3 节：前端正确性六维验证体系与自动化测试精讲

## 1. 这节课做什么

在没有 NPU 芯片后端的情况下，系统化建立商业级前端的 **六维正确性验证门禁**，把“跑通一个 Demo”升级为“可量化的工程可信度”：

```text
维度 1: 正/负向 Verifier 门禁   ──▶ 非法 IR (跨设备/K错配/-1/重复轴) 100% 拦截
维度 2: Pass 幂等性与副作用保序 ──▶ Pipeline(Pipeline(G)) == Pipeline(G)，Chain 严密串行
维度 3: 1 编译 × N 形状泛化     ──▶ 单份符号图覆盖 batch=1/2/3 × seq=1/3/5/7 + 符号冲突必报
维度 4: 三级数值精度对拍        ──▶ Prefill + 多步 Decode 误差 < 1e-6 (CosSim > 0.999999)
维度 5: 确定性与 Bytecode 往返  ──▶ 10 次编译指纹一致 + .aetherbc 写回读出无损 + Python 行号透传
维度 6: 200 轮随机图差分 Fuzz   ──▶ 随机组合 5~10 算子 × 2 动态 batch = 400 次自动差分对拍
```

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `tests/python/test_verification_invariants.py` | 幂等性、10 次编译确定性、1 编译 × 4 组 `(batch, seq_len)` 矩阵、负向契约、源码行号与 Chain 串行校验。 |
| `tests/python/test_differential_fuzzer.py` | 200 轮确定性种子随机图生成器，覆盖广播/批量 Matmul/`-1` Reshape/负轴 Transpose/RMSNorm/SiLU/Softmax 差分对拍。 |
| `compiler/tools/aether-contract-test/aether_contract_test.cpp` | C++ 侧验证前端流水线幂等性、`.aetherbc` 字节码无损往返及 SHA-256 指纹一致性。 |
| `tests/mlir/verify_invalid_*.mlir` & `idempotent_pipeline.mlir` | C++ `aether-opt` 负向 Verifier 拦截与二次运行幂等 `FileCheck` 套件。 |
| `tests/CMakeLists.txt` | 将 C++ 往返测试与全部 8 份 MLIR `FileCheck` 用例注册进 `ctest`。 |

## 3. 分函数深度精讲

### 3.1 `test_pipeline_idempotency_basic_and_llm()` & `test_compilation_determinism_ten_runs()`
- **幂等性验证**：对混合宽松算子图和完整 Mini-Llama 均连续跑两次 `run_frontend_pipeline()`，同时断言文本 IR 与 SHA-256 `content_digest()` 完全相等——专门抓“Pass 反复插入冗余 `broadcast_to` 或改写符号名”的收敛性 Bug。
- **确定性验证**：独立编译 10 次比较指纹集合长度 `len(set(digests)) == 1`，专门防范 Python `set` 迭代无序导致的编译缓存失效。

### 3.2 `test_one_compile_many_shapes_mini_llama(batch, seq_len)`
- 用 `@pytest.mark.parametrize` 覆盖 `(1,1)`、`(1,7)`、`(2,5)`、`(3,3)` 四组含奇数/质数维度的输入，校验同一份符号编译图 `[batch, seq_len]` 无需重编即可全量通过 Golden 数值对拍。

### 3.3 `test_negative_symbol_conflict_and_static_mismatch()` & `test_negative_contract_violations_are_rejected()`
- **负向测试核心价值**：验证编译器**“该拒绝时绝不放行”**——涵盖共享符号绑定冲突（`batch=2` vs `batch=3`）、静态维不匹配、未过流水线的 `aether_r` 图直喂解释器、双 `-1` Reshape、K 维错配 Matmul、以及手工篡改违反无广播契约的 `aether.add`。

### 3.4 `test_side_effect_chain_is_strictly_linear_in_llm()`
- 检查 3 层 LLM 的全部 `aether.custom` 算子：第 1 层吃 `%in_chain` 产 `%ch1`，第 2 层吃 `%ch1` 产 `%ch2`，第 3 层吃 `%ch2` 产 `%ch3`，且图出口返回 `%ch3`——用结构不变量证明 KV Cache 写序零断裂。

### 3.5 `_run_single_fuzz_case(seed)`（`test_differential_fuzzer.py`）
- **为什么随机图差分测试如此有效？** 单独测 `reshape(-1)` 或 `transpose(-1)` 往往都正常，但随机串联 `bcast_add → reshape(-1) → transpose(-1) → matmul → rms_norm → softmax` 时，一旦任何环节漏掉 SSA 类型传播或广播展开，立刻在 200 轮 × 2 个动态 batch（400 次执行）中现形！

### 3.6 `main()`（`aether_contract_test.cpp`）
- 在 C++ 层直接跑完三连验证：`buildFrontendPipeline` 首次运行 → 二次运行幂等比对 → `writeAetherBytecode` 写 `.aetherbc` → `readAetherBytecode` 读回 → `verify` + 文本与 SHA-256 全等比对。

## 4. 一键运行全部验证门禁

```bash
# 1. Python 全量验证门禁（含单测、不变量、4 组动态 LLM 矩阵与 200 轮随机图 Fuzz）
PYTHONPATH=python python3 -m pytest -v tests/python/

# 2. C++ MLIR 与 Bytecode 往返门禁（安装 libmlir-19-dev 并 cmake --build build 后执行）
ctest --test-dir build --output-on-failure
```
