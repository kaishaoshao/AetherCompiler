# 04. MO 图解释器、精度调试器与虚拟芯片抽象设计

> **核心价值**：在未知 NPU 中后端与芯片硬件尚未就绪的阶段，提供**端到端可运行、可数值对拍、可理论性能评估**的完整商业验证闭环。

---

## 1. `aether.interpreter`：面向 Layer 1 契约的参考执行引擎

`aether.interpreter` **严格只消费经过前端 Pass 流水线后的纯 `aether` IR**（严禁直接解释 `aether_r`），充当整个前端契约的“活体黄金检验器”。

### 1.1 执行机制
1. **符号维绑定校验**：根据实际输入张量形状求解 `sym_params`（例如 `{"batch": 1, "seq_len": 16}`），验证所有共享同一符号的输入维度一致。
2. **拓扑执行与强契约断言**：
   - 按拓扑序遍历 `aether.graph` 的每个 `Operation`；
   - 对 `aether.add` / `aether.mul` 等严格算子执行 `assert lhs.shape == rhs.shape`，一旦 `LegalizeRelaxedOps` 漏掉广播，单测第一时间暴露问题；
   - 对 `aether.buffer.*` 直接执行原地内存切片更新（完整模拟 LLM KV Cache 生命周期）；
   - 对 `aether.chain` 执行依赖完备性检查；
   - 对 `aether.custom` 从 `@register_custom_ref("symbol")` 注册表分发参考实现。
3. **双参考计算后端**：
   - **PyTorch 后端（主力）**：原生支持 `bf16` / `fp16` / `fp8` 模拟与可选 CUDA 加速，秒级跑通 Qwen2-0.5B 真实推理；
   - **NumPy 后端（轻量）**：零 PyTorch 依赖，用于轻量 CI 与基础算子单测。

---

## 2. 商业级精度调试器（`PrecisionDebugger`）

基于解释器对每个 `aether` 算子的完整控制权，内置逐层精度排查工具：
- **每算子健康监控**：记录每个输出张量的 `min / max / mean / std / nan_count / inf_count`；
- **Golden 逐节点比对**：与 PyTorch 参考实现逐层计算 `Cosine Similarity`、`Max Abs Error`、`SQNR`；
- **首个发散点定位**：自动定位第一个误差超过阈值的 `aether` Op，直接打印其对应的 **Python 源码文件路径与行号**。

---

## 3. 虚拟芯片能力抽象（`TargetSpec`）与理论 Roofline 分析

芯片微架构定型前，使用声明式 `TargetSpec` JSON/YAML 描述逻辑目标设备，所有前端校验与估算仅通过 `TargetSpec` 只读接口查询：

```yaml
target_name: "virtual_npu_v0"
device_kind: "npu"
num_devices: 8
supported_dtypes: ["f32", "f16", "bf16", "fp8_e4m3fn", "int8", "int4"]
accumulation_dtypes:
  bf16: "f32"
  fp8_e4m3fn: "f32"
  int8: "int32"
constraints:
  max_tensor_rank: 6
  alignment_bytes: 64
reference_envelope:
  peak_bf16_tflops: 256.0
  hbm_bandwidth_gbps: 1600.0
  hbm_capacity_gb: 64.0
```

基于 `aether` IR + `TargetSpec`，前端提供只读静态分析器 `aether.target.analyze(compiled_graph, sym_bindings={"batch": 1, "seq_len": 2048})`：
- 统计模型总 FLOPs、总权重体积、理论激活访存量与算术强度（Arithmetic Intensity）；
- 反向为硬件架构师提供真实 LLM（Prefill vs Decode）的算子占比与带宽瓶颈数据。

---

## 4. 四级商业测试门禁（CI Gate）

| 级别 | 工具与目录 | 覆盖范围 |
| :--- | :--- | :--- |
| **L1: IR 单元测试** | `aether-opt` + `lit` + `FileCheck` (`tests/mlir/`) | 每个 Op Verifier、`aether_r → aether` 合法化、符号化简、Chain 化简、Device 校验 |
| **L2: Python 算子对拍** | `pytest` (`tests/python/`) | 全部 ~115 个 Op 在静态/动态符号形状、多 DType 下的 Interpreter vs PyTorch 精度测试 |
| **L3: 教程与 LLM 端到端回归** | `pytest` (`tests/e2e/` & `tutorials/`) | 所有 7 章教程脚本 + Mini-Llama Prefill/Decode 精度门禁（`CosSim > 0.9999`）+ `.aetherbc` 往返读写 |
| **L4: 构图性能门禁** | `tests/benchmarks/` | 32 层 Transformer 构图 + 前端 Pass 全链路耗时 `< 1.5s` |
