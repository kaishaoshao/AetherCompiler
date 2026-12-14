# Chapter 17：前后端零依赖交接闭环（`.aetherbc` → `AetherToLinalg` → LLVM x86_64 `.so` 真机执行）

> 本章对应路线 2（**Midend/Backend Decoupled Handoff**）的完整工程样板，全部代码位于严格隔离的 `compiler/lib/Conversion/AetherToLinalg/` 与 `midend-demo/`，证明**未来 NPU 中后端团队无需接触前端 Python SDK 或 PyTorch，仅消费冻结的 `.aetherbc` (ABI v1.0) + `weights_plan.json` 即可一路编成原生可执行机器码并比特级对齐前端参考结果**。

---

## 1. 为什么工业编译器必须按 `.aetherbc` + `weights_plan.json` 切割边界？

当自研 NPU 芯片微架构仍在演进时，最容易导致研发停滞的错误是把“前端建模 / 图优化”与“后端 Tiling / Bufferization / 指令选择”耦合在一起。AetherCompiler 采用与 Modular MAX / IREE 同级的**双文件交接契约**：

1. **前端交付物**：`<model>.aetherbc`（强类型 Layer-1 MLIR Bytecode，ABI v1.0）+ `<model>.weights_plan.json`（L3 转置/融合离线打包计划）。
2. **中后端消费端**：只依赖 `aether-opt --aether-to-linalg`（或芯片团队复制改造的 `AetherToMyNPU`）与下游 LLVM/NPU 工具链，完全零 Python 前端依赖！

---

## 2. 核心 C++ 降级设计（`compiler/lib/Conversion/AetherToLinalg/AetherToLinalg.cpp`）

### 2.1 Pre-Pass：外部权重参数提升与 `!aether.chain` 剥离（`hoistExternalWeightsToGraphArgs`）

在进入 DialectConversion 之前，中后端预处理完成两件关键工作：
- **剥离 `!aether.chain`**：上游 `mlir-opt` 不认识自定义 `!aether.chain` 类型；纯图中无副作用算子，直接移除未使用的 chain 参数与返回值，使降级产物达到 **100% 标准 MLIR（零 `aether.*` 算子、零 `!aether.*` 类型）**。
- **外部权重提升（External Weight Hoisting）**：按确定性顺序去重收集全部 `aether.constant.external`，追加为 `func.func` 末尾参数，并在函数属性记录：
  ```mlir
  attributes {
    aether.num_user_inputs = 2 : i64,
    aether.weight_args = ["moe.norm.weight", "moe.experts.gate_up_proj#transpose_0_2_1", "moe.experts.down_proj#transpose_0_2_1"]
  }
  ```
  这样大权重永远不内嵌到 IR 或机器码中，Runtime 在加载期按 `aether.weight_args` 顺序零拷贝绑定显存/HBM 指针即可。

### 2.2 3D 融合专家 `aether.grouped_matmul` → 零循环堆分配的 `scf.for + linalg.matmul`

```cpp
// LowerGroupedMatmulOp 核心思路（支持空专家与零循环内堆分配）：
//   %filled = linalg.fill(0.0, tensor.empty(%M))
//   scf.for %e = 0 to %E iter_args(%acc = %filled):
//     %s = offsets[%e]; %t = offsets[%e + 1]; %len = %t - %s
//     scf.if (%len > 0):
//       %x_slice   = tensor.extract_slice %lhs[%s, 0][%len, K][1, 1]
//       %w_slice   = tensor.extract_slice %rhs[%e, 0, 0][1, K, N][1, 1, 1]
//       // 直接从已清零的 %acc 提取目标切片，one-shot-bufferize 识别为 100% 原地写入！
//       %dst_slice = tensor.extract_slice %acc[%s, 0][%len, N][1, 1]
//       %y_mm      = linalg.matmul ins(%x_slice, %w_slice) outs(%dst_slice)
//       %updated   = tensor.insert_slice %y_mm into %acc[%s, 0][%len, N][1, 1]
//       scf.yield %updated
//     else:
//       scf.yield %acc
```

**难点与避坑指南**：
- 如果在 `scf.if` 内新建 `tensor.empty(%len)`，bufferization 会为每个专家在循环内动态 `malloc`；直接对已清零且各专家区间互斥的 `%acc` 做 `extract_slice -> linalg.matmul(outs=dst_slice) -> insert_slice`，`--one-shot-bufferize` 即可零拷贝原地写入！

### 2.3 `aether.quant.dequantize` (`fp8_ue8m0`) → IEEE-754 单指令解码

对于 DeepSeek-V4 / V4.1 的 `UE8M0` 纯指数缩放因子 $2^{e - 127}$（$e \in [1, 254]$），不需要调用昂贵的 `powf(2.0, e - 127)`：

```cpp
// IEEE-754 float32 指数位位于 [30:23]（bias = 127），尾数全 0 即精确表示 2^(e - 127)！
Value e32  = nb.create<arith::ExtUIOp>(nloc, nb.getI32Type(), sRaw);
Value c23  = nb.create<arith::ConstantIntOp>(nloc, 23, 32);
Value bits = nb.create<arith::ShLIOp>(nloc, e32, c23);
Value sF32 = nb.create<arith::BitcastOp>(nloc, f32Ty, bits);
```

该序列在 CPU / NPU 标量与向量单元上均只需要 **1 条左移 + 0 开销寄存器重解释**，零 `libm` 依赖且比特级精确！

---

## 3. 独立中后端编译管线与 C ABI Runtime（`midend-demo/`）

### 3.1 关键 Pass 顺序坑点（`midend-demo/compile_bc_to_so.py`）

1. **`--buffer-results-to-out-params=hoist-static-allocs=false`**：将函数返回的 `memref` 自动改写为调用方传入的输出指针参数，彻底消除函数内部 `malloc` 泄漏与复杂 C struct 返回值 ABI 问题。
2. **`--expand-strided-metadata` 必须在 `--lower-affine` 之前**：`expand-strided-metadata` 会展开 `subview` 偏移并生成新的 `affine.apply`，若 `--lower-affine` 放前面会导致 `mlir-translate` 报 `Dialect 'affine' not found`。
3. **链接 `libmlir_c_runner_utils.so`**：`memref.copy` 降级生成的 `memrefCopy` 符号位于 `/usr/lib/llvm-19/lib/libmlir_c_runner_utils.so`，通过 `-L/usr/lib/llvm-19/lib -Wl,-rpath,/usr/lib/llvm-19/lib -lmlir_c_runner_utils` 链接后即可直接生成独立 `.so`。

### 3.2 纯 `ctypes + numpy` 独立执行（`midend-demo/run_so_runtime.py`）

`StandaloneAetherSoRuntime` 不导入任何 `aether` 或 `torch` 模块：读取 `*.runtime_abi.json` + `*.weights_plan.json`，用纯 NumPy 执行离线权重转置/拼接，按 MLIR `StridedMemRefType<T, R>` 布局构造指针，直接调用 `lib<name>.so` 导出的 `_mlir_ciface_<graph_name>`！

---

## 4. 一键复现与实测指标

```bash
# 1. 运行端到端双负载交接演示（.aetherbc -> LLVM x86_64 .so -> ctypes 真机执行对拍）
.venv/bin/python -B midend-demo/demo_e2e_handoff.py

# 2. 运行自动化门禁（26/26 CTest + LLVM .so Pytest）
ctest --test-dir build --output-on-failure
.venv/bin/python -B -m pytest tests/python/test_midend_handoff_llvm_cpu.py -v
```

| 交接负载（仅消费 `.aetherbc` + `weights_plan.json`） | `weight_plan` 项 | 编至 `.so` 耗时 | 原生 x86_64 执行耗时 | vs 前端解释器对拍 |
|---|---:|---:|---:|---|
| **Workload A**：`RMSNorm` + 3D `GroupedExpertSwiGLU`（4 专家含空专家 #1） | 2 (`#transpose_0_2_1`) | `445.7 ms` | `0.790 ms` | **`CosSim=1.000000, MaxAbsDiff=9.54e-07`** |
| **Workload B**：`RMSNorm` + 量化转置折叠 `UE8M0` Linear（IEEE-754 移位解码） | 2 (`#transpose_1_0`) | `258.2 ms` | `0.215 ms` | **`CosSim=1.000000, MaxAbsDiff=4.58e-05`** |
