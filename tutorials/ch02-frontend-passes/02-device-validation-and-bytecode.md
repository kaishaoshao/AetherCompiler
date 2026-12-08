# 2.2 节：`ValidateDevices`、`.aetherbc` 字节码、SHA-256 指纹与 `aether-opt`（分函数精讲）

## 1. 这节课做什么

打通硬件无关前端流水线的“最后三公里”：
1. `ValidateDevicesPass`：守住设备归属门禁（跨设备必须显式 `aether.transfer`）；
2. `FrontendPipeline`：用一条 `--aether-frontend-pipeline` 串联全部前端 Pass；
3. `Contract/Bytecode`：把验证通过的 Layer 1 IR 序列化为带版本号的 `.aetherbc` 二进制流并计算 SHA-256 缓存指纹；
4. `aether-opt`：独立命令行调试与回归测试工具。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `compiler/lib/Transforms/ValidateDevices.cpp` | 实现逻辑设备一致性检查 Pass。 |
| `compiler/lib/Transforms/FrontendPipeline.cpp` | 组装并注册 `--aether-frontend-pipeline`。 |
| `compiler/lib/Contract/Bytecode.cpp` | 实现 `.aetherbc` 读写与确定性 SHA-256 指纹计算。 |
| `compiler/tools/aether-opt/aether-opt.cpp` | 组装 MLIR-opt 风格的独立前端命令行工具。 |

## 3. 分函数深度精讲

### 3.1 `getDeviceOfType(Type ty)` & `ValidateDevicesPass::runOnOperation()`（`ValidateDevices.cpp`）
- **`getDeviceOfType()`**：统一从 `aether::TensorType`、`aether::BufferType`、`aether::OpaqueType` 中提取 `DeviceRefAttr`；对于 `!aether.chain` 等无设备辅助类型返回 `std::nullopt`。
- **`runOnOperation()`**：
  1. `module.walk(...)` 遍历所有 Op，跳过容器/终结符及显式跨设备算子 `TransferOp`；
  2. 记录该 Op 首个带设备类型的操作数/结果作为 `expectedDevice`；
  3. 一旦后续操作数或结果的设备与之不一致，立刻 `op->emitOpError("cross-device ...")` 并置 `hasError = true`，最终调用 `signalPassFailure()` 阻止非法图进入下游。

### 3.2 `buildFrontendPipeline(OpPassManager &pm)` & `registerFrontendPasses()`（`FrontendPipeline.cpp`）
- **流水线编排顺序（不可随意颠倒）**：
  1. `createLegalizeRelaxedOps()`：先把全部 `aether_r` 降级到 `aether`；
  2. `pm.addNestedPass<GraphOp>(createCanonicalizerPass())` + `createCSEPass()`：在每个 `aether.graph` 内部做规范化与纯算子去重（`Pure` 算子安全合并，带 `Chain` 的有副作用算子自动受保护）；
  3. `createValidateDevices()`：作为出口门禁确认最终图设备合法。
- **`registerFrontendPasses()`**：通过 `mlir::PassPipelineRegistration<>` 注册 `--aether-frontend-pipeline`，供 `aether-opt` 命令行和 C++ 绑定层共同复用。

### 3.3 `writeAetherBytecode()`、`readAetherBytecode()`、`computeContentDigest()`（`Bytecode.cpp`）
- **`writeAetherBytecode(module, os)`**：构造 `BytecodeWriterConfig("aether-frontend-v0.1")`，调用 MLIR 官方 `writeBytecodeToFile` 写入紧凑二进制格式，供未来未知 NPU 中后端稳定读取。
- **`readAetherBytecode(ctx, bytes)`**：基于 `parseSourceString<ModuleOp>` 自动识别 MLIR Bytecode 或文本 IR，实现无损往返加载。
- **`computeContentDigest(module)`**：先将模块序列化为规范字节码缓冲，再送入 `llvm::SHA256` 生成 64 位小写十六进制指纹，作为商业推理服务中的**编译缓存键（Cache Key）**。

### 3.4 `main()`（`aether-opt.cpp`）
- 注册 `Canonicalizer`、`CSE` 及 `aether::registerFrontendPasses()`；
- 仅向 `DialectRegistry` 装载 L0/L1/L2 三个前端方言，不引入任何硬件后端方言，保证工具轻量、启动毫秒级。

## 4. 验证步骤

```bash
# 验证跨设备非法图被 ValidateDevices 拦截
not ./build/compiler/tools/aether-opt/aether-opt tests/mlir/validate_device_mismatch.mlir --aether-validate-devices 2>&1 \
  | FileCheck-19 tests/mlir/validate_device_mismatch.mlir
```
