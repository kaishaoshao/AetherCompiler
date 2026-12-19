# 2.2 节：`ValidateDevices`、`.aetherbc` 字节码、SHA-256 指纹与 `aether-opt`（完整代码 + 难点拆解）

## 1. 这节课做什么

打通前端编译器与未来未知 NPU 中后端之间的**稳定二进制契约边界**：
1. **`ValidateDevicesPass`**：禁止未显式插入 `aether.transfer` 的跨设备算子；
2. **`FrontendPipeline`**：组装 `--aether-frontend-pipeline`（合法化 → 图内规范化/CSE → 设备门禁）；
3. **`Contract/Bytecode`**：把验证通过的 Layer 1 IR 序列化为带版本号的 `.aetherbc` 并计算 SHA-256 缓存键；
4. **`aether-opt`**：轻量独立命令行工具，用于日常调试和 `FileCheck` 回归。

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `src/frontend/lib/Transforms/ValidateDevices.cpp` | 逻辑设备一致性检查 Pass。 |
| `src/frontend/lib/Transforms/FrontendPipeline.cpp` | 编排并注册 `--aether-frontend-pipeline`。 |
| `src/frontend/lib/Contract/Bytecode.cpp` | `.aetherbc` 读写与确定性 SHA-256 指纹。 |
| `src/tools/aether-opt/aether-opt.cpp` | 前端独立优化器 CLI 入口。 |

### A. 跨设备门禁：`src/frontend/lib/Transforms/ValidateDevices.cpp`

```cpp
#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"

namespace aether {
#define GEN_PASS_DEF_VALIDATEDEVICES
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

// 辅助函数：从各类带设备归属的 Aether 类型中统一提取 DeviceRefAttr。
// 对于 !aether.chain、index 等无设备概念的类型返回 std::nullopt，自动忽略。
static std::optional<DeviceRefAttr> getDeviceOfType(Type ty) {
  if (auto t = dyn_cast<aether::TensorType>(ty)) return t.getDevice();
  if (auto b = dyn_cast<aether::BufferType>(ty)) return b.getDevice();
  if (auto o = dyn_cast<aether::OpaqueType>(ty)) return o.getDevice();
  return std::nullopt;
}

struct ValidateDevicesPass
    : public impl::ValidateDevicesBase<ValidateDevicesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool hasError = false;

    // 深度遍历整个模块的所有算子。
    module.walk([&](Operation *op) {
      // 【注意事项】必须豁免容器/终结符以及唯一合法的跨设备算子 TransferOp！
      // ChainCreateOp 仅做依赖汇聚，也不执行真实张量计算，同样豁免。
      if (isa<ModuleOp, GraphOp, OutputOp, TransferOp, ChainCreateOp>(op))
        return;

      std::optional<DeviceRefAttr> expectedDevice;
      auto checkType = [&](Type ty, StringRef role) {
        auto dev = getDeviceOfType(ty);
        if (!dev) return;
        if (!expectedDevice) {
          expectedDevice = *dev;
          return;
        }
        if (*dev != *expectedDevice) {
          // 直接借助 op->emitOpError 自动带出该 Op 挂载的 Python FileLineColLoc！
          op->emitOpError("cross-device ") << role << " detected: expected "
                                           << *expectedDevice << ", got " << *dev
                                           << "; insert explicit aether.transfer";
          hasError = true;
        }
      };

      for (Type ty : op->getOperandTypes()) checkType(ty, "operand");
      for (Type ty : op->getResultTypes()) checkType(ty, "result");
    });

    if (hasError)
      signalPassFailure();
  }
};

} // namespace
```

### B. 流水线组装：`src/frontend/lib/Transforms/FrontendPipeline.cpp`

```cpp
#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"

#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace aether {

#define GEN_PASS_REGISTRATION
#include "aether/Transforms/Passes.h.inc"

void buildFrontendPipeline(mlir::OpPassManager &pm) {
  // Step 1: 彻底消除全部宽松层 aether_r 算子 -> 严格 aether
  pm.addPass(createLegalizeRelaxedOps());

  // Step 2: 【工程亮点】使用 addNestedPass<GraphOp> 仅在每张计算图内部并行执行
  //         Canonicalizer 与 CSE！当 Module 里有多个子图时，MLIR 多线程调度器
  //         可自动并发优化各个 GraphOp，且不会误跨图合并常量。
  pm.addNestedPass<GraphOp>(mlir::createCanonicalizerPass());
  pm.addNestedPass<GraphOp>(mlir::createCSEPass());

  // Step 3: 出口门禁，确保最终交付给下游的纯 aether IR 设备归属 100% 合法。
  pm.addPass(createValidateDevices());
}

void registerFrontendPasses() {
  registerAetherTransformsPasses();
  mlir::PassPipelineRegistration<>(
      "aether-frontend-pipeline",
      "Run the full hardware-agnostic Aether frontend compilation pipeline",
      buildFrontendPipeline);
}

} // namespace aether
```

### C. `.aetherbc` 字节码与 SHA-256 指纹：`src/frontend/lib/Contract/Bytecode.cpp`

```cpp
#include "aether/Contract/Bytecode.h"

#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;

namespace aether::contract {

// 写出带版本标识的紧凑 MLIR Bytecode，作为交付给未知 NPU 中后端的稳定二进制契约。
LogicalResult writeAetherBytecode(ModuleOp module, llvm::raw_ostream &os) {
  BytecodeWriterConfig config(kAetherBytecodeProducer); // "aether-frontend-v0.1"
  return writeBytecodeToFile(module, os, config);
}

// 从二进制字节码（或文本 MLIR）无损反序列化回 ModuleOp。
OwningOpRef<ModuleOp> readAetherBytecode(MLIRContext *ctx, llvm::StringRef bytes) {
  ParserConfig parseConfig(ctx);
  return parseSourceString<ModuleOp>(bytes, parseConfig);
}

// 计算模块确定性 SHA-256 指纹（用于商业部署时的编译缓存键，避免重复编译大模型）。
FailureOr<std::string> computeContentDigest(ModuleOp module) {
  std::string buffer;
  llvm::raw_string_ostream os(buffer);
  // 【注意】基于规范化 Bytecode 而不是文本格式做哈希：
  // Bytecode 去除了空白与局部 SSA 编号文本差异，序列化速度快 5~10 倍且格式紧凑稳定。
  if (failed(writeAetherBytecode(module, os)))
    return failure();
  os.flush();

  llvm::SHA256 hasher;
  hasher.update(buffer);
  return llvm::toHex(hasher.final(), /*LowerCase=*/true);
}

} // namespace aether::contract
```

### D. 命令行入口：`src/tools/aether-opt/aether-opt.cpp`

```cpp
int main(int argc, char **argv) {
  // 显式注册上游通用 Pass（Canonicalizer/CSE）及全部 Aether 前端 Pass 与流水线。
  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  aether::registerFrontendPasses();

  // 仅注册 L0/L1/L2 三个前端方言，不链接任何硬件后端库，工具体积小、启动毫秒级。
  mlir::DialectRegistry registry;
  registry.insert<aether::sh::AetherSHDialect,
                  aether::AetherDialect,
                  aether::r::AetherRDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Aether Frontend MLIR Optimizer\n", registry));
}
```

---

## 3. 难点与工程注意事项

1. **为什么 `ValidateDevicesPass` 要在收集全部错误后再 `signalPassFailure()`，而不是遇到第一个错就 `return`？**
   - 商业用户一次写错 3 处设备时，一次性把 3 处带 Python 行号的错误全报出来，比修一处再编一次体验好得多。所以循环里只置 `hasError = true`，遍历结束后统一 `signalPassFailure()`。
2. **为什么不要在 `ValidateDevicesPass` 中直接自动插入 `aether.transfer`？**
   - 跨设备搬运（PCIe / 片间互联）代价极高！编译器前端偷偷替用户插跨卡拷贝往往导致性能断崖却浑然不知。**显式报错要求用户在模型侧明确调用 `transfer`（或由显式 `aether.sharding` Pass 统一规划）** 是 Modular MAX 的最佳实践。
3. **关于 `computeContentDigest` 的确定性隐患**：
   - 如果 IR 里挂了绝对路径的 `FileLineColLoc`（比如不同 CI 机器路径不同 `/home/alice/...` vs `/home/bob/...`），Bytecode 会随之变化导致缓存未命中。后续在生产缓存模式下，可以在计算 Digest 前开启 `BytecodeWriterConfig::setDesiredBytecodeVersion` 并剥离绝对路径前缀（转为相对路径），确保跨机器共享缓存 100% 命中。

---

## 4. 验证步骤

```bash
# 安装 libmlir-19-dev 并编译后，一次性运行 C++ Contract 往返 + 全部 MLIR FileCheck 门禁
ctest --test-dir build --output-on-failure
```
