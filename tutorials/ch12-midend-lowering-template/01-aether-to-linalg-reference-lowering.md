# 第 12 章 · 小节 01：中后端契约演练——严格隔离的 `AetherToLinalg` 参考 Lowering 模板

> **状态标记**：`[已验证]`（已实测通过 `ctest -R mlir_conv_aether_to_linalg`，`aether-opt --aether-frontend-pipeline --aether-to-linalg` 零 `aether.*` 残留且通过 MLIR-19 标准 Verifier）
> **本节源码文件**：
> - `compiler/include/aether/Conversion/{CMakeLists.txt,Passes.td,Passes.h}`
> - `compiler/lib/Conversion/AetherToLinalg/{CMakeLists.txt,AetherToLinalg.cpp}`
> - `tests/mlir/conversion/aether_to_linalg.mlir`

---

## 本节学习目标

1. **严守中后端文件隔离规范**：让参考中后端（以及未来真实芯片 NPU 中后端）在物理目录与 CMake 依赖图上**彻底单向依赖 Layer 1 `aether` 契约**，绝不反向污染前端 L0–L3 与 `nanobind` 绑定库！
2. **完整演练 `.aetherbc` / `aether` 被中后端消费的全过程**：将符号张量 `!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>` 转换为标准 MLIR `tensor<?x16xf32>`，并将 `aether.graph / matmul / add / sub / mul / div / scale / relu / silu / transpose / output` 全部降级为标准 MLIR `func + tensor + linalg + arith + math`。

---

## Step 1：严格的目录与 CMake 依赖隔离规范

```text
compiler/
├── include/aether/
│   ├── Dialect/                  # L0 aether_sh, L1 aether, L2 aether_r（纯前端，零 Linalg 依赖）
│   ├── Contract/                 # L1 .aetherbc & SHA-256
│   ├── Transforms/               # L3 硬件无关前端优化（零 Linalg 依赖）
│   └── Conversion/               # [独立隔离] 中后端 Conversion 声明
│       ├── CMakeLists.txt
│       ├── Passes.td
│       └── Passes.h
├── lib/
│   ├── Dialect/                  # 不允许 link AetherToLinalg
│   ├── Transforms/               # 不允许 link AetherToLinalg
│   └── Conversion/               # [独立隔离] 只单向依赖 AetherDialect + 目标方言
│       └── AetherToLinalg/
│           ├── CMakeLists.txt
│           └── AetherToLinalg.cpp
tests/mlir/
├── ...                           # 纯前端测试
└── conversion/                   # [独立隔离] 中后端 Lowering 测试
    └── aether_to_linalg.mlir
```

> **未来芯片 NPU 团队如何接入？**
> 只需复制 `compiler/lib/Conversion/AetherToLinalg/` 为 `compiler/lib/Conversion/AetherToMyNPU/`，将 `target.addLegalDialect<...>()` 替换为自研 NPU 方言（如 `MyNPUDialect`），前端 L0–L6 **一行代码都不用改**！

---

## Step 2：核心类型转换与算子 Lowering 模式（`AetherToLinalg.cpp` 精讲）

1. **类型降级（`convertAetherTensorType`）**：
   - `#aether_sh.const<N>` → 静态整数 `N`；
   - `#aether_sh.sym<...>` / `#aether_sh.expr<...>` → 标准 MLIR `ShapedType::kDynamic`（`?`）；
   - 同时把 `aether.graph` 降为 `func.func` 并保留 `aether.sym_params` 属性元数据供中后端读取。
2. **动态形状空张量构造（`createEmptyLike`）**：
   - 自动遍历 `outTy` 的每个动态维，通过 `tensor.dim` 从输入张量动态提取运行时维度并传给 `tensor.empty`。
3. **算子降级映射表**：
   - `aether.matmul` → `tensor.empty` + `arith.constant 0.0` + `linalg.fill` + `linalg.matmul`
   - `aether.add/sub/mul/div` → `linalg.generic` + `arith.{addf,subf,mulf,divf}`
   - `aether.silu` → `linalg.generic` + `x / (1.0 + math.exp(-x))`
   - `aether.relu` → `linalg.generic` + `arith.maximumf(x, 0.0)`
   - `aether.transpose` → `tensor.empty` + `linalg.transpose`

---

## Step 3：运行验证与真实输出

```bash
./build/compiler/tools/aether-opt/aether-opt \
  tests/mlir/conversion/aether_to_linalg.mlir \
  --aether-frontend-pipeline --aether-to-linalg
```

实测输出（标准 MLIR `func + tensor + linalg + arith + math`，零 `aether.*` 残留）：
```mlir
func.func @mlp_block(%arg0: tensor<?x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<?x32xf32>) -> tensor<?x32xf32> attributes {aether.sym_params = ["batch"]} {
  ...
  %2 = linalg.fill ins(%cst : f32) outs(%0 : tensor<?x32xf32>) -> tensor<?x32xf32>
  %3 = linalg.matmul ins(%arg0, %arg1 : tensor<?x16xf32>, tensor<16x32xf32>) outs(%2 : tensor<?x32xf32>) -> tensor<?x32xf32>
  %4 = linalg.generic ... { arith.addf ... linalg.yield ... }
  %6 = linalg.generic ... { arith.negf ... math.exp ... arith.addf ... arith.divf ... linalg.yield ... }
  return %6 : tensor<?x32xf32>
}
```
