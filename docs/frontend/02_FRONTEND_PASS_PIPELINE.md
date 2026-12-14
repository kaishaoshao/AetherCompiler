# 02. 硬件无关前端编译流水线与 `.aetherbc` 契约规范

> **核心目标**：将任意合法的 `aether_r` + `aether` 混合输入图，经过一组确定性、幂等、硬件无关的 C++ MLIR-19 Pass，输出**零 `aether_r` 残留、符号约束简化、设备合法**的纯 `aether` IR，并序列化为带 ABI 版本号与 `aether.weight_plan` 的 `.aetherbc` 契约。

---

## 1. 已实装的 C++ MLIR-19 Pass 体系与流水线

```mermaid
flowchart LR
    IN["Input IR<br/>(aether_r + aether)"] --> C0["SimplifyWithConstraints<br/>校矛盾 + 整除/上下界归约"]
    C0 --> S1["LegalizeRelaxedOps<br/>100% 消除 aether_r"]
    S1 --> OPT{"是否开启<br/>--aether-opt-pipeline?"}
    OPT -- "是" --> F1["FoldExternalWeightTranspose（含穿透 `aether.quant.dequantize` 同步折叠量化权重与 `UE8M0` scale 并交换 `group_shape` 的 `FoldQuantDequantizeTransposePattern`）<br/>写 aether.weight_plan(transpose)"]
    F1 --> F2["FuseHorizontalMatmul<br/>QKV/Gate+Up 合并 + 写 weight_plan(concat)"]
    F2 --> S2
    OPT -- "否" --> S2["EliminateIdentityOps<br/>消冗余 Broadcast/Reshape/Cast/Scale/Transpose"]
    S2 --> S3["Canonicalize + CSE<br/>死权重清理与公共子表达式消除"]
    S3 --> S4["ValidateDevices<br/>跨设备强门禁 (含 Region 内遍历)"]
    S4 --> OUT[".aetherbc (ABI v1.0)<br/>+ aether.weight_plan<br/>+ SHA-256 ContentDigest"]
```

### 1.1 全部已注册 Pass 与命令行开关（`aether-opt` & `aether._core`）

| Pass / Pipeline | CLI 开关 | 核心职责与实测不变量 |
| :--- | :--- | :--- |
| **标准前端流水线** | `--aether-frontend-pipeline` | `LegalizeRelaxedOps → EliminateIdentityOps → Canonicalize + CSE → ValidateDevices`，满足严格幂等性 |
| **激进图优化流水线** | `--aether-opt-pipeline` | 在标准流水线上叠加 `FoldExternalWeightTranspose` + `FuseHorizontalMatmul`，自动生成模块级 `aether.weight_plan` |
| **L0 约束化简** | `--aether-simplify-constraints` | 检测 `aether.assume` 矛盾并终止编译；整除归约 `mul(ceildiv(s,k),k)→s`、`mod(s,k)→0`、`max(s,c)→s` |
| **静态符号特化** | `--aether-specialize-shapes='bindings=batch=1,seq_len=1'` | 将指定 `#aether_sh.sym` 替换为静态整数并刷新 `GraphOp::function_type` |
| **子图按需内联** | `--aether-inline-calls` | 迭代内联全部 `aether.call`（防自递归保护），可无缝衔接 `--aether-opt-pipeline` |
| **自动混合精度** | `--aether-auto-mixed-precision='dtype=bf16'` | 将 `f32` `matmul` 降为 `bf16`/`f16` 并插 `aether.cast` 边界，严格保留 `rms_norm`/`layer_norm`/`softmax` 为 `f32` |
| **隔离参考中后端** | `--aether-to-linalg` | 位于独立库 `Conversion/AetherToLinalg/`，将 Layer 1 `aether` 降级为标准 MLIR `func + tensor + linalg + arith + math` |

---

## 2. `.aetherbc` 字节码、权重重排与磁盘缓存契约

1. **ABI 版本化（`BytecodeDialectInterface`）**：
   - `aether` 与 `aether_sh` 均在字节码段显式写入 `major=1, minor=0` 与 producer `"aether-frontend-v0.1"`；
   - 反序列化时自动触发 `readVersion` → `upgradeFromVersion`，遇到不兼容的未来主版本立即报错拒绝。
2. **权重离线重排闭环（`aether.weight_plan`）**：
   - L3 优化派生的全部新权重（如 `w#transpose_1_0`、`fused::w1|w2`）均记录在模块属性 `aether.weight_plan` 中，随 `.aetherbc` 无损序列化；
   - Runtime 或离线工具可通过 `extract_weight_plan("model.aetherbc")` + `apply_weight_plan(raw_weights, plan)` 零歧义完成 SafeTensors 重排（`aether-compile --opt-pipeline` 同步输出 `<name>.weights_plan.json`）。
3. **SHA-256 磁盘编译缓存（`CompileCache`）**：
   - 缓存键覆盖 `CACHE_SCHEMA_VERSION`、`dialect_abi`、剥离调用行号后的语义图指纹、`run_pipeline`、`opt_pipeline`、`inline_calls`、`specialize`；
   - 采用临时文件 + `os.replace` 原子写盘、命中时校验 `verify_bytecode` 并支持 `max_size_mb` LRU 自动淘汰。

---

## 3. 明确排除在前端之外的后端 Pass（留待芯片 ISA 定型）
片上 SRAM 分块（Tiling）、硬件专属布局转换（NHWC/FRACTAL）、Double-Buffering / DMA 异步调度、寄存器分配与硬件机器码生成。
