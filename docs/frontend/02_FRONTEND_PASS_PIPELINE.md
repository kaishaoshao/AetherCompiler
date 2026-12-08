# 02. 硬件无关前端编译流水线与 `.aetherbc` 契约规范

> **核心目标**：将任意合法的 `aether_r` + `aether` 混合输入图，经过一组确定性、硬件无关的 Pass，输出**零 `aether_r` 残留、符号规范化、副作用链精确、设备合法**的纯 `aether` IR，并序列化为版本化 `.aetherbc` 二进制契约。

---

## 1. 标准前端 Pass 流水线（`--aether-frontend-pipeline`）

```mermaid
flowchart LR
    S0["Input IR<br/>(aether_r + aether)"] --> S1["1. LegalizeRelaxedOps<br/>消除全部 aether_r"]
    S1 --> S2["2. Canonicalize + CSE<br/>代数化简与去重"]
    S2 --> S3["3. CanonicalizeChains<br/>副作用依赖最小化"]
    S3 --> S4["4. SymbolicShapeOpt<br/>符号等价传播与 Rebind 消除"]
    S4 --> S5["5. SafeConstantFold<br/>小常量安全折叠 (<1MB)"]
    S5 --> S6["6. ValidateDevices<br/>跨设备合法性检查"]
    S6 --> S7["7. VerifyContract + DCE<br/>契约门禁 & 导出 .aetherbc"]
```

### 各 Pass 详细职责与不变量

| 顺序 | Pass 名称 | 核心变换 | 保证的不变量（Post-Condition） |
| :---: | :--- | :--- | :--- |
| 1 | `LegalizeRelaxedOps` | 展开广播、规范化负轴与 `-1` Reshape、规范化 Matmul | IR 中**不再存在任何 `aether_r.*` Op** |
| 2 | `Canonicalize` + `CSE` | 恒等消除（`x+0`, `x*1`, 双 `reshape`/`transpose`/`cast`）、纯算子去重 | 仅对 `Pure` 算子执行 CSE，带 `Chain` 的 `MutableOp` 严格保持原序 |
| 3 | `CanonicalizeChains` | 消除多余 `chain.create`，移除伪顺序依赖，保留真实读写/通信序 | 副作用依赖图最小化，为未来后端指令/流并发调度留足空间 |
| 4 | `SymbolicShapeOpt` | 收集符号等价关系，将冗余符号替换为规范代表，消除无用 `rebind` 与恒真断言 | 所有可静态证明的形状关系已归约 |
| 5 | `SafeConstantFold` | 仅对体积 `< 1MB` 的标量/小常量（如 Mask/Shape 算术）执行常量折叠 | **绝不触碰 `aether.constant.external` 外部大权重** |
| 6 | `ValidateDevices` | 校验每个 Op 的输入/输出是否位于同一 `DeviceRef`（`transfer` 与分布式 Op 除外） | 任何未显式插入 `aether.transfer` 的跨设备计算立刻报 Python 行号错误 |
| 7 | `VerifyContract` + `DCE` | 运行全量强类型 Verifier + 死代码消除 | 输出 100% 满足 Layer 1 契约，可直接交给 `aether.interpreter` 或未来 NPU 后端 |

---

## 2. `.aetherbc` 字节码与缓存键契约（Contract Boundary）

为保证前端与未来未知 NPU 中后端之间具备**稳定的 ABI/二进制接口**，所有前端编译产物统一输出 `.aetherbc`（基于 MLIR Bytecode）：

1. **版本化 Producer Header**：写入 `aether-frontend-v<MAJOR>.<MINOR>`，支持未来版本校验与平滑升级。
2. **外部权重清单元数据**：在顶层 `module` 附带 `aether.external_weights` 摘要（权重名、Shape、DType、预期字节数），后端或运行时可在加载前完成权重完整性校验。
3. **确定性内容指纹（`ContentDigest`）**：基于规范化后的 IR 结构 + `TargetSpec` 摘要计算 SHA-256 哈希，作为商业部署时的**编译缓存键（Compilation Cache Key）**，避免重复编译。
4. **源码位置保留（Debug Info）**：可选携带 `FileLineColLoc`，让中后端报错或 Profiler 热点火焰图都能直接追溯回用户的 Python 模型代码行。

---

## 3. 明确排除在前端流水线之外的 Pass（留待 NPU 架构定型）

以下优化强依赖芯片微架构细节，**严格禁止**混入本流水线：
- 芯片专属 Layout 转换（如 `NHWC`、矩阵分块排布）；
- 硬件感知算子融合（Elementwise / Epilogue / FlashAttention 内部切分融合）；
- 物理 SRAM / HBM 静态内存偏移分配与双缓冲 DMA 调度；
- 硬件特定权重离线重排（Weight Packing）与指令生成。
