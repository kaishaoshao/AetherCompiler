# AetherCompiler 中端技术手册 (`Midend`)

AetherCompiler 的中端位于 **`compiler/lib/Midend/`**（C++17 / MLIR-19 静态库 `libAetherMidend.a`）与 **`midend/run_midend.py`**（独立契约驱动）。
它的核心职责是：**消费硬件无关的契约 #1（`.aetherbc`）+ 外部硬件规格书（`src/midend/profiles/{cpu,gpu,npu,virtual_npu}/*.json`），经过标准化的方言降级、算子融合、最小峰值调度、解析式分块、静态内存规划与异步 DMA 双缓冲标注，输出零 `aether.*` 残留、零后端符号泄漏的契约 #2（`.mid.mlir` + `.midend_manifest.json`）**。

---

## 1. LLVM 风格模块划分 (`compiler/lib/Midend/`)

| 子目录 | 源文件 | 核心职责 |
| :--- | :--- | :--- |
| **`TargetSpec.cpp`** | `src/midend/lib/TargetSpec.cpp` | 解析 `src/midend/profiles/{cpu,gpu,npu,virtual_npu}/*.json` 中的片上 SRAM 容量、寄存器向量宽度、Cube/MMA 尺寸、带宽与对齐参数，生成 `TargetProfile` 驱动全管线决策 |
| **`Conversion/`** | `AetherToLinalg.cpp` | `AetherToLinalg` 降级主控、外部权重提升（Weight Hoisting）、函数签名与动态维度 (`T=?, B=?`) 转换 |
| | `AetherToLinalgElementwise.cpp` | 逐元素、广播、规约、Softmax、SiLU/GELU/Softplus、类型转换、Slice/Concat/Transpose/Reshape、**GPU Argmax (`linalg.generic` 最大值+索引归约)** 降级 |
| | `AetherToLinalgMatmulQuant.cpp` | Matmul / BatchedMatmul / GroupedMatmul 与**零物化融合反量化矩阵乘**（FP8 E4M3 128×128 块量化、UE8M0、MXFP4 E2M1、W4A16 AWQ INT4） |
| | `AetherToLinalgAttentionNorm.cpp` | RMSNorm / LayerNorm、**Tiled Online-Softmax FlashAttention** (`Br×Bc`)、**Paged KV Cache (`kv_append` / `paged_attention`)**、**Ragged NeoX RoPE** |
| | `AetherToLinalgControlFlow.cpp` | `aether.cond` / `aether.while` 结构化控制流 → `scf.if` / `scf.while`，以及分布式集合通信（`all_reduce` / `all_gather`）降级 |
| **`Transforms/`** | `AetherLinalgFuse.cpp` | 生产者-消费者 `linalg.generic` 算子融合与规约后置 Epilogue 融合，消除中间张量回写 |
| | `AetherScheduleMinPeak.cpp` | 基于实时生命周期压力（Live-Range Pressure）的最小峰值内存拓扑重排调度器 |
| | `AetherLinalgTile.cpp` | `TargetProfile` 驱动的解析式 M/K/N 三维分块与微核寄存器块（`Mr×Nr×Kc`）自动切分 |
| | `AetherStaticMemoryPlan.cpp` | 零 `malloc` 静态 Workspace 生命周期区间图分配器、**双层 SRAM/DDR 溢出规划**、**符号上界 (`aether.sym_bound`)** 与嵌套 `scf.if/for` 作用域分析 |
| | `AetherDMAStaging.cpp` | 面向自研 NPU/片上缓存的异步 DMA 搬运插入与 **Ping-Pong 双缓冲 Staging** 标注 |

---

## 2. 核心中端编译技术详解

### 2.1 外部权重提升（External Weight Hoisting）与零拷贝 ABI
在传统 MLIR 管线中，大模型权重若以内联常量保存在 IR 中会导致 `.mlir` 膨胀数 GB 且编译缓慢。
`AetherToLinalg` 将所有 `aether.weight_ref` 算子自动提升为顶层 `func.func` 的只读外部 `memref` 参数，并在 `midend_manifest.json` 中记录精确的张量名、Shape、DType 与偏移索引。后端与纯 C99 运行时（`aether_weights.c`）直接通过 `mmap` 零拷贝绑定 `.aetherw` 文件，实现 28 层 Qwen3-0.6B-FP8 秒级加载。

### 2.2 零物化融合反量化矩阵乘（Fused Dequant-Matmul）
- **痛点**：若先将 FP8/INT4 权重单独反量化成 FP32/BF16 中间矩阵再做 Matmul，会额外消耗 `2× ~ 8×` 显存/SRAM 带宽，彻底抵消量化收益。
- **技术实现**（`--aether-to-linalg=fuse-dequant-matmul=true`）：
  - 在 `AetherToLinalgMatmulQuant.cpp` 中识别 `dequantize(W_q, scale[, zp]) -> matmul(X, W_fp)` 链条；
  - 将其融合为单一 `linalg.generic` 规约算子：在 K 维内层迭代中按块索引 `(n / block_n, k / block_k)` 直接读取 `scale` 并原位反量化为累加精度，**绝不物化任何 FP32 权重张量**；
  - 同时支持 **FP8 E4M3 128×128 块量化**、**UE8M0 共享指数**、**MXFP4 E2M1** 与 **W4A16 AWQ INT4 (`g=128`)**，直接为 CUDA FP8 GEMV、RVV FP8 微核和 AetherNPU-64 `MATMUL_FP8_BLOCK` 提供标准化的可匹配 IR 模式。

### 2.3 Tiled Online-Softmax FlashAttention（`O(1)` 额外 SRAM）
- 在 `AetherToLinalgAttentionNorm.cpp` 中开启 `--aether-to-linalg=flash-attention=true,flash-br=32,flash-bc=32` 后：
  - 将 `aether.scaled_dot_product_attention` 直接降级为带 `scf.for` 的分块在线 Softmax 循环：维护运行期 `(m_i, l_i, acc_i)` 统计量，每次仅在片上保存 `Br × Bc` 局部注意力得分块；
  - 避免物化 `O(S^2)` 全局注意力矩阵，既能被 CUDA 后端 Outline 为专用 FlashAttention PTX 内核，也能在 CPU/NPU 上直接按块执行。

### 2.4 Paged KV Cache、Ragged NeoX RoPE 与 `B=1` 规范化免疫
- **Continuous Batching 支持**：中端原生支持动态 Token 维度 `T=?` 与批大小 `B=?`，将 `kv_append`、`paged_attention` 与基于 `pos_ids` 的 **Ragged NeoX RoPE** 完整降级为 `linalg`/`scf` IR；
- **关键工程防坑（`B=1` Canonicalize Immunity）**：当 `B=1` 时，MLIR 默认 `--canonicalize` 会将静态尺寸为 `1` 的维度从 `linalg.generic` 的 `affine_map` 中折叠消除，导致后端模式匹配失效。中端显式使用动态维度符号与专用 Attribute 标记保留规范的算子结构，确保单一动态 `.so` 在 `B=1`、`T=5` Prefill 与 `B=64` Decode 下走同一套已验证的内核路径。

### 2.5 算子融合（`AetherLinalgFuse`）与最小峰值调度（`AetherScheduleMinPeak`）
1. **生产者-消费者融合**：基于 MLIR `linalg::fuseElementwiseOps` 与自定义匹配规则，将 `RMSNorm → Scale`、`SiLU(Gate) * Up`（SwiGLU）、`Residual Add + RMSNorm` 等连续逐元素链条融合，大幅减少访存往返；
2. **最小峰值内存调度**：在进入 Bufferization 前，对 DAG 中的无依赖算子采用活跃张量字节压力最小化启发式重排（优先消费大体积短生命周期张量，延迟分配可推迟分支），在受限 SRAM NPU 上可降低 **20%~45%** 峰值激活占用。

### 2.6 解析式硬件感知分块（`AetherLinalgTile`）
- 读取 `TargetProfile` 中的 L1D/SRAM 容量、SIMD/RVV 向量宽度与微核寄存器几何（如 RVV `VLEN=256` 对应 `Mr=4, Nr=16`），自动求解三维分块 `(Tm, Tn, Tk)`，并通过 `scf.for` + `tensor.extract_slice` / `insert_slice` 对 `linalg.matmul` 与融合反量化矩阵乘进行多级分块。

### 2.7 零 `malloc` 双层静态内存规划（`AetherStaticMemoryPlan`）
- **完全消除推理热路径动态分配**：在 One-Shot Bufferization 后，分析所有 `memref.alloc` 的首次定义点与最后使用点（跨嵌套 `scf.if`/`scf.for` 作用域保守扩展生命周期），执行对齐约束下的区间图着色（Interval Graph Coloring），将所有临时张量静态映射到单一预分配的 `workspace` 偏移；
- **双层 SRAM / DDR 溢出（Dual-Tier Spill）**：当某时刻活跃张量总字节超过 `TargetProfile.sram_capacity_bytes` 时，按 `字节数 × 访问频次` 代价模型自动将冷张量或超大激活溢出到 DDR Tier (`memory_space = 0`)，保留高频热张量常驻片上 SRAM (`memory_space = 1`)；
- **动态 Shape 符号上界（Symbolic Upper Bounds）**：读取前端保留的 `aether.sym_bound`（如 `T <= 4096, B <= 64`），为动态张量计算安全的静态最大工作区上界。

### 2.8 异步 DMA Staging 与 Ping-Pong 双缓冲（`AetherDMAStaging`）
- 识别驻留于 DDR 的权重/输入块与计算内核之间的访存边界，自动插入片上 SRAM Staging Buffer 及异步 `DMA_LOAD` / `DMA_STORE` 标注；
- 支持 Ping-Pong 双缓冲槽位交替（Slot 0 计算的同时 Slot 1 预取下一 Tile），与 NPU 后端的 `AetherEmitNPUCmdStream` 无缝对接，将访存延迟隐藏在 Cube 矩阵计算周期之后。

---

## 3. 中端标准流水线与契约 #2 校验

```bash
python3 -B src/midend/run_midend.py   --bytecode model.aetherbc   --out-dir /tmp/midend_out   --target-json src/midend/profiles/npu/custom_npu_256k.json   --fuse --schedule-min-peak --static-plan --dma-staging
```

每次运行结束后，`validate_midend_contract()` 自动执行 3 项硬校验：
1. `.mid.mlir` 中零 `aether.*` / `aether_r.*` / `aether_sh.*` 前端方言算子残留；
2. `.mid.mlir` 中零具体后端符号泄漏（不含 `aether_cuda_*`、`aether_ukernel_*`、`aether.npu_cmdstream`、`llvm.*`）；
3. `.midend_manifest.json` 完整包含版本号 `aether.midend.v1`、输入输出/权重 ABI 签名、SRAM/DDR 峰值字节与静态 Workspace 偏移表。
