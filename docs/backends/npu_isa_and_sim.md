# 自研 NPU 双轨后端技术手册（`AetherNPU-64 ISA` + `CmdStream Sim`）

面向“芯片架构尚未完全定型、需同步推进软硬件协同设计（Co-Design）与流片前指令集验证”的商业场景，AetherCompiler 提供了**双轨 NPU 后端**：
1. **指令集轨道（`src/backends/npu/isa/` + `aether-npu-iss`）**：生成真实可执行的固定 64-bit 机器指令二进制 `.anpu`，做比特级功能验证；
2. **微架构性能轨道（`src/backends/npu/sim/` + `AetherEmitNPUCmdStream`）**：生成多引擎异步命令流，做片上 SRAM 容量、Ping-Pong DMA 重叠率与多核 Cluster NoC 周期精确仿真。

---

## 1. 轨道一：固定字长 64-bit `AetherNPU-64 v1.0` ISA 与比特级 ISS

### 1.1 指令集编码格式 (`src/runtime/include/aether/npu_isa.h`)
每条指令固定 **64-bit（8 字节）**，采用定长 RISC-like 张量微码编码：
- `[63:56]` `opcode`（8-bit）：操作码；
- `[55:48]` `flags`（8-bit）：精度模式（FP32 / FP16 / BF16 / FP8_E4M3 块量化）、转置标志、激活融合标志；
- `[47:32]` `dst_desc`（16-bit）：目标张量描述符表索引（指向静态规划后的 SRAM/DDR 基址与步长）；
- `[31:16]` `src0_desc`（16-bit）：源操作数 0 描述符索引；
- `[15:0]` `src1_desc`（16-bit）：源操作数 1 或缩放因子/立即数描述符索引。

### 1.2 支持指令集
- **矩阵引擎（Cube）**：`MATMUL`、`MATMUL_T`、`MATMUL_FP8_BLOCK`（128×128 块量化零物化融合反量化 GEMM）；
- **矢量引擎（Vector）**：`RMSNORM`、`SILU`、`GELU`、`SOFTMAX`、`ROPE_NEOX`、`ARGMAX`、`ADD`、`SUB`、`MUL`、`SCALE`、`CAST`；
- **搬运与同步（DMA / Sync）**：`DMA_LOAD`、`DMA_STORE`、`BARRIER`、`HALT`。

### 1.3 纯 C99 比特级指令集仿真器 (`src/runtime/lib/NPU/aether_npu_iss.c` & `aether-npu-iss`)
- 零 Python / 零外部依赖，直接加载 `.anpu` 二进制程序与输入张量，逐条取指、译码、执行并统计各类引擎指令数与访存字节；
- 实测与 `x86_cpu` `.so` 数值对拍 **`CosSim > 0.999999`**，FP8 块量化 + Argmax 与 NumPy 黄金实现**比特级一致**。

---

## 2. 轨道二：多引擎 NPU 命令流发射与周期精确 Cluster NoC 仿真

### 2.1 C++ 命令流发射 Pass (`src/backends/npu/lib/AetherEmitNPUCmdStream.cpp`)
- 直接消费中端 `AetherStaticMemoryPlan` 与 `AetherDMAStaging` 产出的双层内存偏移与 Ping-Pong 标记；
- 为 **Cube（脉动阵列）**、**Vector（向量单元）**、**DMA_IN / DMA_OUT（双通道异步搬运）** 和 **NoC（核间集合通信）** 四类硬件队列自动插入细粒度事件依赖（`wait_event` / `signal_event`），生成机器可读的命令流 JSON。

### 2.2 周期精确仿真与芯片架构探索 DSE (`src/backends/npu/sim/npu_sim.py`)
- 基于 `src/midend/profiles/npu/{edge_npu_128k,custom_npu_256k,datacenter_npu_2m}.json` 三档芯片配置，模拟多引擎并行发射、Ping-Pong 双缓冲隐藏访存延迟、片上 SRAM 溢出代价以及 4-Core Ring / 2D-Mesh NoC AllReduce 周期；
- 自动导出 **Perfetto / Chrome Tracing JSON** 甘特图与软硬件协同 DSE 报告（基准脚本位于 `benchmarks/npu_sim/`），在流片前量化评估“SRAM 扩容 vs DMA 带宽 vs Cube 算力”的真实端到端收益。
