# 第 22 章：面向未来自研 NPU 的命令流 Codegen 骨架、周期精确多引擎仿真与 Chrome Tracing 协同设计

> **本章定位**：在芯片 ISA 与 RTL 尚未定型前，AI 编译器如何反向赋能芯片架构师完成早期 **硬件-软件协同设计（HW/SW Co-Design）**？本章在 [第 20 章（TargetProfile 抽象层）](../ch20-target-abstraction-and-static-memory-planning/README.md) 与 [第 21 章（Route A+B）](../ch21-fused-dequant-microkernel-and-dma-staging/README.md) 之上，构建了完整的硬件无关 **NPU Command Stream Lowering + 周期精确多引擎仿真器 + Chrome Tracing / Perfetto 可视化时间线 + 3 档芯片架构空间探索（DSE）**。

---

## 1. 整体架构：同一份冻结 `.aetherbc`，零改代码评估多档 NPU 芯片

```text
  [Frozen Frontend Contract]
   model.aetherbc  (Qwen3 / Qwen2.5 / ViT / Whisper — 零前端 SDK / 零 PyTorch 依赖)
        │
        ▼  aether-opt --aether-to-linalg --aether-linalg-fuse --aether-schedule-min-peak
                      --aether-linalg-tile=target-json=<npu.json>
        ▼  mlir-opt-19 --one-shot-bufferize --buffer-results-to-out-params
        ▼  aether-opt --aether-dma-staging=target-json=<npu.json>
                      --aether-static-memory-plan="target-json=<npu.json> enable-tier-spill=true"
                      --aether-emit-npu-cmdstream="target-json=<npu.json> enable-pingpong=true output-json=cmd.json"
        │
        ├─► [AetherEmitNPUCmdStream.cpp]  规范化 NPU 命令流 JSON (`aether.npu.cmdstream.v1`)
        │     • DMA_ENGINE  : DMA_LOAD_2D (DDR→SRAM), DMA_STORE_2D (SRAM→DDR), DMA_COPY
        │     • CUBE_ENGINE : GEMM_TILE (Systolic Cube Matmul / BatchMatmul / MKN Contraction)
        │     • VPU_ENGINE  : VPU_OP (vpu_norm / vpu_act_nonlinear / vpu_exp / vpu_reduce / vpu_elemwise)
        │     • CTRL_SYNC   : SYNC_BARRIER (显式跨阶段生产者-消费者事件同步 DAG)
        │     • Ping-Pong   : 双槽位 SRAM 偏移 (`slot = k % 2`) + `wait_events` / `signal_event`
        │
        └─► [src/backends/npu/sim/npu_sim.py]  周期精确离散事件仿真器 + Chrome Tracing JSON 导出器
              • 独立跟踪 DMA / CUBE / VPU / CTRL 队列空闲周期与事件依赖图（自动检测死锁）
              • 精确计算区间并集重叠周期（真实 DMA 掩盖率 %，非拍脑袋估算）
              • 导出标准 Chrome Tracing JSON，直接拖入 chrome://tracing 或 https://ui.perfetto.dev 查看甘特图！
```

---

## 2. 核心实现详解

### 2.1 硬件无关 NPU 命令流发射 Pass（[AetherEmitNPUCmdStream.cpp](../../src/backends/npu/lib/AetherEmitNPUCmdStream.cpp)）

Pass 名称：`--aether-emit-npu-cmdstream`（定义在 [Passes.td](../../src/midend/include/aether/Midend/Passes.td)），核心机制：

1. **外层 `scf.for` 精确 Tile 恢复**：
   - 不依赖估算公式：直接追踪收缩算子（`linalg.matmul` / `linalg.batch_matmul` / MKN `linalg.generic`）操作数 `memref.subview` 的动态偏移到外层 `scf.for` 归纳变量，100% 精确恢复每个维度 `(M_full, N_full, K_full)` 与分块步长 `(Tm, Tn, Tk)` 以及边界尾块大小。
2. **显式 Ping-Pong 双缓冲事件 DAG**：
   - 设 `slot = kt % 2`（开启 `enable-pingpong=true` 且 `2 * slotBytes <= SRAM` 时为双槽位，否则自动退化为单槽位 `slot = 0`）：
     - `DMA_LOAD_2D(kt, slot)` 的 `wait_events` **仅依赖上一次使用同一个 `slot` 的 `GEMM_TILE(kt-2)`**，而不是 `GEMM_TILE(kt-1)`！
     - 因此 `DMA_LOAD_2D(kt+1, slot=1)` 在事件图上**天然与 `GEMM_TILE(kt, slot=0)` 并发执行**；而当 `enable-pingpong=false` 时全部共享 `slot=0`，`DMA_LOAD_2D(kt+1)` 必须等待 `GEMM_TILE(kt)` 完成，严格串行。
3. **语义级 VPU 核分类与跨阶段屏障**：
   - 对每个非收缩 `linalg.generic` 自动检查循环体内的 `math.rsqrt` / `math.exp` / `arith.divf` / 规约维度，标注 `vpu_norm` / `vpu_act_nonlinear` / `vpu_reduce` / `vpu_elemwise`，并在 `CUBE ↔ VPU` 阶段切换时自动插入 `SYNC_BARRIER`。
4. **双输出接口**：
   - 在 `func.func` 上写入标准 MLIR 遥测属性（`aether.npu_cmd_count` / `aether.npu_dma_cmds` / `aether.npu_cube_cmds` / `aether.npu_vpu_cmds` / `aether.npu_barrier_cmds` / `aether.npu_pingpong_enabled`），便于 FileCheck 回归；
   - 指定 `output-json=<path>` 时使用 LLVM 内置 `llvm::json`（零第三方库依赖）写出规范化命令流 JSON。

### 2.2 周期精确多引擎仿真器与 Chrome Tracing 导出器（[npu_sim.py](../../src/backends/npu/sim/npu_sim.py)）

- **单指令延迟建模（全部由 `TargetProfile` JSON 参数驱动）**：
  - **DMA**：`cycles = tier_latency + ceil(bytes / (tier_bw_gbs / clock_ghz))`（区分 DDR 读/写与片上 SRAM 带宽及启动延迟）；
  - **CUBE**：`cycles = (mac_m + mac_n) + ceil(flops / (2 * mac_m * mac_n * cube_count))`（脉动阵列排空/填充延迟 + 峰值算力，与 `AetherDMAStaging` 完全一致）；
  - **VPU**：`cycles = sram_latency + max(ceil(vpu_ops / lanes), ceil((read_bytes + write_bytes) / eff_bw))`（若静态工作区产生 DDR 溢出，自动体现访存带宽惩罚）。
- **精确区间并集重叠计算**：
  - 将 `DMA` 引擎所有执行区间与 `CUBE ∪ VPU` 区间分别做区间合并与双指针求交，精确得出 `overlap_cycles` 与 `dma_hidden_pct`；
  - 导出标准 `Chrome Trace Event Format`（`displayTimeUnit: "ns"`、`ph: "M"` 引擎轨道名、`ph: "X"` 完整事件与 `slot` / `bytes` / `flops` / `wait_events` 元数据），可直接拖入 `chrome://tracing` 或 `https://ui.perfetto.dev` 进行交互式缩放分析。

---

## 3. 3 档 NPU 目标画像与实测结果

在 [src/midend/profiles/](../../src/midend/profiles/) 中提供 3 份纯 JSON 硬件画像（架构师无需改动一行 C++ 代码）：

| 硬件画像文件 | 定位 | 脉动阵列 CUBE | VPU 向量单元 | 片上 SRAM | 片外主存 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [edge_npu_128k.json](../../src/midend/profiles/npu/edge_npu_128k.json) | 端侧超低功耗 NPU | `1× 16×16×16` (`0.512 TFLOPS @ 1GHz`) | `1× 256-bit` | `128 KB` (`256 GB/s`) | LPDDR5 `32 GB/s` (`120 cyc`) |
| [custom_npu_256k.json](../../src/midend/profiles/npu/custom_npu_256k.json) | 中端边缘推理 NPU | `2× 16×16×16` (`1.024 TFLOPS @ 1GHz`) | `2× 512-bit` | `256 KB` (`512 GB/s`) | LPDDR5X `128 GB/s` (`90 cyc`) |
| [datacenter_npu_2m.json](../../src/midend/profiles/npu/datacenter_npu_2m.json) | 数据中心 AI 加速卡 | `2× 32×32×32` (`4.096 TFLOPS @ 1GHz`) | `4× 1024-bit` | `2 MB` (`2048 GB/s`) | HBM3E `512 GB/s` (`70 cyc`) |

### 一键运行 4 大模型 × 3 档芯片架构探索（零 PyTorch，约 2 秒完成）

```bash
.venv/bin/python -B benchmarks/npu/benchmark_npu_dse.py
```

### 3.1 Ping-Pong 双缓冲消融实验（`Qwen3-0.6B Layer-0, seq=64 @ custom_npu_256k`）

| 模式 | 总周期数（Cycles） | 延迟（@ 1 GHz） | DMA 利用率 | CUBE 利用率 | 真实 DMA 掩盖率 | 加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Serial（单缓冲 `slot=0`）** | `5,102,176` | `5.102 ms` | `54.4%` | `44.1%` | `0.0%` | `1.00x` |
| **Ping-Pong（双缓冲 `slot=0/1`）** | **`3,452,352`** | **`3.452 ms`** | **`80.4%`** | **`65.1%`** | **`59.4%`** | **`1.48x`** |

### 3.2 4 大模型家族 × 3 档芯片架构探索（DSE）实测表

| 模型架构（冻结 `.aetherbc`） | NPU 芯片档位 | 总周期数 | 延迟（@1 GHz） | 实得算力 | DMA% | CUBE% | VPU% | DMA 掩盖% | SRAM / DDR 工作区（KB） | 瓶颈定位 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen3-0.6B` (`seq=64`)** | Edge-128K | `16,527,650` | `16.528 ms` | `0.12 TFLOPS` | `97.2%` | `30.2%` | `1.9%` | `30.2%` | `8.2 / 3072.0` | `dma_bound` |
| **`Qwen3-0.6B` (`seq=64`)** | Mid-256K | `3,452,352` | `3.452 ms` | `0.59 TFLOPS` | `80.4%` | `65.1%` | `2.3%` | `59.4%` | `256.0 / 3072.2` | `dma_bound` |
| **`Qwen3-0.6B` (`seq=64`)** | DC-2MB | **`956,695`** | **`0.957 ms`** | **`2.14 TFLOPS`** | `70.9%` | **`78.3%`** | `2.0%` | **`72.4%`** | `1792.2 / 1792.0` | **`cube_bound`** |
| **`Qwen2.5-0.5B` (`seq=64`)** | Edge-128K | `15,397,227` | `15.397 ms` | `0.12 TFLOPS` | `96.8%` | `30.1%` | `2.2%` | `30.1%` | `32.2 / 4320.0` | `dma_bound` |
| **`Qwen2.5-0.5B` (`seq=64`)** | Mid-256K | `3,247,933` | `3.248 ms` | `0.59 TFLOPS` | `80.0%` | `65.0%` | `2.7%` | `59.6%` | `256.0 / 4320.0` | `dma_bound` |
| **`Qwen2.5-0.5B` (`seq=64`)** | DC-2MB | **`900,085`** | **`0.900 ms`** | **`2.14 TFLOPS`** | `70.6%` | **`78.2%`** | `2.4%` | **`72.6%`** | `1888.2 / 2432.0` | **`cube_bound`** |
| **`ViT-Tiny` (`seq=197`)** | Edge-128K | `2,250,467` | `2.250 ms` | `0.09 TFLOPS` | `74.7%` | `22.8%` | `21.9%` | `26.1%` | `5.4 / 1625.2` | `dma_bound` |
| **`ViT-Tiny` (`seq=197`)** | Mid-256K | `486,277` | `0.486 ms` | `0.43 TFLOPS` | `58.0%` | `47.9%` | **`25.4%`** | `53.9%` | `148.6 / 1625.2` | `dma_bound` |
| **`ViT-Tiny` (`seq=197`)** | DC-2MB | **`145,816`** | **`0.146 ms`** | **`1.43 TFLOPS`** | `51.2%` | `57.3%` | `20.5%` | `56.7%` | **`1625.2 / 0.0`** | **`cube_bound`** |
| **`Whisper-Tiny` (`seq=64`)** | Edge-128K | `2,216,437` | `2.216 ms` | `0.11 TFLOPS` | `85.1%` | `25.6%` | `13.0%` | `27.9%` | `96.2 / 1056.0` | `dma_bound` |
| **`Whisper-Tiny` (`seq=64`)** | Mid-256K | `478,819` | `0.479 ms` | `0.49 TFLOPS` | `68.9%` | `53.4%` | `15.1%` | `54.3%` | `192.2 / 960.0` | `dma_bound` |
| **`Whisper-Tiny` (`seq=64`)** | DC-2MB | **`129,447`** | **`0.129 ms`** | **`1.82 TFLOPS`** | `59.6%` | `65.9%` | `13.6%` | `65.6%` | **`1056.0 / 0.0`** | **`cube_bound`** |

### 3.3 面向芯片架构师的 Co-Design 关键洞察

1. **瓶颈拐点量化可见**：4 大模型在 `Edge-128K` / `Mid-256K` 上均为 **`dma_bound`**，当片上 SRAM 扩至 `2 MB` + HBM3E `512 GB/s`（`DC-2MB`）时全部翻转为 **`cube_bound`**（`Qwen3-0.6B` 提速 **17.3x**，CUBE 利用率升至 **78.3%**）。
2. **零溢出甜蜜点**：`ViT-Tiny`（`1.62 MB` 工作区）与 `Whisper-Tiny`（`1.06 MB` 工作区）在 `DC-2MB` 上实现 **`0.0 KB` DDR 溢出**，全部激活常驻片上 SRAM。
3. **跨模态 VPU 算力配比**：在 LLM（`Qwen3`/`Qwen2.5`）上 VPU 仅占 `2.0%–2.7%`；但在视觉（`ViT-Tiny`）与语音（`Whisper-Tiny`）上 VPU 占比跃升至 **`13%–25.4%`**——明确指导芯片在面向多模态场景时需加宽 VPU 向量通道或配置专用 Softmax/GELU 固定功能单元。

---

## 4. 自动化回归与质量门禁

- **MLIR FileCheck (`CTest #25`)**：[aether_emit_npu_cmdstream.mlir](../../tests/mlir/conversion/aether_emit_npu_cmdstream.mlir)
- **Pytest 端到端测试**：[test_npu_cmdstream_and_sim.py](../../tests/python/test_npu_cmdstream_and_sim.py)（覆盖 Ping-Pong 加速比、Chrome Tracing JSON 格式校验与 4 模型 × 3 芯片 DSE 单调性/瓶颈翻转断言）
- **门禁通过记录**：
  - Release `CTest`：**`36/36 PASSED (100%)`**
  - Clang-19 ASan + UBSan 独立构建 `CTest`：**`36/36 PASSED (100%)`**
  - `.venv` 全量 Pytest：**`63 passed, 21 skipped`**
