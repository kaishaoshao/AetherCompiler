# AetherCompiler Standalone Benchmarks (`benchmarks/`)

本目录集中存放所有**独立于编译器后端代码**的性能基准测试、架构探索（DSE）脚本与 C 侧微基准夹具。
架构门禁（`tests/python/test_architecture_layering.py`）强制保证 `backends/` 中**零 benchmark/demo 脚本**，所有性能评测统一收口于此目录。

## 目录结构

```text
benchmarks/
├── README.md                                  # 本总览文档
├── cuda/                                      # NVIDIA GPU (SM80..SM120 Blackwell) 基准套件
│   ├── README.md                              # CUDA 编译链路与对拍/测速说明
│   ├── benchmark_qwen3_fp8_dynamic.py         # Route H++/J 单一动态 .so (T=?, B=?) 端到端测速
│   └── aether_cuda_llm_bench_rt.c             # 历史参考微基准夹具（与纯编译器运行时物理隔离）
├── riscv/                                     # RISC-V 64-bit (RV64GC / RVV 1.0) 基准套件
│   ├── benchmark_live_rvv_ukernel.py          # 手写 RVV 1.0 微核实时 QEMU 测速
│   ├── benchmark_multi_model_riscv.py         # 多架构模型（LLM/ViT/MoE/SSM）RISC-V 编译评测
│   ├── benchmark_rvv_microkernel_and_multicore.py
│   └── benchmark_ukernel_multicore_rvv.py     # 多核 clone() 线程池 + RVV 1.0 吞吐评测
└── npu_sim/                                   # 自研 NPU 硬件参数探索（DSE）与多核 NoC 仿真
    ├── benchmark_npu_dse.py                   # 128KB / 256KB / 2MB SRAM + Ping-Pong DMA DSE
    ├── benchmark_npu_cluster_noc.py           # 多核 Cluster + Ring/Mesh NoC 集合通信仿真
    ├── benchmark_moe_and_ssm_riscv_npu.py     # MoE / SSM 跨 RISC-V 与 NPU 架构对比
    └── codesign_dse_report.py                 # 软硬件协同设计（Co-Design）报告生成器
```

## 实测性能总览

### 1. NVIDIA Blackwell GPU（RTX PRO 6000 Workstation · 96 GB GDDR7 · `sm_120`）
> 目标模型：真实 28 层 **`Qwen/Qwen3-0.6B-FP8`**（单一动态 `libqwen3_28l_dyn.so`，含 42 个编译器 Outlined PTX 8.5 内核 + GPU Argmax + BF16 `lm_head` + Shape-Bucketed CUDA Graph），对比官方 **`vLLM 0.32.0`**（FP8 + CUDA Graph）：

| 评测场景 | AetherCompiler (单动态 `.so`) | 官方 vLLM 0.32.0 | 相对效率 / 收益 | 数值/文本一致性 |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill (`T=5`) 单次前向** | **`2.0829 ms`** | — | 较逐 Token 预填充提速 **`4.58×`** | 首个输出 Token 比特级一致 |
| **Decode (`B=1`) 延迟 / 吞吐** | **`1.4300 ms/tok` (`699.3 tok/s`)** | `1.5677 ms/tok` (`637.9 tok/s`) | **`109.6%` of vLLM（领先 +9.6%）** | **`65 / 65` Token 比特级完全一致** |
| **Decode (`B=64`) 步长 / 吞吐** | **`2.1703 ms/step` (`29,489 tok/s`)** | `1.924 ms/step` (`33,264 tok/s`) | **`88.6%` of vLLM（较前代 `4.11 ms` 提速 `1.895×`）** | 64 路并发全绿 + 零溢出 |
| **PTX 8.5 内核质量** | 42 个内核，`0 B` Local Spill，含 GQA-128 256B 合并注意力 + 纯 `cp.async` FP8 MMA | — | 零手工改写模型结构，全链路 MLIR 编译产出 | — |

### 2. RISC-V 64-bit (`RV64GC` / `RV64GCV` RVV 1.0 · QEMU 8.2.2)
- 标量 `RV64GC` 与手写 `RVV 1.0` (`VLEN=256`, `Mr=4×Nr=16`) 微核均通过纯静态裸机 ELF 验证；
- 真实 28 层 `Qwen3-0.6B-FP8` 端到端在 QEMU RVV 1.0 下生成准确续写，多核 `clone()` 线程池近线性加速。

### 3. NPU SRAM/DMA DSE & Multi-Core NoC (`npu_sim`)
- `targets/npu/{edge_npu_128k,custom_npu_256k,datacenter_npu_2m}.json` 三档芯片配置自动完成双层 SRAM/DDR 静态规划、Ping-Pong 双缓冲 DMA 重叠率分析与 4-Core Ring/Mesh NoC 通信周期仿真。

## 快速运行命令

```bash
# 1. CUDA GPU：编译并运行单一动态 .so (T=?, B=?) 基准测试（需本地 NVIDIA GPU + libcuda.so）
.venv/bin/python3 -B benchmarks/cuda/benchmark_qwen3_fp8_dynamic.py   --model-dir /path/to/Qwen3-0.6B-FP8 --out-dir /tmp/aether_cuda_bench

# 2. RISC-V：多模型编译与 RVV 1.0 微核基准
.venv/bin/python3 -B benchmarks/riscv/benchmark_live_rvv_ukernel.py
.venv/bin/python3 -B benchmarks/riscv/benchmark_multi_model_riscv.py

# 3. NPU 硬件架构探索（DSE）与多核 NoC 仿真
.venv/bin/python3 -B benchmarks/npu_sim/benchmark_npu_dse.py
.venv/bin/python3 -B benchmarks/npu_sim/benchmark_npu_cluster_noc.py
```
