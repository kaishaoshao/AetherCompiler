# AetherCompiler 共享硬件配置库 (`targets/`)

本目录集中存放所有后端与中端共用的外部 `TargetProfile` JSON 硬件描述文件（供 `compiler/lib/Midend/TargetSpec.cpp` 与 `midend/run_midend.py` 读取）：

| 配置文件 | 适用后端 | 关键硬件参数 |
| :--- | :--- | :--- |
| `riscv_rv64gc.json` | `backends/riscv/` | 标量 RV64GC, 32 KB L1D, 64B 对齐 |
| `riscv_rv64gcv_256.json` | `backends/riscv/` | RVV 1.0 `VLEN=256`, `Mr=4×Nr=16`, 64 KB L1D |
| `x86_64_avx2.json` | `backends/x86_cpu/` | x86_64 AVX2 256-bit, 32 KB L1D |
| `edge_npu_128k.json` | `backends/npu_sim/` | 边缘低功耗 NPU, 128 KB SRAM, 异步 DMA |
| `custom_npu_256k.json` | `backends/npu_sim/` | 中端推理 NPU, 256 KB SRAM, 2× Systolic Cube |
| `datacenter_npu_2m.json` | `backends/npu_sim/` | 数据中心大算力 NPU, 2 MB SRAM |

- `nvidia_rtx5060ti_sm120.json`: NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, Blackwell `sm_120`, PTX 8.5 -> Driver JIT SASS).
- `nvidia_rtx_pro6000_sm120.json`: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, `sm_120`, PTX 8.5 -> Driver JIT SASS).
