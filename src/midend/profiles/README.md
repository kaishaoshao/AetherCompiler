# AetherCompiler 共享硬件配置库 (`src/midend/profiles/`)

本目录集中存放中端、后端与前端 Roofline 分析器共用的 `TargetProfile` JSON 硬件描述文件（单一事实来源，供 `src/midend/libSpec.cpp`、`src/midend/run_midend.py` 与 `src/frontend/python/aether/analysis/spec.py` 统一读取）：

```text
src/midend/profiles/
├── cpu/
│   ├── riscv_rv64gc.json               # 标量 RV64GC, 32 KB L1D, 64B 对齐
│   ├── riscv_rv64gcv_256.json          # RVV 1.0 VLEN=256, Mr=4×Nr=16, 64 KB L1D
│   └── x86_64_avx2.json                # x86_64 AVX2 256-bit, 32 KB L1D
├── gpu/
│   ├── nvidia_rtx5060ti_sm120.json     # RTX 5060 Ti 16 GB GDDR7, Blackwell sm_120, PTX 8.5
│   └── nvidia_rtx_pro6000_sm120.json   # RTX PRO 6000 96 GB GDDR7, Blackwell sm_120, PTX 8.5
├── npu/
│   ├── edge_npu_128k.json              # 边缘 NPU, 128 KB SRAM, 32 GB/s LPDDR5, 1×16×16 Cube
│   ├── custom_npu_256k.json            # 中端推理 NPU, 256 KB SRAM, 128 GB/s LPDDR5X, 2×16×16 Cube
│   └── datacenter_npu_2m.json          # 数据中心 NPU, 2 MB SRAM, 512 GB/s HBM3E, 2×32×32 Cube
└── virtual_npu/
    ├── virtual_npu_edge.json           # 前端 Co-Design 宏观 Roofline 预设（8 MB SRAM / 32 TFLOPS）
    ├── virtual_npu_v0.json             # 前端 Co-Design 宏观 Roofline 预设（32 MB SRAM / 256 TFLOPS）
    └── virtual_npu_cluster_8x.json     # 前端 Co-Design 宏观 Roofline 预设（8× 集群 / 64 MB SRAM）
```
