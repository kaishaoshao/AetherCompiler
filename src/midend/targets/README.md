# AetherCompiler 共享硬件配置库 (`targets/`)

本目录按硬件类别采用多层级目录组织，集中存放所有中端与后端共用的外部 `TargetProfile` JSON 硬件描述文件（供 `compiler/lib/Midend/Target/TargetSpec.cpp` 与 `midend/run_midend.py` 读取）：

```text
targets/
├── cpu/
│   ├── riscv_rv64gc.json               # 标量 RV64GC, 32 KB L1D, 64B 对齐
│   ├── riscv_rv64gcv_256.json          # RVV 1.0 VLEN=256, Mr=4×Nr=16, 64 KB L1D
│   └── x86_64_avx2.json                # x86_64 AVX2 256-bit, 32 KB L1D
├── gpu/
│   ├── nvidia_rtx5060ti_sm120.json     # RTX 5060 Ti 16 GB GDDR7, Blackwell sm_120, PTX 8.5
│   └── nvidia_rtx_pro6000_sm120.json   # RTX PRO 6000 96 GB GDDR7, Blackwell sm_120, PTX 8.5
└── npu/
    ├── edge_npu_128k.json              # 边缘 NPU, 128 KB SRAM, 32 GB/s LPDDR5, 1×16×16 Cube
    ├── custom_npu_256k.json            # 中端推理 NPU, 256 KB SRAM, 128 GB/s LPDDR5X, 2×16×16 Cube
    └── datacenter_npu_2m.json          # 数据中心 NPU, 2 MB SRAM, 512 GB/s HBM3E, 2×32×32 Cube
```
