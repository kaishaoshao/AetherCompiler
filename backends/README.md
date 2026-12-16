# AetherCompiler 可插拔后端目录（`backends/`）

所有后端均严格消费 **契约 #2**（`midend/run_midend.py` 产出的 `<stem>.mid.mlir` + `<stem>.midend_manifest.json`），彼此物理隔离，并可通过 CMake 开关独立裁剪（`-DAETHER_ENABLE_BACKEND_RISCV=ON/OFF`、`-DAETHER_ENABLE_BACKEND_NPU=ON/OFF`）：

| 后端目录 | C++ Pass 库 | 消费输入 | 交付产物 |
| :--- | :--- | :--- | :--- |
| [riscv/](riscv/README.md) | `compiler/lib/Backends/RISCV/libAetherBackendRISCV.a` | 契约 #2 `.mid.mlir` + `manifest.json` | 裸机静态 `RV64GC` / `RV64GCV` ELF + 手写 RVV 1.0 微核 + QEMU 8.2.2 运行器 |
| [x86_cpu/](x86_cpu/README.md) | 纯 LLVM 19 | 契约 #2 `.mid.mlir` + `manifest.json` | 原生 x86_64 共享库 `lib<name>.so` + `ctypes` 运行器 |
| [npu_sim/](npu_sim/README.md) | `compiler/lib/Backends/NPU/libAetherBackendNPU.a` | 契约 #2 `.mid.mlir` + `manifest.json` | 多引擎 NPU 命令流 JSON + 周期精确 / Cluster+NoC 仿真 + Perfetto Trace |

## 未来如何接入自研 NPU 芯片（如 `backends/npu_v1/`）

1. 在 `targets/` 新增芯片参数 JSON（例如 `targets/aether_npu_v1.json`）；
2. 在 `compiler/lib/Backends/NPU_V1/` 新增芯片专属 Pass（单向链接 `AetherMidend`），并在 `CMakeLists.txt` 增加 `option(AETHER_ENABLE_BACKEND_NPU_V1 ...)`；
3. 在 `backends/npu_v1/` 新增驱动，直接消费 `midend/run_midend.py` 的 `model.midend_manifest.json`，无需改动前端和中端任何代码。
