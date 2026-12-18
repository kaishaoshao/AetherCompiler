# AetherCompiler 可插拔后端目录（`backends/`）

所有后端均严格消费 **契约 #2**（`midend/run_midend.py` 产出的 `<stem>.mid.mlir` + `<stem>.midend_manifest.json`），通过 `backends/registry.py` 懒加载注册，彼此物理隔离，并可通过 CMake 开关独立裁剪（`-DAETHER_ENABLE_BACKEND_{CUDA,RISCV,NPU}=ON/OFF`）。

> 架构红线：`backends/` 内**严禁存放任何 demo 或 benchmark 脚本**（全部收口于顶层 `examples/` 与 `benchmarks/`），由 CI 门禁 `tests/python/test_architecture_layering.py` 自动守护。

| 后端目录 | 注册名 (`registry.py`) | C++ Pass 库 | 交付产物 |
| :--- | :--- | :--- | :--- |
| [cuda/](cuda/README.md) | `cuda` | `compiler/lib/Backends/CUDA/libAetherBackendCUDA.a` | 单一动态 `lib<name>.so` + 48 个零 Spill PTX 8.5 内核（含 MoE `grouped_matmul`）+ Shape-Bucketed CUDA Graph |
| [riscv/](riscv/README.md) | `riscv_gc`, `riscv_gcv` | `compiler/lib/Backends/RISCV/libAetherBackendRISCV.a` | 裸机静态 `RV64GC`/`RV64GCV` ELF + 手写 RVV 1.0 微核 + 多核 `clone()` 运行时 |
| [x86_cpu/](x86_cpu/README.md) | `x86_cpu` | 纯 LLVM-19 | 原生 `x86_64` 共享库 `lib<name>.so` + `ctypes` / `libaether_rt.a` 统一 ABI |
| [npu_isa/](npu_isa/README.md) | `npu_isa` | 复用 `AetherMidend` 静态布局 | 固定 64-bit `AetherNPU-64 v1.0` 二进制程序 `.anpu`（供 `aether-npu-iss` 比特级执行） |
| [npu_sim/](npu_sim/README.md) | `npu_sim` | `compiler/lib/Backends/NPU/libAetherBackendNPU.a` | 多引擎 NPU 命令流 JSON + 周期精确 / Multi-Core NoC 仿真 + Perfetto Trace |

## 零改代码接入新后端（如自研 NPU 芯片）

1. 在 `targets/npu/` 新增硬件规格 JSON（如 `targets/npu/aether_npu_v2.json`）；
2. 在 `compiler/lib/Backends/<TARGET>/` 新增目标专属 Pass（单向依赖 `AetherMidend`）；
3. 在 `backends/<target>/` 新增驱动，并通过 `backends.registry.register_backend(...)` 注册——**无需修改前端、中端或 `cli.py` 一行代码**。
