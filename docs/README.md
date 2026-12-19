# AetherCompiler 技术文档中心 (`docs/`)

本目录按照编译器工程分层组织，完整覆盖 **整体架构与契约规范**、**前端**、**硬件参数化中端**、**五大可插拔后端** 以及 **纯 C99 商业运行时**：

| 模块 | 文档入口 | 核心内容 |
| :--- | :--- | :--- |
| **系统架构与契约** | [architecture/00_SYSTEM_OVERVIEW_AND_CONTRACTS.md](architecture/00_SYSTEM_OVERVIEW_AND_CONTRACTS.md) | 三层严格解耦架构、契约 #1 (`.aetherbc`) 与契约 #2 (`.mid.mlir`)、插件注册机制、LLVM 风格目录规范 |
| **前端 (`Frontend`)** | [frontend/00_ARCHITECTURE_AND_LAYERING.md](frontend/00_ARCHITECTURE_AND_LAYERING.md) | 三层方言 (`aether` / `aether_r` / `aether_sh`)、[方言规范](frontend/01_DIALECT_SPEC.md)、[优化管线](frontend/02_FRONTEND_PASS_PIPELINE.md)、[Python SDK](frontend/03_NANOBIND_AND_PYTHON_SDK.md)、[验证器](frontend/04_INTERPRETER_AND_VERIFICATION.md) |
| **中端 (`Midend`)** | [midend/README.md](midend/README.md) | `AetherToLinalg` 五大域降级、零物化 FP8/MXFP4 融合反量化、Tiled FlashAttention、Min-Peak 调度、解析式 Tiling、双层 SRAM/DDR 静态内存规划、Ping-Pong DMA Staging |
| **后端总览 (`Backends`)** | [backends/README.md](backends/README.md) | 五大可插拔后端对比、CMake 物理裁剪、零改代码扩展自定义 NPU 指南 |
| ↳ **NVIDIA CUDA / NVPTX** | [backends/cuda_nvptx.md](backends/cuda_nvptx.md) | C++ CUDA Outlining + 水平融合、37 个零溢出 PTX 8.5 内核、单一动态 `.so` + Shape-Bucketed CUDA Graph、Blackwell 实测 |
| ↳ **RISC-V RV64GC / RVV 1.0** | [backends/riscv_rvv.md](backends/riscv_rvv.md) | RVV 微核 Outlining、手写 RVV 1.0 `4×16` 微核、裸机多核 `clone()` 静态 ELF 与 QEMU 8.2.2 验证 |
| ↳ **x86_64 LLVM CPU** | [src/backends/x86.md](src/backends/x86.md) | MLIR → LLVM-19 AVX2 原生 `.so` 编译链路与 `_mlir_ciface_*` 统一 ABI |
| ↳ **自研 NPU (ISA + Sim)** | [backends/npu_isa_and_sim.md](backends/npu_isa_and_sim.md) | 64-bit `AetherNPU-64 v1.0` 指令集 & 比特级 ISS + 多引擎命令流 / Multi-Core NoC 周期精确仿真器 |
| **商业运行时 (`Runtime`)** | [src/runtime/README.md](src/runtime/README.md) | 纯 C99 `libaether_rt.a`、`.aetherw` 零拷贝 mmap、Paged KV Cache、Continuous Batching 服务引擎与 OpenAI SSE 接口 |

> 另请参阅：逐行代码实战教程 [tutorials/README.md](../tutorials/README.md)（`Ch00` ~ `Ch39`）与独立性能基准套件 [benchmarks/README.md](../benchmarks/README.md)。
