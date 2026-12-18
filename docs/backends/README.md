# AetherCompiler 后端技术总览 (`Backends`)

AetherCompiler 采用**插件化、物理隔离的多后端架构**。所有后端均以中端产出的 **契约 #2**（`<stem>.mid.mlir` + `<stem>.midend_manifest.json`）为唯一输入，由 [`backends/registry.py`](../../backends/registry.py) 按需懒加载注册，且每个 C++ 后端 Pass 库均可通过 CMake 开关独立关闭。

## 五大后端技术全景对比

| 后端 | 注册名 | C++ MLIR Pass 库 (`compiler/lib/Backends/`) | 底层目标代码 / 指令集 | 交付产物与运行时 | 详细技术手册 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA CUDA** | `cuda` | `CUDA/` (`AetherOutlineCUDAKernels`, `CUDAPatternMatchers`, `CUDAHorizontalFusion`) | **PTX 8.5**（Driver JIT → `sm_80..sm_120` Blackwell SASS） | 单一动态 `.so` (`T=?, B=?`) + 48 个零 Spill PTX 内核（含稀疏 3D MoE `grouped_matmul`）+ Shape-Bucketed CUDA Graph | [cuda_nvptx.md](cuda_nvptx.md) |
| **RISC-V 64-bit** | `riscv_gc`, `riscv_gcv` | `RISCV/` (`AetherOutlineMicrokernel`) | **RV64GC** / **RVV 1.0** (`VLEN=256`, `4×16` 手写微核) | 零依赖裸机静态 ELF + Linux `clone()` 多核线程池 + QEMU 8.2.2 运行器 | [riscv_rvv.md](riscv_rvv.md) |
| **x86_64 CPU** | `x86_cpu` | 纯 LLVM-19 管线 | **x86_64 AVX2 / FMA** | 原生共享库 `lib<name>.so` (`_mlir_ciface_*` ABI) + `libaether_rt.a` `dlopen` | [x86_cpu.md](x86_cpu.md) |
| **AetherNPU-64 ISA** | `npu_isa` | 复用 `AetherMidend` 静态布局 | 固定 64-bit **`AetherNPU-64 v1.0`** 指令集 | 二进制指令包 `.anpu` + 纯 C99 比特级指令集仿真器 `aether-npu-iss` | [npu_isa_and_sim.md](npu_isa_and_sim.md) |
| **NPU CmdStream Sim** | `npu_sim` | `NPU/` (`AetherEmitNPUCmdStream`) | 多引擎异步命令流（Cube/Vector/DMA/NoC） | 命令流 JSON + 周期精确 / Cluster NoC 仿真器 + Perfetto Trace | [npu_isa_and_sim.md](npu_isa_and_sim.md) |

## CMake 物理裁剪能力

当交付面向特定芯片的商业编译器包时，只需通过 CMake 选项按需编译目标后端，无需携带其他硬件代码：

```bash
# 示例：仅构建前端 + 通用中端（零任何后端代码，用于芯片选型分析或二次开发 SDK）
cmake -G Ninja -S . -B build-midend-only   -DAETHER_ENABLE_BACKEND_CUDA=OFF   -DAETHER_ENABLE_BACKEND_RISCV=OFF   -DAETHER_ENABLE_BACKEND_NPU=OFF
```
