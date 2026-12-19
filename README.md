# AetherCompiler

**AetherCompiler** 是一个面向大模型（LLM / MoE / VLM / SSM）与异构硬件协同设计（CPU / NVIDIA GPU / RISC-V RVV / 自研 NPU）的**模块化、全栈自研 AI 编译器**，基于 **LLVM/MLIR 19** 构建，坚持**三层严格解耦**（Frontend → Midend → Pluggable Backends）与**零 Python 纯 C99 商用运行时**。

---

## 1. 极简 6 顶层目录结构（Layout B — 按流水线纵向内聚）

```text
AetherCompiler/
├── src/
│   ├── frontend/          # 前端：3 套自定义 MLIR Dialect (Aether/AetherR/AetherSH) + nanobind + Python SDK
│   ├── midend/            # 中端：硬件无关 Linalg 降级、融合、静态内存规划 + TargetSpec JSON（零后端依赖）
│   ├── backends/          # 后端（各后端完全自包含：MLIR Pass + Python 编排 + 设备运行时）
│   │   ├── cuda/          #   NVIDIA NVPTX64：48 零 Spill PTX 8.5 内核 + MLIR->NVVM 自动代码生成（零 nvcc）
│   │   ├── riscv/         #   RISC-V 64 + RVV 1.0 微核 Outlining + QEMU 验证
│   │   ├── npu/           #   自研 NPU 命令流 + 周期精确仿真器 (`sim/`) + 64-bit 二进制 ISA (`isa/`)
│   │   └── x86/           #   x86_64 Native `.so`
│   ├── runtime/           # 纯 C99 商用运行时 (`libaether_rt.a`) + 连续批 Serving + CLI
│   └── tools/aether-opt/  # 统一 MLIR 优化器驱动（输出至 `build/bin/aether-opt`）
├── models/                # 独立参考模型库（Qwen3 / Qwen4-MoE / DeepSeek-V4 / Mamba / SmolVLM / ViT / Whisper）
├── tests/                 # 统一测试套件：`mlir/` (46 FileCheck) + `python/` (104 Pytest) + `runtime/` (C99)
├── benchmarks/            # 性能评测与端到端示例（cuda / riscv / npu / examples）
├── docs/                  # 架构文档 + 4 阶段整理版源码教程（`docs/tutorials/01..04/`）
└── tools/                 # 权重打包 (`aether_weight_pack.py`)、OpenAI 服务、圈复杂度审计
```

---

## 2. 核心技术指标（均经真机与 CI 实测）

| 维度 | 实测结果 |
| :--- | :--- |
| **NVIDIA Blackwell (`sm_120`)** | 真实 28L **`Qwen3-0.6B-FP8`** 单一动态 `.so` (`T=?, B=?`)：`B=1` Decode **`1.3249 ms/tok` (`754.8 tok/s` = `118.3%` 官方 `vLLM 0.32.0`)**，65/65 Token 比特级一致；`B=64` **`1.9105 ms/step` (`33,499.6 tok/s` = `100.6%` vLLM)** |
| **35B 稀疏 MoE (`Qwen4-35B-A3B`)** | 真实 Layer-0 256-Expert `aether.grouped_matmul`（`rem_cpu=0`）：`B=1` (8/256 激活) **`0.0820 ms/L`**、`B=64` (216/256 激活) **`1.3399 ms/L` (`1,014.2 GB/s`)**，**`CosSim = 1.0000000`** |
| **通用 GPU 自动代码生成** | 新增 `--aether-gpu-auto-codegen`（MLIR `linalg.generic -> gpu -> NVVM -> PTX 8.5`），任意未模板化算子（GELU/Tanh/Sigmoid/Sub/Broadcast/融合链）自动生成**零 `.extern`、零 `.local` Spill** 原生 PTX |
| **RISC-V RVV & NPU Co-Design** | RVV 1.0 硬件微核 Outlining + QEMU 实测；NPU 多引擎异步 DMA/Cube/VPU/NoC 命令流 + 周期精确仿真器 + 64-bit ISA/ISS |
| **代码质量与架构防线** | 四重 CI 门禁全绿（Release `46/46`、Midend-Only `39/39`、Pytest `104 passed`、ASan+UBSan `46/46`）；全仓 **0 个函数 `CC > 80`**（Max CC `75`） |

---

## 3. 快速构建与验证

```bash
# 1. 配置与编译（依赖 LLVM/MLIR 19 + Clang 19 + CMake + Ninja）
cmake -G Ninja -S . -B build \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 \
  -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir \
  -DPython_EXECUTABLE="$(pwd)/.venv/bin/python3"
cmake --build build -j"$(nproc)"

# 2. 运行 C++ / C99 / MLIR FileCheck 测试（46/46）
ctest --test-dir build --output-on-failure

# 3. 运行 Python 全量测试与架构分层/复杂度门禁（104 passed）
.venv/bin/python3 -B -m pytest tests/python/ -q
```

---

## 4. 文档导航

- 总体架构与三层契约：[docs/architecture/overview.md](docs/architecture/overview.md)
- 中端技术文档与源码精讲：[docs/midend/README.md](docs/midend/README.md) · [Ch40 中端 Pass 源码导读](docs/tutorials/02-midend/ch40-midend-passes-source-walkthrough.md)
- 后端技术文档与源码精讲：[docs/backends/README.md](docs/backends/README.md) · [CUDA NVPTX 后端](docs/backends/cuda_nvptx.md) · [Ch41 CUDA 融合与自动代码生成](docs/tutorials/03-backends/ch41-cuda-outlining-fusion-and-auto-codegen.md)
- C99 运行时与 Serving：[docs/src/runtime/README.md](docs/src/runtime/README.md)
- 完整 4 阶段教程索引：[docs/tutorials/README.md](docs/tutorials/README.md)
- 基准评测指南：[benchmarks/README.md](benchmarks/README.md)
