# AetherCompiler

**面向多代异构芯片（GPU / RISC-V / x86 / 自研 NPU）的商业级、全栈 MLIR-19 AI 编译器与纯 C99 推理运行时。**

采用 Modular / MAX 风格前端与严格物理隔离的三层契约架构：前端模型生态、硬件参数化中端、五大可插拔后端彼此零耦合，零 PyTorch/cuBLAS 依赖即可将主流大模型静态编译为原生可执行产物。

---

## 三层架构与双契约边界

```text
  PyTorch / ONNX / HF / Python DSL
        │
        ▼  Layer 1: Frontend (aether_r -> aether + aether_sh)
  ══ Contract #1: model.aetherbc + weight_plan.json
        │
        ▼  Layer 2: Midend (AetherToLinalg -> Fuse -> MinPeak -> Tile -> StaticPlan -> DMA)
  ══ Contract #2: model.mid.mlir + midend_manifest.json   (+ targets/{cpu,gpu,npu}/*.json)
        │
        ▼  Layer 3: Pluggable Backends (backends/registry.py)
        ├── cuda     -> 单一动态 .so (42 PTX 8.5 内核 + CUDA Graph)
        ├── riscv    -> 裸机静态 ELF (RV64GC / RVV 1.0 手写微核)
        ├── x86_cpu  -> 原生 x86_64 AVX2 .so
        ├── npu_isa  -> AetherNPU-64 v1.0 二进制 (.anpu) + C99 比特级 ISS
        └── npu_sim  -> 多引擎命令流 + Cluster NoC 周期精确仿真
        │
        ▼  Layer 4: Pure-C99 Runtime (libaether_rt.a · aether-serve · OpenAI SSE)
```

---

## 核心实测成果

| 维度 | 实测指标与验证结果 |
| :--- | :--- |
| **NVIDIA Blackwell (`sm_120`)** | 真实 28L **`Qwen3-0.6B-FP8`** 单一动态 `.so` (`T=?, B=?`)：`B=1` Decode **`1.3249 ms/tok` (`754.8 tok/s` = `118.3%` 官方 `vLLM 0.32.0`)**，65/65 Token 比特级一致；`B=64` **`1.9105 ms/step` (`33,499.6 tok/s` = `100.6%` vLLM)**；真实 **`Qwen4-35B-A3B`** 256-Expert MoE 稀疏 `grouped_matmul` (`CosSim=1.0000000`) `B=1` **`0.0820 ms/L`**、`B=64` **`1.3399 ms/L` (`1,014.2 GB/s`)**；48 个 PTX 8.5 内核全部 `0 B` Spill |
| **RISC-V (`RV64GCV` RVV 1.0)** | 零依赖裸机静态 ELF + 手写 RVV 1.0 `4×16` 微核 + 多核 `clone()` 线程池，真实 28L `Qwen3-0.6B-FP8` 在 QEMU 8.2.2 端到端正确续写 |
| **自研 NPU 双轨验证** | 固定 64-bit `AetherNPU-64 v1.0` ISA + 纯 C99 比特级 ISS（与 x86 对拍 `CosSim > 0.999999`）+ 多核 NoC 周期精确仿真与 DSE |
| **前沿模型全栈覆盖** | 稠密 LLM / FP8 / W4A16 AWQ / 32E–256E MoE / Whisper / ViT / Mamba SSM / SmolVLM / DeepSeek-V4 / Qwen4-MoE / Kimi-K3，Golden 对拍 `CosSim = 1.000000` |
| **商业工程质量门禁** | Release CTest `45/45` · Midend-Only 裁剪 `39/39` · Pytest `100+` 全绿 · Clang-19 ASan+UBSan `45/45` · 架构隔离自动化门禁 |

---

## 目录结构（LLVM 风格多层级组织）

```text
AetherCompiler/
├── compiler/                         # C++17 / MLIR-19 核心编译器
│   ├── include/aether/               # Dialect / Contract / Transforms / Midend / Backends
│   ├── lib/
│   │   ├── Dialect/                  # aether / aether_r / aether_sh 方言实现
│   │   ├── Contract/                 # .aetherbc 二进制契约编解码
│   │   ├── Transforms/               # 前端优化 Pass（水平融合、量化折叠、AMP）
│   │   ├── Midend/{Conversion,Transforms,Target}/   # 硬件参数化中端 Pass 库
│   │   └── Backends/{CUDA,RISCV,NPU}/               # CMake 物理隔离后端 Pass 库
│   └── tools/                        # aether-opt, aether-contract-test
├── runtime/                          # 零依赖纯 C99 商业运行时 (libaether_rt.a)
│   ├── include/aether/               # runtime / weights / serving / llm_server / npu_isa
│   ├── lib/{Core,Serving,NPU}/       # 统一会话、.aetherw mmap、Continuous Batching、ISS
│   ├── tools/                        # aether-run, aether-serve, aether-npu-iss
│   └── tests/                        # 纯 C99 单元测试
├── python/aether/                    # Modular/MAX 风格前端 SDK、模型库与 CLI
├── midend/                           # 独立中端驱动（契约 #1 -> 契约 #2）
├── backends/                         # 五大纯可插拔后端 (cuda/riscv/x86_cpu/npu_isa/npu_sim) + registry.py
├── targets/{cpu,gpu,npu}/            # 外部硬件 TargetProfile JSON 配置库
├── benchmarks/{cuda,riscv,npu_sim}/  # 独立性能基准与 DSE 套件（与 backends/ 严格分离）
├── examples/{riscv,x86_cpu}/         # 独立端到端示例
├── tools/                            # OpenAI HTTP/SSE 服务、代码复杂度审计
├── docs/{architecture,frontend,midend,backends,runtime}/   # 分层技术手册
├── tutorials/                        # Ch00 ~ Ch39 逐行代码实战教程
└── tests/
    ├── mlir/{Dialect,Transforms,Conversion,Diagnostics}/   # MLIR FileCheck 测试集
    └── python/                       # 全栈端到端、差值 Fuzz 与架构隔离测试
```

---

## 快速上手

```bash
# 1. 编译 C++17 MLIR-19 编译器与纯 C99 运行时，并运行 CTest 全量门禁
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo   -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19   -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir -DPython_EXECUTABLE=$(pwd)/.venv/bin/python3
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# 2. 运行 Python 全栈测试与架构隔离门禁
.venv/bin/python3 -B -m pytest -q tests/python/

# 3. 端到端编译模型（自动走 Frontend -> Midend -> 注册后端）
.venv/bin/aether-compile --model qwen3 --backend cuda   --target-json targets/gpu/nvidia_rtx_pro6000_sm120.json --out-dir /tmp/aether_out
```

---

## 文档与导航

| 文档 | 说明 |
| :--- | :--- |
| **[技术文档总览](docs/README.md)** | 架构与双契约规范、前端、中端、五大后端与运行时全套技术手册 |
| **[中端技术手册](docs/midend/README.md)** | `AetherToLinalg`、零物化 FP8 融合、FlashAttention、Min-Peak 调度、双层 SRAM 静态规划、DMA |
| **[后端技术手册](docs/backends/README.md)** | [CUDA PTX 8.5](docs/backends/cuda_nvptx.md) · [RISC-V RVV 1.0](docs/backends/riscv_rvv.md) · [x86_64 CPU](docs/backends/x86_cpu.md) · [自研 NPU ISA & Sim](docs/backends/npu_isa_and_sim.md) |
| **[纯 C99 运行时手册](docs/runtime/README.md)** | `libaether_rt.a`、`.aetherw` mmap、Continuous Batching 服务与 OpenAI SSE |
| **[独立性能基准套件](benchmarks/README.md)** | Blackwell vs vLLM 0.32.0、RISC-V RVV 1.0 与 NPU DSE 复现指南 |
| **[逐行代码实战教程](tutorials/README.md)** | `Ch00` ~ `Ch39` 全栈源码级教学文档与 [新模型扩展手册](tutorials/APPENDIX_A_NEW_MODEL_PLAYBOOK.md) |
| **[版本变更日志](CHANGELOG.md)** | `v0.1.0` 发布记录与后续演进里程碑 |

## License

本项目采用 [Apache License 2.0](LICENSE)。
