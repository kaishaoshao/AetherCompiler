# 第 37 章 · 路线 I：商业级编译器架构大扫除——四大巨石拆解、后端纯净隔离、插件式注册表与自动化分层红线

> **本章定位**：在 [第 36 章](../ch36-route-hplus-real-qwen3-fp8-vs-vllm-and-layering/README.md) 完成真实 28 层 `Qwen3-0.6B-FP8` 对决 `vLLM 0.32.0`（`B=1` 达 `82.7%`）与仓库架构体检后，本章彻底执行**路线 I（编译器模块化大扫除）**，在不破坏任何一条编译/运行语义的前提下，将工程结构收口为真正商业级、可扩展的多后端编译器骨架。

---

## 1. 重构前后全景对比

| 维度 | 重构前（Route H+ 体检发现） | 重构后（Route I 落地） |
| :--- | :--- | :--- |
| **`AetherToLinalg` 中端 Lowering** | 单文件 `2,724` 行巨石 | 拆分为 **5 个领域编译单元** + 1 个内部头：`AetherToLinalg.cpp` (`435` 行)、`Elementwise` (`503`)、`MatmulQuant` (`467`)、`AttentionNorm` (`1,070`)、`ControlFlow` (`332`)，Ninja 并行编译 |
| **`AetherOutlineCUDAKernels` 后端 Pass** | 单文件 `1,415` 行巨石 | 拆分为 **3 个独立编译单元** + 1 个内部头：`CUDAPatternMatchers.cpp` (`518` 行)、`CUDAHorizontalFusion.cpp` (`299` 行)、`AetherOutlineCUDAKernels.cpp` (`604` 行) |
| **CUDA 驱动运行时 (`cuda_driver_rt.c`)** | `2,711` 行，编译出的 `.so` 混入 616 行遗留 `aether_cuda_llm_*` 手写 benchmark 代码 | 拆为 `cuda_driver_core.c.inc` (`809`) + `cuda_mlir_ops.c.inc` (`962`) + `cuda_mlir_fused_fp8_ops.c.inc` (`335`)；遗留手写 harness 彻底抽离至 `benchmarks/cuda/aether_cuda_llm_bench_rt.c`，**编译 `.so` 符号 100% 纯净** |
| **NVPTX64 36 核 PTX 套件** | 单文件 `2,788` 行 | 拆为 `kernels/` 下 5 个算子域模块（`ptx_common.h`, `gemm_mma.c.inc`, `gemv_fp8.c.inc`, `attention_kv.c.inc`, `elementwise_norm.c.inc`），单命令编译仍精确产出 36 核 `0 B` spill PTX 8.5 |
| **`backends/` 目录纯洁性** | `riscv/`、`npu_sim/`、`x86_cpu/` 内混杂 13 个 demo/benchmark/DSE 脚本（~4,600 行），反向导入 `aether.models` | 全部通过 `git mv` 迁至顶层 `examples/` 与 `benchmarks/`，**4 个后端均实现零前端导入、零兄弟后端导入** |
| **CLI 后端调度 & 前端分层** | `cli.py` 硬编码 `import` 4 个后端；`aether.nn/blocks.py` 反向导入 `aether.models.whisper` | 新增插件式懒加载 **`backends/registry.py`**（新 NPU 后端可热注册，无需改 `cli.py`）；`whisper_mha` 移至 `aether.nn.custom_ops`，彻底消除 `nn ↔ models` 循环依赖 |
| **防回退机制** | 仅靠人工 code review | 新增 CI 自动化红线测试 **`tests/python/test_architecture_layering.py`**（6 项静态 AST + C++ `#include` DAG + 文件行数预算 + `.so` 符号纯洁性门禁） |

---

## 2. 新的三层 + 插件式目录边界

```text
AetherCompiler/
├── src/frontend/python/aether/              # L0-L3 前端（严格 DAG: cli -> models -> nn -> graph；cli 仅经由 backends.registry 调度）
├── compiler/
│   ├── include/aether/         # Dialect / Transforms / Midend / Backends 头文件（严格无环 DAG）
│   └── lib/
│       ├── Dialect/            # 仅依赖 MLIR 核心（0 Midend/Backend 引用）
│       ├── Transforms/         # 仅依赖 Dialect（0 Midend/Backend 引用）
│       ├── Midend/             # AetherToLinalg 5 域 TU + 融合/分块/静态内存规划（0 Backend 引用）
│       └── Backends/{CUDA,RISCV,NPU}/ # 可插拔后端 Pass（各后端间 0 交叉引用）
├── backends/
│   ├── registry.py             # 插件式懒加载后端注册表（register_backend / list_backends / compile_midend_for_backend）
│   ├── x86_cpu/                # 仅含编译器与运行时（0 demo/benchmark，0 前端依赖）
│   ├── riscv/                  # 仅含编译器与 RVV 运行时（0 demo/benchmark，0 前端依赖）
│   ├── npu_sim/                # 仅含命令流编译与仿真核（0 demo/benchmark，0 前端依赖）
│   └── cuda/runtime/           # 仅含纯编译器运行时 + kernels/ 5 域 PTX 模块（0 遗留 benchmark harness）
├── runtime/                    # 零依赖纯 C99 推理运行时 `libaether_rt.a` + `.aetherw` mmap 加载器
├── examples/                   # 端到端演示与生成脚本（从 backends/ 迁出）
├── benchmarks/                 # 全平台基准评测、DSE 报告与遗留 Route G/G+ CUDA harness（从 backends/ 迁出）
└── tests/python/test_architecture_layering.py  # 永久架构分层红线 CI 门禁
```

---

## 3. 如何接入一个新的自研 NPU 后端（不修改 `cli.py`）

得益于 `backends/registry.py`，未来芯片团队接入新后端只需三步：

```python
from backends.registry import BackendSpec, register_backend

def compile_my_npu(mid_manifest_path, be_dir, out_root, opts):
    # 消费 Contract #2 (`midend_manifest.json` + `.mid.mlir`) -> 生成目标芯片固件/指令流
    return {"artifact_path": ..., "runtime_abi_path": ...}

register_backend(BackendSpec(
    name="my_npu_v1",
    description="Proprietary 64-bit NPU backend",
    default_dma_staging=True,
    handler=compile_my_npu,
))
```

---

## 4. 自动化架构红线验证命令

```bash
.venv/bin/python3 -B -m pytest tests/python/test_architecture_layering.py -v
```
