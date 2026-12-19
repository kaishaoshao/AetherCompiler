# 系统整体架构、双契约边界与 LLVM 风格目录规范

AetherCompiler 采用面向未知/多代 AI 芯片（GPU / CPU / 自研 NPU）设计的**三层严格物理隔离架构**。任意两层之间**仅通过冻结的机器可读契约通信**，确保更换或新增硬件后端时，前端模型库与中端优化管线**零改动**。

## 1. 三层流水线与双契约边界

```text
  [ PyTorch / ONNX / HuggingFace / Python DSL ]
                       │
                       ▼
  ┌────────────────────────────────────────────────────────┐
  │  Layer 1: Frontend (`src/frontend/python/aether/` + `compiler/`)    │
  │  aether_r -> aether (L1 语义) + aether_sh (多卡切分)   │
  │  水平 GEMM 融合 · 量化转置折叠 · 约束化简 · AMP        │
  └──────────────────────────┬─────────────────────────────┘
                             │  ══ Contract #1: model.aetherbc (MLIR Bytecode v1.0)
                             │     + model.weight_plan.json (零前端源码依赖)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │  Layer 2: Hardware-Parameterized Midend                │
  │  (`src/midend/lib/` + `midend/run_midend.py`)     │
  │  + External TargetProfile (`src/midend/profiles/{cpu,gpu,npu,virtual_npu}/`)   │
  │  AetherToLinalg -> Fuse -> MinPeak -> Tile ->          │
  │  One-Shot Bufferize -> StaticMemPlan -> DMAStaging     │
  └──────────────────────────┬─────────────────────────────┘
                             │  ══ Contract #2: model.mid.mlir (linalg+memref+scf)
                             │     + model.midend_manifest.json (零 aether.* / 零后端符号)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │  Layer 3: Pluggable Backends (`backends/registry.py`)  │
  │  ├─ cuda     -> 单一动态 .so (37 PTX 8.5 内核 + Graph) │
  │  ├─ riscv    -> 静态裸机 ELF (RV64GC / RVV 1.0 微核)   │
  │  ├─ x86_cpu  -> 原生 x86_64 AVX2 .so                   │
  │  ├─ npu_isa  -> AetherNPU-64 v1.0 二进制 (.anpu)       │
  │  └─ npu_sim  -> 多引擎 CmdStream + NoC 周期精确仿真    │
  └──────────────────────────┬─────────────────────────────┘
                             │  ══ Runtime Bundle (`runtime_abi.json` + `.aetherw`)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │  Layer 4: Pure-C99 Commercial Runtime (`runtime/`)     │
  │  libaether_rt.a · aether-run · aether-serve (CB/SSE)   │
  │  aether-npu-iss (零 Python / 零 MLIR / 热路径零 malloc) │
  └────────────────────────────────────────────────────────┘
```

## 2. 强制架构隔离红线（CI 自动化守护）

由 [`tests/python/test_architecture_layering.py`](../../tests/python/test_architecture_layering.py) 在每次构建中强制执行：

1. **C++ 单向依赖规则**：
   - `src/frontend/lib/Dialect/` 与 `src/frontend/lib/Transforms/` **禁止** `#include` `aether/Midend/` 或 `aether/Backends/`；
   - `src/midend/lib/` **禁止** `#include` `aether/Backends/`；
   - `src/backends/{CUDA,RISCV,NPU}/` 彼此**禁止**交叉 `#include`，仅单向依赖 `AetherMidend`；
   - 支持 `-DAETHER_ENABLE_BACKEND_{CUDA,RISCV,NPU}=OFF` 独立裁剪（Midend-Only 门禁验证 `39/39` 全绿）。
2. **Python 隔离与插件化**：
   - `backends/<target>/` 禁止 import `aether.models` / `aether.nn` / `aether.graph` / `aether.interpreter` 及任何兄弟后端；
   - `src/frontend/python/aether/cli.py` 仅通过 `backends/registry.py` 懒加载分发，不硬编码后端实现；
   - `aether.nn` 禁止循环依赖 `aether.models`。
3. **代码规模与纯洁度红线**：
   - `backends/` 目录严禁存放 demo/benchmark 脚本（统一收口于 `examples/` 与 `benchmarks/`）；
   - `src/backends/cuda/runtime/` 仅保留纯编译器运行时，严禁混入测试微基准夹具；
   - 单文件行数受硬预算约束（Midend/CUDA Runtime `<= 1250` 行，CUDA Backend Pass `<= 800` 行）。

## 3. LLVM 风格多层级目录结构

```text
AetherCompiler/
├── compiler/                         # C++17 / MLIR-19 核心编译器（对齐 llvm-project/mlir 结构）
│   ├── include/aether/               # 公开头文件与 TableGen (.td)
│   │   ├── Dialect/{Aether,AetherR,AetherSH}/
│   │   ├── Contract/
│   │   ├── Transforms/
│   │   ├── Midend/
│   │   └── Backends/{CUDA,RISCV,NPU}/
│   ├── lib/
│   │   ├── Dialect/{Aether,AetherR,AetherSH}/
│   │   ├── Contract/
│   │   ├── Transforms/
│   │   ├── Midend/{Conversion,Transforms,Target}/
│   │   └── Backends/{CUDA,RISCV,NPU}/
│   └── tools/{aether-opt,aether-contract-test}/
├── runtime/                          # 零依赖纯 C99 商业运行时（对齐 compiler-rt 风格）
│   ├── include/aether/
│   ├── lib/{Core,Serving,NPU}/
│   ├── tools/
│   └── tests/
├── src/midend/profiles/{cpu,gpu,npu,virtual_npu}/            # 外部硬件 TargetProfile JSON 配置库
├── src/frontend/python/aether/                    # Modular/MAX 风格前端 SDK & CLI
├── midend/                           # 独立中端驱动（契约 #1 -> 契约 #2）
├── backends/                         # 五大纯可插拔后端 + registry.py
├── benchmarks/{cuda,riscv,npu_sim}/  # 独立性能基准与 DSE 套件
├── examples/{riscv,x86_cpu}/         # 独立端到端示例
├── tools/                            # OpenAI HTTP/SSE 服务、代码复杂度审计
├── docs/{architecture,frontend,midend,backends,runtime}/
├── tutorials/                        # Ch00 ~ Ch39 逐行实战教程
└── tests/
    ├── mlir/{Dialect,Transforms,Conversion,Diagnostics}/
    └── python/
```
