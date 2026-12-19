# 第 23 章：真实 28 层 Qwen3-0.6B 零 Malloc RISC-V 端到端自回归生成 + 32 专家稀疏 MoE 与 O(1) Mamba SSM 双后端实测

> **本章里程碑**：至此，AetherCompiler 独立中后端（`dev/midend`）已覆盖当代全部 7 大主流 AI 模型家族的**真实权重端到端编译执行**——包括**完整 28 层 6 亿参数 LLM 自回归文本生成**、**32 专家 3D 稀疏 MoE** 与 **O(1) 循环状态空间模型（SSM）**，全部仅消费冻结 `.aetherbc` 契约，在 **RISC-V 64-bit（`RV64GC` + `RVV 1.0`）** 与 **3 档 NPU 命令流仿真器** 上完成双后端实测对拍！

---

## 1. 里程碑一：完整 28 层真实 `Qwen3-0.6B` 在单个 `24.6 KB` 零 Malloc RISC-V ELF 上自回归生成

源码：[benchmarks/riscv/run_qwen3_28l_generate_riscv.py](../../benchmarks/riscv/run_qwen3_28l_generate_riscv.py)

### 1.1 商业级部署架构：双契约编译 + 零拷贝 `mmap` 权重流 + 28 层静态 Paged KV 池

传统教学编译器往往把 28 层展开成巨型单体 IR，导致编译缓慢且 ELF 膨胀。本实现采用真实商业推理引擎架构：

```text
  [Frozen Contract #1] qwen3_paged_layer_step.aetherbc
    • 完整 Qwen3 架构：RMSNorm -> Q/K/V -> QK-Norm -> NeoX Split-Half RoPE
      -> aether.paged_kv_write (原地写入 4D KV 池) -> aether.paged_attention (GQA 16Q/8KV)
      -> O-Proj + 残差 -> RMSNorm -> SwiGLU MLP + 残差
    • 编译参数：--aether-linalg-fuse --aether-schedule-min-peak
                --aether-linalg-tile="target=rv64gcv-v256 enable-microkernel=true"
                --aether-static-memory-plan="target=rv64gcv-v256"
    • 结果：单层 .bss 工作区仅 48.0 KB、0 动态 alloc、93 条 RVV 1.0 向量指令！
        │
  [Frozen Contract #2] qwen3_final_norm.aetherbc  (Final RMSNorm)
        │
        ▼  clang-19 -march=rv64gc -O3 -ffreestanding -nostdlib -static -fuse-ld=lld-19
           + qwen3_28l_driver.c + runtime/riscv_freestanding_rt.c (openat/mmap/munmap 裸机系统调用)
   qwen3_28l_generate.rv64gc.elf  (总大小仅 24.6 KB！)
```

- **裸机零拷贝权重加载**：[riscv_freestanding_rt.c](../../src/backends/riscv/runtime/riscv_freestanding_rt.c) 新增 RISC-V Linux 64-bit 原始 `ecall` 系统调用 `rv_open_ro`（`SYS_openat=56`）、`rv_mmap_ro`（`SYS_mmap=222`）、`rv_munmap`（`215`）、`rv_close`（`57`），零拷贝映射 1.19 GB BF16 权重包；逐层复用静态 `.bss` 缓冲解包 BF16→FP32 并依次调用 28 次 MLIR 编译产物 `_mlir_ciface_qwen3_paged_layer_step`，28 层各自持有独立的静态 `.bss` Paged KV 池（共 14 MB），最后调用 `_mlir_ciface_qwen3_final_norm` 与完整 **151,936 词表 LM-Head** 贪心采样输出。

### 1.2 一键复现与实测对拍数据

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B benchmarks/riscv/run_qwen3_28l_generate_riscv.py
```

| 指标 | 实测结果 |
| :--- | :--- |
| **独立裸机 RISC-V ELF 大小** | **`24.6 KB`**（`-ffreestanding -nostdlib -static`，零 glibc） |
| **单层静态 `.bss` 工作区 / 堆 `malloc` 次数** | **`48.0 KB`** / **`model_alloc_count = 0`**（全 28 层 × 9 步共 252 次层调用零堆分配！） |
| **RVV 1.0 向量化指令数（`RV64GCV`）** | **`93` 条 RVV 向量指令** |
| **输入 Prompt** | `'The capital of France is'`（`ids = [785, 6722, 315, 9625, 374]`） |
| **RISC-V ELF 真实自回归输出（`qemu-riscv64`）** | **`'The capital of France is Paris. The capital of'`**（`gen_ids = [12095, 13, 576, 6722, 315]`，耗时 `29.34s`） |
| **PyTorch 28 层 Golden 输出** | **`'The capital of France is Paris. The capital of'`**（`gen_ids = [12095, 13, 576, 6722, 315]`，**100% 逐 token 一致**） |
| **末步全 151,936 词表 Logits 精度** | **`CosSim = 1.000000`**，**`MaxAbsDiff = 4.58e-05`** |

---

## 2. 里程碑二：真实 32 专家稀疏 MoE（`Granite-3.1-1B-A400M`）与 O(1) SSM（`Mamba-130M`）双后端实测

源码：[benchmarks/riscv/benchmark_moe_and_ssm_riscv_npu.py](../../benchmarks/riscv/benchmark_moe_and_ssm_riscv_npu.py)

### 2.1 中端编译器关键增强

为使稀疏 MoE 与循环 SSM 在不改动冻结前端 `AetherOps.td` 契约的前提下原生跑通中后端，本章做了两项通用编译器增强：

1. **溢出安全的 `aether.custom("softplus")` Lowering + 裸机精确 `logf`**：
   - 在 [AetherToLinalg.cpp](../../src/midend/lib/Conversion/AetherToLinalg.cpp) 中新增 `LowerSoftplusCustomOp`，将 Mamba SSM 的时间步投影激活 `softplus(x)` 降级为数值稳定的 `max(x, 0) + math.log(1 + math.exp(-|x|))`；
   - 在 [riscv_freestanding_rt.c](../../src/backends/riscv/runtime/riscv_freestanding_rt.c) 中提供基于 IEEE-754 尾数归约的 11 阶奇数多项式 `logf`（零 `libm` 依赖，精度 `< 5e-8`）。
2. **嵌套 `scf.while` / `scf.for` / `scf.if` 循环体内非逃逸缓冲的静态规划**：
   - 升级 [AetherStaticMemoryPlan.cpp](../../src/midend/lib/Transforms/AetherStaticMemoryPlan.cpp)，扫描嵌套控制流区域中不逃逸（不流入 `scf.yield` / `scf.condition` / `func.return`）的 `memref.alloc`，以宿主顶层控制流节点为生命周期区间 `[topIdx, topIdx]` 自动打包进 `.bss` 静态工作区（循环体内多个非逃逸缓冲自动互斥，同时与循环前后的缓冲复用 `.bss` 槽位）。
   - 在真实 `Mamba-130M` Layer-0（8 步 `aether.while` 递推）中，该增强直接将动态 `memref.alloc` 由 **`16` 降至 `6`（-62.5%）**、运行期堆 `malloc` 由 **`132` 降至 `51`（-61.4%）**，且 `.bss` 工作区保持 `258.0 KB` 未增长 1 字节！

### 2.2 一键复现与双后端实测数据（RISC-V 64-bit + RVV 1.0 + 3 档 NPU DSE）

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B benchmarks/riscv/benchmark_moe_and_ssm_riscv_npu.py
```

| 真实模型与核心原语 | RISC-V ELF 实测（`qemu-riscv64`） | 数值精度 vs PyTorch Golden | RVV 1.0 指令 | 3 档 NPU 命令流 DSE（@1 GHz） |
| :--- | :--- | :--- | :---: | :--- |
| **`Granite-3.1-1B-A400M`**<br>32 专家稀疏 MoE Layer-0<br>（`201 MB` 3D 融合权重, Top-8, `aether.grouped_matmul` + MuP `0.22`） | `1089–1134 ms`, `ELF=15.3 KB`<br>`.bss ws = 448.0 KB`<br>**`model_allocs = 0`**, `dyn_allocs = 0`<br>（本批激活 `20/32` 专家） | **`CosSim = 1.000000`**<br>`MaxDiff = 1.04e-06` | `25` insns | `Edge-128K`: `11.215 ms` (`dma_bound`, 14%)<br>`Mid-256K`: `3.385 ms` (`dma_bound`, 23%)<br>`DC-2MB`: **`1.202 ms`** (**9.3x**, `dma_bound`, 65%) |
| **`Mamba-130M-HF`**<br>O(1) 状态空间模型 SSM Layer-0<br>（4-tap 因果 Conv1D + `softplus` + `aether.while` 递推 + `buffer.slice_store`） | `215–218 ms`, `ELF=22.5 KB`<br>`.bss ws = 258.0 KB`<br>`model_allocs: 132 → 51` (**-61.4%**) | 输出 **`CosSim = 1.000000`**<br>O(1) 隐状态 `h` **`CosSim = 1.000000`** (`MaxDiff=1.53e-04`) | `111` insns | `Edge-128K`: `1.362 ms` (`dma_bound`, 15%)<br>`Mid-256K`: `0.395 ms` (`dma_bound`, 26%)<br>`DC-2MB`: **`0.121 ms`** (**11.3x**, `dma_bound`, 59%) |

> **跨架构 NPU Co-Design 洞察**：与稠密 LLM / ViT / Whisper 在 `DC-2MB` 上全部翻转为 `cube_bound` 不同，**32 专家稀疏 MoE（`Granite`）与 O(1) 递推 SSM（`Mamba`）即便在 `DC-2MB`（512 GB/s HBM3E）上仍然保持 `dma_bound`**——直观量化了稀疏专家权重搬运与状态递推低算术强度对芯片显存带宽与片上缓存容量的真实压力。

---

## 3. 自动化回归与全量质量门禁

- **MLIR FileCheck (`CTest #26`)**：[aether_softplus_and_nested_static_plan.mlir](../../tests/mlir/conversion/aether_softplus_and_nested_static_plan.mlir)
- **Pytest 新增用例（[test_riscv64_rvv_backend.py](../../tests/python/test_riscv64_rvv_backend.py)）**：
  - `test_riscv64_softplus_and_nested_while_ssm_qemu`（纯 NumPy 零 PyTorch，轻量 `.venv` CI 直跑）
  - `test_riscv64_real_granite_moe_and_mamba_ssm_if_downloaded`
  - `test_riscv64_real_qwen3_28l_generate_if_downloaded`
- **全量门禁通过记录**：
  - Release `CTest`：**`37/37 PASSED (100%)`**
  - Clang-19 ASan + UBSan 独立目录构建 `CTest`：**`37/37 PASSED (100%)`**
  - `.venv` 轻量全量 Pytest：**`64 passed, 23 skipped`**
  - `venv-ta` 完整 RISC-V Pytest：**`16/16 PASSED (100%)`**（含全 28 层 Qwen3-0.6B 生成、Granite-32E MoE、Mamba-130M SSM 及 5 模型实测）
