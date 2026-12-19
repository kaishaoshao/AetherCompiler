# 第 24 章：手写 RVV 1.0 微核、裸机多核并行、28 层 FP8 自回归与多核 NPU Cluster + NoC 集合通信仿真

> **本章主题**：同时交付两条硬核工程主线，并从寄存器级讲透“什么是手写 RVV 微核”：
> 1. **路线 3（RISC-V 性能冲刺）**：手写 RVV 1.0 Intrinsic 微核（`rvv_microkernel.c`）、零 glibc Linux `clone()` 1T/2T/4T 多核并行 GEMM、以及完整 **28 层真实 `Qwen3-0.6B-FP8`** 零物化零 `malloc` RISC-V ELF 端到端自回归生成；
> 2. **路线 2（多核 NPU Cluster + NoC 集合通信仿真）**：将 `aether.collective.{all_reduce, all_gather, all_to_all}` 下沉至 `AetherEmitNPUCmdStream` 与 `npu_sim.py` 第 5 硬件引擎（`05_NOC_COLLECTIVE`），量化评估 1C→2C→4C→8C 集群扩展效率与 Ring vs Tree NoC 拓扑拐点。

---

## 1. 深度解析：什么是手写 RVV 微核（Handwritten RVV Microkernel）？

在现代 AI 编译器（BLIS / XNNPACK / OneDNN / llama.cpp / TVM）中，**“微核（Microkernel）”是指针对特定 CPU 向量寄存器文件手工精确排布指令的最内层极小矩阵块计算函数**（典型形状如 $M_r \times N_r = 4 \times 2\text{VL}$）。

### 1.1 为什么光靠 LLVM 自动向量化（Auto-Vectorization）还不够？

以 GEMM $C[M, N] = A[M, K] \times B[K, N]$ 为例，对比三层进化：

```text
  [层级 1：朴素标量循环 (M, N, K)]
    • 每次内层 k 都要跨步读取 B[k, n]，Cache Miss 严重，且每次只算 1 个标量 MAC。

  [层级 2：LLVM 自动向量化 (M, K, N) Broadcast-FMA]
    • 把内层变成 stride-1 连续访存，LLVM 能生成 `vfmacc.vf`。
    • 缺陷：对同一条 B[k, n..n+vl] 向量通常只配对 1~2 行 A，且在 K 循环内反复读写 C[m, n]（L1 访存压力大）；
      遇到 FP8 在线反量化等位运算时，编译器常因寄存器溢出或无法证明无别名而退回标量/低 LMUL 代码。

  [层级 3：手写 RVV 1.0 寄存器驻留微核 (`Mr=4 x Nr=2*VL`, LMUL=m2)]
    • 核心秘诀 1（累加器锁死在向量寄存器）：
      在 K 循环开始前，把 4 行输出块 `c0, c1, c2, c3` 直接锁在 8 个物理 RVV 向量寄存器（`LMUL=2`，每组占 2 个寄存器，
      在 VLEN=256 下 1 条 `m2` 向量同时装 16 个 FP32，4 行共 64 个累加器！）。整个 K=0..K-1 过程中 **0 次读写 C 内存**！
    • 核心秘诀 2（外积广播 4x 复用 B 带宽）：
      每个 `k` 只执行 **1 条 `vle32.v`** 读入 `B[k, n..n+vl)`，立即执行 **4 条 `vfmacc.vf`** 分别乘加 `A[m+0..3, k]` ——
      B 的 L1 访存带宽利用率直接拉高 **4 倍**！
    • 核心秘诀 3（VLA 向量长度无关 `vsetvli`）：
      与 x86 AVX-512 / ARM NEON 写死宽度不同，RVV 1.0 通过 `__riscv_vsetvl_e32m2(N - n)` 在运行期自动获取硬件 `VL`：
      同一份二进制跑在 VLEN=128 上自动算 8 列、跑在 VLEN=256 上算 16 列、跑在 VLEN=512 上算 32 列，
      连边界尾块（`N % VL != 0`）也自动掩码处理，**零标量尾循环、零重编译**！
```

### 1.2 本项目手写 RVV 1.0 微核源码与反汇编审计（[rvv_microkernel.c](../../midend-riscv/runtime/rvv_microkernel.c)）

我们实现了两个商业级手写 RVV 1.0 微核，并使用 `clang-19 --target=riscv64-unknown-linux-gnu -march=rv64gcv -O3` 编译 + `llvm-objdump-19 -d --mattr=+v` 审计：

1. **`aether_rvv_gemm_f32_mr4`（`4 × 2*VL` 寄存器驻留 FP32 GEMM 微核）**：
   - 反汇编实测：**`52` 条 RVV 1.0 指令**（`vsetvli=4`、`vle32.v=2`、**`vfmacc.vf=5`** — 主循环严格达到 1 次 `vle32.v` 驱动 4 条寄存器驻留 `vfmacc.vf`！）。
2. **`aether_rvv_fp8_e4m3_gemv_block128`（零物化在线 FP8 E4M3FN 块量化 RVV 微核）**：
   - 单条 `__riscv_vle8_v_u8mf2` 一次载入 `2*VL` 个 FP8 字节，在 `vuint32m2_t` 向量寄存器内无分支并行解码常规数与次正规数（`__riscv_vmerge_vvm_f32m2`），直接送入 `__riscv_vfmacc_vf_f32m2`。
   - 反汇编实测：**`46` 条 RVV 1.0 指令**（`vle8.v=1`、`vmerge.vvm=1`、`vfmacc.vf=1` — 100% 向量化在线解码 + FMA，零中间 `[K, N]` FP32 内存分配！）。

---

## 2. 路线 3 实测：裸机 `clone()` 多核并行 + 全 28 层 `Qwen3-0.6B-FP8` 零物化自回归

### 2.1 零 glibc 裸机 RISC-V 多核并行（[benchmark_rvv_microkernel_and_multicore.py](../../midend-riscv/benchmark_rvv_microkernel_and_multicore.py)）

在 `-ffreestanding -nostdlib` 裸机环境下，用 14 行 `__attribute__((naked))` RISC-V 汇编跳板直接调用 Linux `SYS_clone = 220`（`CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM`），在 `qemu-riscv64` 上实跑 `[128, 512] × [512, 512]` FP32 GEMM（×3 轮，零误差 `MaxDiff < 1e-4`）：

| 实现模式 | `qemu-riscv64` 耗时 | 相对朴素 1T 加速比 | 多核并行效率 |
| :--- | ---: | :---: | :---: |
| Naive `(M, N, K)` 1T | `573.1 ms` | `1.00x` | — |
| `Mr=4 × Nr=4` 寄存器分块微核 1T | `424.7 ms` | **`1.35x`** | `100.0%` |
| `Mr=4 × Nr=4` + `clone()` 2T 并行 | `215.3 ms` | **`2.66x`**（较 1T **1.97x**） | **`98.5%`** |
| `Mr=4 × Nr=4` + `clone()` 4T 并行 | **`116.3 ms`** | **`4.93x`**（较 1T **3.65x**） | **`91.3%`** |

### 2.2 完整 28 层真实 `Qwen3-0.6B-FP8` 零物化自回归生成（[run_qwen3_28l_fp8_generate_riscv.py](../../midend-riscv/run_qwen3_28l_fp8_generate_riscv.py)）

与 Ch23 的 28 层 BF16 版本相比，本实现直接将 1-byte `F8_E4M3` 权重 + `128×128` 块缩放因子零拷贝 `mmap` 后直喂 MLIR 融合算子 `--aether-to-linalg=fuse-dequant-matmul=true`：

| 对比维度 | 28 层 `Qwen3-0.6B` (BF16, Ch23) | 28 层 `Qwen3-0.6B-FP8` (E4M3FN, Ch24) |
| :--- | :--- | :--- |
| **总权重包体积** | `1,191 MB` | **`751.9 MB`（-36.9%）** |
| **全部 28 层投影权重** | `880 MB` | **`440.8 MB`（-50.0%！相对 FP32 -75%）** |
| **逐层解包 `.bss` 缓冲** | `60 MB`（`g_layer_w`） | **`0 MB`（零拷贝 `mmap` 直喂融合核！）** |
| **裸机 ELF / 单层 `.bss` / 堆分配** | `24.6 KB` / `48.0 KB` / `0 malloc` | **`19.5 KB` / `44.0 KB` / `model_alloc_count = 0`** |
| **RVV 1.0 指令数** | `93` insns | **`149` insns**（融合 FP8 解码 + PagedAttention） |
| **自回归输出 & 151,936 词表对拍** | `CosSim=1.000000`, 100% Token 一致 | **`'The capital of France is Paris. The capital'`**<br>`gen_ids=[12095, 13, 576, 6722]` (**100% 一致**)<br>**`CosSim = 1.000000`, `MaxAbsDiff = 4.39e-05`** |

---

## 3. 路线 2 实测：多核 NPU Cluster + 片上 NoC 集合通信仿真（[benchmark_npu_cluster_noc.py](../../midend-riscv/benchmark_npu_cluster_noc.py)）

### 3.1 前端多卡 IR 到 NPU NoC 硬件引擎的贯通

1. **[AetherToLinalg.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherToLinalg.cpp)**：新增 `LowerAllReduceOp`、`LowerAllGatherOp`、`LowerAllToAllOp`（采用真多通道归约/分块路由，避免被 `--canonicalize` 误折叠），在 `linalg.generic` 上保留标准 `aether.collective_kind` / `aether.collective_lanes` / `aether.collective_bytes` 元数据；
2. **[AetherEmitNPUCmdStream.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherEmitNPUCmdStream.cpp)**：新增 `--num-cores` / `--noc-bw-gbs` / `--noc-latency-cycles` / `--noc-topology=ring|tree`，将显式多卡集合通信及多核 TP 切分发射为 **`NOC_ALLREDUCE` / `NOC_ALLGATHER` / `NOC_ALLTOALL`** 命令；
3. **[npu_sim.py](../../midend-riscv/npu_sim.py)**：新增第 5 硬件引擎 **`05_NOC_COLLECTIVE`**，精确建模 Ring 与 Tree 通信延迟（含启动跳数 $\alpha$ 与带宽项）并输出 Chrome Tracing 独立轨道。

### 3.2 显式多卡 IR 与 1C→2C→4C→8C 集群扩展实测

- **显式多卡集合通信 IR（`DC-2MB` @ `512 GB/s` NoC）**：
  - 2-NPU TP SwiGLU（`aether.collective.all_reduce`）：`1x NOC_ALLREDUCE`，总 `547,481` cycles（`0.547 ms`），`NOC = 592` cycles（`0.11%`）；
  - 4-NPU EP MoE（`2x aether.collective.all_to_all`）：`2x NOC_ALLTOALL`，总 `253,956` cycles（`0.254 ms`），`NOC = 1,008` cycles（`0.40%`）。
- **1C → 2C → 4C → 8C 集群扩展性与 Ring vs Tree 拐点（`Qwen3-0.6B Layer-0, seq=64`）**：

| 芯片档位（NoC 带宽） | 核数 | 拓扑 | 总周期数 | 延迟（@1 GHz） | 加速比 | 并行效率 | NOC 占比 | CUBE% | DMA% |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `Mid-256K` (`128 GB/s`) | 1C | ring | `3,452,352` | `3.452 ms` | `1.00x` | `100.0%` | `0.00%` | `65.1%` | `80.4%` |
| `Mid-256K` (`128 GB/s`) | 2C | ring | `2,247,379` | `2.247 ms` | `1.54x` | `76.8%` | `0.11%` | `50.0%` | `84.5%` |
| `Mid-256K` (`128 GB/s`) | 4C | ring | `1,646,819` | `1.647 ms` | `2.10x` | `52.4%` | `0.15%` | `34.1%` | `88.6%` |
| `Mid-256K` (`128 GB/s`) | 8C | **ring** | **`1,352,013`** | `1.352 ms` | `2.55x` | `31.9%` | **`0.21%`** | `20.8%` | `91.7%` |
| `Mid-256K` (`128 GB/s`) | 8C | tree | `1,353,773` | `1.354 ms` | `2.55x` | `31.9%` | `0.34%` | `20.8%` | `91.6%` |
| `DC-2MB` (`512 GB/s`) | 1C | ring | `956,695` | `0.957 ms` | `1.00x` | `100.0%` | `0.00%` | `78.3%` | `70.9%` |
| `DC-2MB` (`512 GB/s`) | 2C | ring | `546,698` | `0.547 ms` | `1.75x` | `87.5%` | `0.14%` | `68.6%` | `74.0%` |
| `DC-2MB` (`512 GB/s`) | 4C | ring | `342,450` | `0.342 ms` | `2.79x` | `69.8%` | `0.34%` | `54.7%` | `78.2%` |
| `DC-2MB` (`512 GB/s`) | 8C | ring | `242,236` | `0.242 ms` | `3.95x` | `49.4%` | `0.81%` | `38.7%` | `82.3%` |
| `DC-2MB` (`512 GB/s`) | 8C | **tree** | **`241,956`** | `0.242 ms` | `3.95x` | `49.4%` | **`0.69%`** | `38.7%` | `82.4%` |

> **关键协同设计发现**：在 8 核集群上，`Mid-256K`（带宽受限）下 **Ring 优于 Tree**（`0.21%` vs `0.34%`），而 `DC-2MB`（512 GB/s 高带宽、小消息启动延迟主导）下 **Tree 优于 Ring**（`0.69%` vs `0.81%`），直观复现了真实多芯片互联的带宽-延迟拐点！

---

## 4. 全量质量门禁

- **MLIR FileCheck (`CTest #27`)**：[aether_collective_and_npu_cluster_noc.mlir](../../tests/mlir/conversion/aether_collective_and_npu_cluster_noc.mlir)，Release **`38/38 PASSED (100%)`**。
- **Clang-19 ASan + UBSan 独立目录构建**：**`38/38 PASSED (100%)`**。
- **轻量 `.venv` 全量 Pytest**：**`66 passed, 24 skipped`**（含手写 RVV 审计 + `clone()` 多核 + NPU Cluster NoC）。
- **`venv-ta` 真实权重回归**：NPU Cluster/NoC + Handwritten RVV/MultiCore + 全 28 层 `Qwen3-0.6B-FP8` 生成全部通过。
