# Ch20 · 硬件无关中端抽象层：`TargetProfile` 与静态内存规划（Zero-Malloc Workspace / NPU SRAM）

> **所属分支**：`dev/midend`（严格隔离于 `dev/frontend`，零前端反向依赖，仅消费冻结 `.aetherbc`）。
> **核心目标**：在自研 NPU 指令集尚未定型的前提下，抽离出一套**足够抽象、零 ISA 硬编码**的商业级中端调度与内存规划基础设施——同一份 `.aetherbc` 既能以 **0 次模型 `malloc`/`free`** 编译成静态 RISC-V 64-bit ELF（`.bss` 静态工作区）并在 `qemu-riscv64` 上真机验证，也能一键切换至 `generic-npu-sram256k` / `generic-npu-sram2m` 自动推导分块与片上 SRAM 静态偏移表！

---

## 1. 为什么商业编译器必须把「硬件特征」从 Pass 中彻底抽离？

在早期原型中，Tiling 尺寸（如 `16,16,16`）、对齐字节数（`64B`）与片上容量检查往往散落在各个 Pass 中。一旦切换硬件（例如从 **RISC-V `RV64GCV` L1 Cache** 切换到 **未知自研 NPU 256 KB 片上 SRAM + 128B DMA Burst**），所有 Pass 都会被迫重写。

本章采用与 IREE TargetAttr / Modular TargetInfo / TVM USMP 一致的**两层完全解耦设计**：

```text
                        [Frozen .aetherbc (ABI v1.0)]
                                      │
                                      ▼
                     aether-opt --aether-to-linalg
                     aether-opt --aether-linalg-fuse
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            │   TargetProfile (Zero ISA Lock-In Descriptor)     │
            │   • ComputeUnitSpec (kind, vectorBits, macM/N/K,  │
            │                      supportsAsyncDMA)            │
            │   • MemorySpaceSpec (fastMem L1/SRAM, mainMem)    │
            └─────────────────────────┬─────────────────────────┘
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼                                                       ▼
  --aether-linalg-tile="target=..."                  --aether-static-memory-plan="target=..."
  (解析式工作集求解 -> (M, N, K) scf.for)              (精确活跃区间 + 贪心区间图着色 -> memref.view)
          │                                                       │
          ├──────────────────► RISC-V 64-bit ELF (.bss 0-malloc)  │
          └──────────────────► Future NPU SRAM / DMA Runtime ◄────┘
```

---

## 2. 第一步：声明式硬件画像（`src/midend/include/aether/Midend/TargetSpec.h`）

`TargetProfile` 只描述**计算微核粒度**与**存储层次约束**，不包含任何具体指令名：

```cpp
struct MemorySpaceSpec {
  std::string name;        // "l1_dcache" | "onchip_sram" | "hbm"
  int64_t spaceId;         // 0 = DDR/默认, 1 = 片上 SRAM
  int64_t capacityBytes;   // 例如 64 KB (RV64GCV L1) / 256 KB (NPU SRAM)
  int64_t alignmentBytes;  // 64B (RVV) / 128B-256B (NPU DMA Burst)
  double bandwidthGBs;
};

struct ComputeUnitSpec {
  std::string kind;        // "scalar" | "vector" | "systolic_cube"
  int64_t vectorBits;      // 256 (RVV VLEN=256), 512, 0
  int64_t macM, macN, macK;// 原生矩阵微核粒度
  bool supportsAsyncDMA;   // True -> 自动为双缓冲保留 2x 工作集预算
};
```

### 2.1 解析式 Matmul 分块求解器（`TargetProfile::deriveMatmulTileSizes`）

在 `TargetSpec.cpp` 中，给定元素字节数 `elemBytes`（如 `f32 = 4`），求解器从原生微核粒度 `(macM, macN, macK)` 出发，在工作集约束：

$$(T_M T_K + T_K T_N + T_M T_N) \cdot 	ext{elemBytes} \cdot (	ext{supportsAsyncDMA} ? 2 : 1) \le 0.25 \cdot 	ext{fastMem.capacityBytes}$$

下按 `N → M → K` 轮转倍增，自动为不同目标推导出贴合硬件的 `(M, N, K)` 分块：

| 内置 `TargetProfile` | 计算单元抽象 | 快存容量 & 对齐 | 双缓冲 | 自动推导 `(M, N, K)` |
| :--- | :--- | :--- | :---: | :---: |
| `rv64gc` | `scalar` (`mac=8×8×8`) | 32 KB L1 / `64B` | 否 | `[16, 16, 16]` |
| `rv64gcv-v256` | `vector` (`VLEN=256`, `mac=8×16×8`) | 64 KB L1 / `64B` | 否 | `[32, 32, 16]` |
| `generic-npu-sram256k` | `systolic_cube` (`mac=16×16×16`) | 256 KB SRAM / `128B` | 是 (`2x`) | `[64, 64, 32]` |
| `generic-npu-sram2m` | `systolic_cube` (`mac=32×32×16`) | 2 MB SRAM / `256B` | 是 (`2x`) | `[64, 64, 64]` |

> **如何接入未来自研 NPU？** 只需在 `TargetProfile::fromName()` 新增 ~10 行硬件参数定义（或在 CLI 覆盖 `alignment` / `sram-capacity` / `tile-sizes`），即可零改动复用全部 Fusion、Tiling 与静态内存规划 Pass！

---

## 3. 第二步：静态内存规划与零 `malloc` 重写（`AetherStaticMemoryPlan.cpp`）

`--aether-static-memory-plan` 运行在标准 MLIR Bufferization（`--one-shot-bufferize --buffer-results-to-out-params`）之后，完成以下 4 个确定性步骤：

1. **别名闭包精确活跃区间分析（Liveness）**：
   - 为入口块每条顶层 Op 编号 `0..N-1`，对每个静态 `memref.alloc` 沿 `memref.subview` / `cast` / `reshape` / `collapse_shape` / `expand_shape` 做 BFS 追踪最晚消费者，得到闭区间 `[birth, death]`。
   - **安全守卫**：逃逸至 `func.return`、位于循环内部或存在动态维度的 `memref.alloc` 会被保守跳过，保证静/动态分配安全共存。
2. **贪心区间图静态偏移着色（`strategy=greedy_size`）**：
   - 将所有缓冲区按 `(alignedBytes DESC, birth ASC)` 降序排列（大块优先，最小化碎片）。
   - 对当前缓冲区找出全部活跃区间相交（`!(other.death < cur.birth || cur.death < other.birth)`，闭区间判定确保同条 Op 读写无别名冒险）的已放置区间，选取**满足对齐约束的最低空闲字节偏移**。
3. **零开销 IR 重写（`memref.alloc` → `memref.view`）**：
   - 为 `func.func` 追加唯一平坦工作区参数 `%workspace: memref<W x i8>`；
   - 将所有已规划的 `memref.alloc` 替换为 `memref.view %workspace[%offset][] : memref<W x i8> to memref<...>`（降低到 LLVM IR 后仅是一条指针偏移 `getelementptr`），并擦除对应的 `memref.dealloc`。
4. **结构化 Co-Design & Runtime 契约元数据**：
   - 在 `func.func` 自动写入 `aether.workspace_bytes`、`aether.workspace_unplanned_bytes`、`aether.workspace_alignment`、`aether.workspace_num_buffers`、`aether.workspace_fits_sram`、`aether.sram_capacity_bytes` 以及完整偏移表 `aether.workspace_plan`。

---

## 4. 实测数据：同一 `.aetherbc` 跨 RISC-V 零 `malloc` 真机与未来 NPU SRAM

在 `benchmarks/examples/riscv/demo_riscv_e2e.py`（Workload `#8`：4 层深 `Matmul + SiLU` 链）中，对比动态基线与静态内存规划：

| 编译模式 / 目标画像 | 模型内 `malloc` 次数 | 模型动态峰值堆 | 静态工作区（对比未规划） | 对齐 / SRAM 适配 | `qemu-riscv64` 对拍 & RVV 1.0 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **动态基线** (`fuse=True, static_plan=False`) | `5` 次 | `40.3 KB` | — | `64B` | 基准输出 |
| **静态规划 (`target=rv64gcv-v256`)** | **`0` 次** | **`0 B`** | **`.bss 24.0 KB` vs `40.0 KB`（`-40.0%` 复用）** | `64B` | **`CosSim=1.000000`, `MaxAbsDiff=7.15e-07`（vs 动态 `0.00e+00`）**, **40 条 RVV 1.0** |
| **未来 NPU 预演 (`target=generic-npu-sram256k`)** | **`0` 次**（0 个 `memref.alloc`） | **`0 B`** | **`16.0 KB` SRAM**（derived tiles `[64, 64, 32]`） | **`128B` / `fits_sram=true` (256 KB)** | 同一 `.aetherbc` 零改动编译 |

---


---

## 4.5 进阶抽象：外部 JSON 目标加载、Sethi-Ullman 调度与 SRAM/DDR 双层溢出（`dev/midend`）

吸收 `origin/feat/learn` 的中端抽象精华并以原生 C++ MLIR-19 重构落地后，中端具备以下三项进阶能力：

1. **多异构引擎 + 多级存储 + 零依赖 LLVM JSON 加载（`TargetSpec.cpp` / `--target-json=...`）**：
   - `TargetProfile` 扩展 `EngineKind`（`Scalar` / `Vector` / `SystolicCube` / `FixedASIC` / `PIM`）与多级 `MemorySpaceSpec`（支持读写非对称带宽与延迟），通过 `llvm::json::parse` 直接加载外部配置文件（示例见 `src/midend/profiles/npu/custom_npu_256k.json`），架构师无需改一行 C++ 代码即可评估新 NPU 规格。
2. **Sethi-Ullman 最小峰值内存 DAG 调度（`AetherScheduleMinPeak.cpp` / `--aether-schedule-min-peak`）**：
   - 在 Bufferization 之前对入口块内无副作用张量 DAG 按「严格释放内存 (`da < 0`) → 活跃子链延续 (`da <= 0`) → Sethi-Ullman 高峰值子树优先」重排，并自动排除跨分支共享的 `linalg.fill` 零初始化常量。
3. **SRAM / DDR 双层静态工作区自动溢出（`--aether-static-memory-plan="enable-tier-spill=true"`）**：
   - 当激活峰值超出片上 SRAM 预算时，自动把短寿热缓冲留在 `%sram_workspace`（严格 `<= sram_capacity_bytes`），把溢出缓冲分流到同样经过区间图着色复用的 `%ddr_workspace`，并在 `midend-riscv` 生成双 `.bss` 静态工作区（运行期依旧 **0 次 `malloc`/`free`**）。

### 实测 A/B 对比 #1：真实 60 MB `Qwen3-0.6B` DecoderLayer（`H=1024, I=3072, 16Q/8KV, hd=128, seq=8`）

使用本地真实 SafeTensors 权重（`benchmarks/riscv/run_qwen3_0_6b_layer_riscv.py`）在 `qemu-riscv64` 上实测（所有配置均达成 **`CosSim = 1.000000`, `MaxAbsDiff = 2.38e-06`**, `KV_written = 8192 floats`）：

| 编译配置 | `qemu-riscv64` 耗时 | 模型 `malloc` | 静态 `.bss` 工作区（SRAM / DDR） | Linalg Kernel | `RV64GCV` RVV 1.0 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **M0 · 动态基线**（无融合/无分块/动态堆） | `1453–1633 ms` | `42 次` (`1475.7 KB`) | — | `28` | `1583 条` |
| **M1 · Route B**（`fuse + rv64gcv-v256 + static_plan`） | `801–807 ms` (**`~1.8x–2.0x`**) | **`0 次`** (`0 B`) | `384.1 KB`（未规划 `1104.9 KB`，`-65.2%`） | `19` | `232 条` |
| **M2 · + Sethi-Ullman 调度**（`+ schedule_min_peak`） | `779–802 ms` | **`0 次`** (`0 B`) | `384.1 KB`（注：L3 已融合 QKV 与 GateUp，主干已近乎串行） | `19` | `232 条` |
| **M3 · + JSON NPU 256KB SRAM 双层溢出**（`custom_npu_256k.json`） | `784–789 ms` (**`~1.85x–2.07x`**) | **`0 次`** (`0 B`) | **`256.0 KB` SRAM (`fits_sram=true`) + `224.0 KB` DDR（溢出 4 块）** | `19` | `283 条` |

### 实测 A/B 对比 #2：交错 4-Tower 宽 FFN 多分支 DAG（`32×64 → 32×256 → 32×64 × 4`）

| 编译配置 | Tensor 峰值 | 静态 `.bss` 工作区 | 重排 Op 数 | 模型 `malloc` | `qemu-riscv64` 对拍 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 关闭 `--aether-schedule-min-peak` | `160.0 KB` | `192.0 KB`（未规划 `296.0 KB`） | `0` | `0` | 基准 |
| 开启 `--aether-schedule-min-peak` | **`120.0 KB` (`-25.0%`)** | **`128.0 KB` (`-33.3%` vs 无调度，`-56.8%` vs 未规划)** | **`16`** | **`0`** | **`MaxDiff = 0.00e+00`** |

---

## 4.6 与主流开源方案（`llama.cpp` / `IREE` / `TVM`）的客观差距分析

1. **已具备的优势**：前后端完全解耦（冻结 `.aetherbc` ABI v1.0）、零外部依赖 C++ MLIR-19 原生实现、零 `malloc` 双层静态内存规划（RISC-V `.bss` 与 NPU SRAM 通用）、支持真实 Qwen3 60 MB 权重逐位对拍。
2. **与成熟开源方案的主要差距**：
   - **GEMM 微核与权重打包（vs `llama.cpp` / `OpenBLAS` / `IREE`）**：目前依靠 `scf.for` Tiling + LLVM-19 自动向量化，缺少显式 **权重离线 Packing（`[N/Nr, K, Nr]`）** 与 **寄存器级微核（`Mr × Nr` 寄存器累加器 + 手写/Dialect 级 RVV `vfmacc.vf` 展开）**，在真实硅片上通常还存在 **2x–4x** 算力利用率差距。
   - **低比特量化在线解码 GEMV（vs `llama.cpp` `Q4_0`/`Q4_K`）**：目前 `aether.quant.dequantize` 先物化反量化张量再 `matmul`，尚未融合为 **W4A32/W8A8 在线解包融合微核（Zero-Materialization Dequant-Matmul）**。
   - **多线程与异步调度（vs `IREE` HAL / `llama.cpp` 线程池）**：目前 freestanding RISC-V ELF 是单线程顺序执行，缺少 `scf.forall` → 多核线程池分发与真实片上异步 DMA 双缓冲调度器。

## 5. 一键复现命令

```bash
# 1. FileCheck 验证 NPU 256KB SRAM 静态偏移复用与 128B 对齐（CTest 33/33）
ctest --test-dir build --output-on-failure

# 2. 运行全部 8 大 RISC-V 64-bit（含 #8 零 malloc 静态工作区 + NPU 目标预演）真机对拍
.venv/bin/python -B benchmarks/examples/riscv/demo_riscv_e2e.py

# 3. 手动用目标画像 + 静态工作区交叉编译任意 `.aetherbc`
python3 -B src/backends/riscv/compile_bc_to_riscv.py --bytecode model.aetherbc --out-dir out_rv --arch rv64gcv --fuse --target rv64gcv-v256 --static-plan

# 4. 运行全部 10 项 RISC-V 64-bit Pytest（含真实 Qwen3-0.6B Layer 0） 自动化门禁
.venv/bin/python -B -m pytest tests/python/test_riscv64_rvv_backend.py -v
```
