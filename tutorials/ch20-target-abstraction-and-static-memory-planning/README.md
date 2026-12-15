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

## 2. 第一步：声明式硬件画像（`compiler/include/aether/Conversion/TargetSpec.h`）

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

在 `midend-riscv/demo_riscv_e2e.py`（Workload `#8`：4 层深 `Matmul + SiLU` 链）中，对比动态基线与静态内存规划：

| 编译模式 / 目标画像 | 模型内 `malloc` 次数 | 模型动态峰值堆 | 静态工作区（对比未规划） | 对齐 / SRAM 适配 | `qemu-riscv64` 对拍 & RVV 1.0 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **动态基线** (`fuse=True, static_plan=False`) | `5` 次 | `40.3 KB` | — | `64B` | 基准输出 |
| **静态规划 (`target=rv64gcv-v256`)** | **`0` 次** | **`0 B`** | **`.bss 24.0 KB` vs `40.0 KB`（`-40.0%` 复用）** | `64B` | **`CosSim=1.000000`, `MaxAbsDiff=7.15e-07`（vs 动态 `0.00e+00`）**, **40 条 RVV 1.0** |
| **未来 NPU 预演 (`target=generic-npu-sram256k`)** | **`0` 次**（0 个 `memref.alloc`） | **`0 B`** | **`16.0 KB` SRAM**（derived tiles `[64, 64, 32]`） | **`128B` / `fits_sram=true` (256 KB)** | 同一 `.aetherbc` 零改动编译 |

---

## 5. 一键复现命令

```bash
# 1. FileCheck 验证 NPU 256KB SRAM 静态偏移复用与 128B 对齐（CTest 32/32）
ctest --test-dir build --output-on-failure

# 2. 运行全部 8 大 RISC-V 64-bit（含 #8 零 malloc 静态工作区 + NPU 目标预演）真机对拍
.venv/bin/python -B midend-riscv/demo_riscv_e2e.py

# 3. 手动用目标画像 + 静态工作区交叉编译任意 `.aetherbc`
python3 -B midend-riscv/compile_bc_to_riscv.py --bytecode model.aetherbc --out-dir out_rv --arch rv64gcv --fuse --target rv64gcv-v256 --static-plan

# 4. 运行全部 8 项 RISC-V 64-bit Pytest 自动化门禁
.venv/bin/python -B -m pytest tests/python/test_riscv64_rvv_backend.py -v
```
