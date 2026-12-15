# 第 21 章：零物化量化融合、`(M, K, N)` 微核、动态符号零 Malloc 与 NPU DMA 双缓冲（Route A + Route B）

> **本章定位**：承接 [第 20 章（硬件无关 TargetProfile 与静态内存规划）](../ch20-target-abstraction-and-static-memory-planning/README.md)，本节将 `dev/midend` 推向**商业级性能与未来自研 NPU 硬件对齐**的两条核心主线：
>
> - **Route A（性能主线）**：
>   1. **零物化融合反量化矩阵乘**（`--aether-to-linalg=fuse-dequant-matmul=true`）：消除中间 `[K, N]` FP32 权重物化（在 `Qwen3-0.6B-FP8` 上将 `.bss` 工作区从 **12.6 MB 直降至 320 KB，-97.5%**），采用 **512 B 栈上 L1 单行解码 + 纯 FP32 Broadcast-FMA**，每个权重仅解码 1 次（彻底消除 `M` 倍重复位解码）。
>   2. **`(M, K, N)` Broadcast-FMA 微核循环换序**（`--aether-linalg-tile="target=rv64gcv-v256 enable-microkernel=true"`）：将 L1 分块内层 `linalg.matmul` 由访存跨步的 `(M, N, K)` 改写为 `B[k, n]` 与 `C[m, n]` 双双 **stride-1 连续访存**的 `(M, K, N)` Broadcast-FMA `linalg.generic`，零额外 `memref.subview` 开销，完美对齐 RVV 1.0 `vfmacc.vf`。
> - **Route B（未来 NPU 架构主线）**：
>   3. **L0 符号上界驱动的动态图零 `malloc` 静态规划**（`aether.assume "seq_len" "le" 16` → `aether.sym_upper_bounds` → `--aether-static-memory-plan`）：对含动态维 `seq_len` 的模型编译出**单个静态 `.bss` ELF**，在 `seq=5` 与 `seq=12` 等任意长度下均保持 **`0` 次 `malloc`** 与 `CosSim = 1.000000`。
>   4. **硬件无关片上 Tile DMA Staging 与 Ping-Pong 双缓冲分析**（`--aether-dma-staging`）：基于 `TargetProfile` 自动统计总 DMA 搬运量、计算 FLOPs、Ping-Pong 双缓冲掩盖率（%）与计算/访存瓶颈判定（`compute_bound` vs `dma_bound`），支持 `materialize-copies=true` 显式生成连续片上局部拷贝（NPU 上 1:1 映射 `dma_load_2d`/`dma_wait`）。
> - **多架构真实权重实测**：在 **5 大真实模型家族**（`Qwen3-0.6B`、`Qwen3-0.6B-FP8`、`Qwen2.5-0.5B-Instruct`、`ViT-Tiny-Patch16`、`Whisper-Tiny`）上完成全链路 `qemu-riscv64` + `RVV 1.0` + NPU 256 KB SRAM/DMA 实测验证。

---

## 1. 架构全景：为什么传统编译管线会在这里卡住？

在完成第 20 章的 `TargetProfile` 抽象、Sethi-Ullman 峰值调度与双层 SRAM/DDR 溢出后，对照开源商业推理引擎（llama.cpp / XNNPACK / TVM）与自研 NPU 芯片需求，仍存在 4 个典型瓶颈：

```text
  [性能瓶颈 #1] FP8 / INT8 权重量化先反量化为完整 [K, N] FP32 缓冲再 Matmul
               → 37.7 MB 权重膨胀 + 12.6 MB 临时缓冲，256 KB NPU SRAM 根本放不下！
               ⇒ 解法：LowerFusedDequantMatmulOp（512 B 栈上 L1 单行解码 + Broadcast-FMA）

  [性能瓶颈 #2] linalg.matmul 默认 (m, n, k) 循环序 → B[k, n] 跨步 N 访存，Cache Miss + 阻碍 RVV 向量化
               ⇒ 解法：rewriteMatmulToMKNBroadcastFMA（(m, k, n) stride-1 双连续 Broadcast-FMA）

  [架构瓶颈 #3] 动态 shape（如 seq_len=?）退回堆 malloc，裸机 / NPU 驱动无法零动态分配
               ⇒ 解法：L0 aether.assume("seq_len", "le", 16) 下沉至 aether.sym_upper_bounds，
                       AetherStaticMemoryPlan 按上界预分配 .bss 槽位并用 memref.view 动态切片

  [架构瓶颈 #4] 缺少片上 Tile 搬运显式建模与双缓冲流水掩盖率评估
               ⇒ 解法：AetherDMAStaging（可选 memref.copy 局部暂存 + Ping-Pong Roofline 遥测）
```

---

## 2. Route A 源码导读

### 2.1 零物化融合反量化矩阵乘（`AetherToLinalg.cpp`）

位于 [AetherToLinalg.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherToLinalg.cpp) 的 `LowerFusedDequantMatmulOp`（`benefit = 10`）在 `--aether-to-linalg=fuse-dequant-matmul=true` 时匹配 `aether.matmul(%x, aether.quant.dequantize(%qw, %sc))`：

1. **无分支位级 FP8 E4M3FN 解码（`decodeFP8E4M3FNToF32`）**：
   - 同时覆盖常规数与次正规数（subnormal），纯整数位运算 + `arith.bitcast` 构造 IEEE-754 FP32，零 `libm` 依赖、裸机与 NPU 均可执行。
   - 同步修复了独立 `LowerQuantDequantizeOp` 在 `fp8_e4m3fn` → `i8` 类型转换后的位级解码一致性。
2. **块级 Scale 外提 + 512 B 栈上单行解码缓冲（关键性能优化）**：
   - 早期实现将 `m` 放在 `k/n` 之外，导致 `M = 8` 时每个 FP8 权重被重复位解码 8 次（`1139 ms`）。
   - 优化版在循环外分配仅 `tileN = min(gn, 128)` 个 `f32`（`<= 512 B`）的栈缓冲 `memref.alloca() : memref<128xf32>`：
     - **Phase 1（单行解码）**：每个 `k` 仅解码 1 次 `tileN` 个权重乘以块级 `scale`，存入栈上 L1 缓冲 `wRow`。
     - **Phase 2（纯 FP32 Broadcast-FMA）**：遍历所有 `m` 行执行 `C[m, n] += A[m, k] * wRow[nOff]`，内层无任何整数位运算干扰，直接触发 LLVM-19 向量化至 RVV `vfmacc.vf`（`Qwen3-0.6B-FP8` 从 `1139 ms` 提速近 **2x** 至 **`570 ms`**，RVV 指令由 108 条增至 **177 条**）。
3. **Conversion 后轻量 DCE**：
   - 由于 `LowerQuantDequantizeOp` 可能在同一趟 DialectConversion 中先行转换，严禁在 pattern 内直接 `eraseOp(deqOp)`；我们在 `applyPartialConversion` 完成后通过 `use_empty()` 死代码清理循环安全删除已无消费者的独立反量化 `linalg.generic` 与 `tensor.empty`。

### 2.2 `(M, K, N)` Broadcast-FMA 微核换序（`AetherLinalgTile.cpp`）

位于 [AetherLinalgTile.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherLinalgTile.cpp) 的 `rewriteMatmulToMKNBroadcastFMA`：

- 相比“二次 `scf::tileUsingSCF(Kr=1)`”引入 16 倍 `memref.subview` 描述符开销（实测反而倒退 2.6x），本实现直接在 L1 分块内层将 `linalg.matmul` 原地改写为 `iterator_types = ["parallel", "reduction", "parallel"]` 的 `(M, K, N)` `linalg.generic`：
  - `A` 映射 `(m, k)`（内层 `n` 不变，广播至标量寄存器）
  - `B` 映射 `(k, n)`（内层 `n` 步长 1 连续读取）
  - `C` 映射 `(m, n)`（内层 `n` 步长 1 连续读写累加）
- 零额外 `subview` 开销，并在函数上标注 `aether.microkernel_order = "mkn_broadcast_fma"`。

### 2.3 裸机无 `libm` 依赖的 `tanh` / `gelu` 展开

在接入真实 `ViT-Tiny` 与 `Whisper-Tiny` 时发现 MLIR 19 的 `--convert-math-to-llvm` 不会下沉 `math.tanh`，而在 `-ffreestanding -nostdlib` 裸机环境下外部 `tanhf` 会破坏零 `libm` 自包含性与向量化。因此在 `LowerUnaryMathOp` 中采用**全值域无溢出**的纯 `exp` 恒等式：

$$\tanh(x) = \operatorname{sign}(x)\cdot\frac{1 - e^{-2|x|}}{1 + e^{-2|x|}}$$

由于 $-2|x| \le 0$ 恒成立，$e^{-2|x|} \in [0, 1]$ 永不溢出，且完全由已有的 `math.absf` / `math.exp` / `arith` 组成，在 `ViT-Tiny` 与 `Whisper-Tiny` 上均达到 **`CosSim = 1.000000`**。

---

## 3. Route B 源码导读

### 3.1 L0 符号上界传播与动态图零 `malloc`（`AetherToLinalg.cpp` + `AetherStaticMemoryPlan.cpp`）

1. **前端 L0 契约下沉**：`AetherToLinalg.cpp` 扫描 `aether.assume %sym, ("le"|"eq"|"<="|"=="), %bound`，将上界字典写为 `aether.sym_upper_bounds = {seq_len = 16 : i64}`，同时将函数签名中每个符号维标注为 `aether.arg_sym_dims = ["0:0=seq_len"]`。
2. **静态内存规划器符号追踪**：[AetherStaticMemoryPlan.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherStaticMemoryPlan.cpp) 的 `resolveUpperBound` 沿 `memref.dim` → `BlockArgument` / `memref.alloc` / `memref.view` / `scf.for` `initArgs` / `memref.subview` / `arith.addi` / `arith.muli` 溯源，计算每个动态 `memref.alloc(%d0, ...)` 的最大字节上界，将其打包进统一的 `.bss` 静态工作区，并改写为：
   ```mlir
   %view = memref.view %workspace[%byte_off][%d0] : memref<655360xi8> to memref<?x1024xf32>
   ```
3. **实测效果**：对 `Qwen3-0.6B` 动态图（`seq_len <= 16`）仅编译**单个静态 ELF**（`.bss ws = 640.0 KB`，`5` 个符号动态缓冲、`0` 个剩余动态 `alloc`），分别输入 `seq = 5` 与 `seq = 12` 均以 **`model_alloc_count = 0`**、**`CosSim = 1.000000`** 跑通！

### 3.2 片上 Tile DMA Staging 与 Ping-Pong 双缓冲分析（`AetherDMAStaging.cpp`）

位于 [AetherDMAStaging.cpp](../../compiler/lib/Conversion/AetherToLinalg/AetherDMAStaging.cpp) 的 `--aether-dma-staging`：

- 统一识别标准 `linalg.matmul` 与 `(M, K, N)` Broadcast-FMA `linalg.generic` 收缩算子；
- 当开启 `materialize-copies=true` 时，为跨步片外 `memref.subview` 自动插入连续片上暂存缓冲（`memref.alloc` + `memref.copy` → 局部计算 → `memref.dealloc`），随后由 `--aether-static-memory-plan` 直接复用静态 SRAM 槽位（零堆分配）；
- 结合 `TargetProfile` 带宽与脉动阵列算力，自动输出 5 项标准编译期遥测属性：
  - `aether.dma_staged_ops` / `aether.dma_total_bytes` / `aether.dma_compute_flops`
  - `aether.dma_pingpong_hiding_pct`（双缓冲 DMA 掩盖率 `%`）
  - `aether.dma_bottleneck`（`"compute_bound"` 或 `"dma_bound"`）

---

## 4. 5 大真实模型家族端到端实测数据（`qemu-riscv64` + `RVV 1.0` + NPU 256 KB）

一键复现脚本：[midend-riscv/benchmark_multi_model_riscv.py](../../midend-riscv/benchmark_multi_model_riscv.py)

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B midend-riscv/benchmark_multi_model_riscv.py
```

实测结果汇总（全系 5 模型 **`CosSim = 1.000000`**，全部 **`0` 次模型 `malloc`**）：

| # | 真实模型家族 | 架构与权重特征 | 基线 / 对照 | Route A+B 实测 | 内存 / 工作区收益 | 数值精度 | RVV 1.0 / NPU 256KB DMA |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **`Qwen3-0.6B`** | LLM 稠密 Layer-0 (60 MB, GQA 16Q/8KV, QK-Norm, SwiGLU) | L1-Tile: `780–839 ms`（未优化基线 `1453 ms`） | MKN 微核: **`770–799 ms`**（相对基线 **~1.85x**） | 动态图 `seq_len<=16` 单 ELF 跑 `seq=5/12` 均 **`0 malloc`** (`.bss=640 KB`) | `CosSim=1.000000`<br>`MaxDiff=2.38e-06` | `RVV=232 insns`<br>DMA `78.64 MB`, Ping-Pong **80%** (`dma_bound`) |
| 2 | **`Qwen3-0.6B-FP8`** | FP8 E4M3FN 128×128 块量化 MLP (`9.4 MB` FP8 vs `37.7 MB` FP32) | Unfused: `508 ms`<br>`.bss=12,608 KB` | Fused 512B 栈行解码: **`570 ms`**（较初版融合 `1139 ms` 提速 **2.0x**） | **`.bss = 320.0 KB`（-97.5%！）**<br>`0 malloc` | `CosSim=1.000000`<br>`MaxDiff=1.85e-06` | `RVV=177 insns`<br>消除 12.3 MB 中间权重物化 |
| 3 | **`Qwen2.5-0.5B-Instruct`** | LLM Layer-0 (`H=896, I=4864, 14Q/2KV`, 含 QKV Bias) | — | MKN 微核 + Static: **`755–766 ms`** (`ELF=55.1 KB`) | `.bss = 540.0 KB`<br>`0 malloc` | `CosSim=1.000000`<br>`MaxDiff=1.91e-06` | `RVV=290 insns` |
| 4 | **`ViT-Tiny-Patch16`** | 视觉 Encoder Layer-0 (`seq=197, H=192, I=768`, LN + GELU) | `625.6 ms` (`39` 次 `malloc`, 峰值 `7,285 KB`) | Route A+B: **`583.8 ms`** (**1.07x**) | **`.bss = 1,625.2 KB`（-77.7%）**<br>`0 malloc` | `CosSim=1.000000`<br>`MaxDiff=8.58e-06` | `RVV=43 insns`<br>NPU SRAM `148.6 KB`, Ping-Pong **80%** |
| 5 | **`Whisper-Tiny`** | 语音 Encoder Layer-0 (`seq=32, H=384, I=1536`, LN + GELU, 无 `k_bias`) | `368.4 ms` (`39` 次 `malloc`, 峰值 `1,997 KB`) | Route A+B: **`324.5 ms`** (**1.14x**) | **`.bss = 528.0 KB`（-73.6%）**<br>`0 malloc` | `CosSim=1.000000`<br>`MaxDiff=1.18e-05` | `RVV=84 insns`<br>NPU SRAM `240.1 KB`, Ping-Pong **80%** |

> **QEMU 性能解读提示**：在 `Qwen3-0.6B-FP8` 中，QEMU 用户态仿真不模拟真实的 DDR 访存延迟与带宽瓶颈，因此 Unfused 写回再读取 37.7 MB FP32 权重在 QEMU 中几乎无内存墙惩罚；但在真实 RISC-V CPU / NPU 上，Fused 方案直接省去 **97.5% 工作区（12.6 MB → 320 KB）** 与 **37.7 MB DDR 往返流量**，是从“根本装不下片上 SRAM”到“零 `malloc` 片上执行”的决定性跨越。

---

## 5. 自动化回归与质量门禁

本章新增的自动化验证覆盖 MLIR FileCheck、轻量 CI Pytest 与真实权重 RISC-V Pytest：

- **MLIR FileCheck (`CTest #23, #24`)**：
  - [aether_route_a_fused_deq_and_mkn.mlir](../../tests/mlir/conversion/aether_route_a_fused_deq_and_mkn.mlir)
  - [aether_route_b_sym_bounds_and_dma.mlir](../../tests/mlir/conversion/aether_route_b_sym_bounds_and_dma.mlir)
- **Pytest 端到端用例（[test_riscv64_rvv_backend.py](../../tests/python/test_riscv64_rvv_backend.py)）**：
  - `test_riscv64_route_a_fused_deq_fp8_and_mkn_microkernel_qemu`（纯 NumPy 零 PyTorch）
  - `test_riscv64_route_b_symbolic_dynamic_zero_malloc_and_dma_staging_qemu`（纯 NumPy 零 PyTorch）
  - `test_riscv64_multi_model_real_weights_if_downloaded`（5 真实模型全量门禁）
- **全量门禁通过记录**：
  - `CTest (Release)`：`35/35 PASSED (100%)`
  - `CTest (Clang-19 ASan + UBSan 独立构建)`：`35/35 PASSED (100%)`
  - `.venv` 轻量 CI Pytest：`61 passed, 21 skipped`
  - `venv-ta` 完整 RISC-V Pytest：`13 passed`（含 5 真实模型实测）
