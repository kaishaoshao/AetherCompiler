# 第 27 章：FP8 融合 RVV 1.0 微核自动外提、常驻 `clone()` 多核线程池与 2026 前沿大模型实测

> **本章定位**：在 [第 26 章](../ch26-three-layer-midend-backend-separation/README.md) 完成前端 / 硬件参数化中端 / 可插拔三后端物理切分后，本章深入 RISC-V 后端（`src/backends/riscv/lib/` 与 `src/backends/riscv/`）完成两项商业级硬核升级，并在 **64 核 Linux 服务器真实 2026 前沿大模型权重** 上跑通端到端验证：
> 1. **FP8 E4M3FN Block-128 融合微核自动外提**（`--aether-outline-rvv-microkernel` 扩展至 `@aether_ukernel_fp8_e4m3_gemm_b128`），跑通 **完整 28 层真实 `Qwen3-0.6B-FP8`（440.8 MB 权重，196 次/token FP8 RVV 微核调用，0 malloc）LIVE QEMU 8.2.2 `RV64GCV VLEN=256` 自回归生成**（`CosSim = 1.000000`，151,936 词表精准输出 `'The capital of France is Paris'`）；
> 2. **裸机常驻 `clone()` 1T/2T/4T 线程池直接并入 FP32 & FP8 RVV 微核**（零 glibc / 零 libpthread，环境变量 `AETHER_RV_THREADS=1|2|4` 动态切换，单份 ELF 实测 **FP8 Prefill `3.96x`、FP32 GEMM `3.43x–3.87x`** 4 核加速）；
> 3. **1 份中端契约 #2 → 双后端（原生 x86_64 `.so` + 4 核 LIVE RVV 1.0 ELF）真实超大模型验证**：在 64 核远程服务器上直接加载真实 **`Qwen4-35B-A3B`**、**`DeepSeek-V4-Flash-0731`（真实 `F8_E4M3` + `F8_E8M0` 微缩放权重）** 与 **`Kimi-K3.1-Pro`（7168 维 KDA 层）** 实测全部 `CosSim = 1.000000`、`3.03x–3.69x` 4 核加速、`0 malloc`。

---

## 1. FP8 E4M3FN Block-128 融合微核自动外提（中端语义打标 + 后端无侵入匹配）

### 1.1 中端零污染原则（[`src/midend/lib/Conversion/AetherToLinalg.cpp`](../../src/midend/lib/Conversion/AetherToLinalg.cpp)）

为了严格守住第 26 章确立的“中端不含任何后端代码”红线，`LowerFusedDequantMatmulOp` 在生成零物化 512 B 栈行解码循环 `kbLoop` 时，仅附加 3 个纯语义元数据属性：

```cpp
if (isFP8Weight && !isUE8M0Scale && scTy.getElementType().isF32() && scTy.getRank() == 2) {
  kbLoop->setAttr("aether.fused_dequant_gemm", rewriter.getStringAttr("fp8_e4m3_block"));
  kbLoop->setAttr("aether.fused_dequant_gk", rewriter.getI64IntegerAttr(gk));
  kbLoop->setAttr("aether.fused_dequant_gn", rewriter.getI64IntegerAttr(gn));
}
```

- 在 `src/backends/x86` 或不启用 UKernel 的路径下，`kbLoop` 保持标准 `scf.for + memref` 正常执行；
- 在 `src/backends/riscv` 启用 `--aether-outline-rvv-microkernel` 时，[`src/backends/riscv/lib/AetherOutlineMicrokernel.cpp`](../../src/backends/riscv/lib/AetherOutlineMicrokernel.cpp) 的 `matchFusedFP8Block128Loop()` 精准识别该 `scf.for`，抽取 `(A, QW, Sc, C)` 4 个行主序 rank-2 MemRef，原地替换为 `func.call @aether_ukernel_fp8_e4m3_gemm_b128(...)` 并自动清理已失效的 512 B 局部 `memref.alloca`！

### 1.2 手写 RVV 1.0 FP8 双向微核（[`src/backends/riscv/runtime/rvv_microkernel.c`](../../src/backends/riscv/runtime/rvv_microkernel.c)）

`fp8_e4m3_gemm_b128_strided_range()` 针对 LLM 推理的两大阶段做了双路径特化：
- **Decode GEMV（`M == 1`）**：每个 128 列块将 `acc` 锁在 `vfloat32m2_t` 寄存器内贯穿整个 `K` 循环，内层仅做 `vle8.v` → `rvv_decode_fp8_e4m3_f32m2`（无分支正常数 + 次正规数位级解码）→ `vfmacc.vf`；
- **Prefill GEMM（`M >= 4`）**：`Mr=4 × Nr=2*VL` 寄存器分块，每轮 `k` 仅解码 **1 次** FP8 权重向量并广播复用到 **4 行** 激活值（**FP8 解码指令数直降 4 倍**）；
- **无向量回退（`#else`）**：在 `RV64GC` 核上自动降级为 512 B 栈行解码标量微核，单份 C 源码通吃标量与向量核。

---

## 2. 完整 28 层真实 `Qwen3-0.6B-FP8` LIVE RVV 1.0 自回归实测

执行脚本：[`src/backends/riscv/run_qwen3_28l_fp8_generate_riscv.py`](../../src/backends/riscv/run_qwen3_28l_fp8_generate_riscv.py)

在 QEMU 8.2.2 `-cpu rv64,v=true,vlen=256`（`AETHER_RV_THREADS=4`）上端到端实跑完整 28 层真实 `Qwen3-0.6B-FP8`（440.8 MB 28 层 FP8 权重，零中间 `[K,N]` FP32 权重物化）：

| 关键指标 | 实测结果 |
| :--- | :--- |
| **裸机 ELF 体积 / 单层 `.bss` 工作区** | **`36.8 KB` ELF** / **`44.0 KB` `.bss`**（`dyn_allocs = 0`, **`model_allocs = 0`**） |
| **外提 FP8 RVV 1.0 微核调用次数** | **`7 / layer`（每 token `196` 次手写 RVV 1.0 FP8 微核调用）** |
| **单层 ELF 含 RVV 1.0 向量指令数** | **`204` 条** |
| **生成结果（Prompt: `"The capital of France is"`）** | **`'The capital of France is Paris'`**（`gen_ids = [12095]`，与 PyTorch 28L FP8 Golden **100% 逐 token 对齐**） |
| **全 151,936 词表 Logits 精度对齐** | **`CosSim = 1.000000`**，`MaxAbsDiff = 6.29e-05`（QEMU 8.2.2 LIVE `69.74s`） |

---

## 3. 裸机常驻 `clone()` 多核线程池并入 RVV 1.0 UKernel

### 3.1 零 glibc 环境变量解析与 `SYS_exit_group` 避坑

在 [`src/backends/riscv/runtime/riscv_freestanding_rt.c`](../../src/backends/riscv/runtime/riscv_freestanding_rt.c) 中实现了两项关键底层机制：
1. **裸机 `_start` 读取 `AETHER_RV_THREADS`**：通过 `__attribute__((naked)) void _start(void)` 将 Linux 初始栈指针 `sp` 传入 `aether_rv_start_c(long *init_sp)`，沿 `envp = sp + 2 + argc` 解析 `AETHER_RV_THREADS=1|2|4`（默认 `1`），无需改动任何 stdin/stdout 二进制协议，**单份 ELF 运行期动态切换 1T/2T/4T**；
2. **`rv_exit()` 必须调用 `SYS_exit_group (94)` 而非 `SYS_exit (93)`**：因为常驻 `CLONE_THREAD` 工作线程处于自旋等待状态，主线程退出时必须用 `exit_group` 一次性干净回收全进程所有线程，避免进程挂起。

### 3.2 常驻线程池与“不要在多核 UKernel 外层过度 L1 分块”的工程教训

在 [`src/backends/riscv/runtime/rvv_microkernel.c`](../../src/backends/riscv/runtime/rvv_microkernel.c) 中，`uk_pool_run()` 在首次多核调用时按需拉起最多 3 个常驻 `CLONE_THREAD` 工作线程，之后每次 GEMM/GEMV 通过原子 `epoch` + 短自旋退让 `SYS_sched_yield` 零 syscall 唤醒：
- **FP32 微核**：`M >= 4 * nt` 时按 4 行块切分 `M` 维，否则 `M=1..3` 时按 16 列块切分 `N` 维；
- **FP8 微核**：`M >= 4 * nt` 时切 `M` 维，`M == 1` 解码时按 **128 列量化块对齐**切分 `N` 维（每个核独占完整 `128×128` scale 块，零伪共享）；
- **避坑记录**：若同时在 MLIR 层用 `--aether-linalg-tile` 把大矩阵切成上千个极小 `16×64×128` L1 分块再外提多核 UKernel，会引发高频栅栏同步开销；因此在微核内设置了 `vol >= 1,048,576`（1M MACs）并行阈值，且配合 `outline_ukernel=True` 时建议直接外提完整矩阵，将寄存器分块与多核切分交给手写 UKernel 统一调度！

### 3.3 本地 QEMU 8.2.2（`VLEN=256`）1T / 2T / 4T 实测（[`benchmark_ukernel_multicore_rvv.py`](../../src/backends/riscv/benchmark_ukernel_multicore_rvv.py)）

| 工作负载（单 ELF 动态切换 `AETHER_RV_THREADS`） | 1T (ms) | 2T (ms) | 4T (ms) | 4T 加速比 | CosSim (`0 malloc`) | MaxDiff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 GEMM `256×1024×1024` (`RV64GC`)** | `927.1` | `471.5` | **`239.4`** | **`3.87x`** | `1.000000` | `< 1e-4` |
| **FP32 GEMM `256×1024×1024` (`RV64GCV VLEN=256`)** | `980.4` | `606.8` | **`285.8`** | **`3.43x`** | `1.000000` | `< 1e-4` |
| **FP32 SwiGLU `128×512→1024→512` (`RV64GCV`)** | `807.9` | `475.5` | **`298.4`** | **`2.71x`** | `1.000000` | `2.68e-07` |
| **FP8 E4M3 Prefill `32×1024×3072` (`RV64GCV`)** | `10034.6` | `4690.2` | **`2532.1`** | **`3.96x`** | `1.000000` | `3.53e-05` |

> **注**：单次调用的小规模 `FP8 Decode GEMV (1×1024×3072, 3.1M MACs)` 在单次短生命周期进程内 `1T = 61.3 ms`，开启多核首次 `clone()` 建池约引入 `~40 ms` 一次性开销；在真实多层长会话（如 28 层 × 196 次调用）中建池开销摊薄至趋近于零。

---

## 4. 64 核远程服务器真实 2026 前沿旗舰大模型跨双后端实测

在 64 核 x86_64 服务器（Ubuntu 24.04, 62 GiB RAM，零额外依赖安装）上，由本地 AetherCompiler 从 **唯一一份中端契约 #2（`.mid.mlir`）** 同时编译出 **原生 x86_64 `.so`（`src/backends/x86`）** 与 **静态 4 核 RV64GCV RVV 1.0 UKernel ELF（`src/backends/riscv`）**，直接加载三套真实前沿大模型 `.safetensors` 权重实跑交叉验证：

| 真实旗舰模型与验证子图（`batch/seq = 32`） | ELF / `.bss` / 外提微核 | 原生 x86_64 `.so` | LIVE RVV 1.0 (1T) | LIVE RVV 1.0 (4T) | 4T 加速 | x86 vs RVV 精度 (`0 malloc`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B`** Layer-0 真实 SharedExpert SwiGLU + 256 专家 Router (`BF16`) | `20.4 KB` / `320 KB` / `4` FP32 UK (`119` RVV) | `226.0 ms` | `544.7 ms` | **`173.9 ms`** | **`3.13x`** | **`CosSim=(1.000000, 1.000000)`**, `MaxDiff=(2.91e-09, 7.45e-08)` |
| **`DeepSeek-V4-Flash-0731`** Layer-0 真实 `wq_a` (`F8_E4M3 [1024,4096]` + `F8_E8M0 [8,32]`) | `18.4 KB` / `128 KB` / `1` FP8 UK (`112` RVV) | `8.6 ms` | `793.1 ms` | **`214.7 ms`** | **`3.69x`** | **`CosSim=1.000000`**, `MaxDiff=1.12e-07` |
| **`Kimi-K3.1-Pro`** Layer-0 真实 KDA `RMSNorm(7168)→f_a(128)→SiLU→f_b(12288)` (`BF16`) | `19.2 KB` / `1552 KB` / `2` FP32 UK (`122` RVV) | `124.8 ms` | `411.4 ms` | **`135.8 ms`** | **`3.03x`** | **`CosSim=1.000000`**, `MaxDiff=4.77e-07` |

---

## 5. 五大质量门禁全绿记录

- **Gate 1 · Release 全后端 `CTest`**：**`40 / 40 PASSED (100%)`**（新增 CTest #29 [`aether_outline_fp8_rvv_microkernel.mlir`](../../tests/mlir/conversion/aether_outline_fp8_rvv_microkernel.mlir)）
- **Gate 2 · 纯中端裁剪构建（`RISCV=OFF, NPU=OFF`）**：**`36 / 36 PASSED (100%)`**（`0.43s`）
- **Gate 3 · 轻量 `.venv` 全量 `Pytest`**：**`71 passed, 24 skipped`**（`26.10s`，含新增 `test_riscv64_fp8_ukernel_outlining_and_multicore_clone_rvv10`）
- **Gate 4 · `venv-ta` 真实权重 LIVE RVV 1.0 + FP8 + 多核 `Pytest`**：**`2 passed`**（`12.24s`）
- **Gate 5 · 独立目录 Clang-19 `ASan + UBSan` `CTest`**：**`40 / 40 PASSED (100%)`**（`0.88s`）
