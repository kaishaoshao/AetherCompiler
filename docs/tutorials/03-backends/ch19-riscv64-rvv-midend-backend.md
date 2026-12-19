# Chapter 19：独立中后端 → RISC-V 64-bit（`RV64GC` + `RVV 1.0`）CPU 后端与零 Sysroot 静态 ELF 执行

> 本章位于 **`dev/midend`** 分支，完整展示如何仅消费前端冻结交付物 **`.aetherbc`（ABI v1.0）+ `weights_plan.json`**，在**零 `gcc-riscv64-linux-gnu` / 零 glibc sysroot / 零 Python 前端依赖**的前提下，将完整 Transformer LLM、3D 融合专家 MoE 与 `UE8M0` 块量化线性层编译为 **13 KB 级静态 RISC-V 64-bit Linux ELF 可执行文件**，在 `qemu-riscv64` 上真机运行对拍 `CosSim = 1.000000`，并在 `RV64GCV` 目标下生成数百条真实 **RVV 1.0 向量指令**！

---

## 1. 架构分层：从 `.aetherbc` 到 RISC-V 64-bit 机器码

```text
  [Frontend Contract (dev/frontend & release/v0.1.0-frontend)]
     model.aetherbc + model.weights_plan.json
        │
        ▼  aether-opt --aether-to-linalg
     model.linalg.mlir   (Embedding / RMSNorm / LayerNorm / Softmax / Matmul / GroupedMatmul / UE8M0)
        │
        ▼  mlir-opt-19  (--one-shot-bufferize --buffer-results-to-out-params
                         --convert-linalg-to-loops --expand-strided-metadata --lower-affine
                         --convert-scf-to-cf --arith-expand --convert-math-to-llvm
                         --convert-arith-to-llvm --finalize-memref-to-llvm --llvm-request-c-wrappers)
     model.llvm.mlir ──► mlir-translate --mlir-to-llvmir ──► model.ll
        │
        ▼  clang-19 --target=riscv64-unknown-linux-gnu -march=rv64gc|rv64gcv -O3
           -ffreestanding -nostdlib -static -fuse-ld=lld-19
           + src/backends/riscv/runtime/riscv_freestanding_rt.c
     model.rv64gc.elf (qemu-riscv64 真机执行) / model.rv64gcv.elf (RVV 1.0 向量化 ELF)
```

---

## 2. 整网 Transformer 算子补齐（`src/midend/lib/Conversion/AetherToLinalg.cpp`）

在 Ch17 基础上，`AetherToLinalg` 新增了整网大模型所需的全部核心算子：
- **`LowerEmbeddingOp`**：`linalg.generic` 通过 `tensor.extract %indices` + `arith.index_cast` + `tensor.extract %table[%tok, %d]` 查表；
- **`LowerSoftmaxOp`**：三阶段数值稳定 Softmax（`max` 归约 → `sum(exp(x - max))` 归约 → 归一化）；
- **`LowerLayerNormOp`**：三阶段 `mean` → `var` → `(x - mean) * math.rsqrt(var + eps) * weight (+ bias)`；
- **`LowerReshapeOp` / `LowerConcatOp` / `LowerUnaryMathOp`**（`gelu` / `sigmoid` / `tanh` / `exp` / `sqrt` / `neg`）。

---

## 3. 零 Sysroot 独立 RISC-V 64-bit 运行时设计（`src/backends/riscv/runtime/riscv_freestanding_rt.c`）

为什么不依赖 `gcc-riscv64-linux-gnu` 与庞大 glibc？
为了让任何开发机与 CI 容器只需 `clang-19 + lld-19 + qemu-riscv64` 就能编出静态 RISC-V ELF，我们实现了仅 ~150 行的独立运行时：
1. **原始 Linux RISC-V `ecall` 系统调用**：直接封装 `SYS_read (63)`、`SYS_write (64)`、`SYS_exit (93)`，宿主机通过二进制 `stdin/stdout` 管道喂入张量与打包权重、读出输出张量；
2. **64 字节对齐的 32 MB 静态 Arena 分配器**：满足 RVV 向量对齐要求，零动态堆碎片；
3. **硬件指令与高精度数学库**：`sqrtf` 直接内联单条 RISC-V 浮点指令 `fsqrt.s`，`expf` 采用 Cody-Waite 区间归约 + 6 阶多项式 + IEEE-754 移位缩放（误差 `< 1e-6`），自带支持任意步长 Rank 的 `memrefCopy`。

---

## 3.5 进阶中后端优化：结构化控制流降级与 Linalg Tiling（L1 Cache / NPU SRAM 分块）

在跑通基础 Transformer/MoE/量化算子之后，商业级中后端必须进一步打通两大核心能力：

1. **结构化控制流降级（`AetherToLinalg.cpp`）**：
   - **逆程序序 `!aether.chain` 剥离**：在 `hoistExternalWeightsToGraphArgs` 中先剥离 `aether.output` 的链输出，再按逆序重写 `aether.while` 与 `aether.cond`，彻底消除中间链悬空引用（Clang-19 ASan 零报错）；同时改为递归 `graphOp.walk` 提升嵌套区域内的 `aether.constant.external`。
   - **`aether.cond` → `scf.if` / `aether.while` → `scf.while`**：从 0-D `tensor<i1>` 标量谓词抽取 `i1` 条件，在 `scf.while` 的 `before` Region 生成 `scf.condition(%cond) %args`，并同步扩展 `LowerBinaryElemOp`（支持整型循环计数器 `i32`/`i64`）与 `LowerCastOp`（支持 `int/float -> i1` 非零谓词比较）。
   - **Bufferization 与 0-D C ABI 踩坑修复**：
     - MLIR-19 `--one-shot-bufferize` 需开启 `allow-return-allocs-from-loops=true`，允许 `scf.while` 循环体返回新分配的中间缓冲区（由 freestanding 32 MB Arena 分配器安全承接）；
     - 0-D `memref<i1>` / `memref<i32>` 在 `_mlir_ciface_*` 中不含 `sizes[]`/`strides[]` 字段，同时 NumPy `np.ascontiguousarray` 会把 0-D 标量提升为 1-D `(1,)`，因此 `run_riscv_qemu.py` 按 `len(spec["dims"]) > 0` 决定是否写入 shape 头。
2. **MLIR-19 原生 Linalg Tiling Pass（`AetherLinalgTile.cpp` / `--aether-linalg-tile`）**：
   - 基于 MLIR-19 `mlir::scf::tileUsingSCF` + `TilingInterface`（并在 `aether-opt.cpp` 注册 `linalg::registerTilingInterfaceExternalModels`），将 `linalg.matmul` 与 `linalg.batch_matmul` 自动切分为 `(M_tile, N_tile, K_tile)` 三层 `scf.for` 循环，自动生成边界安全 `affine.min` + `tensor.extract_slice` / `tensor.insert_slice`。
   - 在 `src/backends/riscv/compile_bc_to_riscv.py` 中通过 `--tile-sizes 16,16,16` 一键开启：既用于 **RISC-V CPU L1 Cache 分块与 RVV 1.0 向量化**，也为未来 **自研 NPU 片上 SRAM 双缓冲 / DMA 调度** 提供标准 Tiling 锚点。

3. **可变 `!aether.buffer`、PagedAttention 连续批降级与原地 KV 池持久化（`AetherToLinalg.cpp`）**：
   - 将不可变 `!aether.tensor` 映射为 `tensor<...>`，将可变状态 `!aether.buffer` 直接映射为原地可变 `memref<...>`；入口 `!aether.chain` 参数在提升阶段被替换为图内 `aether.chain.create` 并从 `func.func` 签名彻底擦除。
   - `aether.paged_kv_write` 与 `aether.buffer.slice_store` 直接降级为 `scf.for + memref.store` 原地散射写入（零中间缓冲）；
   - `aether.paged_attention` 降级为**零 `scores[]` 临时缓冲的两趟数值稳定 Softmax + GQA 嵌套循环**（内层 `d = 0..head_dim` 连续步长 1 访存，LLVM-19 自动向量化为 RVV 1.0 `vfmacc.vf` / `vle32.v` / `vse32.v`），输出经 `bufferization.to_tensor restrict writable` 无缝衔接后续 Linalg 图；
   - `src/backends/riscv/compile_bc_to_riscv.py` 与 `run_riscv_qemu.py` 支持 `is_buffer=True` 的 `memref` 双向透传：QEMU 执行结束后将原地修改过的 `k_pool` / `v_pool` 写回宿主机 NumPy 数组，支持真正跨步执行的**混合 Prefill + 投机验证 + Rollback + 并发 Decode**！
4. **Elementwise 算子融合（`--aether-linalg-fuse`）+ Buffer Deallocation + Free-List Arena 峰值内存监控**：
   - 新增 `AetherLinalgFuse.cpp`（`--aether-linalg-fuse`）：基于 MLIR-19 `linalg::populateElementwiseOpsFusionPatterns` 的单消费者融合策略，将连续逐元素链（如 `silu -> scale -> mul`）合并为单个融合 Kernel，避免重复计算 `math.exp` 并直接砍掉中间张量分配；
   - 升级 `riscv_freestanding_rt.c` 为 **64 字节对齐的 First-Fit Free-List Arena 分配器**，配合 MLIR-19 `--buffer-deallocation-pipeline --convert-bufferization-to-memref`（CLI 参数 `--dealloc`）实现真实 `free()` 内存复用，并在退出前通过 `stderr (fd=2)` 输出 `AETHER_RV_MEM peak_bytes=... arena_hwm_bytes=... free_count=...`（零干扰 `stdout` 二进制张量流）。


---

## 4. `RV64GC` 真机运行 vs `RV64GCV`（RVV 1.0）向量化实测

**工具链踩坑提示**：
- Ubuntu 22.04 自带的 `qemu-riscv64 6.2.0` 仅含早期 RVV 0.7.1 实验模拟，尚未支持 LLVM-19 发射的正式定稿 **RVV 1.0** 编码（Ubuntu 24.04 的 QEMU 8.2+ 原生支持 `-cpu rv64,v=true,vlen=256`）。
- 因此 `src/backends/riscv/compile_bc_to_riscv.py` 同时支持 `--arch rv64gc`（全版本 QEMU 直接执行）与 `--arch rv64gcv --vlen 256`（发射正式 RVV 1.0 向量化机器码并由 `llvm-objdump-19 -d --mattr=+v` 自动验证）。

### 七大负载实测结果（`.venv/bin/python -B benchmarks/examples/riscv/demo_riscv_e2e.py`）

| RISC-V 64-bit 负载（仅消费 `.aetherbc` + `weights_plan.json`） | 静态 ELF 体积 | `qemu-riscv64` 对拍与内存实测 | `RV64GCV` RVV 1.0 向量指令数 |
|---|---:|---|---:|
| **#1 完整 Mini-Transformer LLM** (`Embedding + RMSNorm + QKV 融合 Attn + SwiGLU + LMHead`) | **15.2 KB** | **`CosSim=1.000000, MaxAbsDiff=1.07e-06, argmax 100% 一致`** (`7.1 ms`) | **254 条** (`vsetvli`, `vfmul.vv`, ...) |
| **#2 `RMSNorm` + 3D `GroupedExpertSwiGLU` MoE**（含空专家 #1 + `#transpose_0_2_1`） | 静态 ELF | **`CosSim=1.000000, MaxAbsDiff=9.54e-07`** | **129 条** |
| **#3 `RMSNorm` + 量化转置折叠 `UE8M0` Linear**（IEEE-754 单指令解码） | 静态 ELF | **`CosSim=1.000000, MaxAbsDiff=4.58e-05`** | **71 条** |
| **#4 Linalg-Tiled 2-Layer MLP** (`--aether-linalg-tile=16,16,16` → **6 层 `scf.for`**) | **9.5 KB** | **`CosSim=1.000000, MaxAbsDiff=3.58e-07`（vs 未分块 `0.00e+00`）** | **132 条** |
| **#5 结构化控制流** (`aether.cond → scf.if` 双分支 + `aether.while → scf.while` 5 轮循环) | 静态 ELF | **Cond `MaxDiff=1.19e-07`；While(5x) `MaxDiff=4.77e-07`** | **4 条** (`cond=2, while=2`) |
| **#6 连续批 + 投机回滚 `PagedGQAAttention`**（原地可变 `memref` KV 池跨 3 步持久化） | **11.3 KB** | **`CosSim=1.000000, MaxAbsDiff=1.28e-06`**（混合 Prefill+Verify+Rollback+Decode） | **84 条** |
| **#7 融合 + 分块 + 内存回收对比** (`--fuse --tile-sizes 16,16,16 --dealloc`) | 静态 ELF | **Linalg Kernel `4 → 2`；Peak Live Heap `208.4 → 176.2 KB (-15.4%)`；Arena HWM `-15.4%`（`frees=4`）；`CosSim=1.000000`** | **74 条** |

---

## 5. 一键复现命令

```bash
# 运行完整 7 负载 RISC-V 64-bit 编译、QEMU 真机对拍、峰值内存对比与 RVV 1.0 反汇编校验
.venv/bin/python -B benchmarks/examples/riscv/demo_riscv_e2e.py

# 手动启用 融合 + 16x16x16 分块 + 内存回收 交叉编译任意 `.aetherbc` 到 RVV 1.0
python3 -B src/backends/riscv/compile_bc_to_riscv.py --bytecode model.aetherbc --out-dir out_rv --arch rv64gcv --fuse --tile-sizes 16,16,16 --dealloc

# 运行全套中后端门禁（31/31 CTest + Clang-19 ASan/UBSan + 7/7 RISC-V Pytest）
ctest --test-dir build --output-on-failure
.venv/bin/python -B -m pytest tests/python/test_riscv64_rvv_backend.py -v
```
