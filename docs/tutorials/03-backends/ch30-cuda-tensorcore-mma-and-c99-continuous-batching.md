# 第 30 章：NVIDIA Tensor Core（PTX `mma.sync`）全图 GPU 化与纯 C99 Continuous Batching 服务引擎

> **本章核心成果（路线 A + 路线 C 双线收官）**：
> 1. **路线 A · NVIDIA GPU 后端 v2（零 `nvcc` Tensor Core + 全算子 GPU 化 + 常驻权重缓存）**：
>    - 在 [`src/backends/cuda/runtime/aether_cuda_kernels.c`](../../src/backends/cuda/runtime/aether_cuda_kernels.c) 中用纯 LLVM-19 NVPTX64 产出 **4,373 行 PTX 8.5（8 大核函数，`ptxas -arch=sm_120` 实测全部 `0 bytes register spill`！）**：
>      - **原生 Tensor Core TF32 MMA（`aether_ptx_gemm_tf32_mma`）**：32 条展开 `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`（`AETHER_CUDA_MMA=1` 零重编译切换）。
>      - **4×4 寄存器分块 IEEE-754 FP32 & 零物化 FP8 B128 GEMM**：共享内存读流量直降 `4×`。
>      - **全图算子 GPU 化**：Warp-Shuffle `RMSNorm` / `Softmax`、融合 `SwiGLU` / `SiLU`、共享内存 Online-Softmax **`GPU FlashAttention (Br=32, Bc=32)`**，配合内容指纹常驻权重缓存（`AETHER_CUDA_WEIGHT_CACHE=1`）与 `fill(0)` 融合（`@aether_cuda_gemm_f32_zero`）。
>    - **双 Blackwell 实机性能飞跃**：
>      - **RTX PRO 6000 96 GB (`sm_120`)**：`GEMM 4096³` Tensor Core 含 128 MB PCIe 拷贝达 **`9.25 TFLOPS`（`14.86 ms`, `21,433×` 加速）**；FP8 B128 暴涨至 **`4.06 TFLOPS`（`0.530 ms`）**；全图 `RMSNorm+3×GEMM+SwiGLU+Softmax` **`1.055 ms`（`2,400×`）**；GPU FlashAttention `H=8,S=512,D=64` **`1.822 ms`（`115.8×`）**，全数 **`CosSim = 1.0000000`**！
>      - **RTX 5060 Ti 16 GB (`sm_120`)**：`GEMM 4096³` **`4.83 TFLOPS`（`10,026×`）**，FP8 B128 **`2.54 TFLOPS`（较 v1 提升 `3.07×`）**，全图 Block **`1.406 ms`（`1,741.6×`）**。
> 2. **路线 C · 零 Python 纯 C99 Paged KV + Continuous Batching 推理服务引擎（`libaether_rt.a` + `aether-serve`）**：
>    - 在 [`src/runtime/include/aether/serving.h`](../../src/runtime/include/aether/serving.h) 与 [`src/runtime/lib/Serving/aether_serving.c`](../../src/runtime/lib/Serving/aether_serving.c) 中零依赖实现 O(1) 空闲栈 Paged KV 内存池、CoW 前缀共享（`refcounts`）、GQA PagedAttention、投机解码回滚（Speculative Rollback）与 KV 水位抢占/恢复调度器。
>    - **同一个纯 C99 二进制 `build/build/bin/aether-serve` 零代码改动透明横跨三大真实硬件后端**：在 `x86_cpu`、4 核 `riscv_gcv` RVV 1.0 与 **RTX 5060 Ti Blackwell GPU** 上执行完全相同的 4 请求混部 Continuous Batching + 投机回滚，全部产出 **6 位小数比特级一致校验和 `checksum = -0.000433`、`kv_leaked = 0`**！

---

## 1. 路线 A 深度解析：零 `nvcc` PTX Tensor Core 与一个经典 GPU 编译器陷阱

### 1.1 中端硬件无关语义提示 + 后端全算子外提（保持三层物理隔离）

为在不破坏中端契约 #2（`.mid.mlir`）硬件无关性的前提下实现全图 GPU 化：
- [`src/midend/lib/Conversion/AetherToLinalg.cpp`](../../src/midend/lib/Conversion/AetherToLinalg.cpp) 仅在标准 `linalg.generic` / `scf.for` 上附加硬件无关的语义属性 `aether.semantic_op = "rms_norm" | "softmax" | "flash_attention"`（不含任何后端符号，x86 / RISC-V / NPU 后端可完全忽略或按需消费）。
- [`src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp`](../../src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp) 消费契约 #2，将 7 类算子全量外提至 GPU，并自动完成两类关键死代码清理：
  1. **`linalg.fill(0.0, C)` + `linalg.matmul` 融合**：擦除 Host CPU 清零循环，直接下发 `@aether_cuda_gemm_f32_zero`（运行时跳过 `HtoD(C)` 拷贝！）。
  2. **多阶段归约消除**：外提 `RMSNorm` / `Softmax` 后自动通过 `eraseDeadWritersOf()` 擦除 `sumSq` / `maxVals` / `sumVals` 中间缓冲写入循环。

### 1.2 PTX 8.5 Tensor Core `mma.sync.aligned.m16n8k8` 实现要点

```c
// 每个 Warp (32 线程) 协同计算 32x32（2x4 个 m16n8k8 Tensor Core 瓦片），CTA 4 Warp 计算 64x64
__asm__ volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
    : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]), "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
    : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]),
      "r"(b_reg[ni][0]), "r"(b_reg[ni][1]));
```

### 1.3 实战避坑记录：LLVM Sink Pass 引发的 `shfl.sync` 线程束死锁

在编写 Warp-Shuffle `RMSNorm` 与 `Softmax` 时，若内联汇编 `shfl.sync.bfly.b32` 未标注 `volatile`：
- LLVM 优化器会发现归约结果仅在 `if (lane == 0) g_rmsWarp[wid] = ssq;` 中被使用，于是将全部 5 条 `shfl.sync.bfly.b32(..., 0xffffffff)` **下沉（Sink）进 `if (lane == 0)` 分支**！
- 在 Volta / Ada / Blackwell 独立线程调度（ITS）架构上，仅 Lane 0 执行需要 32 Lane 同步（`0xffffffff`）的 `shfl.sync` 会直接导致 **GPU 硬件永久挂起（100% GPU 利用率死锁）**！
- **根治方案**：在 `ptx_shfl_bfly_f32()` 中严格使用 `__asm__ volatile("shfl.sync.bfly.b32 ..." ...)` 禁止编译器跨控制流移动同步指令。

### 1.4 双 Blackwell 实机全量实测表（`ptxas -arch=sm_120` 全部 `0 bytes spill`）

| 核函数 / 端到端测试项 | `sm_120` 寄存器 / Spill | RTX 5060 Ti (16 GB) | RTX PRO 6000 (96 GB) | 数值对拍 (`CosSim` / `MaxDiff`) |
| :--- | :---: | :---: | :---: | :---: |
| **`GEMM 4096³` [TensorCore MMA]** | `134 regs` / **`0 B`** | `30.35 ms` (`4.53 TFLOPS`, `9228×`) | **`14.86 ms` (`9.25 TFLOPS`, `21,433×`)** | **`1.0000000`** / `2.31e-05` |
| **`GEMM 4096³` [FP32 Reg4×4]** | `96 regs` / **`0 B`** | `28.45 ms` (`4.83 TFLOPS`, `10,026×`) | **`15.20 ms` (`9.04 TFLOPS`, `20,891×`)** | **`1.0000000`** / `3.73e-08` |
| **全图 `RMSNorm+SwiGLU+Softmax` [FP32]** | `28/18/32 regs` / **`0 B`** | `1.406 ms` (`1741.6×`) | **`1.055 ms` (`2400.1×`)** | **`1.0000000`** / `3.82e-08` |
| **GPU FlashAttention (`H=8,S=512,D=64`)** | `40 regs` / **`0 B`** | `3.200 ms` (`26.8×`) | **`1.822 ms` (`115.8×`)** | **`1.0000000`** / `2.98e-08` |
| **FP8 B128 `128×2048×4096` [v2]** | `96 regs` / **`0 B`** | `0.847 ms` (`2.54 TFLOPS`, `68.6×`) | **`0.530 ms` (`4.06 TFLOPS`, `123.6×`)** | **`1.0000000`** / `2.09e-07` |

> 注：以上端到端耗时**包含全部 Host↔Device PCIe 拷贝与 `cuCtxSynchronize()`**（例如 `4096³` 单次含 128 MB PCIe 传输；配合常驻权重缓存与 `fill(0)` 融合已削减 2× 传输量，纯 GPU Tensor Core 计算吞吐达 ~18–20 TFLOPS）。

---

## 2. 路线 C 深度解析：零 Python 纯 C99 Continuous Batching 服务引擎

### 2.1 分层设计与零分配内存管理

```text
  [aether-serve CLI / 用户 C++ Serving 进程]  (零 Python · 零 LLVM 运行时依赖)
                       │
         aether_engine_submit / step / rollback / share_prefix
                       ▼
  [src/runtime/lib/Serving/aether_serving.c]
    ├─ Paged KV Pool (aether_kv_pool_t): 启动一次性 64B 对齐预分配 K/V Slab
    │    ├─ O(1) 空闲栈分配/回收 (free_stack) + 块引用计数 (refcounts -> 前缀共享)
    │    ├─ Speculative Decoding Rollback: 裁剪 seq_len 并立即归还尾部物理 KV 块
    │    └─ Online-Softmax GQA PagedAttention (零 seq_len 临时数组)
    └─ Continuous Batching 调度器:
         ├─ 同一步混合调度正在 Decode 的请求 + 新准入 Prefill 的请求
         └─ KV 池耗尽时自动抢占最年轻请求 (PREEMPTED) 并在释放后无缝恢复
                       │
          aether_session_run() (统一后端虚表 vtable)
                       ▼
  [libaether_rt.a]: x86_cpu (.so) | riscv_gcv (4T RVV 1.0) | cuda (Blackwell sm_120)
```

### 2.2 一份纯 C99 二进制横跨三大真实硬件后端实测（`aether-serve`）

编译同一份 `serving_rmsnorm_swiglu.aetherbc` 为 3 个后端部署包，直接用 `build/build/bin/aether-serve` 跑 4 并发请求 + 第 1 步投机回滚（`rollbacks=1`）：

| 运行后端（同一纯 C99 `aether-serve` 二进制） | 并发完成 | 混部步数（含 Prefill+Decode 同批） | 投机回滚 | KV 块泄漏 | 4 请求汇总校验和 (`checksum`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`x86_cpu`** (原生 x86_64 `.so`) | `4 / 4` | `7 steps` (`step=4`: `1 prefill + 1 decode`) | `1` | **`0`** | **`-0.000433`** |
| **`riscv_gcv`** (4 核 RVV 1.0 ELF, QEMU 8.2.2) | `4 / 4` | `7 steps` (`step=4`: `1 prefill + 1 decode`) | `1` | **`0`** | **`-0.000433`** |
| **`cuda`** (NVIDIA RTX 5060 Ti Blackwell `sm_120`) | `4 / 4` | `7 steps` (`step=4`: `1 prefill + 1 decode`) | `1` | **`0`** | **`-0.000433`** |

---

## 3. 复现命令

```bash
# 1. C++ & C99 全栈编译与 45 项 CTest（含 aether_c_serving_engine 与 aether_outline_cuda_full_ops）
cmake -B build -G Ninja -DAETHER_ENABLE_BACKEND_CUDA=ON
ninja -C build
ctest --test-dir build --output-on-failure

# 2. CUDA v2 离线校验与跨后端纯 C99 Serving 自动化对拍
.venv/bin/python -B -m pytest tests/python/test_cuda_nvptx_backend.py tests/python/test_c_serving_multi_backend.py -v

# 3. 启用 Blackwell Tensor Core TF32 MMA 模式（零重编译环境变量切换）
AETHER_CUDA_MMA=1 AETHER_CUDA_WEIGHT_CACHE=1 ./build/build/bin/aether-serve /path/to/pkg_cuda/aether_package.json
```
