# RISC-V 64-bit 后端技术手册（`RV64GC` & `RV64GCV` RVV 1.0）

RISC-V 后端位于 **`src/backends/riscv/lib/`** 与 **`src/backends/riscv/`**，实现了从契约 #2（`.mid.mlir`）到**零外部共享库依赖的裸机静态 ELF 可执行文件**的完整 AOT 编译链路，覆盖通用标量 `RV64GC` 与 256-bit 矢量扩展 **RVV 1.0 (`RV64GCV`)**。

---

## 1. 编译链路

```text
  model.mid.mlir (Contract #2)
       │
       ▼  aether-opt --aether-outline-rvv-microkernel
  [ Matmul & Fused FP8 Dequant-Matmul -> call @aether_ukernel_rvv_* ]
       │
       ▼  mlir-opt (Linalg -> Loops -> LLVM Dialect) -> mlir-translate
       ▼  llc-19 -mtriple=riscv64-unknown-linux-gnu -mattr=+m,+a,+f,+d,+c,+v -O3
  model.o  +  rvv_microkernel.o  +  riscv_freestanding_rt.o
       │
       ▼  riscv64-linux-gnu-gcc -static -O3
  model.elf  (纯静态 RISC-V 64-bit 可执行文件，零 libc/libm 以外依赖)
```

---

## 2. 核心关键技术

### 2.1 C++ RVV 微核 Outlining Pass (`src/backends/riscv/lib/AetherOutlineMicrokernel.cpp`)
- 扫描 Bufferize 后的 `linalg.matmul` 与中端产出的**融合 FP8 反量化矩阵乘 `linalg.generic`**；
- 将核心内层计算子图替换为对外部 C/RVV 微核函数（`aether_ukernel_gemm_f32_rvv`、`aether_ukernel_gemm_fp8_e4m3_rvv`）的直接调用，避免 LLVM 自动向量化器在复杂多维规约或 FP8 解包循环上退化为低效标量代码。

### 2.2 手写 RVV 1.0 微核 (`src/backends/riscv/runtime/rvv_microkernel.c`)
- **寄存器分块几何（`Mr = 4 × Nr = 16`）**：针对 `VLEN = 256`（`LMUL = 2`，每组矢量寄存器容纳 16 个 FP32 元素），使用 4 组累加矢量寄存器同时计算 4 行 × 16 列输出瓦片，最大化 `vfmacc.vf`（矢量-标量融合乘加）计算密度；
- **动态尾块处理**：利用 RVV 1.0 原生长度无关指令 `vsetvli` 自动处理非 16 对齐的尾列，无需额外标量尾循环；
- **FP8 块量化原位解包微核**：在 K 维内层直接读取 FP8 权重与 128×128 块缩放因子并矢量乘加，保持 L1D 缓存零冗余膨胀。

### 2.3 零依赖裸机运行时与多核 `clone()` 线程池 (`src/backends/riscv/runtime/riscv_freestanding_rt.c`)
- 不依赖 OpenMP 或复杂线程库，直接通过底层 Linux RISC-V 系统调用（`clone` + futex 同步）实现轻量级多核并行派发；
- 支持静态内存 Workspace 绑定、`.aetherw` 权重读取与标准二进制 stdin/stdout / 文件协议，既可由 `src/runtime/lib/Core/aether_runtime.c` 经 POSIX `pipe/fork/execv` 统一调度，也可在 **QEMU 8.2.2 (`-cpu rv64,v=true,vlen=256`)** 或真实 RISC-V 开发板上独立运行。

---

## 3. 已验证能力
- 真实 28 层 `Qwen3-0.6B` 与 `Qwen3-0.6B-FP8` 在 RISC-V 静态 ELF + QEMU 8.2.2 RVV 1.0 下完成端到端真实文本续写与数值对拍；
- 支持 `x86_cpu` 与 `riscv_gcv` 通过同一套 `aether-serve` 纯 C99 Continuous Batching 引擎运行。
