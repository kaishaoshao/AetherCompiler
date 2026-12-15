# `midend-riscv/`：独立中后端 → RISC-V 64-bit（`RV64GC` + `RVV 1.0`）CPU 后端

本目录位于 `dev/midend` 分支，**零前端 Python SDK / 零 PyTorch / 零 glibc sysroot 依赖**，仅消费冻结的 `.aetherbc`（ABI v1.0）与 `weights_plan.json`，直接交叉编译出静态 **RISC-V 64-bit Linux ELF 可执行文件**并在 `qemu-riscv64` 上运行对拍！

## 端到端编译与执行链路

```text
  [Frozen Frontend Contract]
   model.aetherbc + model.weights_plan.json
        │
        ▼  aether-opt --aether-to-linalg [--aether-linalg-fuse] [--aether-linalg-tile=target=<profile>]
   model.linalg.mlir    (PagedAttention / Mutable MemRef KV Pool / Fused Elementwise / Tiled Matmul / MoE / UE8M0 / scf.if / scf.while)
        │
        ▼  mlir-opt-19  (One-Shot Bufferize -> Out-Params -> [--aether-static-memory-plan=target=<profile>] -> Loops -> LLVM Dialect -> C ABI)
   model.llvm.mlir  ──►  mlir-translate-19 --mlir-to-llvmir  ──►  model.ll
        │
        ▼  clang-19 --target=riscv64-unknown-linux-gnu -march=rv64gc|rv64gcv -O3 -nostdlib -fuse-ld=lld-19
           + runtime/riscv_freestanding_rt.c (Linux ecall + 32MB 64B-aligned Free-List Arena w/ peak telemetry + fsqrt.s/expf/tanhf + memrefCopy)
   model.rv64gc.elf  (qemu-riscv64 真机执行)   /   model.rv64gcv.elf  (RVV 1.0 向量化指令集)
```

## 一键运行

```bash
.venv/bin/python -B midend-riscv/demo_riscv_e2e.py
```
