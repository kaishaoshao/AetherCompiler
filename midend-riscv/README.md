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


## Route A + B：零物化量化融合、`(M, K, N)` 微核、动态符号零 Malloc 与 NPU DMA Staging

在 `compile_bc_to_riscv.py` 中新增以下可组合开关（均保持零前端/零 PyTorch 依赖）：

- `--fuse-dequant-matmul`：启用 `--aether-to-linalg=fuse-dequant-matmul=true`（512 B 栈上 L1 单行解码 + 纯 FP32 Broadcast-FMA，在 `Qwen3-0.6B-FP8` 上将 `.bss` 工作区由 `12,608 KB` 压缩至 `320 KB`，**-97.5%**）。
- `--enable-microkernel`：在 `--aether-linalg-tile` 内启用 `(M, K, N)` Broadcast-FMA 微核换序，消除 `B[k, n]` 跨步访存并对齐 RVV `vfmacc.vf`。
- `--sym-upper-bounds`（或自动读取前端 L0 `aether.assume`）：将动态 shape（如 `seq_len <= 16`）按上界静态规划进 `.bss`，单 ELF 在任意运行期长度下实现 **0 `malloc`**。
- `--dma-staging` / `--dma-materialize-copies`：启用 `--aether-dma-staging`，基于 `TargetProfile` 输出 DMA 搬运字节数、计算 FLOPs、Ping-Pong 双缓冲掩盖率（%）与计算/访存瓶颈判定，并可选显式物化片上连续 `memref.copy`。

### 5 大真实模型家族端到端基准

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B midend-riscv/benchmark_multi_model_riscv.py
```

覆盖 `Qwen3-0.6B`、`Qwen3-0.6B-FP8`、`Qwen2.5-0.5B-Instruct`、`ViT-Tiny-Patch16`、`Whisper-Tiny` 5 大真实权重模型，全系在 `qemu-riscv64` 上达到 `CosSim = 1.000000`、`0` 次模型 `malloc` 与 RVV 1.0 向量化代码生成。详见 [Ch21 教程](../tutorials/ch21-fused-dequant-microkernel-and-dma-staging/README.md)。


## Route 3：面向未来自研 NPU 的命令流 Codegen 骨架 + 周期精确仿真器 + Chrome Tracing DSE

在不绑定任何具体未发布芯片 ISA 的前提下，同一份冻结 `.aetherbc` 可直接通过 `--aether-emit-npu-cmdstream` 发射规范化多引擎命令流（`DMA_LOAD_2D` / `GEMM_TILE` / `VPU_OP` / `DMA_STORE_2D` / `SYNC_BARRIER` + Ping-Pong 双槽位事件 DAG），并由 [npu_sim.py](npu_sim.py) 执行周期精确多引擎仿真与 Chrome Tracing / Perfetto（`ui.perfetto.dev`）时间线导出：

```bash
# 一键运行 4 大模型 x 3 档 NPU 芯片（Edge-128K / Mid-256K / DC-2MB）DSE + Ping-Pong 消融
.venv/bin/python -B midend-riscv/benchmark_npu_dse.py

# 单模型 CLI 仿真并导出 Chrome Tracing JSON
.venv/bin/python -B midend-riscv/npu_sim.py model.aetherbc --target-json midend-riscv/targets/custom_npu_256k.json --trace-out trace.json
```

详见 [第 22 章教程](../tutorials/ch22-npu-cmdstream-and-cycle-accurate-sim/README.md)。


## 全 28 层真实 LLM 自回归生成 + 稀疏 MoE / O(1) SSM 双后端实测

- **全 28 层真实 `Qwen3-0.6B` + Paged KV-Cache 自回归文本生成**（单个 `24.6 KB` 零 `malloc` 裸机 RISC-V ELF，全 151,936 词表 Logits `CosSim = 1.000000`，与 PyTorch 28 层 Golden 100% 逐 token 对齐）：
  ```bash
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
    /home/kaikai/work/venv-ta/bin/python -B midend-riscv/run_qwen3_28l_generate_riscv.py
  ```
- **真实 32 专家稀疏 MoE（`Granite-3.1-1B-A400M`, 201 MB 3D 权重）与 O(1) SSM（`Mamba-130M`, `aether.while` + `softplus`）RISC-V + 3 档 NPU DSE 双后端验证**：
  ```bash
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
    /home/kaikai/work/venv-ta/bin/python -B midend-riscv/benchmark_moe_and_ssm_riscv_npu.py
  ```

详见 [第 23 章教程](../tutorials/ch23-qwen3-28l-riscv-generation-and-moe-ssm/README.md)。


## 手写 RVV 1.0 微核、多核 `clone()` 并行、28 层 FP8 生成与多核 NPU Cluster + NoC

- **手写 RVV 1.0 微核审计 + 裸机 `clone()` 1T/2T/4T 多核实跑**（`4.93x` 相对朴素 1T 提速）：
  ```bash
  .venv/bin/python -B midend-riscv/benchmark_rvv_microkernel_and_multicore.py
  ```
- **完整 28 层真实 `Qwen3-0.6B-FP8` 零物化零 `malloc` 自回归生成**（`19.5 KB ELF`, `440.8 MB` 28 层 FP8 权重, `CosSim = 1.000000`）：
  ```bash
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
    /home/kaikai/work/venv-ta/bin/python -B midend-riscv/run_qwen3_28l_fp8_generate_riscv.py
  ```
- **多核 NPU Cluster（1C/2C/4C/8C）+ 片上 NoC 集合通信（Ring vs Tree `AllReduce`/`AllGather`/`AllToAll`）**：
  ```bash
  .venv/bin/python -B midend-riscv/benchmark_npu_cluster_noc.py
  ```

详见 [第 24 章教程](../tutorials/ch24-rvv-microkernel-fp8-28l-and-npu-cluster-noc/README.md)。
## Route 2：MLIR 自动外提手写 RVV 1.0 微核（`--outline-ukernel`）与 QEMU 8.2.2 RVV 1.0 真指令实跑

- **自动外提 Pass（`--aether-outline-rvv-microkernel`）**：在 `compile_bc_to_riscv.py` 中传入 `--outline-ukernel`（或 `outline_ukernel=True`），自动将全图行主序 FP32 `linalg.matmul` 与 L1 分块 `(M, K, N)` 收缩 `linalg.generic` 原地替换为 `func.call @aether_ukernel_gemm_f32`（`llvm.emit_c_interface`），链接 `runtime/rvv_microkernel.c` 中的手写 RVV 1.0 `Mr=4 × Nr=2*VL` 步长累加微核（`RV64GC` 下自动降级为 `Mr=4 × Nr=4` 标量微核）。
- **QEMU 8.2.2 RVV 1.0 自动执行**：`run_riscv_qemu.py` 自动优先使用 `~/.local/bin/qemu-riscv64`（8.2.2 静态版），对 `rv64gcv` 自动附加 `-cpu rv64,v=true,vlen=<N>`，支持同一份 `zvl128b` ELF 跨 `VLEN=128 / 256 / 512` 零重编译 VLA 实跑。
- **一键运行 SwiGLU + VLA + FP8 RVV 1.0 + 真实 60 MB `Qwen3-0.6B` Layer-0 四路真指令基准**：
  ```bash
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
    /home/kaikai/work/venv-ta/bin/python -B midend-riscv/benchmark_live_rvv_ukernel.py
  ```

详见 [第 25 章教程](../tutorials/ch25-mlir-rvv-ukernel-outlining-and-qemu-rvv10/README.md)。
