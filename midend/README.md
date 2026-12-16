# AetherCompiler 硬件参数化中端（`midend/`）

本目录实现了与前端和所有具体后端**完全解耦**的硬件参数化中端（底层 C++ 对应 `compiler/lib/Midend/libAetherMidend.a`）。

## 契约边界

- **输入（契约 #1）**：冻结的 `model.aetherbc` + 可选外部 `targets/*.json`（`TargetProfile`）
- **输出（契约 #2 · `aether.midend.v1`）**：
  - `<stem>.mid.mlir`：已完成融合、最小峰值调度、解析式分块、One-Shot Bufferization、零 `malloc` 静态内存规划与 DMA Staging 标注的规范化 `memref + linalg + scf` IR；
  - `<stem>.midend_manifest.json`：机器可读的 ABI、工作区字节布局、DMA 统计与调度指标。
- **硬性隔离保证**（由 `validate_midend_contract()` 自动校验）：
  1. 零 `aether` 前端 SDK / PyTorch 依赖；
  2. 零残留前端 `aether.*` 算子；
  3. 零具体后端符号（不含 `aether_ukernel_*`、`aether.npu_cmdstream`、`llvm.*`）。

## 独立运行中端

```bash
python3 -B midend/run_midend.py \
  --bytecode model.aetherbc \
  --out-dir /tmp/midend_out \
  --target-json targets/riscv_rv64gcv_256.json \
  --fuse --schedule-min-peak --static-plan --dma-staging
```

产出的 `model.midend_manifest.json` 可直接交给任意后端独立消费：
- `backends/riscv/compile_riscv.py` → RISC-V `RV64GC` / `RV64GCV` 静态 ELF
- `backends/x86_cpu/compile_x86.py` → x86_64 原生 `.so`
- `backends/npu_sim/npu_sim.py` → NPU 命令流 + 周期精确仿真
