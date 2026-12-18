# AetherCompiler 端到端示例 (`examples/`)

本目录存放开箱即用的端到端示例脚本（与编译器后端及基准套件物理分离）：

- `examples/x86_cpu/demo_e2e_handoff.py`：演示完整三层契约交接（`.aetherbc` → `.mid.mlir` → `x86_64 .so`）并自动数值对拍；
- `examples/riscv/demo_riscv_e2e.py`：RISC-V `RV64GC`/`RV64GCV` 编译到静态 ELF 并在 QEMU 8.2.2 上运行；
- `examples/riscv/run_qwen3_0_6b_layer_riscv.py`：单层 Qwen3 Transformer 在 RISC-V RVV 1.0 下执行对拍；
- `examples/riscv/run_qwen3_28l_generate_riscv.py` / `run_qwen3_28l_fp8_generate_riscv.py`：真实 28 层 Qwen3-0.6B / FP8 在 RISC-V 静态 ELF 下端到端文本续写。
