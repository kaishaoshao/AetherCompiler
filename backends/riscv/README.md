# AetherCompiler RISC-V 64-bit 后端（`backends/riscv/`）

本目录是严格隔离的 **RISC-V 64-bit (`RV64GC` / `RV64GCV` RVV 1.0)** 后端插件（C++ 对应 `compiler/lib/Backends/RISCV/libAetherBackendRISCV.a`），消费中端契约 #2（`midend/run_midend.py` 产出的 `.mid.mlir` + `.midend_manifest.json`）或通过两段式入口编译 `.aetherbc`。

## 核心组件

- `compile_riscv.py`：`compile_midend_to_riscv()`（纯后端入口，仅消费契约 #2）与 `compile_aetherbc_to_riscv()`（中端+后端两段式入口），支持 `--outline-ukernel` 自动调用 `--aether-outline-rvv-microkernel`。
- `run_riscv_qemu.py`：自动优先调用 `~/.local/bin/qemu-riscv64`（8.2.2 静态版，完整支持 RVV 1.0 `-cpu rv64,v=true,vlen=128|256|512`）。
- `runtime/riscv_freestanding_rt.c`：裸机 Linux `ecall` 运行时 + 64B 对齐 Arena + `clone()` 多核线程池。
- `runtime/rvv_microkernel.c`：手写 RVV 1.0 `Mr=4 × Nr=2*VL` 步长累加微核、FP8 E4M3 块反量化微核及 `_mlir_ciface_aether_ukernel_gemm_f32` C-ABI 桥接。

## 一键运行

```bash
# 1. 纯后端模式（消费中端契约 #2）
python3 -B backends/riscv/compile_riscv.py --midend-manifest /tmp/midend_out/model.midend_manifest.json --out-dir /tmp/rv_out --arch rv64gcv --outline-ukernel

# 2. SwiGLU + VLA (VLEN=128/256/512) + FP8 RVV 1.0 + 真实 60 MB Qwen3-0.6B LIVE 实跑
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B backends/riscv/benchmark_live_rvv_ukernel.py

# 3. 全 28 层真实 Qwen3-0.6B / Qwen3-0.6B-FP8 裸机自回归生成
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B backends/riscv/run_qwen3_28l_generate_riscv.py
# 4. 裸机常驻 clone() 多核 (1T/2T/4T) RVV 1.0 FP32 & FP8 微核扩展基准
.venv/bin/python -B backends/riscv/benchmark_ukernel_multicore_rvv.py

# 5. 完整 28 层真实 Qwen3-0.6B-FP8 LIVE RVV 1.0 UKernel + 4 核自回归生成
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B backends/riscv/run_qwen3_28l_fp8_generate_riscv.py
```

