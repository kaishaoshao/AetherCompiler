# AetherCompiler NVIDIA GPU 后端（`backends/cuda/`）

本目录是严格隔离的 **NVIDIA GPU (`NVPTX64 PTX 8.5 + CUDA Driver API`)** 可插拔后端（C++ 对应 `compiler/lib/Backends/CUDA/libAetherBackendCUDA.a`，受 `-DAETHER_ENABLE_BACKEND_CUDA=ON/OFF` 控制）：

- **零本机 `nvcc` 依赖**：直接调用 LLVM-19 内置 `clang-19 --target=nvptx64-nvidia-cuda -march=sm_89 -O3 -S` 将 Shared-Memory `32×32` Tiled FP32 GEMM 与零物化 FP8 E4M3FN Block-128 微核编译为标准 **PTX 8.5**；
- **零推理机 CUDA Toolkit 依赖**：宿主驱动 `runtime/cuda_driver_rt.c` 通过 `dlopen("libcuda.so.1")` 调用 NVIDIA Driver API 实时 JIT 为原生 **Ada (`sm_89`) / Hopper (`sm_90`) / Blackwell RTX 5060 Ti & RTX PRO 6000 (`sm_120`)** SASS 机器码；
- **无缝接入 `libaether_rt.a` 与统一 CLI**：`aether-compile --bytecode model.aetherbc --backend cuda --static-plan --out-dir pkg_cuda` 直接输出 `aether_package.json`，由纯 C 运行时 `aether_session_create()` 零 Python 推理。
