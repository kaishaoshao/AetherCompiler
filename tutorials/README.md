# 《Aether AI 编译器前端开发实战》四卷本全书目录

更新日期：2026-12-14 · **全栈 `[已验证]`**（Clang 19.1.7 + `libmlir-19-dev` · **CTest `22/22`** · **Pytest `54/54`** · **8 套真实开源模型端到端闭环**）

这是一套面向 AI 芯片 / 编译器前端工程师的**“商业单核 × 书籍化逐行注释代码精讲”**完整实战教程。全书直接基于本仓库 `compiler/`、`bindings/`、`python/aether/` 编写，目标是在**芯片 NPU 中后端尚未定型**的前提下，打造一套 Modular (MAX) 风格的商业级强类型 AI 编译器前端，将 **8 套真实开源模型**（稠密 LLM / FP8 / W4A16 AWQ INT4 / 32 专家 MoE / 音频 Whisper / 视觉 ViT / 循环状态 Mamba SSM / 图文多模态 SmolVLM）与 **双黑盒生态（`torch.export` / `ONNX`）** 统一下降到原生 C++ MLIR-19 `.aetherbc` 契约，并打通 **多卡 TP/EP 切分**、**L3 水平 GEMM 融合** 与 **严格隔离的 `aether → linalg` 中后端对接模板**。

---

## 卷一 · 编译器底座：三层 MLIR 方言、契约与 `nanobind`（Ch00–Ch03）

| 章节 | 内容与核心产物 | 状态 |
| :---: | :--- | :---: |
| **Ch00** | [0.1 节：为什么采用 Modular 风格及七层模块化架构](ch00-overview/01-modular-style-and-7-layers.md) | `[已验证]` |
| **Ch01** | [1.1 节：基于 `libmlir-19-dev` 的 CMake + Ninja 构建体系与 TableGen 宏](ch01-build-and-dialects/01-cmake-ninja-mlir19.md) | `[已验证]` |
| **Ch01** | [1.2 节：Layer 0 `aether_sh` 符号维度方言与规范化求解](ch01-build-and-dialects/02-aether-sh-symbolic-dims.md) | `[已验证]` |
| **Ch01** | [1.3 节：Layer 1 `aether` 核心强类型方言与 Layer 2 `aether_r` 宽松方言](ch01-build-and-dialects/03-aether-core-and-relaxed-dialects.md) | `[已验证]` |
| **Ch02** | [2.1 节：`LegalizeRelaxedOps`（`aether_r → aether` 四大降级模式）](ch02-frontend-passes/01-legalize-relaxed-ops.md) | `[已验证]` |
| **Ch02** | [2.2 节：`ValidateDevices`、`.aetherbc` 字节码、SHA-256 指纹与 `aether-opt`](ch02-frontend-passes/02-device-validation-and-bytecode.md) | `[已验证]` |
| **Ch03** | [3.1 节：`aether._core`（`nanobind` C++ 桥接与 `FileLineColLoc` 透传）](ch03-nanobind-and-python-sdk/01-nanobind-core-bridge.md) | `[已验证]` |
| **Ch03** | [3.2 节：`aether.graph` 与 `aether.nn`（符号维、隐式 Chain 与 `Module.compile`）](ch03-nanobind-and-python-sdk/02-graph-and-nn-sdk.md) | `[已验证]` |

---

## 卷二 · 验证门禁与主流真实模型闭环（Ch04–Ch07）

| 章节 | 内容与核心产物 | 状态 |
| :---: | :--- | :---: |
| **Ch04** | [4.1 节：`aether.interpreter`、强契约校验、`PrecisionDebugger` 与 Roofline](ch04-interpreter-and-llm/01-interpreter-and-precision-debugger.md) | `[已验证]` |
| **Ch04** | [4.2 节：Mini-Llama（RMSNorm + RoPE + GQA + KV Cache + SwiGLU）实战](ch04-interpreter-and-llm/02-mini-llama-prefill-decode.md) | `[已验证]` |
| **Ch04** | [4.3 节：前端正确性六维验证体系与自动化测试（含 200 轮 Fuzz）](ch04-interpreter-and-llm/03-frontend-verification-suite.md) | `[已验证]` |
| **Ch05** | [5.1 节：真实稠密旗舰 `Qwen3-0.6B`（QK-Norm + NeoX RoPE + SafeTensors）](ch05-real-models/01-qwen3-architecture-and-safetensors.md) | `[已验证]` |
| **Ch05** | [5.2 节：DeepSeek-V3 稀疏 MoE 扩展与 `torch.export` 黑盒统一导入](ch05-real-models/02-deepseek-moe-and-torch-export.md) | `[已验证]` |
| **Ch06** | [6.1 节：三态执行上下文 `RealizationContext` 与 `ONNX (Opset 14-21)` 商业导入器](ch06-cross-modal-and-onnx/01-realization-context-and-onnx-importer.md) | `[已验证]` |
| **Ch06** | [6.2 节：真实语音模型 `openai/whisper-tiny`（Encoder + Decoder 双图协同）](ch06-cross-modal-and-onnx/02-whisper-tiny-encoder-decoder.md) | `[已验证]` |
| **Ch07** | [7.1 节：真实 32 专家稀疏 MoE `Granite-3.1-1B-A400M`（MuP + 融合 3D 权重）](ch07-real-moe/01-granite-32-expert-moe-end-to-end.md) | `[已验证]` |

---

## 卷三 · 商业进阶特性：原生合流、量化、视觉、优化与多卡分布式（Ch08–Ch10）

| 章节 | 内容与核心产物 | 状态 |
| :---: | :--- | :---: |
| **Ch08** | [8.1 节：原生 C++ MLIR-19 全算子合流与低比特量化（`Qwen3-0.6B-FP8` & `Qwen2.5-0.5B-AWQ`）](ch08-native-mlir-and-quantization/01-native-mlir-bridge-and-fp8-awq.md) | `[已验证]` |
| **Ch09** | [9.1 节：视觉模型 `ViT-tiny`、公共积木库、L3 优化 Pass 与商业 `aether-compile` CLI](ch09-vision-and-frontend-opt/01-vit-reusable-blocks-opt-passes-and-cli.md) | `[已验证]` |
| **Ch10** | [10.1 节：分布式多卡切分（2-NPU TP / EP）与 L3 水平 GEMM 融合优化](ch10-distributed-and-fusion/01-distributed-tp-ep-and-horizontal-fusion.md) | `[已验证]` |

---

## 卷四 · 前沿异构、商业契约硬化与中后端对接模板（Ch11–Ch28 + 附录）

| 章节 | 内容与核心产物 | 状态 |
| :---: | :--- | :---: |
| **Ch11** | [11.1 节：前沿异构实战——`Mamba-130M`（O(1) SSM）与 `SmolVLM-256M`（图文 VLM）](ch11-mamba-ssm-and-smolvlm/01-mamba-ssm-and-smolvlm-multimodal.md) | `[已验证]` |
| **Ch12** | [12.1 节：严格隔离的中后端参考 Lowering 模板（`AetherToLinalg`）](ch12-midend-lowering-template/01-aether-to-linalg-reference-lowering.md) | `[已验证]` |
| **Ch13** | [13.1 节：商业 ABI 版本化、`aether.weight_plan`、真单源直连构图与 `aether.call`](ch13-commercial-abi-packer-direct-builder/01-weight-plan-abi-direct-builder-and-call.md) | `[已验证]` |
| **Ch14** | [14.1 节：`.aetherbc` 芯片选型分析器、源码高亮诊断、缓存配额与 ASan/UBSan 封版](ch14-codesign-analyzer-diagnostics-asan/01-aetherbc-codesign-analyzer-and-hardening.md) | `[已验证]` |
| **Ch15** | [15.1 节：进阶 IR——`cond`/`while` 控制流、L0 `assume` 约束、自动混合精度与黑盒自动切图](ch15-control-flow-constraints-and-partitioning/01-cond-while-assume-and-hybrid-partitioning.md) | `[已验证]` |
| **Ch16** | [2026 前沿原语：`!aether.fp8_e8m0fnu` / `!aether.fp4_e2m1fn`、量化转置穿透折叠与 3D `aether.grouped_matmul`](ch16-frontier-2026-microscaling-and-grouped-matmul/README.md) | `[已验证]` |
| **Ch17** | [前后端零依赖交接闭环：`.aetherbc` → `AetherToLinalg` → LLVM x86_64 `.so` 真机执行](ch17-midend-handoff-and-llvm-cpu-execution/README.md) | `[已验证]` |
| **Ch18** | [商业级服务 IR：Paged KV-Cache 连续批处理、投机回滚、多租户 LoRA 与 50-Op `torch.export` / 42-Op ONNX](ch18-production-serving-paged-kv-lora-and-importers/README.md) | `[已验证]` |
| **Ch19** | [独立中后端：`.aetherbc` → RISC-V 64-bit（`RV64GC` QEMU 真机执行 + `RV64GCV` RVV 1.0 向量化）](ch19-riscv64-rvv-midend-backend/README.md) | `[已验证]` |
| **Ch20** | [硬件无关中端抽象层：`TargetProfile` 解析式分块与静态内存规划（Zero-Malloc Workspace / NPU SRAM）](ch20-target-abstraction-and-static-memory-planning/README.md) | `[已验证]` |
| **Ch21** | [零物化 FP8 融合、`(M, K, N)` 微核、L0 动态符号零 Malloc 与 NPU DMA 双缓冲（5 真实模型实测）](ch21-fused-dequant-microkernel-and-dma-staging/README.md) | `[已验证]` |
| **Ch22** | [面向未来自研 NPU 的命令流 Codegen 骨架、周期精确多引擎仿真与 Chrome Tracing 协同设计（3 档芯片 DSE）](ch22-npu-cmdstream-and-cycle-accurate-sim/README.md) | `[已验证]` |
| **Ch23** | [真实 28 层 `Qwen3-0.6B` 零 Malloc RISC-V 自回归生成 + 32 专家 `Granite` MoE 与 O(1) `Mamba-130M` SSM 双后端实测](ch23-qwen3-28l-riscv-generation-and-moe-ssm/README.md) | `[已验证]` |
| **Ch24** | [手写 RVV 1.0 微核、裸机多核 `clone()` 并行、28 层 `Qwen3-0.6B-FP8` 自回归与多核 NPU Cluster + NoC 仿真](ch24-rvv-microkernel-fp8-28l-and-npu-cluster-noc/README.md) | `[已验证]` |
| **Ch25** | [MLIR 自动外提手写 RVV 1.0 微核 Pass（`--aether-outline-rvv-microkernel`）与 QEMU 8.2.2 RVV 1.0 真指令实跑](ch25-mlir-rvv-ukernel-outlining-and-qemu-rvv10/README.md) | `[已验证]` |
| **Ch26** | [商业编译器标准三层物理隔离：前端 / 硬件参数化中端（契约 #2） / 可插拔后端（RISC-V · x86 · NPU）](ch26-three-layer-midend-backend-separation/README.md) | `[已验证]` |
| **Ch27** | [FP8 融合 RVV 1.0 微核自动外提、常驻 `clone()` 4 核线程池与 2026 前沿大模型实测](ch27-fp8-rvv-ukernel-multicore-pool-and-frontier-remote/README.md) | `[已验证]` |
| **Ch28** | [中端硬件无关分块 FlashAttention（Online-Softmax）、统一 `aether-compile` CLI 与零依赖 C 运行时库（`libaether_rt.a`）](ch28-flash-attention-unified-cli-and-c-runtime/README.md) | `[已验证]` |
| **附录 A** | [工程师 30 分钟扩展速查手册（新模型 / 新算子 / 新 Pass / 新 NPU 后端 SOP）](APPENDIX_A_NEW_MODEL_PLAYBOOK.md) | `[已验证]` |
| **Ch29** | [ch29-nvidia-cuda-nvptx-backend-and-codesign-dse](./ch29-nvidia-cuda-nvptx-backend-and-codesign-dse/README.md) | 零 `nvcc` 可插拔 NVIDIA GPU（LLVM-19 NVPTX64 PTX 8.5）后端（RTX 5060 Ti + RTX PRO 6000 96GB 真实前沿权重实测 `CosSim=1.000000`）与 6 模型 × 4 维度软硬件协同 DSE 架构师报告器 |
| **Ch30** | [ch30-cuda-tensorcore-mma-and-c99-continuous-batching](./ch30-cuda-tensorcore-mma-and-c99-continuous-batching/README.md) | NVIDIA Tensor Core PTX `mma.sync` 全图 GPU 化（RTX PRO 6000 `9.25 TFLOPS` / FP8 `4.06 TFLOPS` / GPU FlashAttention `115.8×`）与纯 C99 Paged KV + Continuous Batching 服务引擎（x86/RVV/CUDA 三端比特一致） |
| **Ch31** | [ch31-auto-incrementalization-state-contracts-and-vllm-reflection](./ch31-auto-incrementalization-state-contracts-and-vllm-reflection/README.md) | 路线 E：InferGen 风格自动增量综合与 `aether.state_contract.v1` 推导 + 纯 C99 异构混合状态引擎（`722.8×` 压缩、$O(w)$ 驱逐、COW 快照、$\mathcal{R}(S)$ 守卫，x86/RVV/RTX 5060 Ti 三端一致）+「能否超越 vLLM」深度反思 |
| **Ch32** | [ch32-cuda-graphs-ragged-paged-attention-and-infergen-diff](./ch32-cuda-graphs-ragged-paged-attention-and-infergen-diff/README.md) | 路线 F：CUDA v3（显存驻留 + 64 槽/28L 链式 CUDA Graphs + 合并访存 GEMV + 单 Launch Ragged GPU PagedAttention，RTX PRO 6000 实测 `2.20×`/`60.7×`/`673×` 加速、12 核 `0 B` 溢出、`CosSim=1.0000000`）+「实现 InferGen 前后」全景实测对比 |
| **Ch33** | [ch33-bf16-fp8-tensor-core-70b-and-vllm-pk](./ch33-bf16-fp8-tensor-core-70b-and-vllm-pk/README.md) | 路线 G：20 核零 `nvcc` PTX 8.5（BF16 `227.7 TFLOPS` / FP8 UE8M0 `172.5 TFLOPS` / `uint4` GEMV `1,629 GB/s` / 8-Warp FlashDecoding）+ `0.6B → 8B → 32B → 70B FP8` 80 层整网实机对决 `vLLM 0.32.0`（32B `B=1` 达 vLLM 的 `92.2%`！） |
| **Ch34** | [ch34-route-gplus-frontier-models-and-compiler-boundary](./ch34-route-gplus-frontier-models-and-compiler-boundary/README.md) | 路线 G+（MLIR 编译期 `Gate+Up+SwiGLU` / `Add+RMSNorm` 融合 + 26 核零 `nvcc` PTX 8.5：`m64` MMA + 原生 BF16 KV，80L 70B `B=64` `+88%`）+ DeepSeek-V4/V4.1/Qwen4/Kimi-1.5T 真实权重实测 +「现在是在做编译器吗？」边界剖析 |
| **Ch35** | [ch35-true-compiler-compiled-multi-layer-llm-e2e](./ch35-true-compiler-compiled-multi-layer-llm-e2e/README.md) | 路线 H：真正的全栈编译器编译多层 LLM（消灭手写 C 层循环！单 `.aetherbc` 28 层 Qwen3-0.6B FP8 编译为 `815.8 KB` 独立零 Python ELF；RTX PRO 6000 `x86==CUDA CosSim=1.0000000`，1-Launch 28L Graph `2.88 ms`/`347.5 tok/s`/`23.94×` 加速，B=64 `8,255 tok/s`） |
| **Ch36** | [ch36-route-hplus-real-qwen3-fp8-vs-vllm-and-layering](./ch36-route-hplus-real-qwen3-fp8-vs-vllm-and-layering/README.md) | 路线 H+：真实 28 层 `Qwen3-0.6B-FP8` 纯 C99 零 Python 对决官方 `vLLM 0.32.0`（中英文/数学真实输出、`65/65` 比特一致、`B=1` 达 **`1.895 ms/tok` / `527.7 tok/s` = vLLM 的 `82.7%`**；32B `B=1` `1,134.9 GB/s` / `B=64` 达 vLLM 的 `67.7%`）+ 36 核零溢出 PTX 8.5 + `.aetherw` 零拷贝 `mmap` + 编译器代码分层体检 |
| **Ch37** | [ch37-route-i-compiler-modularization-and-layering-guardrails](./ch37-route-i-compiler-modularization-and-layering-guardrails/README.md) | 路线 I：商业级编译器架构大扫除——四大巨石文件按域拆解（`AetherToLinalg` 5 TU、`AetherOutlineCUDAKernels` 3 TU、CUDA PTX 5 域 + 纯净编译期 Runtime）、13 个 demo/benchmark 迁出 `backends/`、插件式 `backends/registry.py`、消除 `nn ↔ models` 循环依赖与 CI 自动化分层红线门禁 |
| **Ch38** | [ch38-route-hpp-and-route-j-dynamic-shape-beating-vllm](./ch38-route-hpp-and-route-j-dynamic-shape-beating-vllm/README.md) | 路线 H++ & 路线 J：编译期 GPU Argmax（37 核零溢出 PTX 8.5）+ BF16 `lm_head` Tensor Core MMA + 单份动态 Shape `.so`（`T=?, B=?`）+ Shape-Bucketed CUDA Graphs；RTX PRO 6000 真实 28 层 `Qwen3-0.6B-FP8` 单次真 Prefill `2.23 ms`（`4.28×`）、**`B=1` 达 `1.5555 ms/tok`（`642.9 tok/s` = 官方 `vLLM 0.32.0` 的 `100.8%` 反超，`65/65` 比特一致）**、`B=64` 达 `15,565 tok/s`（`+81.5%`） |
| **Ch39** | [ch39-route-b-npu-64bit-isa-iss-route-k-openai-serving-and-complexity](./ch39-route-b-npu-64bit-isa-iss-route-k-openai-serving-and-complexity/README.md) | 路线 B（自研 64-bit NPU ISA `AetherNPU-64 v1.0` + 纯 C99 比特精确 `aether-npu-iss` + `npu_isa` 插件后端，`CosSim>0.999999`）+ 路线 K（纯 C99 `aether-serve --llm-dynamic` Continuous Batching + 零依赖 OpenAI HTTP/SSE 服务端）+ 全仓代码复杂度深度体检（985 函数，Mean CC=`7.57`，89% 绿区） |
