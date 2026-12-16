# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，已实测将 **8 套真实开源模型权重（稠密 LLM / FP8 / W4A16 AWQ INT4 / 32 专家 MoE / 音频 Whisper / 视觉 ViT / O(1) 循环状态 Mamba SSM / 图文多模态 SmolVLM）** 与 **双黑盒工业生态（`torch.export` / `ONNX Opset 14–21`）** 统一下降到由 **原生 C++17 MLIR-19** 校验并导出的唯一硬件无关契约层（`aether` 方言 / `.aetherbc` 字节码），并配套 **多卡 TP/EP 切分**、**L3 水平 GEMM 融合优化**、**SHA-256 `.aetherbc` 磁盘编译缓存**、**`scikit-build-core` 零配置 `pip install -e .` + `aether-compile` CLI**、**严格隔离的 `AetherToLinalg` 中后端对接模板** 以及 **GitHub Actions CI 自动化门禁**。

---

## 全栈实测验证矩阵（`CTest 29/29 (含 Clang-19 ASan+UBSan)` · `13 套真实模型` · `RISC-V 64-bit RV64GC/RVV 1.0 后端`）

| 架构 / 能力 | 真实开源权重 / 验证目标 | 原生 `.aetherbc` | 实测 Golden 对拍 & 输出 |
| :--- | :--- | :---: | :--- |
| **稠密 LLM** | `Qwen/Qwen3-0.6B` (28L, QK-Norm) | 支持导出 | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. ...'` |
| **FP8 块量化 LLM** | `Qwen/Qwen3-0.6B-FP8` (F8_E4M3 128×128) | `41.5 KB` | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. The capital of'` |
| **W4A16 INT4 AWQ** | `Qwen/Qwen2.5-0.5B-Instruct-AWQ` (g=128) | `44.3 KB` | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. The capital of'` |
| **32 专家稀疏 MoE** | `ibm-granite/granite-3.1-1b-a400m-instruct` | 支持导出+特化 | `CosSim=1.000000, MaxDiff=1.91e-06`, `'The capital of France is' -> ' Paris.\nParagraph 0 states'` |
| **语音 Encoder-Decoder** | `openai/whisper-tiny` (Conv1d + Cross-Attn) | 支持导出 | Encoder & Decoder 均 `CosSim=1.000000, MaxDiff=0.00e+00` |
| **视觉 ViT** | `WinKawaks/vit-tiny-patch16-224` (Conv2d + Concat/Slice) | `17.7 KB` | Batch=1 `MaxDiff=0.00e+00`, Batch=2 `CosSim=1.000000` |
| **循环状态 SSM** | `state-spaces/mamba-130m-hf` (24L O(1) State Buffer) | `15.0 KB` | Prefill & Decode 均 `CosSim=1.000000, MaxDiff=0.00e+00`, 续写 `' in the city of Paris'` |
| **图文多模态 VLM** | `HuggingFaceTB/SmolVLM-256M-Instruct` (SigLIP+PixelShuffle+30L) | `19.8 + 26.5 KB` | Vision & 30L Decoder 均 `CosSim=1.000000, MaxDiff=0.00e+00` |
| **多卡分布式 TP / EP** | 2-NPU TP SwiGLU & 2-NPU EP 32-Expert MoE | `1.4 / 2.1 KB` | `CosSim=1.000000, MaxDiff < 6e-07`（与单卡 Golden 一致） |
| **L3 优化 & 中后端模板** | `--aether-opt-pipeline`（水平 GEMM 融合）+ `--aether-to-linalg` | `CTest 15/15` | 2 matmuls → 1 fused GEMM + 2 slices；零 `aether.*` 残留输出标准 `func + linalg` |
| **商业打包与磁盘缓存** | `pip install -e .` + `aether-compile` + `CompileCache` | 原子落盘 + 往返校验 | 零 `PYTHONPATH` 导入 `aether._core`；二次编译 `cache_hit=true` 比特级一致 |
| **ABI / 权重重排 / 单源构图** | `BytecodeDialectInterface v1.0` + `aether.weight_plan` + `aether.call` | `via_direct_builder=True` | L3 融合权重离线打包 Golden 对拍 `CosSim=1.000000`；16L 子图复用 `.aetherbc` 压缩 `1.58×` |
| **芯片选型分析与商业加固** | `aether-analyze` + `AetherCompileError` + LRU/ABI 缓存 + ASan/UBSan | 零源码吃 `.aetherbc` | 8 套真实模型 SRAM/HBM/通信实测表；Clang-19 ASan+UBSan `22/22` 全绿；构图 `0.13s/28L` |
| **进阶 IR 与自动子图切分** | `aether.cond`/`while` + L0 `assume` + AMP `bf16` + `HybridPartitionedModel` | 多段 `.aetherbc` + Fallback | `ceildiv` 整除归约 + 矛盾拦截；`torch.export`/`ONNX` 含 `TopK` 自动切图对拍 `CosSim=1.000000` |
| **2026 旗舰前沿原语与模型库** | `Qwen2.5-VL-7B` / `DeepSeek-V4 & V4.1` / `Qwen4-35B-A3B` / `Kimi-K3.1-Pro` (Blackwell GPU) | `!aether.fp8_e8m0fnu` / `!aether.fp4_e2m1fn` / `grouped_matmul` | 7B 端到端 `0.00e+00`；`FP8_E8M0` 量化转置折叠 `0.00e+00`；256E 3D MoE `0.30 ms` 编译；MXFP4 `CosSim=1.000000` |

---

## 快速构建、一键安装与验证

```bash
# 1. 编译 C++ MLIR-19 全栈（含独立隔离的 Conversion/AetherToLinalg）并运行 29/29 CTest
bash scripts/setup_mlir19.sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 \
  -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir -DPython_EXECUTABLE=$(pwd)/.venv/bin/python3
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# 2. 通过 scikit-build-core 一键 editable 安装（直接产出 aether._core + aether-compile CLI，无需 PYTHONPATH）
CC=clang-19 CXX=clang++-19 CMAKE_ARGS="-DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir" \
  .venv/bin/pip install --no-build-isolation --no-deps -e .

# 3. 使用商业 CLI 一键编译模型为 `.aetherbc` 产物包（支持 L3 融合与 SHA-256 磁盘缓存）
.venv/bin/aether-compile --model vit \
  --model-dir /home/kaikai/learn/models/vit-tiny-patch16-224 \
  --out-dir /tmp/vit_bundle --specialize batch=1 --opt-pipeline --cache-dir ~/.cache/aether_compiler

# 3b. 直接基于 `.aetherbc` 输出芯片选型静态分析报告（FLOPs / 峰值 SRAM 激活 / KV 状态 / 多卡通信）
.venv/bin/aether-analyze --bytecode /tmp/vit_bundle/vit_classifier.aetherbc --bind batch=1 --target v0

# 3c. 一条命令导出 2026 前沿架构（qwen4-moe / deepseek-v4 / deepseek-v41 / kimi-k3）完整交付包 + 芯片选型报告
#     （免下载权重直接跑官方架构预设，或通过 --model-dir 指向真实 checkpoint 的 config.json）
.venv/bin/aether-compile --model deepseek-v4 --out-dir /tmp/ds4_bundle --opt-pipeline --analyze --analyze-bind batch=1,seq_len=128 --target v0
.venv/bin/aether-compile --model qwen4-moe   --out-dir /tmp/q4_bundle  --opt-pipeline --analyze --analyze-bind batch=1,seq_len=128 --target v0
.venv/bin/aether-compile --model kimi-k3     --out-dir /tmp/k3_bundle  --opt-pipeline --analyze --mxfp4-logical --analyze-bind batch=1,seq_len=128

# 4. 运行验证门禁
# 4a) 轻量级原生门禁（无需 PyTorch 与本地权重，与 .github/workflows/ci.yml 一致）
.venv/bin/python3 -m pytest -v tests/python/

# 4b) 全量 60 项端到端门禁（含 8 套真实开源权重 + 200 轮 Fuzz + 磁盘缓存 + 原生 aether._core）
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/
```

---

## 文档与四卷本教程导航

- **架构与模块设计规范**：[docs/frontend/](docs/frontend/)
- **版本变更日志（`v0.1.0` 仅前端部分）**：[CHANGELOG.md](CHANGELOG.md)
- **版本发布说明（`v0.1.0-frontend`）**：[docs/frontend/RELEASE_NOTES_v0.1.0-frontend.md](docs/frontend/RELEASE_NOTES_v0.1.0-frontend.md)
- **共享硬件配置库（`TargetProfile` JSON）**：[targets/README.md](targets/README.md)
- **硬件参数化中端（契约 #1 `.aetherbc` → 契约 #2 `.mid.mlir`）**：[midend/README.md](midend/README.md)
- **可插拔后端总览（RISC-V / x86_64 / NPU Sim）**：[backends/README.md](backends/README.md)（[riscv](backends/riscv/README.md) · [x86_cpu](backends/x86_cpu/README.md) · [npu_sim](backends/npu_sim/README.md)）
- **零依赖商业 C 运行时库（`libaether_rt.a` + `aether-run`）**：[runtime/README.md](runtime/README.md)
- **四卷本逐行代码实战教程**：[tutorials/README.md](tutorials/README.md)（`Ch00` ~ `Ch19` 全栈 `[已验证]`）
- **工程师 30 分钟扩展速查手册**：[tutorials/APPENDIX_A_NEW_MODEL_PLAYBOOK.md](tutorials/APPENDIX_A_NEW_MODEL_PLAYBOOK.md)
- **CI 持续集成工作流**：[.github/workflows/ci.yml](.github/workflows/ci.yml)

## License

本项目采用 [Apache License 2.0](LICENSE)。
