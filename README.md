# AetherCompiler Frontend (`dev/frontend`)

**面向未知 NPU 中后端的商业级、教程化、高度模块化 AI 编译器前端（Modular / MAX 架构风格）**

`dev/frontend` 从零独立构建，将 **6 套真实开源模型权重（稠密 LLM / FP8 块量化 / W4A16 AWQ INT4 / 32 专家稀疏 MoE / 音频 Encoder-Decoder / 视觉 ViT）** 与 **双黑盒工业生态（`torch.export` / `ONNX Opset 14–21`）** 统一下降到由 **原生 C++17 MLIR-19** 校验并导出的唯一硬件无关契约层（`aether` 方言 / `.aetherbc` MLIR Bytecode）。

---

## 核心特性与实测验证矩阵

### 1. 严格七层模块化架构 + 原生 C++ MLIR-19 Single Source of Truth
- **L0 `aether_sh`**：命名符号维、结合律常量合并、递归 `floordiv` 消元与 Rank-0 标量形状解析。
- **L1 `aether` + `.aetherbc`**：强类型无隐式广播、显式设备与副作用 Chain、原生 `f8E4M3FN` 与 `aether.quant.dequantize` 量化契约。
- **L2 `aether_r` → L3 `Transforms`**：`LegalizeRelaxedOps` + `EliminateIdentityOps`（含连续 `transpose` 融合）+ `SpecializeShapes`（`batch=1,seq_len=1` 静态特化）+ `ValidateDevices`。
- **L4 `nanobind` (`aether._core`) → L5 `native_bridge` + `RealizationContext`**：Python SDK 构图一键下沉 C++ MLIR-19 产出无损往返 `.aetherbc`（`ML\xefR`）与 64 位 SHA-256 指纹。

### 2. 已实测通过的 6 套真实开源模型 + 双黑盒导入器

| 模型 / 模态 | 真实验证权重 | 原生 `.aetherbc` | Golden 精度对拍 / 实测输出 |
| :--- | :--- | :---: | :--- |
| **稠密 LLM** | `Qwen/Qwen3-0.6B` (28 层, QK-Norm) | 支持导出 | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. ...'` |
| **FP8 块量化 LLM** | `Qwen/Qwen3-0.6B-FP8` (F8_E4M3 128×128) | `41.5 KB` | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. The capital of'` |
| **W4A16 INT4 AWQ** | `Qwen/Qwen2.5-0.5B-Instruct-AWQ` (g=128) | `44.3 KB` | `CosSim=1.000000, MaxDiff=0.00e+00`, `'The capital of France is' -> ' Paris. The capital of'` |
| **32 专家稀疏 MoE** | `ibm-granite/granite-3.1-1b-a400m-instruct` | 支持导出+特化 | `CosSim=1.000000, MaxDiff=1.91e-06`, `'The capital of France is' -> ' Paris.\nParagraph 0 states'` |
| **语音 Encoder-Decoder** | `openai/whisper-tiny` (Conv1d + Cross-Attn) | 支持导出 | Encoder & Decoder 均 `CosSim=1.000000, MaxDiff=0.00e+00` |
| **视觉 ViT** | `WinKawaks/vit-tiny-patch16-224` (Conv2d + Concat/Slice) | `17.7 KB` | Batch=1 `MaxDiff=0.00e+00`, Batch=2 `CosSim=1.000000` |
| **黑盒生态导入** | `torch.export` + `ONNX` (Conv/BN 折叠/Concat/Slice/Gemm) | 支持导出 | 覆盖率门禁 + 多 Batch 动态形状 `CosSim=1.000000` |

---

## 快速构建与全量验证

### 1. CMake + Ninja 编译 C++ MLIR-19 全栈并运行 `CTest`（11/11 通过）

```bash
bash scripts/setup_mlir19.sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 \
  -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir -DPython_EXECUTABLE=$(pwd)/.venv/bin/python3
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

### 2. 运行全量 Python 验证门禁（33/33 通过，含 6 套真实权重 + 200 轮 Fuzz + 原生 `aether._core`）

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/
```

### 3. 一键商业打包 CLI（产出 `.aetherbc` + `.mlir` + `.manifest.json`）

```bash
PYTHONPATH=python .venv/bin/python3 -m aether.cli \
  --model vit \
  --model-dir /home/kaikai/learn/models/vit-tiny-patch16-224 \
  --out-dir /tmp/aether_bundle \
  --specialize batch=1
```

---

## 文档与教程导航

- **架构与模块设计规范**：[docs/frontend/](docs/frontend/)（`00_ARCHITECTURE_AND_LAYERING.md` ~ `05_ROADMAP_AND_TUTORIAL_PLAN.md`）
- **书籍化逐行注释实战教程**：[tutorials/README.md](tutorials/README.md)（`ch00` ~ `ch09`，全栈 `[已验证]`）

## License

本项目采用 [Apache License 2.0](LICENSE)。
