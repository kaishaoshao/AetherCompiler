# AetherCompiler Frontend — `v0.1.0-frontend` Release Notes

- **发布日期**：2026-12-14
- **分支**：`dev/frontend`（与 `main` 完全隔离，面向未知 NPU 中后端的商业级 AI 编译器前端里程碑）
- **工具链锁定**：`LLVM / MLIR 19` (`libmlir-19-dev`) · `Clang-19` · `CMake + Ninja` · `nanobind` · `scikit-build-core`

---

## 1. 核心交付特性总览

### 1.1 三层解耦 MLIR-19 方言与 ABI v1.0 字节码契约
- **Layer 0 (`aether_sh`)**：符号维度与复合代数表达式（`add/sub/mul/floordiv/ceildiv/mod/min/max`）+ `aether.assume` 符号约束与 `--aether-simplify-constraints`（编译期 `ceildiv` 整除化简 + 矛盾检测）。
- **Layer 1 (`aether`)**：硬件无关强类型严格图 IR（`!aether.tensor` / `!aether.buffer` / `!aether.chain` / `!aether.opaque`），新增 2026 前沿一等微缩类型 **`!aether.fp8_e8m0fnu`** 与 **`!aether.fp4_e2m1fn`**，以及 3D 融合专家原语 **`aether.grouped_matmul`**；支持结构化控制流（`aether.cond` / `aether.while` / `aether.yield`）、子图模块化（`aether.call` + `--aether-inline-calls`）和多卡集合通信（`all_reduce` / `all_gather` / `all_to_all` / `transfer`）。
- **Layer 2 (`aether_r`)**：面向 Python SDK / 外部导入器的宽松构图层，经 `--aether-frontend-pipeline` 彻底合法化归约到 Layer 1（零 `aether_r.*` 残留）。
- **ABI v1.0 (`.aetherbc`)**：实现 `BytecodeDialectInterface`（Major=1, Minor=0），前后端仅通过 `.aetherbc` 二进制文件与 `weights_plan.json` 交接，C++ 侧通过 100% `AetherOps.td` ↔ `aether_core.cpp` 绑定完备性门禁保护。

### 1.2 单源构图、L3 图优化与离线权重打包闭环
- **真单源直连构图（Direct C++ `GraphBuilder`）**：`Graph(..., native_direct=True)` 构图期直连 C++ MLIR-19 `OpBuilder`（配合零 I/O `sys._getframe(2)` 源码定位），28 层 7B LLM 构图 + L3 优化 + `.aetherbc` 导出仅需 **~20–40 ms**。
- **L3 优化管线（`--aether-opt-pipeline`）**：
  - `EliminateIdentityOps`（含连续 Reshape 合并与 `bf16/f16 -> f32 -> bf16/f16` 无损 Cast 链消除）
  - `FoldExternalWeightTranspose`（含 3D 专家权重 `#transpose_0_2_1` 及穿透 `aether.quant.dequantize` 同步折叠量化权重与 `UE8M0` scale 并交换 `group_shape`）
  - `FuseHorizontalMatmul`（QKV / Gate+Up 水平 GEMM 融合）
  - `--aether-auto-mixed-precision="dtype=bf16|f16"` 与 `--aether-specialize-shapes`
- **离线权重打包器（`src/frontend/python/aether/weights/packer.py`）**：直读 `.aetherbc` 内嵌的 `aether.weight_plan`，离线执行 `transpose` / `concat`（支持 PyTorch Tensor / `float8_e4m3fn` / `float8_e8m0fnu` 与 NumPy ndarray）。

### 1.3 工业导入生态、芯片选型分析器与工程基础设施
- **双黑盒导入 + 自动切图 Fallback**：`torch.export`（含递归 SymPy 复合 `SymInt`）与 `ONNX`（36 算子），以及 `from_torch_export_hybrid` / `from_onnx_hybrid` 黑盒自动子图切分器（遇到不支持算子自动切分为多段 Aether 子图 + CPU Fallback）。
- **商业双 CLI**：`aether-compile`（含 SHA-256 磁盘缓存 + ABI 失效 + LRU 淘汰）与 **`aether-analyze`**（直读 `.aetherbc` 输出 FLOPs、亚字节权重容量、SSA Liveness 峰值激活 SRAM、多卡通信流量与瓶颈判定）。
- **源码高亮诊断**：C++ `ScopedDiagCapture` + `AetherCompileError` 精确回指 Python 建模源码行号。
- **11 套标准化模型库（`src/frontend/python/aether/models/`）**：`qwen3`、`qwen2_awq`、`granite_moe`、`whisper`、`vit`、`mamba`、`smolvlm`、`deepseek_moe`，以及本次新增的 2026 前沿模型参考包 **`qwen4_moe`**、**`deepseek_v4`**、**`kimi_k3`**。

---

## 2. 13 套真实开源模型全栈验证矩阵

### 2.1 本地 8 套真实权重端到端对拍（WSL CPU / PyTorch Golden）

| 模型 | 架构特性 | 对拍结果 |
|---|---|---|
| `Qwen/Qwen3-0.6B` | 28L 稠密 LLM + QK-Norm + KV Cache | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `Qwen/Qwen3-0.6B-FP8` | 28L 2D 块量化 `F8_E4M3` (`128×128`) | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `Qwen/Qwen2.5-0.5B-Instruct-AWQ` | W4A16 AutoAWQ INT4 (`group=128`) | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `ibm-granite/granite-3.1-1b-a400m` | 32 专家 Top-8 稀疏 MoE | `CosSim=1.000000, MaxDiff=1.91e-06` |
| `openai/whisper-tiny` | 语音 Encoder-Decoder + Conv1d + Cross-Attn | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `WinKawaks/vit-tiny-patch16-224` | 视觉 ViT + Conv2d + Concat/Slice | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `state-spaces/mamba-130m-hf` | 24L O(1) 循环状态 SSM Buffer | `CosSim=1.000000, MaxDiff=0.00e+00` |
| `HuggingFaceTB/SmolVLM-256M` | SigLIP Vision + PixelShuffle + 30L Decoder | `CosSim=1.000000, MaxDiff=0.00e+00` |

### 2.2 远端真机 5 套 2026 旗舰模型验证（RTX PRO 6000 Blackwell 96 GB）

| 模型 (`/mnt/llm_models/...`) | 架构特性 | 实测结果 |
|---|---|---|
| `Qwen-Image-2512/text_encoder` (Qwen2.5-VL-7B) | 28L 16 GB BF16，339/339 权重加载 | Prefill & 12-step Decode **`CosSim=1.000000, MaxDiff=0.00e+00`** (`27.9 ms/tok`)，续写 `' Paris. The capital of the United States is Washington, D'` |
| `DeepSeek-V4-Flash-0731` | 43L, `H=4096`, `F8_E4M3` + `F8_E8M0` (`128×128`), 256E MoE | 16/16 真实权重键匹配；原生 `FP8_E8M0` `CosSim=1.000000`；离线转置折叠 **`0.00e+00`**（516 条 `weight_plan`） |
| `DeepSeek-V4.1-Flash-1017` | 40L, `H=5120`, `F8_E4M3` + `F8_E8M0` (`32×32`), 256E MoE | 16/16 真实权重键匹配；原生 `FP8_E8M0` `CosSim=1.000000`；离线转置折叠 **`0.00e+00`**（480 条 `weight_plan`） |
| `Qwen4-35B-A3B` | 40L 3:1 Gated DeltaNet / GQA + 256E 3D 融合 MoE (`[256,1024,2048]`) | 8/8 Layer-0 键全匹配并跑通完整 Layer-0；256E `GroupedExpertSwiGLU` 编译 `0.30 ms`、同 kernel **`0.00e+00`** |
| `Kimi-K3.1-Pro` | 93L, `H=7168`, 3:1 KDA / MLA+DSA + 896E MXFP4 (`group=32`) | 8/8 Layer-11 MXFP4 键全匹配；真实 Expert-0 GPU 对拍 **`CosSim=1.000000, MaxDiff=1.38e-05`** |

---

## 3. 质量门禁与教程体系

- **C++ MLIR-19 CTest**：`25/25 PASSED`（常规构建 `0.44s`）+ **Clang-19 ASan + UBSan `25/25 PASSED`**（`0.59s`）
- **Python 验证门禁**：轻量级 CI 门禁 `39 passed`（零 PyTorch 依赖）+ 全量端到端门禁 **60/60 PASSED**（0 skipped，含 200 轮 Fuzz、100% Op 绑定完备性门禁、全部本地真实权重与 3 套 2026 模型包）
- **四卷本实战教程**：`tutorials/README.md`（`Ch00`–`Ch16` + 附录 A 全部 `[已验证]`）

---

## 4. 前后端边界声明（未来 NPU 中后端交接契约）

- **前端永久拥有**：Python 建模 SDK、黑盒导入与自动切图、Layer 2→1 合法化、硬件无关 L3 优化、`.aetherbc` (ABI v1.0) + `weights_plan.json` 导出、静态 Co-Design 分析器、双参考解释器。
- **未来 NPU 中后端拥有**：仅消费 `.aetherbc` + 打包权重（参考隔离模板 `src/midend/lib/Conversion/`），负责 Tiling、SRAM Bufferization、DMA 异步双缓冲、芯片专属算子 Lowering（如 `aether.grouped_matmul` / `aether.quant.dequantize` 融合指令）与最终二进制生成。
