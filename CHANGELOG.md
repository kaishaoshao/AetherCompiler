# Changelog

本文件记录 **AetherCompiler** 的重要版本变更（遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 规范）。

---

## [Unreleased]（`dev/frontend` 持续演进中）

### Added
- **商业在线服务一等原语（Ch18）**：新增 `aether.paged_kv_write` 与 `aether.paged_attention`（显式 `!aether.chain` 偏序 + C++ GQA/Shape 强校验器 + 双解释器参考实现 + `aether-analyze` 注意力 FLOPs/KV 带宽建模）。
- **连续批处理、投机回滚与多租户 LoRA 模块（`python/aether/nn/serving.py`）**：新增 `PagedKVCacheBlockManager`（支持混合 Prefill+Decode 与投机解码 `rollback`）、`PagedGQAAttention` 与零自定义算子的 `MultiTenantLoRALinear`（基于 `aether.grouped_matmul`）。
- **黑盒导入器扩容**：`torch.export` 扩展至 **50 算子**（新增 `rms_norm` / `rsqrt` / `pow` / `expand` / `split` / `chunk` / `clone` 及标量字面量与 `operator.getitem` 修复，支持标准 HuggingFace `RMSNorm+SwiGLU` 零 Fallback 导入）；`ONNX` 扩展至 **42 算子**（新增 `RMSNormalization` / `SimplifiedLayerNormalization` / `QuickGelu` / `Reciprocal` / `Expand` / `CastLike`）。
- **真实 28 层 `PagedQwen3ForCausalLM` 连续批与投机回滚闭环**：为 `PagedKVCacheBlockManager` 与 `PagedGQAAttention` 补齐 `positions[num_tokens]` Ragged NeoX RoPE 与可选 QK-Norm；在真实 28 层 `Qwen3-0.6B` 上验证混合 Prefill + Continuous-Batch Decode + Speculative Rollback 与独立稠密 Golden 逐位对齐（`CosSim = 1.000000`，`MaxDiff <= 3.05e-05`，生成文本 100% 一致，`.aetherbc = 32.2 KB`）。
- **质量门禁升级**：`CTest 28/28` + `Clang-19 ASan/UBSan 28/28` 全绿。

---

## [v0.1.0]（仅前端部分 / Frontend-Only） - 2026-12-14

> **版本范围说明**：`v0.1.0` 仅包含 **AetherCompiler 编译器前端（Frontend）全栈能力** 以及严格隔离的 **中后端交接契约样板（`Conversion/AetherToLinalg` & `midend-demo/`）**，**不包含**特定自研 NPU 的中后端 Tiling、片上 SRAM 调度、DMA 异步双缓冲或硬件指令集 Codegen。前后端唯一交接边界为冻结的 **`.aetherbc`（ABI v1.0）** 与 **`weights_plan.json`**。

### 支持功能清单（Supported Features）

#### 1. 三层解耦 MLIR-19 方言与强类型契约（C++17 / `libmlir-19-dev`）
- **Layer 0 (`aether_sh`)**：符号维度与复合代数表达式（`const` / `sym` / `add` / `sub` / `mul` / `floordiv` / `ceildiv` / `mod` / `min` / `max`）；L0 符号约束 `aether.assume` 与 `--aether-simplify-constraints`（编译期 `ceildiv` 整除化简与矛盾拦截）。
- **Layer 1 (`aether`)**：硬件无关严格图 IR（`!aether.tensor` / `!aether.buffer` / `!aether.chain` / `!aether.opaque`），覆盖全量商业 AI 算子与精度：
  - 数值类型：`f32` / `f16` / `bf16` / `f8E4M3FN` / `f8E5M2` / **`!aether.fp8_e8m0fnu`**（OCP UE8M0 纯指数缩放）/ **`!aether.fp4_e2m1fn`**（OCP MXFP4/NVFP4）/ `i64` / `i32` / `i8` / `u8` / `i4` / `bool`。
  - 核心算子：`matmul`、**`grouped_matmul`**（3D 融合专家 CSR Grouped GEMM）、`rms_norm`、`layer_norm`、`conv1d`、`conv2d`、`softmax`、`embedding`、`silu` / `gelu` / `relu` / `sigmoid` / `tanh` / `exp` / `sqrt` / `neg` / `reduce_mean` / `reduce_sum` / `scale` / `cast` / `reshape` / `transpose` / `broadcast_to` / `concat` / `slice`、`buffer_slice_store`。
  - 低比特量化契约：`aether.quant.dequantize`（支持 `fp8_block`、`fp8_ue8m0`、`mxfp4`、`awq_int4`、`symmetric_int8`、`affine_int4`）。
  - 进阶控制流与模块化：`aether.cond` / `aether.while` / `aether.yield` 多 Region 结构化控制流；`aether.call` 子图模块化与 `--aether-inline-calls`；`aether.custom` 带参数字典的硬件扩展逃生舱。
  - 多卡分布式原语：`aether.transfer`、`aether.collective.all_reduce` / `all_gather` / `all_to_all`。
- **Layer 2 (`aether_r`)**：面向 Python SDK 与外部导入器的宽松构图层，经 `--aether-frontend-pipeline` 彻底合法化至 Layer 1（零 `aether_r.*` 残留）。
- **ABI v1.0 二进制契约（`.aetherbc`）**：`BytecodeDialectInterface`（Major=1, Minor=0）版本校验、C++ 无损往返校验及 100% `AetherOps.td` ↔ `aether_core.cpp` 绑定完备性门禁。

#### 2. 真单源构图、L3 图优化管线与离线权重打包
- **真单源直连构图**：`Graph(..., native_direct=True)` 构图期直连 C++ MLIR-19 `OpBuilder`（配合零 I/O `sys._getframe(2)` 源码定位），28 层 7B 模型编译导出 `.aetherbc` 耗时约 `20–40 ms`。
- **L3 硬件无关优化（`--aether-opt-pipeline`）**：
  - `EliminateIdentityOps`：恒等消除、连续 Reshape 合并、`bf16/f16 -> f32 -> bf16/f16` 无损冗余 Cast 链消除、连续 Transpose 合成。
  - `FoldExternalWeightTranspose`：折叠 2D/3D 外部权重转置（含 MoE `#transpose_0_2_1`），并支持**穿透 `aether.quant.dequantize`** 同步折叠 FP8 权重与 `UE8M0` scale（自动交换 `group_shape`）。
  - `FuseHorizontalMatmul`：共享激活的 QKV / Gate+Up 水平 GEMM 自动融合为单次大 GEMM + Slice。
  - `--aether-auto-mixed-precision="dtype=bf16|f16"` 与 `--aether-specialize-shapes`。
- **离线权重打包器（`python/aether/weights/packer.py`）**：自动读取 `.aetherbc` 内嵌的 `aether.weight_plan` / `weights_plan.json`，离线执行 `transpose` / `concat`（兼容 PyTorch Tensor、`float8_e4m3fn`、`float8_e8m0fnu` 与 NumPy ndarray）。

#### 3. 工业黑盒导入、自动子图切分与模型库
- **双黑盒导入生态**：`torch.export`（含递归 SymPy 复合 `SymInt` → `aether_sh.expr`）与 `ONNX Opset 14–21`（36 算子）。
- **黑盒自动子图切分器**：`from_torch_export_hybrid` / `from_onnx_hybrid` 遇到不支持算子自动切分为多段 Aether `.aetherbc` 子图 + CPU Fallback 混合执行。
- **11 套标准化模型包（`python/aether/models/`）**：`qwen3`、`qwen2_awq`、`granite_moe`、`whisper`、`vit`、`mamba`、`smolvlm`、`deepseek_moe`，以及 2026 前沿参考模型 **`qwen4_moe`**、**`deepseek_v4`**、**`kimi_k3`**。
- **13 套真实开源模型权重端到端验证**：
  - 本地 8 套（WSL CPU Golden 对拍）：`Qwen3-0.6B`、`Qwen3-0.6B-FP8`、`Qwen2.5-0.5B-AWQ`、`Granite-3.1-1B-MoE (32E)`、`Whisper-tiny`、`ViT-tiny`、`Mamba-130M`、`SmolVLM-256M`（全部 `CosSim = 1.000000`）。
  - 远端真机 5 套（RTX PRO 6000 Blackwell 96 GB）：`Qwen2.5-VL-7B (16 GB BF16, 0.00e+00)`、`DeepSeek-V4-Flash (43L FP8 UE8M0 128×128)`、`DeepSeek-V4.1-Flash (40L FP8 UE8M0 32×32)`、`Qwen4-35B-A3B (40L Hybrid Gated DeltaNet + 256E 3D Grouped MoE)`、`Kimi-K3.1-Pro (93L 896E MXFP4)`。

#### 4. 商业工具链、软硬协同分析器与诊断基础设施
- **商业打包**：`scikit-build-core` 一键 `pip install -e .`（零 `PYTHONPATH` 导入 `aether._core`）。
- **双 CLI 工具**：
  - `aether-compile`：支持 13 种模型（含 `qwen4-moe` / `deepseek-v4` / `deepseek-v41` / `kimi-k3` 免下载权重架构预设）、SHA-256 `.aetherbc` 磁盘缓存（含 ABI 失效与 LRU 淘汰）、以及 `--analyze` 一条命令产出 `.aetherbc` + `.mlir` + `weights_plan.json` + `codesign_report.json` + `manifest.json`。
  - `aether-analyze`：无需 Python 模型源码或 PyTorch，直读 `.aetherbc` 输出全算子 FLOPs（含 MoE 活跃算力）、亚字节权重显存（`0.5 B` FP4/INT4）、SSA Liveness 峰值激活 SRAM、状态 Buffer 与多卡通信瓶颈判定。
- **源码高亮诊断与双解释器**：`ScopedDiagCapture` + `AetherCompileError` 精确回指 Python 建模行号；零依赖纯 Python `AetherInterpreter` 与 GPU 加速 `AetherTorchInterpreter` 双参考后端。

#### 5. 严格隔离的中后端交接参考样板与全栈文档教程
- **中后端零依赖交接样板（仅作参考模板）**：`compiler/lib/Conversion/AetherToLinalg/` + `midend-demo/` 演示仅消费 `.aetherbc` + `weights_plan.json` 编译为原生 LLVM x86_64 `.so` 并通过纯 `ctypes + numpy` 执行（含 `RMSNorm` + 3D `GroupedExpertSwiGLU` 与量化转置折叠 `UE8M0` Linear，`CosSim = 1.000000`）。
- **质量门禁**：`CTest 26/26` + `Clang-19 ASan/UBSan 26/26` + 轻量 CI `Pytest 47 passed` + 全量端到端 `Pytest 60/60` + 200 轮随机 Fuzz + GitHub Actions CI。
- **全套文档与教程**：架构设计规范 `docs/frontend/00~05`、发布说明 `docs/frontend/RELEASE_NOTES_v0.1.0-frontend.md` 以及四卷本逐行实战教程 `Ch00`–`Ch17` + 附录 A。

### 不包含范围（Out of Scope in `v0.1.0`）
- 特定自研 NPU 芯片的中后端优化（硬件 Tiling、片上 SRAM 内存规划、DMA 搬运调度、自定义 ISA 指令选择与二进制汇编）。
- 面向物理 NPU 设备的 C++ Runtime 驱动、内存池与多卡硬件集合通信库（NCCL/HCCL 级实现）。
