# Aether Cloud NPU — 新模型接入经验、ISA 算子覆盖与中长期编译器架构指南

> 本文档总结了在自研云端 AI NPU（`64×64 MAC` 脉动阵列、`32 MB` 片上显式 SRAM、`64 GB` HBM @ `1.0 TB/s`、`256-bit` 二进制微码 ISA V1.1）上，连续接入 **7 个不同范式真实 HuggingFace 模型** 的一线工程经验、踩坑根因、算子覆盖矩阵与标准化 Bring-Up 流程。

---

## 一、已实测接入的 7 类真实模型全景

| # | 模型 | 范式与关键特征 | 核心新增适配点 | 4-Core Cloud NPU 实测表现 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **`Qwen2.5-0.5B-Instruct`** | Dense CausalLM（24 层，GQA 14:2，有 Attn Bias） | 基础 Dense LLM 管线（Paged KV-Cache + Ping-Pong DMA） | W4A8：TTFT `2.30 ms`（MAC 84.5%），Decode **`667.8 tok/s`**（8 核 `1,206 tok/s`） |
| 2 | **`Qwen2.5-0.5B-Instruct-AWQ`** | 预量化 **AWQ INT4 GEMM**（`qweight`/`qzeros`/`scales`，`group_size=128`） | 仅权重打包层新增 C99 AWQ 解包，中后端零改动 | W4A8：TTFT `2.30 ms`，Decode **`667.8 tok/s`**，中文质量优于朴素 RTN W4A8 |
| 3 | **`Qwen3-0.6B`** | Dense CausalLM（28 层，显式 `head_dim=128` 解耦 `q_dim=2048`、Per-Head `Q/K-Norm`、`<think>`） | 显式 `head_dim`、零 ISA 改动复用 `VEC_RMSNORM`、非 special `added_tokens` 原子分词、tied `lm_head` 311 MB 去重 | W4A8：TTFT `2.90 ms`（MAC 81.4%），Decode **`566.7 tok/s`**（8 核 `1,037 tok/s`），支持 `<think>` 思考模式 |
| 4 | **`Qwen3-0.6B-FP8`** | 预量化 **FP8 E4M3 `[128,128]` 分块缩放**（`F8_E4M3` + `weight_scale_inv`） | 仅权重打包层新增 C99 FP8 分块反量化，中后端零改动 | W8A8：TTFT `3.01 ms`（MAC 78.3%），Decode **`535.9 tok/s`** |
| 5 | **`granite-3.1-1b-a400m-instruct`** | 稀疏 **MoE**（32 专家 Top-8 + 3D 权重 + 4 个 MuP 缩放系数） | ISA V1.1 `MAT_MOE_SWIGLU`、`VEC_SCALE`、自定义 `VEC_PAGED_ATTN` scale、多核专家并行、Granite Role 模板 | W4A8：稀疏 HBM 仅搬运活跃 8/32 专家，TTFT `3.66 ms`，Decode **`1,515.6 tok/s`**（专家并行提速 1.83×） |
| 6 | **`vit-tiny-patch16-224`** | 视觉 **ViT Encoder**（12 层 `197×192`，`LayerNorm` + `GELU` + 双向 MHA） | ISA V1.1 `VEC_LAYERNORM`、`VEC_GELU`，复用中端自动融合（72 次 `MatMulAdd`）与活跃度 HBM（18.1× 压缩） | BF16 4 核 **`0.315 ms`（`3,174 img/s`）**，FP32 1c==4c 误差 `0.00e+00` |
| 7 | **`whisper-tiny`** | 语音 **Encoder-Decoder**（`Conv1d` + `LayerNorm` + `GELU` + 双向 Encoder + 交叉注意力 Decoder） | `Conv1d` → `im2col + MAT_GEMM`、`Cross-Attention` 缓存 `K_enc/V_enc`、Encoder/Decoder 双阶段调度 | BF16 4 核 Encoder **`0.083 ms`** / Decoder **`0.985 ms`**，FP32 1c==4c 误差 `0.00e+00` |

---

## 二、为什么换模型常常不能一次跑通？—— 6 大核心断点

按发生频率和定位难度，所有“换模型失败”几乎都落在以下 6 个契约断点：

### 1. 权重格式与量化打包协议碎片化（Loader 层，占比最高）
- **症状**：直接 `KeyError` 或加载后全屏乱码。
- **典型案例**：
  - `AWQ` 把 `.weight` 拆成 `qweight(I32)` + `qzeros(I32)` + `scales(F16)`，且按 AutoAWQ `[0, 2, 4, 6, 1, 3, 5, 7]` 交错位打包。
  - `FP8` 使用 `F8_E4M3` + `[128, 128]` 伴随张量 `weight_scale_inv`（而非逐通道 scale）。
  - `Granite-MoE` 把 32 个专家的 Gate+Up 拼成 3D `[32, 2*I, H]`。
  - `Qwen3` 虽然 `tie_word_embeddings=true`，但 safetensors 中物理冗余存了一份 311 MB 的 `lm_head.weight`。
- **工程对策**：权重加载与反量化/重打包必须**插件化（Weight Adapter）**，在 `npu_weight_packer.py` 层全部归一化为硬件标准 HBM 布局，绝不把 checkpoint 格式泄漏到中端和后端。

### 2. Config 语义与隐藏数学公式（Frontend 层，最隐蔽的“静默乱码”来源）
- **症状**：不报错、不崩溃，但输出完全胡言乱语。
- **典型案例**：
  - `Qwen3` 显式声明 `head_dim=128`，打破 `head_dim = hidden_size // num_heads`（`1024 // 16 = 64`），导致 `q_dim = 2048 != hidden_size`。
  - `Granite-3.1` 依赖 4 个 MuP 系数：`embedding_multiplier=12.0`、`attention_multiplier=0.015625 (1/64)`、`residual_multiplier=0.22`、`logits_scaling=6.0`，漏掉任意一个数值分布立刻爆炸。
  - `Whisper` 使用 `d_model` 而非 `hidden_size`，且 `k_proj` 唯独没有 bias 而 `q/v/o` 有 bias。
- **工程对策**：
  - 短期：通过 `ModelArchSpec`（`compiler/frontend/model_frontend.py`）声明式抽象所有架构维度；
  - 中长期：通过 **`torch.export` / ONNX** 直接导入显式计算图，让隐藏缩放系数和特殊归一化直接成为图节点。

### 3. 硬件 ISA 与算子原语覆盖不足（ISA / Backend 层）
- **经验规律**：从 `Qwen2.5 → Qwen3 → AWQ → FP8 → ViT` 这 5 个模型，**后端 Tiling / DMA 双缓冲 / SRAM 规划一行代码没改**；真正触发 ISA 扩展的只有**全新数学原语**（`LayerNorm`、`GELU`、`Scale`、稀疏 `MoE`、`Conv1d`）。
- **最佳实践**：将 NPU ISA 收敛到 **~20–25 个正交原语**（见下文矩阵），能复用绝不加新指令（例如 Qwen3 Per-Head `Q/K-Norm` 通过 `[S, H×hd] == [S×H, hd]` 零拷贝复用 `VEC_RMSNORM`；`Conv1d` 通过 `im2col + MAT_GEMM` 复用 64×64 脉动阵列）。

### 4. 算子融合边界被新拓扑打断（Mid-End 层）
- **典型案例**：
  - `Qwen3` 在 `k_proj` 和 `RoPE` 之间插入 `K-Norm`，手写融合脚本会崩溃；而基于 SSA Def-Use 的 `RewriteDriver` 自动匹配 `k_norm -> rope -> paged_kv_append` 并仅在 `len(users) == 1`（Decode）时融合，Prefill 自动跳过。
  - `Granite` 的 `scaled_add` 取代普通 `add`，导致原有 `Add + RMSNorm` 模式不再命中。
- **工程对策**：**前端永远只发射 100% 未融合的标准原语**，所有融合由中端 `RewriteDriver` 自动发现并安全退化。

### 5. Tokenizer 与前后处理协议差异（Serving Runtime 层）
- **典型案例**：
  - `Qwen3` 的 `<think>`（151667）和 `</think>`（151668）在 `tokenizer.json` 中标为 `"special": false`，若只对 `special=true` 做正则切分会被错误 BPE 拆碎。
  - `Granite` 用 `<|start_of_role|>` 角色标签且 `eos_token_id=0`；`Qwen` 用 `<|im_start|>` + 多 EOS；`Whisper` 需要 `forced_decoder_ids` 与 Log-Mel 频谱；`ViT` 需要 Patchify + CLS 分类。
- **工程对策**：Tokenizer 严格区分 `added_tokens`（全部原子切分）与 `special_tokens`（仅解码过滤）；EOS 统一合并 `config["eos_token_id"]`（兼容 int/list）与词表常见结束符。

### 6. 执行范式切换（Runtime Orchestrator 层）
- **三种基本执行骨架**：
  1. **Causal Decoder-Only**（Qwen/Llama/Granite）：`Prefill(S)` + `Decode(1)` 共享统一 HBM Paged KV-Cache（零拷贝）。
  2. **Bidirectional Encoder-Only**（ViT/BERT）：无 KV-Cache、双向 `attention(causal=False)`、单次前向。
  3. **Encoder-Decoder**（Whisper/T5）：Encoder 单次执行并缓存每层 Cross-Attention `K_enc/V_enc` 到 HBM → Decoder 自回归阶段同时读 Self Paged KV-Cache 与静态 Cross KV-Cache。

---

## 三、Aether-NPU ISA V1.1 算子覆盖矩阵与多核并行策略

| 引擎 | ISA 指令 | 对应 IR 算子 | 单核 SRAM 融合 | 多核 SPMD 并行策略 | 覆盖模型族 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Matrix** | `MAT_GEMM (0x20)` | `matmul`, `fused_matmul_add`, `quant_matmul`, `conv1d(im2col)` | 3-Stage Ping-Pong + SRAM 驻留 | `N` 维输出通道并行（对齐 `64`/`group_size`） | 全模型 |
| **Matrix** | `MAT_MOE_SWIGLU (0x21)` | `moe_swiglu` | 稀疏活跃专家按需加载 | Prefill 按 Token 行并行；**Decode 按 Top-K 专家并行** | Granite-MoE / Mixtral |
| **Vector** | `VEC_RMSNORM (0x30)` | `rmsnorm`（含 Per-Head `head_dim`）, `fused_add_rmsnorm` | 驻留 + 融合残差 | Row / Head 并行 | Qwen2/3 / Llama / Granite |
| **Vector** | `VEC_LAYERNORM (0x3B)` | `layernorm` | 驻留 | **Row 并行** | ViT / Whisper / BERT / GPT-2 |
| **Vector** | `VEC_ROPE (0x31)` | `rope` | 驻留 | Core 0（轻量元数据） | Qwen2/3 / Llama / Granite |
| **Vector** | `VEC_SOFTMAX (0x32)` | `softmax`, Prefill `attention` | 全片上 SRAM 驻留 | Prefill 按 Attention Head 并行 | 全模型（支持 `causal=True/False` 及 `Sq != Skv`） |
| **Vector** | `VEC_SILU_MUL (0x33)` | `silu`, `fused_silu_mul` | 驻留 | Element 并行 | Qwen2/3 / Llama |
| **Vector** | `VEC_GELU (0x3C)` | `gelu`, `fused_gelu_mul` | 驻留 | **Element 并行** | ViT / Whisper / Gemma-2/3 |
| **Vector** | `VEC_SCALE (0x3D)` | `scale`, `scaled_add` | 驻留 + 融合残差 | **Element 并行** | Granite MuP / Gemma |
| **Vector** | `VEC_ADD / MUL / CAST / DYN_QUANT` | `add`, `mul`, `cast`, 动态 INT8 量化 | 驻留 | Element 并行 | 全模型 |
| **Vector** | `VEC_EMBEDDING / PAGED_KV_APPEND / PAGED_ATTN` | `embedding`, `paged_kv_append`, `fused_rope_paged_kv_append`, `paged_attention`（支持自定义 `scale`） | 原地 HBM KV-Cache | Core 0 / Head-Aware | 全自回归模型 |

---

## 四、中长期 4 层编译器架构（对标 Modular MAX + Mojo）

```text
[Frontend]  HF ModelArchSpec / Binary .onnx / PyTorch FX
              └── 仅发射 100% 未融合标准原语图 (Zero Fused / Zero Quant / Zero HBM Addr)
       │
[Mid-End]   NpuMidendPipeline (compiler/midend/npu_graph_passes.py)
              ├── Pass 1: NpuFusionPass (SSA RewriteDriver 定点自动融合)
              ├── Pass 2: NpuQuantizationLoweringPass (统一降级 W8A8/W4A8/W4A16)
              └── Pass 3: NpuHbmMemoryPlannerPass (精确拓扑活跃度区间着色, 8x-18x 压缩)
       │
[Backend]   CloudNpuCodegen (1-Core 32MB SRAM Arena + Ping-Pong DMA)
            MultiCoreNpuCodegen (SPMD + CORE_BARRIER + 2-Card PCIe P2P Overlap)
       │
[Runtime]   Aether-NPU V1.1 256-bit 二进制微码 -> C99 OpenMP 周期级模拟器 / 真实 NPU 驱动
```

---

## 五、新模型标准 Bring-Up 5 步检查清单（Checklist）

1. **Schema 探测**：打印 `config.json` 全部字段与 `model.safetensors` 第 0 层所有张量名/dtype/shape，重点核查 `head_dim`、`quantization_config`、缩放系数（`*_multiplier`/`*_scaling`）、偏置存在性与 `tie_word_embeddings`。
2. **Tokenizer 冒烟**：核对 `added_tokens`（尤其 `special=false` 标签如 `<think>`）、`eos_token_id`（int 或 list）及官方 `chat_template` 编码后的精确 Token ID 序列。
3. **单算子 FP64 Golden 对齐**：若引入新原语，先用 1 个节点在 `FP32` 下与纯 Python FP64 参考比对 `max_abs_err < 1e-4`。
4. **合成迷你模型 1-Core vs 4-Core 逐 Bit 一致性**：用 2 层随机权重跑 `FP32`/`BF16` 验证 `1-Core == 4-Core`（排干多核切分与 barrier bug）。
5. **真实权重端到端与 Roofline 体检**：先跑 `BF16/FP32` 确认语言/分类逻辑正确，再开 `W8A8/W4A8` 与多核并检查 MAC 利用率、Load Balance 与 `CORE_BARRIER` 数量。
