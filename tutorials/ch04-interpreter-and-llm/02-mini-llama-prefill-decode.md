# 4.2 节：Mini-Llama（RMSNorm + RoPE + GQA + KV Cache + SwiGLU）Prefill & Decode 端到端实战

## 1. 这节课做什么

把前 4 章的全部模块串成一个真实的 **LLM 端到端编译与自回归推理闭环**：
- 用 `aether.nn` 构建 2 层标准 Llama/Qwen 架构（`Embedding → N × (RMSNorm + GQA Attention + RoPE + KV Cache Buffer 原地更新 + SwiGLU FFN) → Final RMSNorm → LM Head`）；
- **只编译一次**（输入符号签名 `[batch, seq_len]`），产出一份标准 Layer 1 `aether` IR；
- 同一份编译图先跑 **Prefill（`seq_len = 4, start_pos = 0`）**，再连续跑 **4 步 Decode（`seq_len = 1, start_pos = 4..7`）**，每一步都与独立 Golden 实现做数值对拍（要求 `Cosine Sim > 0.999999` 且 `Max Abs Diff < 1e-6`）。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `tutorials/ch04-interpreter-and-llm/run_mini_llama.py` | 完整可运行的 Mini-Llama 模型定义、符号编译、Prefill+Decode 推理与 Golden 对拍脚本。 |
| `tests/python/test_frontend_end_to_end.py` | 将 `run_mini_llama_demo()` 直接接入 `pytest` 自动化门禁。 |

## 3. 分函数深度精讲（`run_mini_llama.py`）

### 3.1 `_apply_rope_and_gqa_impl(...)` 与 `ref_rope_and_gqa_custom(...)`
- **为什么用 `aether.custom` 承载 RoPE + KV Cache 更新 + GQA Attention？**
  - 在商业 LLM 编译器中，Attention + RoPE + KV Cache 是芯片后端最核心的融合手写大算子（如 FlashAttention / PagedAttention）。在芯片架构未定型前，将其建模为带 `has_side_effect=True` 的 `aether.custom "aether.rope_and_gqa_attention"`，既能保证前端 IR 干净简洁且有 `!aether.chain` 保护 KV Cache 写顺序，又能通过 `@register_custom_ref` 在解释器上完成 100% 精确的数学验证！
- **内部 2 步计算**：
  1. 对 `Q`、`K` 按 `t_idx = pos + s` 应用旋转位置编码（RoPE），并将旋转后的 `K` 与 `V` **原地写入 `k_cache`、`v_cache` Buffer 的 `[b, t_idx, :, :]` 槽位**；
  2. 读取 `[0 : pos + s]` 全部历史 KV，按 `kh = h // (num_heads // num_kv_heads)` 执行 Causal GQA Scaled Dot-Product Attention。

### 3.2 `LlamaDecoderBlock.forward(x, k_cache, v_cache, start_pos)`
- 完整演示了 Modular 风格构图的优雅性：
  - `self.in_norm(x)` → `aether.rms_norm`；
  - `self.q_proj(h)` → `aether.constant.external` + `aether_r.matmul`（自动降级为批量广播 + 严格 `aether.matmul`）；
  - `ops.custom("aether.rope_and_gqa_attention", ..., has_side_effect=True)` → `Graph` 自动串联 `%ch_i → %ch_{i+1}`；
  - `ops.silu(self.gate_proj(h2)) * self.up_proj(h2)` → 严格同形状 SwiGLU 门控乘法。

### 3.3 `MiniLlamaForCausalLM.forward(input_ids, start_pos, *kv_caches)`
- 串联 `Embedding`、所有 `LlamaDecoderBlock`、`final_norm` 与 `lm_head`，一次 `model.compile(input_ids_ty, start_pos_ty, *kv_tys)` 即可生成完整符号图。

### 3.4 `run_mini_llama_demo()`（完整 4 步执行闭环）
1. **符号编译**：仅调用一次 `model.compile(...)`，绑定符号 `["batch", "seq_len"]`；
2. **虚拟芯片 Roofline 评估**：调用 `analyze_roofline(compiled.ir, {"batch": 1, "seq_len": 4})` 打印总 FLOPs、权重字节数及 `.aetherbc` 内容指纹；
3. **Prefill 验证**：喂入长度 4 的 prompt，调用 `PrecisionDebugger.compare(logits_prefill, golden_prefill)`；
4. **4 步 Decode 复用同一张图**：每步把 `seq_len` 变为 `1`、`start_pos` 递增 `4, 5, 6, 7`，复用并原地更新同一组 `kv_aether` Buffer，每步断言 `Cosine Sim > 0.999999` 且 `Max Abs Diff < 1e-6`。

## 4. 立即运行验证（零外部依赖，开箱即跑）

```bash
PYTHONPATH=python python3 tutorials/ch04-interpreter-and-llm/run_mini_llama.py
PYTHONPATH=python pytest -v tests/python/test_frontend_end_to_end.py
```
