# Chapter 18：商业级 LLM 服务 IR 契约（Paged KV-Cache / 连续批处理 / 多租户 LoRA / 50-Op `torch.export` & 42-Op ONNX）

> 本章对应方向 A（**前端商业化服务能力深化**）在 `dev/frontend` 上的完整实现，将现代在线推理引擎（vLLM / SGLang / Modular MAX）最核心的 4 项生产能力沉淀为 Aether 一等 Layer-1 IR 契约，并全部通过 **C++ MLIR-19 `28/28` CTest（含 Clang-19 ASan+UBSan）** 与双解释器端到端对拍验证。

---

## 1. 为什么固定稠密 KV Cache 无法支撑商业在线服务？

在原型阶段，我们用 `BufferType([B, max_seq, n_kv, head_dim])` 表达 KV Cache；但在线服务（Serving）面临 3 大痛点：
1. **显存碎片高达 60–80%**：为每条请求预留 `max_seq` 连续显存导致极大浪费，必须引入 **Paged KV-Cache**（按固定 `block_size` 分配物理页池 `[num_blocks, block_size, n_kv, head_dim]`）。
2. **混合 Prefill + Decode 连续批处理（Continuous Batching）与投机解码（Speculative Decoding）**：同一批次中，请求 0 可能在做 512-token Prefill，请求 1 在做 1-token Decode，请求 2 在做 4-token 投机草稿验证（验证失败后需立即回滚多余 KV 页）。必须采用 **Ragged 无填充打包布局 `[num_tokens, ...]` + CSR `cu_seqlens_q[num_seqs + 1]`**！
3. **多租户动态 LoRA（Punica / S-LoRA）**：同一批次内的不同请求可能挂载不同业务微调适配器，需要零 `custom op` 的原生批量路由乘法表达。

---

## 2. 第一步：一等副作用分页原语 `aether.paged_kv_write` 与 `aether.paged_attention`

### 2.1 TableGen 定义与 `!aether.chain` 严格偏序（`AetherOps.td`）

为什么两个算子都携带显式 `!aether.chain` 令牌？
因为 `paged_kv_write` 原地修改 `k_cache` / `v_cache` Buffer，而 `paged_attention` 紧接着读取同一块 Buffer；借助 SSA 显式 `in_chain -> out_chain` 串联，任何图优化 Pass 都**不可能**把读操作重排到写操作之前：

```tablegen
def Aether_PagedKVWriteOp : Aether_Op<"paged_kv_write"> {
  let summary = "Scatter ragged K/V tokens [num_tokens, n_kv, hd] into paged KV block pool via slot_mapping";
  let arguments = (ins
    Aether_TensorType:$key,
    Aether_TensorType:$value,
    Aether_BufferType:$k_cache,
    Aether_BufferType:$v_cache,
    Aether_TensorType:$slot_mapping,
    Aether_ChainType:$in_chain
  );
  let results = (outs Aether_ChainType:$out_chain);
  let hasVerifier = 1;
}

def Aether_PagedAttentionOp : Aether_Op<"paged_attention"> {
  let summary = "Continuous-batching ragged Prefill+Decode Paged Attention over mutable KV block pool";
  let arguments = (ins
    Aether_TensorType:$query,
    Aether_BufferType:$k_cache,
    Aether_BufferType:$v_cache,
    Aether_TensorType:$block_tables,
    Aether_TensorType:$context_lens,
    Aether_TensorType:$cu_seqlens_q,
    Aether_ChainType:$in_chain,
    F32Attr:$scale,
    BoolAttr:$causal
  );
  let results = (outs Aether_TensorType:$result, Aether_ChainType:$out_chain);
  let hasVerifier = 1;
}
```

### 2.2 C++ 静态契约校验（`AetherDialect.cpp`）

- `PagedKVWriteOp::verify()` 强制检查：`key/value` 为 Rank-3、`k_cache/v_cache` 为同构 Rank-4 Buffer、`slot_mapping` 为 `i32`/`i64` 且长度与 `num_tokens` 符号一致、同设备、`[n_kv, head_dim]` 精确对齐。
- `PagedAttentionOp::verify()` 额外强制检查：**`num_heads % num_kv_heads == 0`**（GQA 整除不变量，负向测试见 `tests/mlir/verify_invalid_paged_attention.mlir`）以及静态 `len(cu_seqlens_q) == num_seqs + 1`。

---

## 3. 第二步：连续批调度、投机回滚与多租户 LoRA 模块（`python/aether/nn/serving.py`）

### 3.1 `PagedKVCacheBlockManager` 与投机回滚（Speculative Rollback）

```python
mgr = PagedKVCacheBlockManager(num_blocks=16, block_size=4)
# Step 1: Seq 0 Prefill (5 tokens -> 分配 2 个物理页)
m1 = mgr.build_batch_metadata([(0, 5)], max_blocks_per_seq=4)
# Step 2: 混合连续批 — Seq 0 投机验证 2 个草稿 token + Seq 1 新请求 6-token Prefill 同批执行！
m2 = mgr.build_batch_metadata([(0, 2), (1, 6)], max_blocks_per_seq=4)
# Step 3: 草稿第 2 个 token 被拒绝 -> 零拷贝回滚 ctx_len 7 -> 6 并自动回收多余物理页！
mgr.rollback(seq_id=0, new_context_len=6)
```

### 3.2 `MultiTenantLoRALinear`：零自定义算子的多租户动态 LoRA

借助 Ch16 引入的一等 `aether.grouped_matmul`，多租户 LoRA 的低秩旁路无需任何 `aether.custom`：

$$Y = X W_{\text{base}} + \frac{\alpha}{r} \cdot \text{grouped\_matmul}\big(\text{grouped\_matmul}(X, A, \text{offsets}), B, \text{offsets}\big)$$

- `A: [num_adapters, in_features, rank]`、`B: [num_adapters, rank, out_features]`
- 同一连续批次内不同租户的请求通过 `adapter_offsets[num_adapters + 1]` 自动路由到各自适配器，空闲适配器零算力开销，且天然兼容 L3 优化与 `AetherToLinalg` 中后端降级！

---


### 3.3 真实 28 层 `PagedQwen3ForCausalLM` 连续批与投机回滚（`run_qwen3_28l_paged_serving.py`）

为了将生产级 Serving 原语完整闭环到真实商业大模型，我们在 `python/aether/models/qwen3/paged_model.py` 中实现了 **`PagedQwen3ForCausalLM`**，并升级 `PagedGQAAttention` 支持：
1. **Ragged `positions[num_tokens]` NeoX RoPE**：混合连续批次中，Seq 0 的 Decode Token（如 `pos=5`）与 Seq 1 的 Prefill Token（如 `pos=0..4`）打平在同一个 `num_tokens` 维度，必须按 `positions[t]` 独立施加 NeoX 旋转位置编码；
2. **可选 QK-Norm（一等 `aether.rms_norm`）**：直接对齐 Qwen3 的 `q_norm` / `k_norm`，实现与稠密单请求参考图逐位对齐。

在真实 28 层权重 **`Qwen3-0.6B`** 上执行混合 **Prefill + 投机草稿验证 + 零拷贝 Rollback + 并发 Decode**（`run_qwen3_28l_paged_serving.py`）的实测指标：

| 指标 / 验证项 | 实测结果 |
| :--- | :--- |
| 整图编译（28 层，`native_direct=True`） | **958 ops**，56 个 Paged KV Buffer，`.aetherbc = 32.2 KB`，耗时 **~91 ms** |
| `aether-analyze` 离线评估 | Paged KV Pool = **28.00 MB**，Attn = **0.073 GFLOPs**，L3 `weight_plan = 56` 项 |
| Prompt A（连续批 + 投机回滚 vs 独立稠密 Golden） | **`CosSim = 1.000000`**，`MaxDiff = 3.05e-05`，生成文本 100% 一致（`' Paris. The capital of Italy'`） |
| Prompt B（混合批 Prefill + 并发 Decode vs 独立稠密 Golden） | **`CosSim = 1.000000`**，`MaxDiff = 2.96e-05`，生成文本 100% 一致（`' used to optimize code in a'`） |

## 4. 第三步：工业黑盒导入器扩容（50-Op `torch.export` & 42-Op ONNX）

1. **`torch.export`（40 → 50 ATen 算子）**：
   - 新增 `aten.rms_norm.default`、`aten.rsqrt.default`、`aten.pow.Tensor_Scalar`（支持 `x^2` / `x^0.5` / `x^-0.5`）、`aten.expand.default`、`aten.broadcast_to.default`、`aten.split.Tensor`、`aten.chunk.default`、`aten.clone/contiguous/alias`。
   - 修复实测踩坑：PyTorch 导出的 `x + 1e-6` 会落为 `aten.add.Tensor(x, 1e-6)`（Python float 字面量），且 `str(operator.getitem)` 为 `'<built-in function getitem>'`。修复后，标准 HuggingFace `RMSNorm (pow(2)+mean+rsqrt) + Fused SwiGLU (chunk(2))` 可 **零 Fallback 100% 原生导入 Aether IR**（`CosSim = 1.000000`）！
2. **`ONNX`（36 → 42 算子）**：
   - 新增 `SimplifiedLayerNormalization` / `RMSNormalization`、`QuickGelu`、`Reciprocal`、`Expand`、`CastLike`。
3. **`aether-analyze` 升级**：精确统计 `aether.paged_kv_write` 写入带宽与 `aether.paged_attention` 的注意力 FLOPs（$4 \cdot N_{\text{tok}} \cdot L_{\text{ctx}} \cdot H_q \cdot D$）及 KV 读取流量。

---

## 5. 验证命令

```bash
# 1. C++ MLIR-19 28/28 CTest（含 Paged KV 正/负向 FileCheck）
ctest --test-dir build --output-on-failure

# 2. Paged KV 连续批 + 投机回滚 + Multi-LoRA + 50-Op torch.export + 42-Op ONNX 测试
.venv/bin/python -B -m pytest tests/python/test_serving_paged_kv_lora_and_importers.py -v

# 3. 真实 28 层 Qwen3-0.6B PagedAttention 连续批 + 投机回滚端到端验证（需本地 Qwen3-0.6B 权重与 torch）
PYTHONPATH=python:build/bindings python3 -B tutorials/ch18-production-serving-paged-kv-lora-and-importers/run_qwen3_28l_paged_serving.py
```
