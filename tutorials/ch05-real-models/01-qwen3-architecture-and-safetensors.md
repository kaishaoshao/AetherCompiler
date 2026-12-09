# 5.1 节：对接最新真实模型 Qwen3-0.6B（QK-Norm + NeoX RoPE + SafeTensors 零拷贝加载完整代码与难点拆解）

## 1. 这节课做什么

参考 Modular MAX 的 `pipelines/architectures/qwen3/` 模块化设计，在不改动任何 Layer 0/1/2 核心方言代码的前提下，把 **Qwen3（2025/2026 最新稠密旗舰架构）** 完整接入 Aether Frontend，并用真实下载的 **`Qwen/Qwen3-0.6B`（28 层、~6 亿参数、BF16 SafeTensors）** 跑通：
- 一次性符号编译 `[batch, seq_len]` 产出标准 Layer 1 `aether` IR；
- `WeightRegistry` 预校验全部 311 个外部权重（含 `tie_word_embeddings` 词表权重共享与 Linear 转置）；
- `AetherTorchInterpreter` 跑通真实 Prefill + 连续 Decode 吐字，并与独立 PyTorch Golden 对拍验证 `CosSim > 0.999999`。

```text
/home/kaikai/learn/models/Qwen3-0.6B/
  ├── config.json         ──▶ Qwen3Config.from_hf_json()
  ├── model.safetensors   ──▶ load_qwen3_weights() -> WeightRegistry (verify_against_ir)
  └── tokenizer.json      ──▶ Tokenizer.from_file()
                                │
                                ▼
  Qwen3ForCausalLM.compile([batch, seq_len]) ──▶ 28 层标准 Layer 1 aether IR (零权重内联)
                                │
                                ▼
  AetherTorchInterpreter (BF16 CPU/GPU) ──▶ Prefill + Decode 真实生成 + Golden 对拍
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `python/aether/weights/safetensors_loader.py` | 支持单文件/分片 SafeTensors 加载、自动 `[out, in]→[in, out]` 转置、别名共享与 IR 契约预校验。 |
| `python/aether/interpreter/torch_backend.py` | 保持严格 Layer 1 无广播契约的高性能 PyTorch 解释器 `AetherTorchInterpreter`。 |
| `python/aether/models/qwen3/custom_ops.py` | 实现 Qwen3 标志性的 **Per-Head QK-Norm + NeoX Half-Split RoPE + KV Cache + Causal GQA**。 |
| `python/aether/models/qwen3/model.py` | 28 层 `Qwen3DecoderLayer` 与 `Qwen3ForCausalLM`。 |
| `tutorials/ch05-real-models/run_qwen3_0_6b.py` | 一键跑通真实 `Qwen3-0.6B` 编译、Roofline、推理吐字与 Golden 对拍。 |

### A. Qwen3 核心差异点：Per-Head QK-Norm + NeoX Half-Split RoPE（`python/aether/models/qwen3/custom_ops.py`）

```python
def _rms_norm_head(x, weight, eps: float):
    # 【数值稳定坑点】BF16 下必须先提升到 float32 计算平方均值与 rsqrt，再 cast 回原精度乘 weight！
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * weight


def _rotate_half(x):
    # 【极易踩坑点】HuggingFace Llama/Qwen2/Qwen3 均采用 NeoX 风格“前半/后半劈分”旋转，
    # 即 (-x[D/2:], x[:D/2])，而不是交错偶奇对 (x[0::2], x[1::2])！
    # 如果 RoPE 配对方式写反，Prefill 精度瞬间崩盘且生成全是乱码！
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qwen3_qk_norm_rope_gqa_reference(
    q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, start_pos,
    *, num_heads, num_kv_heads, head_dim, rms_norm_eps, rope_theta,
):
    bsz, seq_len, _ = q.shape
    pos = int(start_pos.item())

    # 1. 拆分多头：注意 Qwen3-0.6B 中 hidden_size=1024，但 num_heads*head_dim = 16*128 = 2048！
    #    绝不能假设 head_dim == hidden_size // num_heads，必须从 config.json 显式读取 head_dim！
    q = q.view(bsz, seq_len, num_heads, head_dim)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim)

    # 2. Qwen3 相比 Qwen2/Llama3 的最大架构升级：在 RoPE 之前对每个 Head 独立做 QK-Norm！
    q = _rms_norm_head(q, q_norm_w, rms_norm_eps)
    k = _rms_norm_head(k, k_norm_w, rms_norm_eps)

    # 3. NeoX RoPE (Qwen3 rope_theta 默认高达 1,000,000，支持 40K 长上下文)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim))
    positions = torch.arange(pos, pos + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)          # [S, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)           # [S, D]
    cos = emb.cos()[None, :, None, :].to(q.dtype)
    sin = emb.sin()[None, :, None, :].to(q.dtype)

    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)

    # 4. 原地写入 KV Cache Buffer（受 !aether.chain 保护）
    k_cache[:, pos : pos + seq_len, :, :] = k
    v_cache[:, pos : pos + seq_len, :, :] = v

    # 5. Causal GQA Attention（统一支持 Prefill、Chunked Prefill 与单步 Decode）
    total_len = pos + seq_len
    k_full = k_cache[:, :total_len, :, :].repeat_interleave(num_heads // num_kv_heads, dim=2)
    v_full = v_cache[:, :total_len, :, :].repeat_interleave(num_heads // num_kv_heads, dim=2)

    q_t, k_t, v_t = q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2)
    if seq_len > 1:
        q_pos = torch.arange(pos, pos + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(0, total_len, device=q.device)[None, :]
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=(k_pos <= q_pos))
    else:
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)

    return attn.transpose(1, 2).contiguous().view(bsz, seq_len, num_heads * head_dim)
```

### B. SafeTensors 零拷贝加载与共享词表权重（`python/aether/models/qwen3/weight_adapter.py`）

```python
def _is_linear_weight(name: str) -> bool:
    # Embedding 表保持 [vocab, hidden] 原样；其余 2D 线性权重由 HF [out, in] 转置为 [in, out]。
    return name.endswith(".weight") and name != "model.embed_tokens.weight"

def load_qwen3_weights(model_dir, cfg: Qwen3Config, *, dtype=None, device="cpu") -> WeightRegistry:
    # 【高频坑点】Qwen3-0.6B 的 tie_word_embeddings=True，磁盘 model.safetensors 里
    # 根本没有 "lm_head.weight" 这个 key！必须通过 aliases 指向 "model.embed_tokens.weight"
    # 并触发 2D 转置 [vocab, hidden] -> [hidden, vocab]，否则运行前校验会立刻报缺失权重。
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if cfg.tie_word_embeddings else None
    return WeightRegistry.from_safetensors_dir(
        model_dir, dtype=dtype, device=device,
        transpose_2d_pred=_is_linear_weight, aliases=aliases,
    )
```

---

## 3. 难点与工程注意事项（真实大模型必踩的 4 个坑）

1. **`head_dim` 不等于 `hidden_size // num_attention_heads`！**
   - 在 `Qwen3-0.6B` 中，`hidden_size = 1024`，`num_attention_heads = 16`，但 `head_dim = 128`（所以 `q_proj` 输出维是 `2048`，是 `hidden_size` 的 2 倍，`o_proj` 再从 `2048` 投影回 `1024`！）。如果在 `Qwen3DecoderLayer` 中误写 `out_types=[x.type]`（`1024`）而非 `num_heads * head_dim`（`2048`），构图期就会立刻因为 `o_proj` 缩并维不匹配报错。
2. **NeoX RoPE（半劈）与 Llama 原始论文 RoPE（偶奇交错）的差异**：
   - HuggingFace `transformers` 的 Llama2/3、Qwen2/3 全部使用 NeoX 半劈公式 `_rotate_half`。千万不要混用两种 RoPE 公式。
3. **`tie_word_embeddings = True` 导致的 SafeTensors 缺键**：
   - 0.6B/1.7B 等小尺寸开源权重为省显存普遍开启权重绑定，磁盘里只存一份 `model.embed_tokens.weight`。`WeightRegistry.verify_against_ir(compiled.ir)` 能在启动推理前毫秒级捕获所有缺键或转置方向错误。
4. **15 万大词表 Logits 对拍的经典坑：`float32` Cosine Similarity 规约舍入误差！**
   - 真实 `Qwen3-0.6B` 词表高达 `151,936`，5 个 token 的输出向量长 `759,680`。即使两个张量逐元素完全位相等（`Max Abs Diff = 0.00e+00`），如果用 `float32` 算 `F.cosine_similarity`，平方和规约舍入会让余弦值掉到 `0.999938`！因此 `torch_compare()` 必须显式提升到 **`.double()`（`float64`）** 再算点积与范数。
5. **Prefill vs Decode 的虚拟芯片 Roofline 启示**：
   - 运行 `run_qwen3_0_6b.py` 实测可见：同一份 28 层 Qwen3-0.6B 图，`Prefill(S=16)` 的算术强度 `AI = 12.69`，而 `Decode(S=1)` 骤降 16 倍到 `AI = 0.79`——前者偏算力、后者严重受显存带宽限制，直接指导未来 NPU 中后端分别做大 Tile 与低比特权重压缩。

---

## 4. 验证步骤（本机已验证通过）

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 tutorials/ch05-real-models/run_qwen3_0_6b.py
```

实测输出：

```text
[Compile] 28-layer Qwen3-0.6B compiled in 104.5 ms | ops=903 | weights=311 | digest=7023f6b971ee2021...
[Roofline] Prefill(S=16): FLOPs=19.07 G, Weights=1.50 GB, AI=12.69
[Roofline] Decode (S=1) : FLOPs=1.19 G, Weights=1.50 GB, AI=0.79
[Weights] Loaded & verified 311 tensors from SafeTensors in 1.45s
[Parity] Prefill(5 toks) in 1.86s | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Parity] Decode step 0 | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Output] Prompt: 'The capital of France is'
[Output] Generated (12 toks): ' Paris. The capital of France is also the capital of the'
```
