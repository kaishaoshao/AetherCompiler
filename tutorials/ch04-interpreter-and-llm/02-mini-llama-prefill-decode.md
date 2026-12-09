# 4.2 节：Mini-Llama（RMSNorm + RoPE + GQA + KV Cache + SwiGLU）Prefill & Decode 完整代码与难点拆解

## 1. 这节课做什么

用前 4 章搭好的全部组件，跑通一个标准 **Llama-3 / Qwen2 同构 LLM 端到端闭环**：
- **一份符号图（只编译一次）**：输入符号 `[batch, seq_len]` 同时通吃 **Prefill（`seq_len=4`）** 与 **连续 4 步 Decode（`seq_len=1`）**；
- **原地更新 KV Cache Buffer**：通过 `BufferType` + `has_side_effect=True` 自动生成 `%in_chain → %ch1 → %ch2` 严格串行副作用链；
- **每一步都与独立 Golden 精度对拍**：要求 `Cosine Sim > 0.999999`、`Max Abs Diff < 1e-6`。

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `tutorials/ch04-interpreter-and-llm/run_mini_llama.py` | 完整模型定义、Custom RoPE+GQA 参考实现、符号编译、Prefill+Decode 推理与 Golden 对拍。 |

### A. 自定义融合算子参考实现（RoPE + 原地 KV Cache 写入 + Causal GQA）

```python
def _apply_rope_and_gqa_impl(
    q: RefTensor, k: RefTensor, v: RefTensor,
    k_cache: RefTensor, v_cache: RefTensor, start_pos_t: RefTensor,
    num_heads: int, num_kv_heads: int, head_dim: int,
) -> RefTensor:
    b_size, seq_len, _ = q.shape
    # 【极易踩坑点 1】start_pos 决定当前 token 写入 KV Cache 的起始时间步与 RoPE 旋转角度！
    # Prefill 时 pos=0 (写入 [0..3])；Decode 第 1 步 pos=4 (写入 [4])，第 2 步 pos=5 (写入 [5])...
    pos = int(start_pos_t.data[0])
    group_size = num_heads // num_kv_heads  # GQA 分组比：多个 Query Head 共享 1 个 KV Head
    inv_freqs = [1.0 / (10000.0 ** (2 * i / head_dim)) for i in range(head_dim // 2)]

    q4 = q.reshape((b_size, seq_len, num_heads, head_dim))
    k4 = k.reshape((b_size, seq_len, num_kv_heads, head_dim))
    v4 = v.reshape((b_size, seq_len, num_kv_heads, head_dim))

    def rope_vec(vec: list[float], t_idx: int) -> list[float]:
        # 标准旋转位置编码：对相邻偶数/奇数通道 (x0, x1) 按角度 t_idx * inv_freq 做 2D 旋转
        out = [0.0] * head_dim
        for i in range(head_dim // 2):
            ang = t_idx * inv_freqs[i]
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = vec[2 * i], vec[2 * i + 1]
            out[2 * i] = x0 * c - x1 * s
            out[2 * i + 1] = x0 * s + x1 * c
        return out

    # Step 1: 旋转 Q 与 K，并把旋转后的 K 与原始 V 【原地写入】 k_cache / v_cache Buffer！
    q_rot = RefTensor.zeros(q4.shape)
    for b in range(b_size):
        for s in range(seq_len):
            t_idx = pos + s
            for h in range(num_heads):
                rvec = rope_vec([q4.get(b, s, h, d) for d in range(head_dim)], t_idx)
                for d in range(head_dim):
                    q_rot.set((b, s, h, d), rvec[d])
            for kh in range(num_kv_heads):
                rk = rope_vec([k4.get(b, s, kh, d) for d in range(head_dim)], t_idx)
                for d in range(head_dim):
                    k_cache.set((b, t_idx, kh, d), rk[d])
                    v_cache.set((b, t_idx, kh, d), v4.get(b, s, kh, d))

    # Step 2: Causal GQA Attention
    # 【极易踩坑点 2】注意内层循环上界是 `cur_t + 1` (= pos + s + 1)！
    # - Prefill (pos=0, s=0..3): token s 只看 [0..s]，天然实现严格下三角因果掩码；
    # - Decode  (pos=4, s=0):    当前新 token 看全部历史 [0..4] (含刚写入的第 4 位)，零分支统一公式！
    out = RefTensor.zeros((b_size, seq_len, num_heads * head_dim))
    scale = 1.0 / math.sqrt(head_dim)
    for b in range(b_size):
        for s in range(seq_len):
            cur_t = pos + s
            for h in range(num_heads):
                kh = h // group_size
                scores = [
                    sum(q_rot.get(b, s, h, d) * k_cache.get(b, kt, kh, d) for d in range(head_dim)) * scale
                    for kt in range(cur_t + 1)
                ]
                # 数值稳定 Softmax：先减去 max(scores) 防止 exp 溢出
                m = max(scores)
                exps = [math.exp(sc - m) for sc in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                for d in range(head_dim):
                    val = sum(probs[kt] * v_cache.get(b, kt, kh, d) for kt in range(cur_t + 1))
                    out.set((b, s, h * head_dim + d), val)
    return out


# 把参考实现注册到 aether.custom 符号表；注意最后一个位置参数是 in_chain，返回列表末尾返回新 chain！
@register_custom_ref("aether.rope_and_gqa_attention")
def ref_rope_and_gqa_custom(q, k, v, k_cache, v_cache, start_pos, in_chain,
                            num_heads: int, num_kv_heads: int, head_dim: int):
    out = _apply_rope_and_gqa_impl(
        q, k, v, k_cache, v_cache, start_pos, num_heads, num_kv_heads, head_dim
    )
    return [out, f"{in_chain}->rope_gqa"]
```

### B. Decoder Block 与符号编译调用：`LlamaDecoderBlock` + `run_mini_llama_demo()`

```python
class LlamaDecoderBlock(Module):
    def forward(self, x: TensorValue, k_cache: BufferValue, v_cache: BufferValue, start_pos: TensorValue):
        h = self.in_norm(x)                              # aether.rms_norm
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)  # aether_r.matmul (批量广播权重)

        # 【关键设计】将 RoPE + KV 更新 + GQA 封装为带副作用的 aether.custom：
        # 1) 芯片未定型前走上面的 Python 参考实现完成 100% 数值验证；
        # 2) 未来 NPU 定型后，后端直接把符号 "aether.rope_and_gqa_attention" 映射为手写 NPU 大算子！
        attn_out = ops.custom(
            "aether.rope_and_gqa_attention",
            values=[q, k, v, k_cache, v_cache, start_pos],
            out_types=[x.type],
            parameters={
                "num_heads": self.cfg.num_heads,
                "num_kv_heads": self.cfg.num_kv_heads,
                "head_dim": self.cfg.head_dim,
            },
            has_side_effect=True,  # 自动接入并更新隐式 !aether.chain！
        )[0]
        x = x + self.o_proj(attn_out)                    # 残差相加

        h2 = self.post_norm(x)
        # SwiGLU FFN: down(silu(gate(h2)) * up(h2))
        ffn = self.down_proj(ops.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn
```

```python
def run_mini_llama_demo():
    cfg = MiniLlamaConfig()
    device = DeviceRef.NPU(0)
    weights = init_deterministic_weights(cfg)

    # 1. 声明符号签名：batch 与 seq_len 均为命名符号，使同一份编译图通吃 Prefill 与 Decode！
    input_ids_ty = TensorType(DType.i64, ["batch", "seq_len"], device=device)
    start_pos_ty = TensorType(DType.i64, [1], device=device)
    kv_tys = [
        BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=device)
        for _ in range(cfg.num_layers * 2)
    ]

    model = MiniLlamaForCausalLM(cfg, device=device)
    compiled = model.compile(input_ids_ty, start_pos_ty, *kv_tys, name="mini_llama")

    # 2. Prefill (seq_len=4, start_pos=0)
    interp = compiled.load_interpreter(weights)
    prompt = RefTensor([1, 5, 9, 3], (1, 4))
    pos0 = RefTensor([0], (1,))
    kv_aether = [RefTensor.zeros((1, cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim)) for _ in range(cfg.num_layers * 2)]
    kv_golden = [t.clone() for t in kv_aether]  # 注意：Golden 必须用独立 clone 的 KV Cache，严禁共享同一块内存！

    logits_prefill = interp.execute(prompt, pos0, *kv_aether)[0]
    golden_prefill = run_golden_reference(cfg, weights, prompt, pos0, kv_golden)
    cos_sim, max_diff = PrecisionDebugger.compare(logits_prefill, golden_prefill)

    # 3. 复用同一份编译图执行 4 步 Decode (seq_len=1, start_pos=4..7)，每步都做 Golden 对拍！
    next_tok = argmax_last(logits_prefill)
    for step in range(4):
        tok_in = RefTensor([next_tok], (1, 1))
        pos = RefTensor([4 + step], (1,))
        logits_step = interp.execute(tok_in, pos, *kv_aether)[0]
        golden_step = run_golden_reference(cfg, weights, tok_in, pos, kv_golden)
        s_cos, s_diff = PrecisionDebugger.compare(logits_step, golden_step)
        assert s_cos > 0.999999 and s_diff < 1e-6
        next_tok = argmax_last(logits_step)
```

---

## 3. 难点与工程注意事项

1. **测试时最容易踩的坑：`kv_aether` 与 `kv_golden` 绝不能共享同一个 `RefTensor`！**
   - 因为 `aether.rope_and_gqa_attention` 是**原地修改** KV Cache Buffer 的，如果两者共用同一份内存，Prefill 写完后 Golden 再读就会发生重复覆写或读到脏数据。必须 `kv_golden = [t.clone() for t in kv_aether]` 彻底隔离。
2. **为什么一定要同时测 Prefill + 多步 Decode，不能只测 Prefill？**
   - 仅测 Prefill（`start_pos = 0`）根本发现不了 `RoPE` 角度漏加 `pos`、或者 KV Cache 写入槽位写死成 `0..S` 而非 `pos..pos+S` 的 Bug！连续跑 4 步 Decode 且每步与 Golden 对拍，能 100% 暴露状态累积偏移错误。
3. **权重维度与批量广播的隐式协同**：
   - 在 `LlamaDecoderBlock` 里，`h` 的形状是 `[batch, seq_len, 16]`（3D），而权重 `w_q` 是 `[16, 16]`（2D）。`Linear` 发射的是 `aether_r.matmul`，前端 `LegalizeMatmulPattern` 会自动插入 `aether.broadcast_to` 把 2D 权重升维对齐为 `[batch, 16, 16]` 再送入严格 `aether.matmul`——用户在模型代码里完全无感，但 Layer 1 契约 100% 干净。

---

## 4. 验证步骤（本机已验证通过）

```bash
PYTHONPATH=python python3 tutorials/ch04-interpreter-and-llm/run_mini_llama.py
# 预期输出：
# [Roofline] target=virtual_npu_v0, FLOPs=40960, WeightBytes=22848
# [Contract] digest=b1f47b14b3e579fc...
# [PASS] Prefill Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00
# [PASS] Traced Ops = 335, Generated tokens = [0, 11, 16, 2, 8]
```
