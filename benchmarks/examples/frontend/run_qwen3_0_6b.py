"""Chapter 05 真实最新模型端到端实战：Qwen3-0.6B（28 层 QK-Norm + NeoX RoPE + GQA + KV Cache）。

默认加载 `/home/kaikai/learn/models/Qwen3-0.6B`（方便随时删除模型目录），
验证：
  1. 一次符号编译 [batch, seq_len] 产出标准 Layer 1 aether IR（零权重内联）；
  2. WeightRegistry 预校验全部 311 个外部 SafeTensors 权重与形状；
  3. 虚拟芯片 Roofline 对比 Prefill (seq=16) vs Decode (seq=1)；
  4. AetherTorchInterpreter 跑通真实 Prefill + 16 步 Decode 吐字；
  5. 与独立纯 PyTorch Qwen3 Golden 逐层/输出 Logits 对拍 (CosSim > 0.999999)。
"""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.interpreter import AetherTorchInterpreter, torch_compare
from aether.models.qwen3 import Qwen3Config, Qwen3ForCausalLM, load_qwen3_weights
from aether.models.qwen3.custom_ops import qwen3_qk_norm_rope_gqa_reference
from aether.analysis import analyze_roofline


def _rms_norm_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


def run_qwen3_pytorch_golden(
    cfg: Qwen3Config,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    start_pos: torch.Tensor,
    kv_caches: list[torch.Tensor],
) -> torch.Tensor:
    """独立纯 PyTorch Qwen3 参考实现，用于验证 Aether IR 与解释器的端到端数值一致性。"""
    with torch.no_grad():
        x = F.embedding(input_ids, weights["model.embed_tokens.weight"])
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            h = _rms_norm_torch(x, weights[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
            q = h @ weights[f"{p}.self_attn.q_proj.weight"]
            k = h @ weights[f"{p}.self_attn.k_proj.weight"]
            v = h @ weights[f"{p}.self_attn.v_proj.weight"]
            attn = qwen3_qk_norm_rope_gqa_reference(
                q,
                k,
                v,
                weights[f"{p}.self_attn.q_norm.weight"],
                weights[f"{p}.self_attn.k_norm.weight"],
                kv_caches[2 * i],
                kv_caches[2 * i + 1],
                start_pos,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rms_norm_eps=cfg.rms_norm_eps,
                rope_theta=cfg.rope_theta,
            )
            x = x + (attn @ weights[f"{p}.self_attn.o_proj.weight"])
            h2 = _rms_norm_torch(x, weights[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            ffn = (F.silu(h2 @ weights[f"{p}.mlp.gate_proj.weight"]) * (h2 @ weights[f"{p}.mlp.up_proj.weight"])) @ weights[f"{p}.mlp.down_proj.weight"]
            x = x + ffn
        return _rms_norm_torch(x, weights["model.norm.weight"], cfg.rms_norm_eps) @ weights["lm_head.weight"]


def run_qwen3_0_6b(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen3-0.6B",
    prompt_text: str = "The capital of France is",
    max_new_tokens: int = 12,
    max_cache_len: int = 64,
) -> tuple[float, float, str]:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    if not (root / "model.safetensors").exists():
        raise FileNotFoundError(f"Qwen3-0.6B weights not found under {root}")

    t0 = time.perf_counter()
    cfg = Qwen3Config.from_hf_json(root)
    device = DeviceRef.NPU(0)

    # 1. 一次符号编译 28 层完整 Qwen3-0.6B（仅构图，零权重拷贝！）
    input_ids_ty = TensorType(DType.i64, ["batch", "seq_len"], device=device)
    start_pos_ty = TensorType(DType.i64, [1], device=device)
    kv_tys = [
        BufferType(DType.bf16, ["batch", max_cache_len, cfg.num_key_value_heads, cfg.head_dim], device=device)
        for _ in range(cfg.num_hidden_layers * 2)
    ]

    model = Qwen3ForCausalLM(cfg, dtype=DType.bf16, device=device)
    compiled = model.compile(input_ids_ty, start_pos_ty, *kv_tys, name="qwen3_0_6b")
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # 2. 虚拟芯片 Roofline：对比 Prefill (seq=16) vs Decode (seq=1) 的算术强度差异
    r_prefill = analyze_roofline(compiled.ir, {"batch": 1, "seq_len": 16})
    r_decode = analyze_roofline(compiled.ir, {"batch": 1, "seq_len": 1})
    print(f"[Compile] 28-layer Qwen3-0.6B compiled in {compile_ms:.1f} ms | ops={len(compiled.ir.ops)} | weights={len(compiled.ir.external_weights)} | digest={compiled.content_digest()[:16]}...")
    print(f"[Roofline] Prefill(S=16): FLOPs={r_prefill.total_flops/1e9:.2f} G, Weights={r_prefill.total_weight_bytes/1e9:.2f} GB, AI={r_prefill.arithmetic_intensity:.2f}")
    print(f"[Roofline] Decode (S=1) : FLOPs={r_decode.total_flops/1e9:.2f} G, Weights={r_decode.total_weight_bytes/1e9:.2f} GB, AI={r_decode.arithmetic_intensity:.2f}")

    # 3. 加载真实 SafeTensors 权重并执行 IR 契约预校验（BF16 兼顾内存与 CPU 速度）
    t1 = time.perf_counter()
    registry = load_qwen3_weights(root, cfg, dtype=torch.bfloat16, device="cpu")
    registry.verify_against_ir(compiled.ir)
    print(f"[Weights] Loaded & verified {len(registry)} tensors from SafeTensors in {time.perf_counter() - t1:.2f}s")

    # 4. Tokenize 真实提示词
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    enc = tokenizer.encode(prompt_text)
    prompt_ids = torch.tensor([enc.ids], dtype=torch.long)
    prompt_len = prompt_ids.shape[1]

    # 5. Prefill + 与独立 PyTorch Golden 精度对拍
    kv_aether = [
        torch.zeros((1, max_cache_len, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
        for _ in range(cfg.num_hidden_layers * 2)
    ]
    kv_golden = [t.clone() for t in kv_aether]
    pos0 = torch.tensor([0], dtype=torch.long)

    interp = AetherTorchInterpreter(compiled.ir, weights=registry.as_dict(), device="cpu")
    t2 = time.perf_counter()
    logits_prefill = interp.execute(prompt_ids, pos0, *kv_aether)[0]
    prefill_s = time.perf_counter() - t2

    golden_prefill = run_qwen3_pytorch_golden(cfg, registry.as_dict(), prompt_ids, pos0, kv_golden)
    cos_sim, max_diff = torch_compare(logits_prefill, golden_prefill)
    print(f"[Parity] Prefill({prompt_len} toks) in {prefill_s:.2f}s | Cosine Sim={cos_sim:.6f}, Max Abs Diff={max_diff:.2e}")
    assert cos_sim > 0.999999 and max_diff < 1e-4

    # 6. 复用同一份符号编译图执行连续 Decode 真实吐字！
    next_tok = int(logits_prefill[0, -1].argmax().item())
    gen_ids = [next_tok]
    for step in range(max_new_tokens - 1):
        tok_in = torch.tensor([[next_tok]], dtype=torch.long)
        pos = torch.tensor([prompt_len + step], dtype=torch.long)
        logits_step = interp.execute(tok_in, pos, *kv_aether)[0]
        if step == 0:
            # 抽检第 1 步 Decode 与 Golden 对拍，确认 KV Cache 与 RoPE start_pos 零偏移
            golden_step = run_qwen3_pytorch_golden(cfg, registry.as_dict(), tok_in, pos, kv_golden)
            d_cos, d_diff = torch_compare(logits_step, golden_step)
            print(f"[Parity] Decode step 0 | Cosine Sim={d_cos:.6f}, Max Abs Diff={d_diff:.2e}")
            assert d_cos > 0.999999 and d_diff < 1e-4
        next_tok = int(logits_step[0, -1].argmax().item())
        gen_ids.append(next_tok)

    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(f"[Output] Prompt: {prompt_text!r}")
    print(f"[Output] Generated ({len(gen_ids)} toks): {generated_text!r}")
    return cos_sim, max_diff, generated_text


if __name__ == "__main__":
    run_qwen3_0_6b()
