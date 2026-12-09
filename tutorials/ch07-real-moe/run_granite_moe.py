"""Chapter 07 真实 32-Expert MoE 端到端实战：ibm-granite/granite-3.1-1b-a400m-instruct。

验证 Aether 前端处理真实大规模稀疏 MoE 模型的能力：
  - 24 层 × 32 专家 Top-8 路由（1.3B 总参数 / ~400M 活跃参数，218 个真实 SafeTensors 张量）
  - 完整对齐 IBM Granite MuP 缩放超参：
      embedding_multiplier = 12.0
      attention_multiplier = 0.015625 (= 1/64, 非 1/sqrt(64)!)
      residual_multiplier  = 0.22
      logits_scaling       = 6.0
  - 单次符号编译（["batch", "seq_len"]）同时驱动 Prefill 与多步自回归 Decode
  - 真实文本续写 + 独立纯 PyTorch Golden 数值精度对拍 (Cosine Sim = 1.000000)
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
from aether.models.granite_moe import (
    GraniteMoeConfig,
    GraniteMoeForCausalLM,
    load_granite_moe_weights,
)
from aether.models.granite_moe.custom_ops import (
    granite_moe_topk_swiglu_reference,
    granite_rope_gqa_reference,
)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


def run_granite_pytorch_golden(
    cfg: GraniteMoeConfig,
    weights: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    start_pos: int,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
) -> torch.Tensor:
    """完全独立的纯 PyTorch GraniteMoeForCausalLM Golden 参考实现（不经过 Aether Graph IR）。"""
    with torch.no_grad():
        x = F.embedding(input_ids, weights["model.embed_tokens.weight"]) * cfg.embedding_multiplier
        pos_t = torch.tensor(start_pos, dtype=torch.long)

        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            h = _rms_norm(x, weights[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
            q = h @ weights[f"{p}.self_attn.q_proj.weight"]
            k = h @ weights[f"{p}.self_attn.k_proj.weight"]
            v = h @ weights[f"{p}.self_attn.v_proj.weight"]
            attn = granite_rope_gqa_reference(
                q,
                k,
                v,
                k_caches[i],
                v_caches[i],
                pos_t,
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                rope_theta=cfg.rope_theta,
                attention_multiplier=cfg.attention_multiplier,
            )
            x = x + (attn @ weights[f"{p}.self_attn.o_proj.weight"]) * cfg.residual_multiplier

            h2 = _rms_norm(x, weights[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
            router_logits = h2 @ weights[f"{p}.block_sparse_moe.router.layer.weight"]
            moe_out = granite_moe_topk_swiglu_reference(
                h2,
                router_logits,
                weights[f"{p}.block_sparse_moe.input_linear.weight"],
                weights[f"{p}.block_sparse_moe.output_linear.weight"],
                top_k=cfg.num_experts_per_tok,
            )
            x = x + moe_out * cfg.residual_multiplier

        logits = _rms_norm(x, weights["model.norm.weight"], cfg.rms_norm_eps) @ weights["lm_head.weight"]
        return logits / cfg.logits_scaling


def run_granite_moe_demo(
    model_dir: str | Path = "/home/kaikai/learn/models/granite-3.1-1b-a400m-instruct",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 8,
    max_seq_len: int = 64,
) -> tuple[str, float, float]:
    from tokenizers import Tokenizer

    root = Path(model_dir)
    cfg = GraniteMoeConfig.from_hf_json(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    dev = DeviceRef.NPU(0)

    # 1. 编译完整 24 层 32-Expert MoE 符号计算图（一次编译，同时覆盖 Prefill & Decode！）
    t0 = time.perf_counter()
    model = GraniteMoeForCausalLM(cfg, dtype=DType.f32, device=dev)
    input_specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv_ty = BufferType(
            DType.f32,
            ["batch", max_seq_len, cfg.num_key_value_heads, cfg.head_dim],
            device=dev,
        )
        input_specs.extend([kv_ty, kv_ty])

    compiled = model.compile(*input_specs, name="granite_3_1_1b_a400m_moe")
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # 统计图规模：24 层 × 32 专家全部收拢为紧凑的 3D 外部权重 + custom MoE 节点，零 IR 膨胀！
    ir = compiled.ir
    assert "aether_r." not in ir.dump_mlir()
    num_weights = sum(1 for op in ir.ops if op.name == "aether.constant.external")
    print(
        f"[Compile] Granite-3.1-1B-A400M (24 layers x 32 experts Top-8): "
        f"{len(ir.ops)} ops, {num_weights} external weights in {compile_ms:.1f} ms"
    )

    # 2. 加载真实 SafeTensors 权重并对 219 个外部权重声明执行严格契约预检（含 lm_head alias）
    t1 = time.perf_counter()
    reg = load_granite_moe_weights(root, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(ir)
    print(f"[Weights] Loaded & verified {num_weights} tensors in {time.perf_counter() - t1:.2f} s")

    # 3. 初始化双套独立 KV Cache（Aether 解释器 vs PyTorch Golden）
    a_caches = [
        torch.zeros(1, max_seq_len, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.float32)
        for _ in range(2 * cfg.num_hidden_layers)
    ]
    g_k = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]
    g_v = [torch.zeros_like(a_caches[0]) for _ in range(cfg.num_hidden_layers)]

    interp = AetherTorchInterpreter(ir, reg.as_dict())
    prompt_ids = tok.encode(prompt).ids
    ids_t = torch.tensor([prompt_ids], dtype=torch.long)

    # 4. Prefill 执行 + Golden 对拍
    t2 = time.perf_counter()
    a_logits = interp.execute(ids_t, torch.tensor(0, dtype=torch.long), *a_caches)[0]
    g_logits = run_granite_pytorch_golden(cfg, reg.as_dict(), ids_t, 0, g_k, g_v)
    prefill_cos, prefill_diff = torch_compare(a_logits, g_logits)
    print(
        f"[Prefill] seq_len={len(prompt_ids)} | "
        f"Cosine Sim={prefill_cos:.6f}, Max Abs Diff={prefill_diff:.2e} "
        f"({(time.perf_counter() - t2) * 1000:.1f} ms)"
    )

    # 5. 自回归 Decode 生成 + 第 0 步 Decode Golden 对拍
    next_id = int(a_logits[0, -1].argmax().item())
    generated = [next_id]
    pos = len(prompt_ids)
    decode0_cos, decode0_diff = 1.0, 0.0

    for step in range(max_new_tokens - 1):
        step_ids = torch.tensor([[next_id]], dtype=torch.long)
        a_step = interp.execute(step_ids, torch.tensor(pos, dtype=torch.long), *a_caches)[0]
        if step == 0:
            g_step = run_granite_pytorch_golden(cfg, reg.as_dict(), step_ids, pos, g_k, g_v)
            decode0_cos, decode0_diff = torch_compare(a_step, g_step)
            print(
                f"[Decode 0] pos={pos} | "
                f"Cosine Sim={decode0_cos:.6f}, Max Abs Diff={decode0_diff:.2e}"
            )
        next_id = int(a_step[0, -1].argmax().item())
        generated.append(next_id)
        pos += 1

    text = tok.decode(generated)
    print(f"[Generate] Prompt: {prompt!r} -> Continuation: {text!r}")
    assert prefill_cos > 0.999999 and prefill_diff < 1e-4
    assert decode0_cos > 0.999999 and decode0_diff < 1e-4
    return text, prefill_cos, decode0_cos


if __name__ == "__main__":
    run_granite_moe_demo()
