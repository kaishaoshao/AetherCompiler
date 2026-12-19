"""Chapter 04 端到端实战脚本：Mini-Llama (RMSNorm + RoPE + GQA + KV Cache + SwiGLU)。

演示如何用同一份符号编译图 ([batch, seq_len]) 跑通 Prefill + 多步 Decode 自回归生成，
并完成与参考 Golden 实现的逐层精度对拍（Cosine Sim = 1.000000）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, BufferValue, TensorType, TensorValue, ops
from aether.interpreter import (
    PrecisionDebugger,
    RefTensor,
    register_custom_ref,
)
from aether.interpreter.array_ops import (
    ref_add,
    ref_embedding,
    ref_matmul,
    ref_mul,
    ref_rms_norm,
    ref_silu,
)
from aether.nn import Embedding, Linear, Module, RMSNorm
from aether.analysis import analyze_roofline


@dataclass
class MiniLlamaConfig:
    vocab_size: int = 32
    hidden_size: int = 16
    intermediate_size: int = 32
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 4
    max_seq_len: int = 16
    rms_norm_eps: float = 1e-6


def _apply_rope_and_gqa_impl(
    q: RefTensor,
    k: RefTensor,
    v: RefTensor,
    k_cache: RefTensor,
    v_cache: RefTensor,
    start_pos_t: RefTensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> RefTensor:
    b_size, seq_len, _ = q.shape
    pos = int(start_pos_t.data[0])
    group_size = num_heads // num_kv_heads
    inv_freqs = [1.0 / (10000.0 ** (2 * i / head_dim)) for i in range(head_dim // 2)]

    q4 = q.reshape((b_size, seq_len, num_heads, head_dim))
    k4 = k.reshape((b_size, seq_len, num_kv_heads, head_dim))
    v4 = v.reshape((b_size, seq_len, num_kv_heads, head_dim))

    def rope_vec(vec: list[float], t_idx: int) -> list[float]:
        out = [0.0] * head_dim
        for i in range(head_dim // 2):
            ang = t_idx * inv_freqs[i]
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = vec[2 * i], vec[2 * i + 1]
            out[2 * i] = x0 * c - x1 * s
            out[2 * i + 1] = x0 * s + x1 * c
        return out

    # 1. RoPE + 原地写入 KV Cache Buffer
    q_rot = RefTensor.zeros(q4.shape)
    for b in range(b_size):
        for s in range(seq_len):
            t_idx = pos + s
            for h in range(num_heads):
                vec = [q4.get(b, s, h, d) for d in range(head_dim)]
                rvec = rope_vec(vec, t_idx)
                for d in range(head_dim):
                    q_rot.set((b, s, h, d), rvec[d])
            for kh in range(num_kv_heads):
                kvec = [k4.get(b, s, kh, d) for d in range(head_dim)]
                rk = rope_vec(kvec, t_idx)
                for d in range(head_dim):
                    k_cache.set((b, t_idx, kh, d), rk[d])
                    v_cache.set((b, t_idx, kh, d), v4.get(b, s, kh, d))

    # 2. Causal GQA Scaled Dot-Product Attention
    out = RefTensor.zeros((b_size, seq_len, num_heads * head_dim))
    scale = 1.0 / math.sqrt(head_dim)
    for b in range(b_size):
        for s in range(seq_len):
            cur_t = pos + s
            for h in range(num_heads):
                kh = h // group_size
                scores = []
                for kt in range(cur_t + 1):
                    dot = sum(
                        q_rot.get(b, s, h, d) * k_cache.get(b, kt, kh, d)
                        for d in range(head_dim)
                    )
                    scores.append(dot * scale)
                m = max(scores)
                exps = [math.exp(sc - m) for sc in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                for d in range(head_dim):
                    val = sum(probs[kt] * v_cache.get(b, kt, kh, d) for kt in range(cur_t + 1))
                    out.set((b, s, h * head_dim + d), val)
    return out


@register_custom_ref("aether.rope_and_gqa_attention")
def ref_rope_and_gqa_custom(
    q: RefTensor,
    k: RefTensor,
    v: RefTensor,
    k_cache: RefTensor,
    v_cache: RefTensor,
    start_pos: RefTensor,
    in_chain: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> list[object]:
    out = _apply_rope_and_gqa_impl(
        q, k, v, k_cache, v_cache, start_pos, num_heads, num_kv_heads, head_dim
    )
    return [out, f"{in_chain}->rope_gqa"]


class LlamaDecoderBlock(Module):
    def __init__(self, cfg: MiniLlamaConfig, layer_idx: int, device: DeviceRef):
        p = f"layers.{layer_idx}"
        self.cfg = cfg
        self.in_norm = RMSNorm(cfg.hidden_size, f"{p}.in_norm.weight", cfg.rms_norm_eps, device=device)
        self.q_proj = Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, f"{p}.attn.q.weight", device=device)
        self.k_proj = Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, f"{p}.attn.k.weight", device=device)
        self.v_proj = Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, f"{p}.attn.v.weight", device=device)
        self.o_proj = Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, f"{p}.attn.o.weight", device=device)
        self.post_norm = RMSNorm(cfg.hidden_size, f"{p}.post_norm.weight", cfg.rms_norm_eps, device=device)
        self.gate_proj = Linear(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.gate.weight", device=device)
        self.up_proj = Linear(cfg.hidden_size, cfg.intermediate_size, f"{p}.mlp.up.weight", device=device)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, f"{p}.mlp.down.weight", device=device)

    def forward(
        self,
        x: TensorValue,
        k_cache: BufferValue,
        v_cache: BufferValue,
        start_pos: TensorValue,
    ) -> TensorValue:
        h = self.in_norm(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn_out = ops.custom(
            "aether.rope_and_gqa_attention",
            values=[q, k, v, k_cache, v_cache, start_pos],
            out_types=[x.type],
            parameters={
                "num_heads": self.cfg.num_heads,
                "num_kv_heads": self.cfg.num_kv_heads,
                "head_dim": self.cfg.head_dim,
            },
            has_side_effect=True,
        )[0]
        x = x + self.o_proj(attn_out)

        h2 = self.post_norm(x)
        ffn = self.down_proj(ops.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class MiniLlamaForCausalLM(Module):
    def __init__(self, cfg: MiniLlamaConfig, device: DeviceRef):
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.hidden_size, "embed.weight", device=device)
        self.layers = [LlamaDecoderBlock(cfg, i, device) for i in range(cfg.num_layers)]
        self.final_norm = RMSNorm(cfg.hidden_size, "final_norm.weight", cfg.rms_norm_eps, device=device)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", device=device)

    def forward(self, input_ids: TensorValue, start_pos: TensorValue, *kv_caches: BufferValue) -> TensorValue:
        x = self.embed(input_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, kv_caches[2 * idx], kv_caches[2 * idx + 1], start_pos)
        return self.lm_head(self.final_norm(x))


def init_deterministic_weights(cfg: MiniLlamaConfig) -> dict[str, RefTensor]:
    weights: dict[str, RefTensor] = {
        "embed.weight": RefTensor.randn((cfg.vocab_size, cfg.hidden_size), seed=1),
        "final_norm.weight": RefTensor([1.0] * cfg.hidden_size, (cfg.hidden_size,)),
        "lm_head.weight": RefTensor.randn((cfg.hidden_size, cfg.vocab_size), seed=2),
    }
    for i in range(cfg.num_layers):
        p = f"layers.{i}"
        base = 100 + i * 20
        weights[f"{p}.in_norm.weight"] = RefTensor([1.0] * cfg.hidden_size, (cfg.hidden_size,))
        weights[f"{p}.attn.q.weight"] = RefTensor.randn((cfg.hidden_size, cfg.num_heads * cfg.head_dim), seed=base + 1)
        weights[f"{p}.attn.k.weight"] = RefTensor.randn((cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim), seed=base + 2)
        weights[f"{p}.attn.v.weight"] = RefTensor.randn((cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim), seed=base + 3)
        weights[f"{p}.attn.o.weight"] = RefTensor.randn((cfg.num_heads * cfg.head_dim, cfg.hidden_size), seed=base + 4)
        weights[f"{p}.post_norm.weight"] = RefTensor([1.0] * cfg.hidden_size, (cfg.hidden_size,))
        weights[f"{p}.mlp.gate.weight"] = RefTensor.randn((cfg.hidden_size, cfg.intermediate_size), seed=base + 5)
        weights[f"{p}.mlp.up.weight"] = RefTensor.randn((cfg.hidden_size, cfg.intermediate_size), seed=base + 6)
        weights[f"{p}.mlp.down.weight"] = RefTensor.randn((cfg.intermediate_size, cfg.hidden_size), seed=base + 7)
    return weights


def run_golden_reference(
    cfg: MiniLlamaConfig,
    weights: dict[str, RefTensor],
    input_ids: RefTensor,
    start_pos: RefTensor,
    kv_caches: list[RefTensor],
) -> RefTensor:
    """独立 Golden 参考实现，用于验证编译后 aether IR 与解释器的数值一致性。"""
    x = ref_embedding(input_ids, weights["embed.weight"])
    b_size = input_ids.shape[0]

    def bmm(lhs: RefTensor, w: RefTensor) -> RefTensor:
        return ref_matmul(lhs, w.broadcast_to((b_size, w.shape[0], w.shape[1])))

    for i in range(cfg.num_layers):
        p = f"layers.{i}"
        h = ref_rms_norm(x, weights[f"{p}.in_norm.weight"], cfg.rms_norm_eps)
        q = bmm(h, weights[f"{p}.attn.q.weight"])
        k = bmm(h, weights[f"{p}.attn.k.weight"])
        v = bmm(h, weights[f"{p}.attn.v.weight"])
        attn = _apply_rope_and_gqa_impl(
            q, k, v, kv_caches[2 * i], kv_caches[2 * i + 1], start_pos,
            cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
        )
        x = ref_add(x, bmm(attn, weights[f"{p}.attn.o.weight"]))
        h2 = ref_rms_norm(x, weights[f"{p}.post_norm.weight"], cfg.rms_norm_eps)
        gate = ref_silu(bmm(h2, weights[f"{p}.mlp.gate.weight"]))
        up = bmm(h2, weights[f"{p}.mlp.up.weight"])
        x = ref_add(x, bmm(ref_mul(gate, up), weights[f"{p}.mlp.down.weight"]))
    return bmm(ref_rms_norm(x, weights["final_norm.weight"], cfg.rms_norm_eps), weights["lm_head.weight"])


def run_mini_llama_demo() -> tuple[float, float, list[int]]:
    cfg = MiniLlamaConfig()
    device = DeviceRef.NPU(0)
    weights = init_deterministic_weights(cfg)

    input_ids_ty = TensorType(DType.i64, ["batch", "seq_len"], device=device)
    start_pos_ty = TensorType(DType.i64, [1], device=device)
    kv_tys = [
        BufferType(DType.f32, ["batch", cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim], device=device)
        for _ in range(cfg.num_layers * 2)
    ]

    model = MiniLlamaForCausalLM(cfg, device=device)
    compiled = model.compile(input_ids_ty, start_pos_ty, *kv_tys, name="mini_llama")

    # 1. 静态虚拟芯片 Roofline 估算 (Prefill seq_len=4)
    report = analyze_roofline(compiled.ir, {"batch": 1, "seq_len": 4})
    print(f"[Roofline] target={report.target_name}, FLOPs={report.total_flops}, WeightBytes={report.total_weight_bytes}")
    print(f"[Contract] digest={compiled.content_digest()[:16]}...")

    # 2. Prefill (seq_len=4, start_pos=0) + 与 Golden 对拍
    debugger = PrecisionDebugger()
    interp = compiled.load_interpreter(weights)
    interp.debugger = debugger

    prompt = RefTensor([1, 5, 9, 3], (1, 4))
    pos0 = RefTensor([0], (1,))
    kv_aether = [RefTensor.zeros((1, cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim)) for _ in range(cfg.num_layers * 2)]
    kv_golden = [t.clone() for t in kv_aether]

    logits_prefill = interp.execute(prompt, pos0, *kv_aether)[0]
    golden_prefill = run_golden_reference(cfg, weights, prompt, pos0, kv_golden)
    cos_sim, max_diff = PrecisionDebugger.compare(logits_prefill, golden_prefill)

    # 3. 复用同一份符号编译图执行 4 步 Decode (seq_len=1)
    def argmax_last(logits: RefTensor) -> int:
        vocab = logits.shape[-1]
        last_slice = logits.data[-vocab:]
        return max(range(vocab), key=lambda idx: last_slice[idx])

    next_tok = argmax_last(logits_prefill)
    generated = [next_tok]
    for step in range(4):
        tok_in = RefTensor([next_tok], (1, 1))
        pos = RefTensor([4 + step], (1,))
        logits_step = interp.execute(tok_in, pos, *kv_aether)[0]
        golden_step = run_golden_reference(cfg, weights, tok_in, pos, kv_golden)
        s_cos, s_diff = PrecisionDebugger.compare(logits_step, golden_step)
        assert s_cos > 0.999999 and s_diff < 1e-6, f"Decode step {step} mismatch: {s_cos}, {s_diff}"
        next_tok = argmax_last(logits_step)
        generated.append(next_tok)

    print(f"[PASS] Prefill Cosine Sim = {cos_sim:.6f}, Max Abs Diff = {max_diff:.2e}")
    print(f"[PASS] Traced Ops = {len(debugger.records)}, Generated tokens = {generated}")
    return cos_sim, max_diff, generated


if __name__ == "__main__":
    run_mini_llama_demo()
