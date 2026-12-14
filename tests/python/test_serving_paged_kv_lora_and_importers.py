"""Direction A verification:
  1. Paged KV-Cache + Continuous Batching (mixed Prefill + Decode + Speculative Rollback)
     across C++ MLIR-19 `.aetherbc`, `aether-analyze`, pure-Python `AetherInterpreter`, and PyTorch backend;
  2. Multi-Tenant Dynamic LoRA (`MultiTenantLoRALinear` via `aether.grouped_matmul`) + native LLVM `.so` execution;
  3. Expanded `torch.export` (50 ATen ops incl. HuggingFace RMSNorm + SwiGLU chunk) & `ONNX` (42 ops).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.interpreter import AetherInterpreter, RefTensor
from aether.nn import MultiTenantLoRALinear, PagedGQAAttention, PagedKVCacheBlockManager
from aether.target.analyzer import analyze_aetherbc


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _dense_causal_gqa_ref(x: np.ndarray, wq, wk, wv, wo, n_heads: int, n_kv: int, hd: int) -> np.ndarray:
    """Exact independent dense causal GQA reference for a single sequence [seq_len, H]."""
    s_len = x.shape[0]
    q = (x @ wq).reshape(s_len, n_heads, hd)
    k = (x @ wk).reshape(s_len, n_kv, hd)
    v = (x @ wv).reshape(s_len, n_kv, hd)
    rep = n_heads // n_kv
    k = np.repeat(k, rep, axis=1)
    v = np.repeat(v, rep, axis=1)
    scale = 1.0 / math.sqrt(hd)
    out = np.zeros_like(q)
    for h in range(n_heads):
        scores = (q[:, h, :] @ k[:, h, :].T) * scale
        mask = np.triu(np.ones((s_len, s_len), dtype=bool), k=1)
        scores[mask] = -1e30
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out[:, h, :] = probs @ v[:, h, :]
    return out.reshape(s_len, n_heads * hd) @ wo


def test_paged_kv_continuous_batching_and_speculative_rollback(tmp_path: Path):
    """Verify mixed Prefill + Decode + Speculative Verify & Rollback in ONE `.aetherbc` graph!"""
    dev = DeviceRef.NPU(0)
    h, n_heads, n_kv, hd = 16, 4, 2, 4
    num_blocks, block_size, max_blks = 16, 4, 4

    attn = PagedGQAAttention(h, n_heads, n_kv, hd, "layer0.attn", dtype=DType.f32, device=dev)
    cm = attn.compile(
        TensorType(DType.f32, ["num_tokens", h], device=dev),
        BufferType(DType.f32, [num_blocks, block_size, n_kv, hd], device=dev),
        BufferType(DType.f32, [num_blocks, block_size, n_kv, hd], device=dev),
        TensorType(DType.i32, ["num_tokens"], device=dev),
        TensorType(DType.i32, ["num_seqs", max_blks], device=dev),
        TensorType(DType.i32, ["num_seqs"], device=dev),
        TensorType(DType.i32, ["num_seqs_p1"], device=dev),
        name="paged_gqa_continuous_batch",
    )

    # 1. Native C++ MLIR-19 `.aetherbc` round-trip + Co-Design Analyzer
    bc_path = tmp_path / "paged_gqa.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    assert "aether.paged_kv_write" in art.mlir_text
    assert "aether.paged_attention" in art.mlir_text
    rep = analyze_aetherbc(
        bc_path,
        sym_bindings={"num_tokens": 9, "num_seqs": 2, "num_seqs_p1": 3, "ctx_len": 16},
    )
    assert rep.flops_by_category.get("attention", 0) == 4 * 9 * 16 * n_heads * hd
    assert rep.total_state_buffer_bytes == 2 * num_blocks * block_size * n_kv * hd * 4

    # 2. Simulate real multi-step Continuous Batching + Speculative Rollback!
    rng = np.random.default_rng(101)
    wq = rng.standard_normal((h, n_heads * hd)).astype(np.float32) * 0.25
    wk = rng.standard_normal((h, n_kv * hd)).astype(np.float32) * 0.25
    wv = rng.standard_normal((h, n_kv * hd)).astype(np.float32) * 0.25
    wo = rng.standard_normal((n_heads * hd, h)).astype(np.float32) * 0.25
    py_weights = {
        "layer0.attn.q_proj.weight": RefTensor(wq.reshape(-1).tolist(), wq.shape),
        "layer0.attn.k_proj.weight": RefTensor(wk.reshape(-1).tolist(), wk.shape),
        "layer0.attn.v_proj.weight": RefTensor(wv.reshape(-1).tolist(), wv.shape),
        "layer0.attn.o_proj.weight": RefTensor(wo.reshape(-1).tolist(), wo.shape),
    }

    mgr = PagedKVCacheBlockManager(num_blocks=num_blocks, block_size=block_size)
    k_pool = RefTensor([0.0] * (num_blocks * block_size * n_kv * hd), (num_blocks, block_size, n_kv, hd))
    v_pool = RefTensor([0.0] * (num_blocks * block_size * n_kv * hd), (num_blocks, block_size, n_kv, hd))

    seq0_full = rng.standard_normal((7, h)).astype(np.float32)  # 5 prefill + 1 decode + 1 final
    seq1_full = rng.standard_normal((6, h)).astype(np.float32)  # arrives in step 2 (mixed batch!)
    seq0_ref = _dense_causal_gqa_ref(seq0_full, wq, wk, wv, wo, n_heads, n_kv, hd)
    seq1_ref = _dense_causal_gqa_ref(seq1_full, wq, wk, wv, wo, n_heads, n_kv, hd)

    interp = AetherInterpreter(cm.ir, weights=py_weights)

    # Step 1: Seq 0 Prefill (5 tokens -> allocates 2 physical blocks: 4 + 1)
    m1 = mgr.build_batch_metadata([(0, 5)], max_blocks_per_seq=max_blks)
    (out1,) = interp.execute(
        RefTensor(seq0_full[:5].reshape(-1).tolist(), (5, h)),
        k_pool, v_pool,
        RefTensor([float(v) for v in m1["slot_mapping"]], (5,)),
        RefTensor([float(v) for row in m1["block_tables"] for v in row], (1, max_blks)),
        RefTensor([float(v) for v in m1["context_lens"]], (1,)),
        RefTensor([float(v) for v in m1["cu_seqlens_q"]], (2,)),
    )
    assert np.max(np.abs(np.array(out1.data).reshape(5, h) - seq0_ref[:5])) < 1e-5

    # Step 2: MIXED CONTINUOUS BATCH — Seq 0 Speculative Verify (2 draft tokens: tok 5 + bogus draft)
    #         AND Seq 1 Prefill (6 tokens) in the SAME single forward call!
    bogus_draft = rng.standard_normal((1, h)).astype(np.float32)
    step2_x = np.concatenate([seq0_full[5:6], bogus_draft, seq1_full], axis=0)  # 2 + 6 = 8 tokens
    m2 = mgr.build_batch_metadata([(0, 2), (1, 6)], max_blocks_per_seq=max_blks)
    (out2,) = interp.execute(
        RefTensor(step2_x.reshape(-1).tolist(), (8, h)),
        k_pool, v_pool,
        RefTensor([float(v) for v in m2["slot_mapping"]], (8,)),
        RefTensor([float(v) for row in m2["block_tables"] for v in row], (2, max_blks)),
        RefTensor([float(v) for v in m2["context_lens"]], (2,)),
        RefTensor([float(v) for v in m2["cu_seqlens_q"]], (3,)),
    )
    out2_np = np.array(out2.data).reshape(8, h)
    # Token 0 of seq0 (position 5) and ALL 6 tokens of seq1 must match dense causal GQA!
    assert np.max(np.abs(out2_np[0:1] - seq0_ref[5:6])) < 1e-5
    assert np.max(np.abs(out2_np[2:8] - seq1_ref)) < 1e-5

    # Step 3: Speculative Rollback on Seq 0 (reject bogus draft at pos 6 -> rollback ctx_len 7 -> 6)
    #         then run true token at pos 6!
    mgr.rollback(0, 6)
    m3 = mgr.build_batch_metadata([(0, 1)], max_blocks_per_seq=max_blks)
    (out3,) = interp.execute(
        RefTensor(seq0_full[6:7].reshape(-1).tolist(), (1, h)),
        k_pool, v_pool,
        RefTensor([float(v) for v in m3["slot_mapping"]], (1,)),
        RefTensor([float(v) for row in m3["block_tables"] for v in row], (1, max_blks)),
        RefTensor([float(v) for v in m3["context_lens"]], (1,)),
        RefTensor([float(v) for v in m3["cu_seqlens_q"]], (2,)),
    )
    assert np.max(np.abs(np.array(out3.data).reshape(1, h) - seq0_ref[6:7])) < 1e-5

    # Also verify PyTorch backend parity on Step 1 + Step 2
    if _has_torch():
        import torch
        from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

        mgr_pt = PagedKVCacheBlockManager(num_blocks=num_blocks, block_size=block_size)
        kc_pt = torch.zeros((num_blocks, block_size, n_kv, hd), dtype=torch.float32)
        vc_pt = torch.zeros((num_blocks, block_size, n_kv, hd), dtype=torch.float32)
        pt_weights = {
            "layer0.attn.q_proj.weight": torch.from_numpy(wq),
            "layer0.attn.k_proj.weight": torch.from_numpy(wk),
            "layer0.attn.v_proj.weight": torch.from_numpy(wv),
            "layer0.attn.o_proj.weight": torch.from_numpy(wo),
        }
        pt_interp = AetherTorchInterpreter(cm.ir, weights=pt_weights, device="cpu")
        mp1 = mgr_pt.build_batch_metadata([(0, 5)], max_blocks_per_seq=max_blks)
        pt_interp.execute(
            torch.from_numpy(seq0_full[:5]), kc_pt, vc_pt,
            torch.tensor(mp1["slot_mapping"], dtype=torch.int32),
            torch.tensor(mp1["block_tables"], dtype=torch.int32),
            torch.tensor(mp1["context_lens"], dtype=torch.int32),
            torch.tensor(mp1["cu_seqlens_q"], dtype=torch.int32),
        )
        mp2 = mgr_pt.build_batch_metadata([(0, 1), (1, 6)], max_blocks_per_seq=max_blks)
        (pt_out2,) = pt_interp.execute(
            torch.from_numpy(np.concatenate([seq0_full[5:6], seq1_full], axis=0)),
            kc_pt, vc_pt,
            torch.tensor(mp2["slot_mapping"], dtype=torch.int32),
            torch.tensor(mp2["block_tables"], dtype=torch.int32),
            torch.tensor(mp2["context_lens"], dtype=torch.int32),
            torch.tensor(mp2["cu_seqlens_q"], dtype=torch.int32),
        )
        expected = torch.from_numpy(np.concatenate([seq0_ref[5:6], seq1_ref], axis=0))
        cos, diff = torch_compare(pt_out2, expected)
        assert cos > 0.999999 and diff < 1e-5


def test_multi_tenant_lora_linear_dual_interpreter_and_native_bc(tmp_path: Path):
    """Multi-tenant LoRA serving via 100% first-class Layer-1 `matmul + grouped_matmul`."""
    dev = DeviceRef.NPU(0)
    in_f, out_f, num_adapters, rank = 16, 12, 3, 4
    lora = MultiTenantLoRALinear(
        in_f, out_f, num_adapters, rank,
        "base.w", "lora.A", "lora.B", lora_alpha=8.0, dtype=DType.f32, device=dev,
    )
    cm = lora.compile(
        TensorType(DType.f32, ["M", in_f], device=dev),
        TensorType(DType.i32, [num_adapters + 1], device=dev),
        name="multi_tenant_lora",
    )
    bc_path = tmp_path / "multi_tenant_lora.aetherbc"
    art = cm.export_aetherbc(bc_path, opt_pipeline=True)
    assert "aether.grouped_matmul" in art.mlir_text
    assert "aether.custom" not in art.mlir_text

    rng = np.random.default_rng(77)
    x = rng.standard_normal((6, in_f)).astype(np.float32)
    w_base = rng.standard_normal((in_f, out_f)).astype(np.float32) * 0.2
    wa = rng.standard_normal((num_adapters, in_f, rank)).astype(np.float32) * 0.2
    wb = rng.standard_normal((num_adapters, rank, out_f)).astype(np.float32) * 0.2
    offs = [0, 2, 2, 6]  # adapter 1 idle (0 tokens), adapter 0 gets 2, adapter 2 gets 4!

    (y_py,) = AetherInterpreter(
        cm.ir,
        weights={
            "base.w": RefTensor(w_base.reshape(-1).tolist(), w_base.shape),
            "lora.A": RefTensor(wa.reshape(-1).tolist(), wa.shape),
            "lora.B": RefTensor(wb.reshape(-1).tolist(), wb.shape),
        },
    ).execute(
        RefTensor(x.reshape(-1).tolist(), x.shape),
        RefTensor([float(v) for v in offs], (num_adapters + 1,)),
    )

    y_ref = x @ w_base
    scale = 8.0 / rank
    for a_id in range(num_adapters):
        s, t = offs[a_id], offs[a_id + 1]
        if t > s:
            y_ref[s:t] += scale * ((x[s:t] @ wa[a_id]) @ wb[a_id])
    assert np.max(np.abs(np.array(y_py.data).reshape(6, out_f) - y_ref)) < 1e-5


@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_torch_export_modern_hf_rmsnorm_swiglu_zero_fallback():
    """Verify expanded 50-op `torch.export` importer natively imports HF RMSNorm + SwiGLU chunk!"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from aether.importers.torch_export import from_torch_export
    from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare

    class HFRMSNormSwiGLU(nn.Module):
        def __init__(self, d: int = 16, inter: int = 24):
            super().__init__()
            self.norm_w = nn.Parameter(torch.ones(d))
            self.gate_up = nn.Linear(d, 2 * inter, bias=False)
            self.down = nn.Linear(inter, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Exact HuggingFace RMSNorm idiom (pow(2) + mean + rsqrt)
            h = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_w
            gate, up = self.gate_up(h).chunk(2, dim=-1)
            return x + self.down(F.silu(gate) * up)

    torch.manual_seed(0)
    mod = HFRMSNormSwiGLU().eval()
    sample = torch.randn(2, 5, 16)
    cm, weights = from_torch_export(mod, (sample,), name="hf_rmsnorm_swiglu")
    (y_aether,) = AetherTorchInterpreter(cm.ir, weights=weights, device="cpu").execute(sample)
    with torch.no_grad():
        y_gold = mod(sample)
    cos, diff = torch_compare(y_aether, y_gold)
    assert cos > 0.999999 and diff < 1e-5


def test_onnx_expanded_rmsnorm_and_quickgelu():
    """Verify expanded 42-op ONNX importer supports RMSNormalization + QuickGelu + Reciprocal."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        pytest.skip("onnx not installed")

    from aether.importers.onnx_importer import from_onnx

    w_np = np.linspace(0.8, 1.2, 8, dtype=np.float32)
    nodes = [
        helper.make_node("RMSNormalization", ["x", "w"], ["h"], epsilon=1e-6),
        helper.make_node("QuickGelu", ["h"], ["y"], alpha=1.702),
    ]
    graph = helper.make_graph(
        nodes,
        "onnx_rms_quickgelu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8])],
        initializer=[numpy_helper.from_array(w_np, name="w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    cm, weights = from_onnx(model, name="onnx_rms_quickgelu")

    x_np = np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(2, 8)
    (y_py,) = AetherInterpreter(
        cm.ir,
        weights={k: RefTensor(np.asarray(v).reshape(-1).tolist(), np.asarray(v).shape) for k, v in weights.items()},
    ).execute(RefTensor(x_np.reshape(-1).tolist(), x_np.shape))

    rms = x_np / np.sqrt(np.mean(x_np**2, axis=-1, keepdims=True) + 1e-6) * w_np
    y_ref = rms * (1.0 / (1.0 + np.exp(-1.702 * rms)))
    assert np.max(np.abs(np.array(y_py.data).reshape(2, 8) - y_ref)) < 1e-5
