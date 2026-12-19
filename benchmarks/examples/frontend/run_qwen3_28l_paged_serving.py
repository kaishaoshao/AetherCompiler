#!/usr/bin/env python3
"""Real 28-Layer Qwen3-0.6B Continuous Batching (Mixed Prefill + Decode + Speculative Rollback) E2E Demo!

验证全链路生产级 Serving 闭环：
  1. 编译完整 28 层 `PagedQwen3ForCausalLM`（56 个 Paged KV Buffer、56 次链式 `!aether.chain`），
     通过原生 C++ MLIR-19 `--aether-opt-pipeline` 导出 `.aetherbc` + 56 条 QKV/Gate-Up 水平融合 `weight_plan`，
     并用 `analyze_aetherbc` 输出芯片选型画像；
  2. 加载本机真实 `/home/kaikai/learn/models/Qwen3-0.6B`（311/311 权重契约校验）；
  3. 对两条不同真实英文 Prompt 执行：
     - Step 1: Prompt A Prefill
     - Step 2: **混合连续批** — Prompt A 投机验证（1 正确 + 1 错误草稿）与 Prompt B Prefill 同批前向！
     - Step 3: **投机回滚**（回收 Prompt A 错误草稿 KV）+ Prompt A & Prompt B 连续 6 步并发 Decode！
  4. 与独立单请求 Dense Qwen3-0.6B Golden 对拍：验证 logits `CosSim = 1.000000` 且生成文本 100% 逐 token 一致！
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import time

import torch
from tokenizers import Tokenizer

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, TensorType
from aether.interpreter.torch_backend import AetherTorchInterpreter, torch_compare
from aether.models.qwen3 import (
    PagedQwen3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    load_qwen3_weights,
)
from aether.nn import PagedKVCacheBlockManager
from aether.analysis.analyzer import analyze_aetherbc


def run_qwen3_28l_paged_serving(
    model_dir: str | Path = "/home/kaikai/learn/models/Qwen3-0.6B",
    decode_steps: int = 6,
) -> dict:
    root = Path(model_dir)
    cfg = Qwen3Config.from_hf_json(root)
    dev = DeviceRef.NPU(0)
    num_blocks, block_size, max_blks = 32, 4, 8

    # 1. Compile 28-Layer PagedQwen3ForCausalLM + export native C++ `.aetherbc`
    t0 = time.perf_counter()
    paged_specs = [
        TensorType(DType.i64, ["num_tokens"], device=dev),
        TensorType(DType.i32, ["num_tokens"], device=dev),
        TensorType(DType.i32, ["num_tokens"], device=dev),
        TensorType(DType.i32, ["num_seqs", max_blks], device=dev),
        TensorType(DType.i32, ["num_seqs"], device=dev),
        TensorType(DType.i32, ["num_seqs_p1"], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv = BufferType(DType.f32, [num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim], device=dev)
        paged_specs.extend([kv, kv])
    paged_cm = PagedQwen3ForCausalLM(cfg, dtype=DType.f32, device=dev).compile(
        *paged_specs, name="qwen3_0_6b_28l_paged_serving"
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    with tempfile.TemporaryDirectory(prefix="aether_qwen3_paged_") as td:
        bc_path = Path(td) / "qwen3_paged.aetherbc"
        art = paged_cm.export_aetherbc(bc_path, opt_pipeline=True)
        rep = analyze_aetherbc(
            bc_path,
            sym_bindings={"num_tokens": 10, "num_seqs": 2, "num_seqs_p1": 3, "ctx_len": 32},
        )
        bc_kb = rep.bytecode_bytes / 1024.0
        wp_entries = len(art.weight_plan)
        attn_gflops = rep.flops_by_category.get("attention", 0) / 1e9
        kv_pool_mb = rep.total_state_buffer_bytes / (1024**2)

    print(
        f"[Paged Qwen3-0.6B 28L Compile] {len(paged_cm.ir.ops)} ops, 56 Paged KV Buffers, "
        f".aetherbc={bc_kb:.1f} KB, L3 weight_plan={wp_entries} entries in {compile_ms:.1f} ms | "
        f"Paged KV Pool={kv_pool_mb:.2f} MB, Attn={attn_gflops:.3f} GFLOPs"
    )

    # 2. Load real 28L Qwen3-0.6B weights once & share between Dense Golden and Paged Serving!
    reg = load_qwen3_weights(root, cfg, dtype=torch.float32, device="cpu")
    reg.verify_against_ir(paged_cm.ir)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    prompt_a = "The capital of France is"
    prompt_b = "Artificial intelligence compilers are"
    ids_a = tok.encode(prompt_a).ids
    ids_b = tok.encode(prompt_b).ids

    # 3. Compute Independent Dense Single-Request Golden trajectories for Prompt A & Prompt B
    dense_specs = [
        TensorType(DType.i64, ["batch", "seq_len"], device=dev),
        TensorType(DType.i64, [], device=dev),
    ]
    for _ in range(cfg.num_hidden_layers):
        kv = BufferType(DType.f32, ["batch", 64, cfg.num_key_value_heads, cfg.head_dim], device=dev)
        dense_specs.extend([kv, kv])
    dense_cm = Qwen3ForCausalLM(cfg, dtype=DType.f32, device=dev).compile(*dense_specs, name="qwen3_dense_golden")
    dense_interp = AetherTorchInterpreter(dense_cm.ir, weights=reg.as_dict(), device="cpu")

    def run_dense_golden(prompt_ids: list[int], n_decode: int) -> tuple[list[int], torch.Tensor]:
        kvs = [torch.zeros((1, 64, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.float32)
               for _ in range(2 * cfg.num_hidden_layers)]
        (pf_logits,) = dense_interp.execute(torch.tensor([prompt_ids], dtype=torch.long), torch.tensor(0, dtype=torch.long), *kvs)
        gen = [int(pf_logits[0, -1].argmax().item())]
        pos = len(prompt_ids)
        last_logits = pf_logits[0, -1]
        for _ in range(n_decode - 1):
            (step_l,) = dense_interp.execute(torch.tensor([[gen[-1]]], dtype=torch.long), torch.tensor(pos, dtype=torch.long), *kvs)
            last_logits = step_l[0, -1]
            gen.append(int(last_logits.argmax().item()))
            pos += 1
        return gen, last_logits

    gold_a_ids, gold_a_last = run_dense_golden(ids_a, decode_steps)
    gold_b_ids, gold_b_last = run_dense_golden(ids_b, decode_steps)

    # 4. Run 28-Layer Paged Continuous Batching + Speculative Rollback!
    paged_interp = AetherTorchInterpreter(paged_cm.ir, weights=reg.as_dict(), device="cpu")
    mgr = PagedKVCacheBlockManager(num_blocks=num_blocks, block_size=block_size)
    paged_kvs = [
        torch.zeros((num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.float32)
        for _ in range(2 * cfg.num_hidden_layers)
    ]

    def paged_step(tok_list: list[int], reqs: list[tuple[int, int]]) -> torch.Tensor:
        meta = mgr.build_batch_metadata(reqs, max_blocks_per_seq=max_blks)
        (out_logits,) = paged_interp.execute(
            torch.tensor(tok_list, dtype=torch.long),
            torch.tensor(meta["positions"], dtype=torch.int32),
            torch.tensor(meta["slot_mapping"], dtype=torch.int32),
            torch.tensor(meta["block_tables"], dtype=torch.int32),
            torch.tensor(meta["context_lens"], dtype=torch.int32),
            torch.tensor(meta["cu_seqlens_q"], dtype=torch.int32),
            *paged_kvs,
        )
        return out_logits

    # Step 1: Prompt A Prefill alone
    l1 = paged_step(ids_a, [(0, len(ids_a))])
    paged_a_ids = [int(l1[-1].argmax().item())]

    # Step 2: MIXED CONTINUOUS BATCH — Prompt A Speculative Verify (true next tok + bogus draft tok=1234)
    #         AND Prompt B Prefill in ONE SINGLE 28-layer forward pass!
    bogus_tok = 1234
    l2 = paged_step([paged_a_ids[-1], bogus_tok] + ids_b, [(0, 2), (1, len(ids_b))])
    # Token 0 of l2 is Prompt A's verified step-2 prediction; l2[-1] is Prompt B's prefill prediction!
    paged_a_ids.append(int(l2[0].argmax().item()))
    paged_b_ids = [int(l2[-1].argmax().item())]

    # Step 3: SPECULATIVE ROLLBACK on Prompt A (reject bogus_tok -> rollback ctx_len by 1!)
    mgr.rollback(0, len(ids_a) + 1)

    # Step 4..N: Concurrent Continuous-Batch Decode for BOTH Prompt A & Prompt B!
    # Catch up Prompt B to step 2 while Prompt A advances to step 3..N
    last_a_logits = l2[0]
    last_b_logits = l2[-1]
    while len(paged_a_ids) < decode_steps or len(paged_b_ids) < decode_steps:
        batch_toks: list[int] = []
        batch_reqs: list[tuple[int, int]] = []
        idx_a = idx_b = -1
        if len(paged_a_ids) < decode_steps:
            idx_a = len(batch_toks)
            batch_toks.append(paged_a_ids[-1])
            batch_reqs.append((0, 1))
        if len(paged_b_ids) < decode_steps:
            idx_b = len(batch_toks)
            batch_toks.append(paged_b_ids[-1])
            batch_reqs.append((1, 1))
        lb = paged_step(batch_toks, batch_reqs)
        if idx_a != -1:
            last_a_logits = lb[idx_a]
            paged_a_ids.append(int(last_a_logits.argmax().item()))
        if idx_b != -1:
            last_b_logits = lb[idx_b]
            paged_b_ids.append(int(last_b_logits.argmax().item()))

    cos_a, diff_a = torch_compare(last_a_logits, gold_a_last)
    cos_b, diff_b = torch_compare(last_b_logits, gold_b_last)
    text_a = tok.decode(paged_a_ids)
    text_b = tok.decode(paged_b_ids)
    print(f"[Prompt A Continuous Batch + SpecRollback] CosSim={cos_a:.6f}, MaxDiff={diff_a:.2e} | {prompt_a!r} -> {text_a!r}")
    print(f"[Prompt B Mixed-Batch Prefill + Decode]    CosSim={cos_b:.6f}, MaxDiff={diff_b:.2e} | {prompt_b!r} -> {text_b!r}")

    assert paged_a_ids == gold_a_ids, f"Prompt A mismatch: {paged_a_ids} vs {gold_a_ids}"
    assert paged_b_ids == gold_b_ids, f"Prompt B mismatch: {paged_b_ids} vs {gold_b_ids}"
    assert cos_a > 0.999999 and diff_a < 1e-4
    assert cos_b > 0.999999 and diff_b < 1e-4
    return {
        "cos_a": cos_a,
        "diff_a": diff_a,
        "cos_b": cos_b,
        "diff_b": diff_b,
        "text_a": text_a,
        "text_b": text_b,
        "weight_plan_entries": wp_entries,
        "bc_kb": bc_kb,
    }


if __name__ == "__main__":
    run_qwen3_28l_paged_serving()
    print("=== REAL 28-LAYER QWEN3-0.6B PAGED CONTINUOUS BATCHING + SPECULATIVE ROLLBACK PASSED ===")
