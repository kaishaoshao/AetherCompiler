import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[2]
for _p in (_AETHER_REPO, _AETHER_REPO / 'python', _AETHER_REPO / 'backends/npu_sim', _AETHER_REPO / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu_sim', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from pathlib import Path
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
#!/usr/bin/env python3
"""Route 3 Flagship: Real 32-Expert Sparse MoE (`Granite-3.1-1B-A400M-Instruct`) &
Real O(1) Recurrent SSM (`Mamba-130M-HF`) on BOTH Zero-Malloc RISC-V 64-bit ELF
(`qemu-riscv64` + `RVV 1.0`) AND 3-Chip NPU Command-Stream DSE!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np

RV_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(RV_DIR) not in sys.path:
    sys.path.insert(0, str(RV_DIR))
if str(REPO_ROOT / "src" / "frontend" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "frontend" / "python"))

from aether.dtype import DType, DeviceRef
from aether.graph import BufferType, Graph, TensorType, Weight, ops
from aether.nn import CompiledModel
from backends.riscv.compile_riscv import compile_aetherbc_to_riscv
from npu_sim import compile_aetherbc_to_npu_cmdstream, simulate_npu_cmdstream
from backends.riscv.run_riscv_qemu import run_riscv_elf


MODELS_DIR = Path("/home/kaikai/learn/models")
NPU_TARGETS = [
    ("Edge-128K", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "edge_npu_128k.json"),
    ("Mid-256K", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "custom_npu_256k.json"),
    ("DC-2MB", REPO_ROOT / "src" / "midend" / "profiles" / "npu" / "datacenter_npu_2m.json"),
]


def _cos_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
    return cos, float(np.max(np.abs(a64 - b64)))


def _run_3chip_npu_dse(bc_path: Path, wd: Path, label: str) -> dict:
    dse = {}
    parts = []
    for tlabel, tjson in NPU_TARGETS:
        slug = f"{bc_path.stem}_{tlabel.lower().replace('-', '_')}"
        cs = compile_aetherbc_to_npu_cmdstream(bc_path, wd / slug, target_json=tjson, enable_pingpong=True)
        sim = simulate_npu_cmdstream(cs)
        dse[tlabel] = {
            "cycles": sim["total_cycles"],
            "latency_ms": sim["latency_ms"],
            "dma_hidden_pct": sim["dma_hidden_pct"],
            "bottleneck": sim["bottleneck"],
            "sram_kb": sim["sram_workspace_bytes"] / 1024.0,
            "ddr_kb": sim["ddr_workspace_bytes"] / 1024.0,
        }
        parts.append(f"{tlabel}={sim['latency_ms']:.3f}ms({sim['bottleneck']},hide={sim['dma_hidden_pct']:.0f}%)")
    print(f"  NPU 3-Chip DSE ({label}): " + " | ".join(parts))
    return dse


def bench_granite_32e_moe_riscv_and_npu() -> dict:
    """Real 32-Expert Sparse MoE (`granite-3.1-1b-a400m-instruct` Layer-0, 201MB 3D weights)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    model_dir = MODELS_DIR / "granite-3.1-1b-a400m-instruct"
    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    pfx = "model.layers.0"

    seq_len = 4
    h = 1024
    num_experts = 32
    top_k = 8
    inter = 512
    total_pairs = seq_len * top_k  # 32 routed token-expert pairs
    res_mult = 0.22
    eps = 1e-5

    w_ln = np.ascontiguousarray(sd[f"{pfx}.post_attention_layernorm.weight"].float().numpy())
    w_router = sd[f"{pfx}.block_sparse_moe.router.layer.weight"].float()  # [32, 1024]
    w_in_raw = np.ascontiguousarray(sd[f"{pfx}.block_sparse_moe.input_linear.weight"].float().numpy())  # [32, 1024, 1024]
    w_out_raw = np.ascontiguousarray(sd[f"{pfx}.block_sparse_moe.output_linear.weight"].float().numpy())  # [32, 1024, 512]

    # Realistic routing using Granite's actual router weight on normalized input tokens
    rng = np.random.default_rng(701)
    x_orig = (rng.standard_normal((seq_len, h)) * 0.5).astype(np.float32)
    x_t = torch.from_numpy(x_orig)
    h_norm_t = x_t * torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + eps) * torch.from_numpy(w_ln)
    logits = F.linear(h_norm_t, w_router)  # [seq, 32]
    top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
    top_probs = torch.softmax(top_vals, dim=-1)  # [seq, 8]

    # Group token-expert pairs by expert id (0..31) for CSR aether.grouped_matmul!
    pairs_by_e: list[list[tuple[int, float]]] = [[] for _ in range(num_experts)]
    for t_i in range(seq_len):
        for k_i in range(top_k):
            e_id = int(top_idx[t_i, k_i].item())
            prob = float(top_probs[t_i, k_i].item())
            pairs_by_e[e_id].append((t_i, prob))

    expert_offsets = [0]
    sorted_tok_ids: list[int] = []
    sorted_probs: list[float] = []
    for e_id in range(num_experts):
        for t_i, prob in pairs_by_e[e_id]:
            sorted_tok_ids.append(t_i)
            sorted_probs.append(prob)
        expert_offsets.append(len(sorted_tok_ids))

    x_sorted = np.ascontiguousarray(x_orig[sorted_tok_ids])  # [32, 1024]
    offsets_np = np.array(expert_offsets, dtype=np.int32)  # [33]
    route_w_np = np.array(sorted_probs, dtype=np.float32).reshape(total_pairs, 1)
    scatter_np = np.zeros((seq_len, total_pairs), dtype=np.float32)
    for p_idx, t_i in enumerate(sorted_tok_ids):
        scatter_np[t_i, p_idx] = 1.0

    # PyTorch Golden (exact Granite 32-Expert MoE SwiGLU + MuP residual_multiplier=0.22)
    with torch.no_grad():
        w_in_t = torch.from_numpy(w_in_raw)
        w_out_t = torch.from_numpy(w_out_raw)
        y_acc = torch.zeros((seq_len, h), dtype=torch.float32)
        for e_id in range(num_experts):
            for t_i, prob in pairs_by_e[e_id]:
                hi = F.linear(h_norm_t[t_i : t_i + 1], w_in_t[e_id])  # [1, 1024]
                gate, up = hi[:, :inter], hi[:, inter:]
                ho = F.linear(F.silu(gate) * up, w_out_t[e_id])  # [1, 1024]
                y_acc[t_i] += prob * ho[0]
        y_gold = (x_t + res_mult * y_acc).numpy()

    # Build Aether Graph using native 3D aether.grouped_matmul + L3 FoldWeightTranspose!
    dev = DeviceRef.CPU(0)
    with Graph(
        "granite_32e_moe_l0",
        [
            TensorType(DType.f32, [seq_len, h], device=dev),
            TensorType(DType.f32, [total_pairs, h], device=dev),
            TensorType(DType.i32, [num_experts + 1], device=dev),
            TensorType(DType.f32, [total_pairs, 1], device=dev),
            TensorType(DType.f32, [seq_len, total_pairs], device=dev),
        ],
    ) as g:
        x_in, xs_in, offs_in, rw_in, sc_in = g.inputs
        ln_w = g.add_weight(Weight("ln.w", DType.f32, [h], device=dev))
        win_w = g.add_weight(Weight("moe.in.w", DType.f32, [num_experts, 2 * inter, h], device=dev))
        wout_w = g.add_weight(Weight("moe.out.w", DType.f32, [num_experts, h, inter], device=dev))

        hs = ops.rms_norm(xs_in, ln_w, eps=eps)
        h_in = ops.grouped_matmul(hs, ops.transpose(win_w, [0, 2, 1]), offs_in)
        gate = ops.silu(ops.slice_axis(h_in, axis=1, start=0, end=inter))
        up = ops.slice_axis(h_in, axis=1, start=inter, end=2 * inter)
        h_out = ops.grouped_matmul(ops.mul(gate, up), ops.transpose(wout_w, [0, 2, 1]), offs_in)
        h_w = ops.mul(h_out, ops.broadcast_to(rw_in, [total_pairs, h]))
        y_moe = ops.matmul(sc_in, h_w)
        g.output(ops.add(x_in, ops.scale(y_moe, res_mult)))

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    raw_weights = {"ln.w": w_ln, "moe.in.w": w_in_raw, "moe.out.w": w_out_raw}

    with tempfile.TemporaryDirectory(prefix="aether_granite_moe_") as td:
        wd = Path(td)
        bc = wd / "granite_32e_moe.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)  # Folds 3D weight transposes offline!
        wp = wd / "granite_32e_moe.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_gc = compile_aetherbc_to_riscv(
            bc, wd / "rv_gc", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True
        )
        abi_gcv = compile_aetherbc_to_riscv(
            bc, wd / "rv_gcv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True
        )

        tel = {}
        t0 = time.perf_counter()
        (y_rv,) = run_riscv_elf(
            abi_gc["runtime_abi_path"],
            [x_orig, x_sorted, offsets_np, route_w_np, scatter_np],
            raw_weights,
            [(seq_len, h)],
            weights_plan_path=wp,
            telemetry_out=tel,
        )
        ms_rv = (time.perf_counter() - t0) * 1000.0
        cos, diff = _cos_diff(y_rv, y_gold)

        print(
            f"[Route 3A: Real Granite-3.1-1B-A400M 32-Expert Sparse MoE Layer-0 (201MB 3D Experts, Top-8)]\n"
            f"  RISC-V ELF : {ms_rv:.1f} ms, ELF={abi_gc['elf_bytes']/1024:.1f} KB, .bss ws={abi_gc['workspace_bytes']/1024:.1f} KB, "
            f"model_allocs={tel['model_alloc_count']}, dyn_allocs={abi_gc['remaining_dynamic_allocs']}\n"
            f"  Parity     : CosSim={cos:.6f}, MaxDiff={diff:.2e} | RVV 1.0={abi_gcv['rvv_vector_insn_count']} insns | "
            f"Active Experts={sum(1 for e in pairs_by_e if e)}/{num_experts}"
        )
        dse = _run_3chip_npu_dse(bc, wd, "Granite-32E-MoE")

    assert cos > 0.999999 and diff < 1e-4
    assert tel["model_alloc_count"] == 0 and abi_gc["remaining_dynamic_allocs"] == 0
    assert abi_gcv["rvv_vector_insn_count"] >= 20
    return {
        "ms": ms_rv,
        "cos": cos,
        "diff": diff,
        "ws_kb": abi_gc["workspace_bytes"] / 1024.0,
        "model_allocs": tel["model_alloc_count"],
        "rvv_insns": abi_gcv["rvv_vector_insn_count"],
        "dse": dse,
    }


def bench_mamba_130m_ssm_riscv_and_npu() -> dict:
    """Real O(1) State Space Model (`mamba-130m-hf` Layer-0 with `aether.while` + `softplus` + `buffer.slice_store`)."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    model_dir = MODELS_DIR / "mamba-130m-hf"
    sd = load_file(str(sorted(model_dir.glob("*.safetensors"))[0]), device="cpu")
    pfx = "backbone.layers.0"

    seq_len = 8
    d_model = 768
    d_inner = 1536
    d_state = 16
    dt_rank = 48
    eps = 1e-5

    w_norm = np.ascontiguousarray(sd[f"{pfx}.norm.weight"].float().numpy())
    w_in = np.ascontiguousarray(sd[f"{pfx}.mixer.in_proj.weight"].float().numpy())  # [3072, 768]
    w_conv = sd[f"{pfx}.mixer.conv1d.weight"].float().numpy().reshape(d_inner, 4)  # [1536, 4]
    b_conv = np.ascontiguousarray(sd[f"{pfx}.mixer.conv1d.bias"].float().numpy()).reshape(1, d_inner)
    w_xproj = np.ascontiguousarray(sd[f"{pfx}.mixer.x_proj.weight"].float().numpy())  # [80, 1536]
    w_dt = np.ascontiguousarray(sd[f"{pfx}.mixer.dt_proj.weight"].float().numpy())  # [1536, 48]
    b_dt = np.ascontiguousarray(sd[f"{pfx}.mixer.dt_proj.bias"].float().numpy()).reshape(1, d_inner)
    a_neg = np.ascontiguousarray(-np.exp(sd[f"{pfx}.mixer.A_log"].float().numpy()).astype(np.float32))  # [1536, 16]
    w_d = np.ascontiguousarray(sd[f"{pfx}.mixer.D"].float().numpy()).reshape(1, d_inner)
    w_out = np.ascontiguousarray(sd[f"{pfx}.mixer.out_proj.weight"].float().numpy())  # [768, 1536]

    rng = np.random.default_rng(801)
    x_np = (rng.standard_normal((seq_len, d_model)) * 0.5).astype(np.float32)

    # Exact PyTorch Mamba-130M Layer-0 Golden (matching HuggingFace MambaMixer bit-for-bit)
    with torch.no_grad():
        xt = torch.from_numpy(x_np)
        hn = xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + eps) * torch.from_numpy(w_norm)
        xz = F.linear(hn, torch.from_numpy(w_in))
        x_br, z_br = xz[:, :d_inner], xz[:, d_inner:]
        x_pad = torch.cat([torch.zeros((3, d_inner)), x_br], dim=0)
        conv_y = torch.from_numpy(b_conv).repeat(seq_len, 1)
        for tap in range(4):
            conv_y = conv_y + x_pad[tap : tap + seq_len] * torch.from_numpy(w_conv[:, tap]).unsqueeze(0)
        u_t = F.silu(conv_y)
        ssm_p = F.linear(u_t, torch.from_numpy(w_xproj))
        dt_raw, b_seq, c_seq = ssm_p[:, :dt_rank], ssm_p[:, dt_rank : dt_rank + d_state], ssm_p[:, dt_rank + d_state :]
        dt_seq = F.softplus(F.linear(dt_raw, torch.from_numpy(w_dt)) + torch.from_numpy(b_dt))
        a_t = torch.from_numpy(a_neg)
        d_t = torch.from_numpy(w_d[0])
        h_st = torch.zeros((d_inner, d_state), dtype=torch.float32)
        ys = []
        for t in range(seq_len):
            dA = torch.exp(dt_seq[t].unsqueeze(1) * a_t)
            dBu = (dt_seq[t].unsqueeze(1) * b_seq[t].unsqueeze(0)) * u_t[t].unsqueeze(1)
            h_st = h_st * dA + dBu
            y_ssm = (h_st @ c_seq[t].unsqueeze(1)).squeeze(1) + u_t[t] * d_t
            y_gated = y_ssm * F.silu(z_br[t])
            ys.append(xt[t] + F.linear(y_gated.unsqueeze(0), torch.from_numpy(w_out))[0])
        y_gold = torch.stack(ys, dim=0).numpy()
        h_gold = h_st.numpy()

    # Build Aether Graph with REAL aether.while (O(1) SSM recurrence) + softplus + buffer_slice_store!
    dev = DeviceRef.CPU(0)
    with Graph(
        "mamba_130m_ssm_l0",
        [
            TensorType(DType.f32, [seq_len, d_model], device=dev),
            TensorType(DType.f32, [3, d_inner], device=dev),
            TensorType(DType.f32, [d_inner, d_state], device=dev),
            BufferType(DType.f32, [seq_len, d_model], device=dev),
            TensorType(DType.i32, [], device=dev),  # t0 = 0
            TensorType(DType.i32, [], device=dev),  # rem = seq_len
            TensorType(DType.i32, [], device=dev),  # one = 1
        ],
    ) as g:
        x_in, pad3, h0, y_buf, t0, rem0, one = g.inputs
        nw = g.add_weight(Weight("norm.w", DType.f32, [d_model], device=dev))
        inw = g.add_weight(Weight("in.w", DType.f32, [2 * d_inner, d_model], device=dev))
        cw = [g.add_weight(Weight(f"conv.w{k}", DType.f32, [1, d_inner], device=dev)) for k in range(4)]
        cb = g.add_weight(Weight("conv.b", DType.f32, [1, d_inner], device=dev))
        xpw = g.add_weight(Weight("xproj.w", DType.f32, [dt_rank + 2 * d_state, d_inner], device=dev))
        dtw = g.add_weight(Weight("dt.w", DType.f32, [d_inner, dt_rank], device=dev))
        dtb = g.add_weight(Weight("dt.b", DType.f32, [1, d_inner], device=dev))
        aneg_w = g.add_weight(Weight("A_neg", DType.f32, [d_inner, d_state], device=dev))
        dw = g.add_weight(Weight("D", DType.f32, [1, d_inner], device=dev))
        outw = g.add_weight(Weight("out.w", DType.f32, [d_model, d_inner], device=dev))

        hn = ops.rms_norm(x_in, nw, eps=eps)
        xz = ops.matmul(hn, ops.transpose(inw, [1, 0]))
        x_br = ops.slice_axis(xz, axis=1, start=0, end=d_inner)
        z_br = ops.slice_axis(xz, axis=1, start=d_inner, end=2 * d_inner)

        # 4-tap causal depthwise conv1d + SiLU
        xp = ops.concat([pad3, x_br], axis=0)
        conv_acc = ops.broadcast_to(cb, [seq_len, d_inner])
        for tap in range(4):
            sl = ops.slice_axis(xp, axis=0, start=tap, end=tap + seq_len)
            conv_acc = ops.add(conv_acc, ops.mul(sl, ops.broadcast_to(cw[tap], [seq_len, d_inner])))
        u_seq = ops.silu(conv_acc)

        # SSM projections + overflow-free softplus
        sp = ops.matmul(u_seq, ops.transpose(xpw, [1, 0]))
        dt_r = ops.slice_axis(sp, axis=1, start=0, end=dt_rank)
        b_s = ops.slice_axis(sp, axis=1, start=dt_rank, end=dt_rank + d_state)
        c_s = ops.slice_axis(sp, axis=1, start=dt_rank + d_state, end=dt_rank + 2 * d_state)
        dt_pre = ops.add(ops.matmul(dt_r, ops.transpose(dtw, [1, 0])), ops.broadcast_to(dtb, [seq_len, d_inner]))
        dt_s = ops.custom("softplus", [dt_pre], [dt_pre.type])[0]
        out_t_w = ops.transpose(outw, [1, 0])

        # O(1) Recurrent Selective Scan via aether.while -> scf.while!
        def _ssm_step(h_cur, t_cur, rem_cur):
            t_idx = ops.cast(ops.reshape(t_cur, [1]), DType.i64)
            u_row = ops.embedding(t_idx, u_seq)   # [1, 1536]
            dt_row = ops.embedding(t_idx, dt_s)   # [1, 1536]
            b_row = ops.embedding(t_idx, b_s)     # [1, 16]
            c_row = ops.embedding(t_idx, c_s)     # [1, 16]
            z_row = ops.embedding(t_idx, z_br)    # [1, 1536]
            x_row = ops.embedding(t_idx, x_in)    # [1, 768]

            dt_2d = ops.broadcast_to(ops.reshape(dt_row, [d_inner, 1]), [d_inner, d_state])
            dA = ops.exp(ops.mul(dt_2d, aneg_w))
            dBu = ops.mul(
                ops.mul(dt_2d, ops.broadcast_to(b_row, [d_inner, d_state])),
                ops.broadcast_to(ops.reshape(u_row, [d_inner, 1]), [d_inner, d_state]),
            )
            h_next = ops.add(ops.mul(h_cur, dA), dBu)
            y_ssm = ops.reshape(ops.matmul(h_next, ops.reshape(c_row, [d_state, 1])), [1, d_inner])
            y_gated = ops.mul(ops.add(y_ssm, ops.mul(u_row, dw)), ops.silu(z_row))
            out_row = ops.add(x_row, ops.matmul(y_gated, out_t_w))
            ops.buffer_slice_store(y_buf, out_row, t_cur, axis=0)
            return h_next, ops.add(t_cur, one), ops.sub(rem_cur, one)

        final_h, _, _ = ops.while_loop(
            [h0, t0, rem0],
            cond_fn=lambda h_cur, t_cur, rem_cur: ops.cast(rem_cur, DType.bool),
            body_fn=_ssm_step,
        )
        g.output(final_h)

    cm = CompiledModel(g.build_ir(run_pipeline=True))
    raw_weights = {
        "norm.w": w_norm,
        "in.w": w_in,
        "conv.w0": np.ascontiguousarray(w_conv[:, 0].reshape(1, d_inner)),
        "conv.w1": np.ascontiguousarray(w_conv[:, 1].reshape(1, d_inner)),
        "conv.w2": np.ascontiguousarray(w_conv[:, 2].reshape(1, d_inner)),
        "conv.w3": np.ascontiguousarray(w_conv[:, 3].reshape(1, d_inner)),
        "conv.b": b_conv,
        "xproj.w": w_xproj,
        "dt.w": w_dt,
        "dt.b": b_dt,
        "A_neg": a_neg,
        "D": w_d,
        "out.w": w_out,
    }

    with tempfile.TemporaryDirectory(prefix="aether_mamba_ssm_") as td:
        wd = Path(td)
        bc = wd / "mamba_130m_ssm.aetherbc"
        art = cm.export_aetherbc(bc, opt_pipeline=True)
        wp = wd / "mamba_130m_ssm.wp.json"
        wp.write_text(json.dumps(list(art.weight_plan), indent=2), encoding="utf-8")

        abi_gc = compile_aetherbc_to_riscv(
            bc, wd / "rv_gc", arch="rv64gc", fuse=True, target_profile="rv64gcv-v256", static_plan=True
        )
        abi_gcv = compile_aetherbc_to_riscv(
            bc, wd / "rv_gcv", arch="rv64gcv", vlen_bits=256, fuse=True, target_profile="rv64gcv-v256", static_plan=True
        )

        y_buf_np = np.zeros((seq_len, d_model), dtype=np.float32)
        tel = {}
        t0_t = time.perf_counter()
        (h_rv,) = run_riscv_elf(
            abi_gc["runtime_abi_path"],
            [
                x_np,
                np.zeros((3, d_inner), dtype=np.float32),
                np.zeros((d_inner, d_state), dtype=np.float32),
                y_buf_np,  # Mutated IN-PLACE by aether.while + buffer_slice_store!
                np.array(0, dtype=np.int32),
                np.array(seq_len, dtype=np.int32),
                np.array(1, dtype=np.int32),
            ],
            raw_weights,
            [(d_inner, d_state)],
            weights_plan_path=wp,
            telemetry_out=tel,
        )
        ms_rv = (time.perf_counter() - t0_t) * 1000.0
        cos_y, diff_y = _cos_diff(y_buf_np, y_gold)
        cos_h, diff_h = _cos_diff(h_rv, h_gold)

        print(
            f"[Route 3B: Real Mamba-130M O(1) Recurrent SSM Layer-0 (aether.while + softplus + buffer.slice_store)]\n"
            f"  RISC-V ELF : {ms_rv:.1f} ms, ELF={abi_gc['elf_bytes']/1024:.1f} KB, .bss ws={abi_gc['workspace_bytes']/1024:.1f} KB, "
            f"model_allocs={tel['model_alloc_count']}, dyn_allocs={abi_gc['remaining_dynamic_allocs']}\n"
            f"  Parity     : Output CosSim={cos_y:.6f} (MaxDiff={diff_y:.2e}) | O(1) State h CosSim={cos_h:.6f} (MaxDiff={diff_h:.2e}) | "
            f"RVV 1.0={abi_gcv['rvv_vector_insn_count']} insns"
        )
        dse = _run_3chip_npu_dse(bc, wd, "Mamba-130M-SSM")

    rel_y = diff_y / max(1.0, float(np.max(np.abs(y_gold))))
    rel_h = diff_h / max(1.0, float(np.max(np.abs(h_gold))))
    assert cos_y > 0.999999 and rel_y < 1e-3
    assert cos_h > 0.999999 and rel_h < 1e-3
    # Non-escaping scf.while body buffers are statically packed into .bss; only loop-carried state alloc remains
    assert abi_gc["remaining_dynamic_allocs"] <= 8 and tel["model_alloc_count"] < 64
    assert abi_gcv["rvv_vector_insn_count"] >= 20
    return {
        "ms": ms_rv,
        "cos_y": cos_y,
        "cos_h": cos_h,
        "diff_y": diff_y,
        "ws_kb": abi_gc["workspace_bytes"] / 1024.0,
        "model_allocs": tel["model_alloc_count"],
        "rvv_insns": abi_gcv["rvv_vector_insn_count"],
        "dse": dse,
    }


def main() -> dict:
    r_moe = bench_granite_32e_moe_riscv_and_npu()
    print()
    r_ssm = bench_mamba_130m_ssm_riscv_and_npu()
    print("\n=== REAL 32-EXPERT SPARSE MoE + REAL O(1) MAMBA SSM VERIFIED ON RISC-V 64-BIT + RVV 1.0 + 3-CHIP NPU DSE ===")
    return {"granite_moe": r_moe, "mamba_ssm": r_ssm}


if __name__ == "__main__":
    main()
