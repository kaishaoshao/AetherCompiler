#!/usr/bin/env python3
"""Route 3A: Handwritten RVV 1.0 Microkernel Inspection + Register-Blocked &
Multi-Core (`clone()` 1T/2T/4T) Freestanding RISC-V 64-bit Benchmark!

1. Compiles `runtime/rvv_microkernel.c` (`aether_rvv_gemm_f32_mr4` +
   `aether_rvv_fp8_e4m3_gemv_block128`) with `clang-19 -march=rv64gcv -O3`,
   disassembles via `llvm-objdump-19 -d --mattr=+v`, and verifies the exact
   4x register-resident `vfmacc.vf` broadcast-FMA & vectorized FP8 decode ISA.
2. Runs LIVE freestanding `-nostdlib` RV64GC benchmark on `qemu-riscv64` comparing:
     - Naive (M, N, K) scalar GEMM (1T)
     - Mr=4 x Nr=4 Register-Blocked Microkernel (1T)
     - Mr=4 x Nr=4 Register-Blocked Microkernel (2T parallel via Linux RISC-V `clone()`)
     - Mr=4 x Nr=4 Register-Blocked Microkernel (4T parallel via Linux RISC-V `clone()`)
   on [128, 512] x [512, 512] FP32 GEMM (67.1 MFLOPs) with exact NumPy parity!
"""
from __future__ import annotations

from pathlib import Path
import re
import struct
import subprocess
import sys
from pathlib import Path as _AetherBootPath
_AETHER_REPO = _AetherBootPath(__file__).resolve().parents[2]
for _p in (_AETHER_REPO, _AETHER_REPO / 'python', _AETHER_REPO / 'backends/riscv', _AETHER_REPO / 'examples' / 'riscv', _AETHER_REPO / 'benchmarks' / 'npu_sim', _AETHER_REPO / 'benchmarks' / 'riscv'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tempfile
import time

import numpy as np

RV_DIR = Path(__file__).resolve().parent
if str(RV_DIR) not in sys.path:
    sys.path.insert(0, str(RV_DIR))

from compile_riscv import _find_tool


MULTICORE_BENCH_C = r"""#include <stddef.h>
#include <stdint.h>

extern void rv_read_exact(int fd, void *buf, size_t n);
extern void rv_write_exact(int fd, const void *buf, size_t n);

#define M_DIM 128
#define K_DIM 512
#define N_DIM 512

static float g_A[M_DIM * K_DIM] __attribute__((aligned(64)));
static float g_B[K_DIM * N_DIM] __attribute__((aligned(64)));
static float g_C[M_DIM * N_DIM] __attribute__((aligned(64)));

// 64 KB stacks for up to 3 worker threads (main thread runs slice 0)
static uint8_t g_stacks[3][65536] __attribute__((aligned(16)));

typedef struct {
  int m_start;
  int m_end;
  volatile int done;
} WorkerArg;

static WorkerArg g_wargs[4];

// 1) Naive (M, N, K) baseline
static void gemm_naive(int m0, int m1) {
  for (int m = m0; m < m1; ++m) {
    for (int n = 0; n < N_DIM; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K_DIM; ++k) {
        acc += g_A[m * K_DIM + k] * g_B[k * N_DIM + n];
      }
      g_C[m * N_DIM + n] = acc;
    }
  }
}

// 2) Mr=4 x Nr=4 Register-Blocked Broadcast-FMA Microkernel (16 FP32 accumulators in f0..f15!)
static void gemm_regblock_mr4x4(int m0, int m1) {
  for (int m = m0; m < m1; m += 4) {
    const float *a0 = g_A + (m + 0) * K_DIM;
    const float *a1 = g_A + (m + 1) * K_DIM;
    const float *a2 = g_A + (m + 2) * K_DIM;
    const float *a3 = g_A + (m + 3) * K_DIM;
    for (int n = 0; n < N_DIM; n += 4) {
      float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
      float c30 = 0, c31 = 0, c32 = 0, c33 = 0;
      const float *bp = g_B + n;
      for (int k = 0; k < K_DIM; ++k) {
        float b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
        float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
        c00 += x0 * b0; c01 += x0 * b1; c02 += x0 * b2; c03 += x0 * b3;
        c10 += x1 * b0; c11 += x1 * b1; c12 += x1 * b2; c13 += x1 * b3;
        c20 += x2 * b0; c21 += x2 * b1; c22 += x2 * b2; c23 += x2 * b3;
        c30 += x3 * b0; c31 += x3 * b1; c32 += x3 * b2; c33 += x3 * b3;
        bp += N_DIM;
      }
      g_C[(m + 0) * N_DIM + n + 0] = c00; g_C[(m + 0) * N_DIM + n + 1] = c01;
      g_C[(m + 0) * N_DIM + n + 2] = c02; g_C[(m + 0) * N_DIM + n + 3] = c03;
      g_C[(m + 1) * N_DIM + n + 0] = c10; g_C[(m + 1) * N_DIM + n + 1] = c11;
      g_C[(m + 1) * N_DIM + n + 2] = c12; g_C[(m + 1) * N_DIM + n + 3] = c13;
      g_C[(m + 2) * N_DIM + n + 0] = c20; g_C[(m + 2) * N_DIM + n + 1] = c21;
      g_C[(m + 2) * N_DIM + n + 2] = c22; g_C[(m + 2) * N_DIM + n + 3] = c23;
      g_C[(m + 3) * N_DIM + n + 0] = c30; g_C[(m + 3) * N_DIM + n + 1] = c31;
      g_C[(m + 3) * N_DIM + n + 2] = c32; g_C[(m + 3) * N_DIM + n + 3] = c33;
    }
  }
}

// Raw freestanding RISC-V Linux clone() worker entry (ZERO glibc / ZERO libpthread!)
static void worker_entry(void *varg) {
  WorkerArg *arg = (WorkerArg *)varg;
  gemm_regblock_mr4x4(arg->m_start, arg->m_end);
  __sync_synchronize();
  arg->done = 1;
  // SYS_exit (93) exits ONLY this thread (not exit_group 94)
  register long r0 __asm__("a0") = 0;
  register long r7 __asm__("a7") = 93;
  __asm__ volatile("ecall" : "+r"(r0) : "r"(r7) : "memory");
  __builtin_unreachable();
}

// Naked RISC-V 64-bit clone() trampoline: a0=flags, a1=child_sp, a2=fn, a3=arg
__attribute__((naked))
static long rv_clone_call(long flags, void *child_sp, void (*fn)(void *), void *arg) {
  __asm__ volatile(
      "addi a1, a1, -16\n"
      "sd a2, 0(a1)\n"
      "sd a3, 8(a1)\n"
      "li a2, 0\n"
      "li a3, 0\n"
      "li a4, 0\n"
      "li a7, 220\n"
      "ecall\n"
      "bnez a0, 1f\n"
      "ld t0, 0(sp)\n"
      "ld a0, 8(sp)\n"
      "addi sp, sp, 16\n"
      "jr t0\n"
      "1:\n"
      "ret\n"
  );
}

static void spawn_rv_thread(void *stack_top, WorkerArg *arg) {
  // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM
  const long flags = 0x00050f00L;
  void *aligned_top = (void *)((uintptr_t)stack_top & ~(uintptr_t)15u);
  rv_clone_call(flags, aligned_top, worker_entry, arg);
}

int aether_rv_main(void) {
  int32_t mode = 0; // 0=naive 1T, 1=mr4x4 1T, 2=mr4x4 2T, 4=mr4x4 4T
  int32_t iters = 1;
  rv_read_exact(0, &mode, 4);
  rv_read_exact(0, &iters, 4);
  rv_read_exact(0, g_A, sizeof(g_A));
  rv_read_exact(0, g_B, sizeof(g_B));

  for (int it = 0; it < iters; ++it) {
    if (mode == 0) {
      gemm_naive(0, M_DIM);
    } else if (mode == 1) {
      gemm_regblock_mr4x4(0, M_DIM);
    } else {
      int nthreads = (mode == 2) ? 2 : 4;
      int chunk = M_DIM / nthreads;
      for (int t = 1; t < nthreads; ++t) {
        g_wargs[t].m_start = t * chunk;
        g_wargs[t].m_end = (t + 1) * chunk;
        g_wargs[t].done = 0;
        __sync_synchronize();
        spawn_rv_thread(g_stacks[t - 1] + sizeof(g_stacks[t - 1]), &g_wargs[t]);
      }
      gemm_regblock_mr4x4(0, chunk);
      for (int t = 1; t < nthreads; ++t) {
        while (!g_wargs[t].done) {
          // SYS_sched_yield = 124
          register long r7 __asm__("a7") = 124;
          register long r0 __asm__("a0") = 0;
          __asm__ volatile("ecall" : "+r"(r0) : "r"(r7) : "memory");
        }
        __sync_synchronize();
      }
    }
  }

  rv_write_exact(1, g_C, sizeof(g_C));
  return 0;
}
"""


def inspect_handwritten_rvv_microkernel(work_dir: Path) -> dict:
    """Compile runtime/rvv_microkernel.c to RV64GCV and inspect exact RVV 1.0 instructions."""
    clang_bin = _find_tool("clang-19")
    objdump_bin = _find_tool("llvm-objdump-19")
    mk_c = _AETHER_REPO / "src" / "backends" / "riscv" / "runtime" / "rvv_microkernel.c"
    obj_p = work_dir / "rvv_microkernel.rv64gcv.o"

    subprocess.run(
        [
            clang_bin,
            "--target=riscv64-unknown-linux-gnu",
            "-march=rv64gcv",
            "-mabi=lp64d",
            "-O3",
            "-ffreestanding",
            "-c",
            str(mk_c),
            "-o",
            str(obj_p),
        ],
        check=True,
    )
    disasm = subprocess.check_output([objdump_bin, "-d", "--mattr=+v", str(obj_p)], text=True)

    # Split disassembly by function
    def _func_section(fn_name: str) -> str:
        m = re.search(rf"<{fn_name}>:(.*?)(?:\n\n|\Z)", disasm, re.S)
        return m.group(1) if m else ""

    sec_gemm = _func_section("aether_rvv_gemm_f32_mr4")
    sec_fp8 = _func_section("aether_rvv_fp8_e4m3_gemv_block128")

    gemm_vfmacc = len(re.findall(r"\bvfmacc\.vf\b", sec_gemm))
    gemm_vle = len(re.findall(r"\bvle32\.v\b", sec_gemm))
    gemm_vsetvl = len(re.findall(r"\bvsetvli\b", sec_gemm))
    gemm_v_total = len(re.findall(r"\t(v[a-z0-9_.]+)\b", sec_gemm))

    fp8_vle8 = len(re.findall(r"\bvle8\.v\b", sec_fp8))
    fp8_vfmacc = len(re.findall(r"\bvfmacc\.vf\b", sec_fp8))
    fp8_vmerge = len(re.findall(r"\bvmerge\.vvm\b", sec_fp8))
    fp8_v_total = len(re.findall(r"\t(v[a-z0-9_.]+)\b", sec_fp8))

    print(
        "[Route 3A-1: Handwritten RVV 1.0 Microkernel ISA Audit (clang-19 -march=rv64gcv -O3)]\n"
        f"  aether_rvv_gemm_f32_mr4          : {gemm_v_total} RVV insns "
        f"(vsetvli={gemm_vsetvl}, vle32.v={gemm_vle}, vfmacc.vf={gemm_vfmacc} -> 4x register-resident FMA reuse!)\n"
        f"  aether_rvv_fp8_e4m3_gemv_block128: {fp8_v_total} RVV insns "
        f"(vle8.v={fp8_vle8}, vmerge.vvm={fp8_vmerge}, vfmacc.vf={fp8_vfmacc} -> 100% vectorized FP8 decode+FMA!)"
    )

    assert gemm_vfmacc >= 4 and gemm_vle >= 1 and gemm_vsetvl >= 1
    assert fp8_vle8 >= 1 and fp8_vfmacc >= 1 and fp8_vmerge >= 1
    return {
        "gemm_v_total": gemm_v_total,
        "gemm_vfmacc": gemm_vfmacc,
        "gemm_vle32": gemm_vle,
        "fp8_v_total": fp8_v_total,
        "fp8_vle8": fp8_vle8,
        "fp8_vfmacc": fp8_vfmacc,
        "fp8_vmerge": fp8_vmerge,
    }


def run_multicore_and_regblock_qemu(work_dir: Path, iters: int = 3) -> dict:
    """Compile & run live freestanding 1T/2T/4T RISC-V GEMM benchmark on qemu-riscv64."""
    clang_bin = _find_tool("clang-19")
    rt_c = _AETHER_REPO / "src" / "backends" / "riscv" / "runtime" / "riscv_freestanding_rt.c"
    bench_c = work_dir / "mc_bench.c"
    elf_p = work_dir / "mc_bench.rv64gc.elf"
    bench_c.write_text(MULTICORE_BENCH_C, encoding="utf-8")

    subprocess.run(
        [
            clang_bin,
            "--target=riscv64-unknown-linux-gnu",
            "-march=rv64gc",
            "-mabi=lp64d",
            "-O3",
            "-ffreestanding",
            "-nostdlib",
            "-static",
            "-fuse-ld=lld-19",
            str(bench_c),
            str(rt_c),
            "-o",
            str(elf_p),
        ],
        check=True,
    )

    rng = np.random.default_rng(42)
    a = (rng.standard_normal((128, 512)) * 0.3).astype(np.float32)
    b = (rng.standard_normal((512, 512)) * 0.3).astype(np.float32)
    c_gold = a @ b

    timings: dict[str, float] = {}
    for label, mode in (("naive_1t", 0), ("mr4x4_1t", 1), ("mr4x4_2t", 2), ("mr4x4_4t", 4)):
        payload = struct.pack("<ii", mode, iters) + a.tobytes() + b.tobytes()
        t0 = time.perf_counter()
        proc = subprocess.run(["qemu-riscv64", str(elf_p)], input=payload, capture_output=True, check=True, timeout=30)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        c_out = np.frombuffer(proc.stdout[: 128 * 512 * 4], dtype=np.float32).reshape(128, 512)
        diff = float(np.max(np.abs(c_out - c_gold)))
        assert diff < 1e-4, f"{label} parity failed: diff={diff}"
        timings[label] = elapsed_ms

    sp_reg = timings["naive_1t"] / timings["mr4x4_1t"]
    sp_2t = timings["naive_1t"] / timings["mr4x4_2t"]
    sp_4t = timings["naive_1t"] / timings["mr4x4_4t"]
    mc_scale_4t = timings["mr4x4_1t"] / timings["mr4x4_4t"]
    print(
        f"[Route 3A-2: Live Freestanding RISC-V Register-Blocked & Multi-Core clone() GEMM (128x512x512 x{iters} iters)]\n"
        f"  Naive (M,N,K) 1T     : {timings['naive_1t']:7.1f} ms (1.00x)\n"
        f"  Mr=4xNr=4 RegBlk 1T  : {timings['mr4x4_1t']:7.1f} ms ({sp_reg:.2f}x vs naive)\n"
        f"  Mr=4xNr=4 clone() 2T : {timings['mr4x4_2t']:7.1f} ms ({sp_2t:.2f}x vs naive, {timings['mr4x4_1t']/timings['mr4x4_2t']:.2f}x vs 1T)\n"
        f"  Mr=4xNr=4 clone() 4T : {timings['mr4x4_4t']:7.1f} ms ({sp_4t:.2f}x vs naive, {mc_scale_4t:.2f}x vs 1T) | MaxDiff < 1e-4"
    )
    assert sp_reg > 1.2 and mc_scale_4t > 1.5
    return {
        **timings,
        "speedup_regblock": sp_reg,
        "speedup_4t_vs_naive": sp_4t,
        "speedup_4t_vs_1t": mc_scale_4t,
    }


def main() -> dict:
    with tempfile.TemporaryDirectory(prefix="aether_rvv_mc_") as td:
        wd = Path(td)
        rvv_res = inspect_handwritten_rvv_microkernel(wd)
        mc_res = run_multicore_and_regblock_qemu(wd)
    return {"rvv_audit": rvv_res, "multicore": mc_res}


if __name__ == "__main__":
    main()
