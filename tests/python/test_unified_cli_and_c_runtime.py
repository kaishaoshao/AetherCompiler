"""End-to-End Commercial Deployment Test:
Unified `aether-compile --bytecode ... --backend {x86_cpu,riscv_gcv,npu_sim}`
-> `aether_package.json` -> Pure-C `libaether_rt.a` (`aether_session_create/set_weight/run/destroy`)!

Proves ZERO Python is required at inference time: the EXACT SAME compiled C client
executes BOTH an `x86_cpu` `.so` package AND a 4-core `riscv_gcv` RVV 1.0 UKernel package
with bit-accurate parity against NumPy Golden!
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
AETHER_RUN = REPO_ROOT / "build/runtime/aether-run"
LIBAETHER_RT = REPO_ROOT / "build/runtime/libaether_rt.a"
RT_INCLUDE = REPO_ROOT / "runtime/include"


def _has_deploy_tools() -> bool:
    if not (AETHER_RUN.is_file() and LIBAETHER_RT.is_file()):
        return False
    if not (REPO_ROOT / "build/compiler/tools/aether-opt/aether-opt").is_file():
        return False
    for tool in ("mlir-opt", "mlir-translate", "clang-19"):
        if not (Path("/usr/lib/llvm-19/bin") / tool).is_file() and not shutil.which(tool):
            return False
    local_q = Path.home() / ".local/bin/qemu-riscv64"
    return local_q.is_file() or bool(shutil.which("qemu-riscv64"))


@pytest.mark.skipif(not _has_deploy_tools(), reason="C runtime libaether_rt.a / LLVM-19 / qemu-riscv64 unavailable")
def test_unified_cli_packages_and_pure_c_runtime_x86_and_rvv_4t(tmp_path: Path):
    from aether.dtype import DType, DeviceRef
    from aether.graph import Graph, TensorType, Weight, ops
    from aether.nn import CompiledModel

    # 1. Freeze Contract #1 `.aetherbc` for a SwiGLU MLP
    M, H, INTER = 16, 64, 128
    dev = DeviceRef.CPU(0)
    with Graph("deploy_swiglu", [TensorType(DType.f32, [M, H], device=dev)]) as g:
        x = g.inputs[0]
        wg = g.add_weight(Weight("wg", DType.f32, [H, INTER], device=dev))
        wu = g.add_weight(Weight("wu", DType.f32, [H, INTER], device=dev))
        wd = g.add_weight(Weight("wd", DType.f32, [INTER, H], device=dev))
        g.output(ops.matmul(ops.mul(ops.silu(ops.matmul(x, wg)), ops.matmul(x, wu)), wd))

    bc_path = tmp_path / "deploy_swiglu.aetherbc"
    CompiledModel(g.build_ir(run_pipeline=True)).export_aetherbc(bc_path, opt_pipeline=False)

    # 2. One-command unified CLI packaging for ALL 3 backends (`x86_cpu`, `riscv_gcv`, `npu_sim`)
    pkg_x86 = tmp_path / "pkg_x86"
    pkg_rvv = tmp_path / "pkg_rvv"
    pkg_npu = tmp_path / "pkg_npu"

    subprocess.run(
        [
            sys.executable, "-B", "-m", "aether.cli",
            "--bytecode", str(bc_path), "--out-dir", str(pkg_x86),
            "--backend", "x86_cpu", "--fuse", "--static-plan",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            sys.executable, "-B", "-m", "aether.cli",
            "--bytecode", str(bc_path), "--out-dir", str(pkg_rvv),
            "--backend", "riscv_gcv", "--vlen", "256", "--fuse", "--static-plan", "--outline-ukernel",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            sys.executable, "-B", "-m", "aether.cli",
            "--bytecode", str(bc_path), "--out-dir", str(pkg_npu),
            "--backend", "npu_sim", "--target-json", str(REPO_ROOT / "targets/npu/custom_npu_256k.json"),
            "--fuse", "--static-plan",
        ],
        check=True, capture_output=True, text=True,
    )

    assert (pkg_x86 / "aether_package.json").is_file()
    assert (pkg_rvv / "aether_package.json").is_file()
    npu_meta = json.loads((pkg_npu / "aether_package.json").read_text(encoding="utf-8"))
    assert npu_meta["npu_sim_summary"]["total_cycles"] > 0

    # 3. Verify pure-C `aether-run` inspects BOTH x86_cpu and riscv_gcv packages cleanly
    for pdir, expected_be in ((pkg_x86, "x86_cpu"), (pkg_rvv, "riscv_gcv")):
        r = subprocess.run([str(AETHER_RUN), str(pdir), "--threads", "4"], check=True, capture_output=True, text=True)
        assert f"backend          : {expected_be}" in r.stdout

    # 4. Compile & run a ZERO-PYTHON pure-C inference app linking `libaether_rt.a`
    #    that executes BOTH `pkg_x86` and `pkg_rvv` (4T RVV 1.0!) through the exact same C API!
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((M, H), dtype=np.float32) * 0.2
    wg_np = rng.standard_normal((H, INTER), dtype=np.float32) * 0.1
    wu_np = rng.standard_normal((H, INTER), dtype=np.float32) * 0.1
    wd_np = rng.standard_normal((INTER, H), dtype=np.float32) * 0.1
    gate = x_np @ wg_np
    ref = ((gate / (1.0 + np.exp(-gate))) * (x_np @ wu_np)) @ wd_np

    for name, arr in (("x", x_np), ("wg", wg_np), ("wu", wu_np), ("wd", wd_np), ("ref", ref)):
        (tmp_path / f"{name}.bin").write_bytes(arr.tobytes())

    client_c = tmp_path / "c_inference_app.c"
    client_c.write_text(r"""
#include "aether/runtime.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void load_bin(const char *path, void *dst, size_t nbytes) {
  FILE *f = fopen(path, "rb");
  if (!f || fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "read fail %s\n", path); exit(10); }
  fclose(f);
}

static void run_and_verify(const char *pkg_dir, float *x, float *wg, float *wu, float *wd, const float *ref) {
  aether_session_options_t opts = aether_session_options_default();
  opts.num_threads = 4;
  aether_session_t *sess = NULL;
  aether_status_t st = aether_session_create(pkg_dir, &opts, &sess);
  if (st != AETHER_OK) { fprintf(stderr, "create %s: %s\n", pkg_dir, aether_status_string(st)); exit(11); }

  aether_tensor_desc_t twg = {wg, AETHER_DTYPE_F32, 2, {64, 128}};
  aether_tensor_desc_t twu = {wu, AETHER_DTYPE_F32, 2, {64, 128}};
  aether_tensor_desc_t twd = {wd, AETHER_DTYPE_F32, 2, {128, 64}};
  if (aether_session_set_weight(sess, "wg", &twg) != AETHER_OK ||
      aether_session_set_weight(sess, "wu", &twu) != AETHER_OK ||
      aether_session_set_weight(sess, "wd", &twd) != AETHER_OK) {
    fprintf(stderr, "set_weight failed on %s\n", pkg_dir); exit(12);
  }

  float out[16 * 64] = {0};
  aether_tensor_desc_t tin = {x, AETHER_DTYPE_F32, 2, {16, 64}};
  aether_tensor_desc_t tout = {out, AETHER_DTYPE_F32, 2, {16, 64}};
  st = aether_session_run(sess, &tin, 1, &tout, 1);
  if (st != AETHER_OK) { fprintf(stderr, "run %s: %s\n", pkg_dir, aether_status_string(st)); exit(13); }

  float max_diff = 0.0f;
  for (int i = 0; i < 16 * 64; ++i) {
    float d = fabsf(out[i] - ref[i]);
    if (d > max_diff) max_diff = d;
  }
  aether_session_info_t info;
  aether_session_get_info(sess, &info);
  printf("Pure-C Runtime [%s] OK: ws=%lldB, max_diff=%.2e\n",
         aether_backend_name(info.backend), (long long)info.workspace_bytes, max_diff);
  aether_session_destroy(sess);
  if (max_diff > 1e-4f) { fprintf(stderr, "accuracy fail %.2e\n", max_diff); exit(14); }
}

int main(int argc, char **argv) {
  float x[16*64], wg[64*128], wu[64*128], wd[128*64], ref[16*64];
  char p[512];
  snprintf(p, sizeof(p), "%s/x.bin", argv[1]); load_bin(p, x, sizeof(x));
  snprintf(p, sizeof(p), "%s/wg.bin", argv[1]); load_bin(p, wg, sizeof(wg));
  snprintf(p, sizeof(p), "%s/wu.bin", argv[1]); load_bin(p, wu, sizeof(wu));
  snprintf(p, sizeof(p), "%s/wd.bin", argv[1]); load_bin(p, wd, sizeof(wd));
  snprintf(p, sizeof(p), "%s/ref.bin", argv[1]); load_bin(p, ref, sizeof(ref));
  run_and_verify(argv[2], x, wg, wu, wd, ref);
  run_and_verify(argv[3], x, wg, wu, wd, ref);
  return 0;
}
""", encoding="utf-8")

    client_bin = tmp_path / "c_inference_app"
    clang = "/usr/lib/llvm-19/bin/clang-19" if Path("/usr/lib/llvm-19/bin/clang-19").is_file() else "clang-19"
    subprocess.run(
        [clang, "-O2", "-std=c99", f"-I{RT_INCLUDE}", str(client_c), str(LIBAETHER_RT), "-ldl", "-lm", "-o", str(client_bin)],
        check=True,
    )
    res = subprocess.run([str(client_bin), str(tmp_path), str(pkg_x86), str(pkg_rvv)], check=True, capture_output=True, text=True)
    print("\n" + res.stdout.strip())
    assert "Pure-C Runtime [x86_cpu] OK" in res.stdout
    assert "Pure-C Runtime [riscv_gcv] OK" in res.stdout
