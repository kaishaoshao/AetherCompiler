# `midend-demo/`：前后端零依赖交接样板（`.aetherbc` → LLVM x86_64 `.so`）

本目录严格独立于前端 `python/aether/` 与 `compiler/lib/Transforms/`，直接实证 **AetherCompiler 的核心商业模式**：

> **前端团队**冻结并交付 `<model>.aetherbc`（ABI v1.0 二进制）+ `<model>.weights_plan.json`；
> **未来 NPU 中后端团队**无需接触任何 Python 建模代码或 PyTorch，仅消费 `.aetherbc`，即可通过 `AetherToLinalg`（或复制改造为 `AetherToMyNPU`）完成全栈 Lowering、Bufferization、代码生成与真机执行！

## 编译与执行流水线

```text
  [Frontend Delivery]
   model.aetherbc + model.weights_plan.json
        │
        ▼  aether-opt --aether-to-linalg  (外部权重提升为 func 参数 + 零 aether.* 残留)
   model.linalg.mlir   (func + tensor + linalg + scf + arith + math)
        │
        ▼  mlir-opt-19  (--one-shot-bufferize --buffer-results-to-out-params
                         --convert-linalg-to-loops --convert-scf-to-cf
                         --finalize-memref-to-llvm --llvm-request-c-wrappers)
   model.llvm.mlir
        │
        ▼  mlir-translate-19 --mlir-to-llvmir  +  clang-19 -O2 -fPIC -shared
   libmodel.so  +  model.runtime_abi.json
        │
        ▼  run_so_runtime.py (纯 ctypes + numpy，加载 weights_plan 离线打包权重并调用 _mlir_ciface_*)
   Native x86_64 Machine Code Output (CosSim = 1.000000 vs Frontend Reference)
```

## 一键运行

```bash
.venv/bin/python -B midend-demo/demo_e2e_handoff.py
```

## 文件说明

- `compile_bc_to_so.py`：**零 `aether` / 零 `torch` 依赖**的独立中后端驱动，直接消费 `.aetherbc` 产出 `lib*.so` 与 `*.runtime_abi.json`。
- `run_so_runtime.py`：**纯 `ctypes + numpy`** 独立运行时，内置离线 `weights_plan.json` 打包器与 MLIR `StridedMemRefType` C ABI 调用封装。
- `demo_e2e_handoff.py`：端到端双负载实测（Workload A：`RMSNorm` + 3D `GroupedExpertSwiGLU` 含空专家；Workload B：`RMSNorm` + `UE8M0` 块量化转置穿透折叠 Linear）。
