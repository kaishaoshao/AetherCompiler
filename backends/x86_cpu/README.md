# AetherCompiler 原生 x86_64 CPU 后端（`backends/x86_cpu/`）

本目录是严格隔离的 **x86_64 LLVM CPU 共享库（`.so`）后端**（由原 `midend-demo/` 迁移重构而来），消费中端契约 #2（`midend/run_midend.py` 产出的 `.mid.mlir` + `.midend_manifest.json`）并通过 LLVM 19 编译为原生 `.so`。

## 一键运行

```bash
.venv/bin/python -B backends/x86_cpu/demo_e2e_handoff.py
```
