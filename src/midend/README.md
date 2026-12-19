# AetherCompiler 硬件参数化中端 (`midend/`)

本目录提供与前端和所有具体后端**完全解耦**的中端驱动入口（对应 C++ 库 `compiler/lib/Midend/libAetherMidend.a`，内部按 LLVM 规范分为 `Conversion/`、`Transforms/`、`Target/` 三大子目录）。

> 完整中端技术细节（所有 11 个 C++ 模块与算法原理）请参阅 **[docs/midend/README.md](../docs/midend/README.md)**。

## 契约边界
- **输入（契约 #1）**：冻结的 `model.aetherbc` + 外部 `src/midend/profiles/{cpu,gpu,npu,virtual_npu}/*.json`（`TargetProfile`）
- **输出（契约 #2 · `aether.midend.v1`）**：`<stem>.mid.mlir` + `<stem>.midend_manifest.json`

## 独立运行中端

```bash
python3 -B src/midend/run_midend.py   --bytecode model.aetherbc   --out-dir /tmp/midend_out   --target-json src/midend/profiles/npu/custom_npu_256k.json   --fuse --schedule-min-peak --static-plan --dma-staging
```
