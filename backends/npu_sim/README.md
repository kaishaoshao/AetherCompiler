# AetherCompiler NPU 命令流与周期精确仿真后端（`backends/npu_sim/`）

本目录是严格隔离的 **NPU 架构探索与周期精确仿真后端**（C++ 对应 `compiler/lib/Backends/NPU/libAetherBackendNPU.a`），消费中端契约 #2（`midend/run_midend.py` 产出的 `.mid.mlir` + `.midend_manifest.json`）。

## 一键运行

```bash
# 3 档 NPU 芯片（Edge-128K / Mid-256K / DC-2MB）DSE + Ping-Pong 消融
.venv/bin/python -B backends/npu_sim/benchmark_npu_dse.py

# 多核 NPU Cluster (1C/2C/4C/8C) + 片上 NoC 集合通信（Ring vs Tree）
.venv/bin/python -B backends/npu_sim/benchmark_npu_cluster_noc.py

# 单模型仿真并导出 Perfetto / Chrome Tracing JSON
.venv/bin/python -B backends/npu_sim/npu_sim.py model.aetherbc --target-json targets/custom_npu_256k.json --trace-out trace.json
```
