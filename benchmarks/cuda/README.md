# CUDA / Blackwell GPU 基准套件 (`benchmarks/cuda/`)

本目录包含面向 NVIDIA GPU（`sm_80` / `sm_89` / `sm_90` / `sm_120` Blackwell）的独立评测工具与参考夹具，严格与纯编译器后端 `backends/cuda/` 物理隔离：

| 文件 | 用途 |
| :--- | :--- |
| `benchmark_qwen3_fp8_dynamic.py` | 端到端编译单一动态 `libqwen3_28l_dyn.so`（`T=?, B=?`），自动执行 Prefill (`T=5`)、Decode (`B=1`) 逐 Token 贪心生成与并发 Decode (`B=64`) 延迟/吞吐评测 |
| `aether_cuda_llm_bench_rt.c` | 历史 Route G/G+ 参考手写基准夹具（仅保留作性能基线对照，**不被编译器后端链接或编译**） |

## 运行方式

```bash
# 使用真实本地 HuggingFace 权重（例如 Qwen3-0.6B-FP8）
.venv/bin/python3 -B benchmarks/cuda/benchmark_qwen3_fp8_dynamic.py   --model-dir /path/to/Qwen3-0.6B-FP8   --target-json targets/gpu/nvidia_rtx_pro6000_sm120.json   --out-dir /tmp/aether_qwen3_bench   --batch-sizes 1,64 --warmup 10 --iters 100

# 或使用随机合成权重快速验证单层编译与 CUDA Graph 流水线（无需下载模型）
.venv/bin/python3 -B benchmarks/cuda/benchmark_qwen3_fp8_dynamic.py   --synthetic-layers 2 --out-dir /tmp/aether_synth_bench --batch-sizes 1,16
```
