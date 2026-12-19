# AetherCompiler 分阶段教程目录（4 阶段整理版）

原 40 个单文件碎目录（`ch00..ch39`）已按编译器流水线整理为 4 个清晰阶段，并新增 Ch40/Ch41 中后端源码精讲：

1. **[01-frontend/](01-frontend/)**（Ch00–Ch11, Ch13–Ch16）：MLIR-19 方言构建（`aether`/`aetherr`/`aethersh`）、前端优化、nanobind、多模态与 MoE 模型、ABI 打包、控制流与符号约束。
2. **[02-midend/](02-midend/)**（Ch12, Ch17, Ch20, Ch21, Ch26, **Ch40**）：`Aether -> Linalg` 降级、目标抽象 `TargetSpec`、双层 SRAM/DDR 静态内存规划、反量化融合与三层解耦源码精讲。
3. **[03-backends/](03-backends/)**（Ch19, Ch22–Ch25, Ch27, Ch29–Ch30, Ch32–Ch38, **Ch41**）：RISC-V RVV 1.0 微核、NPU 异步命令流与周期仿真、NVIDIA CUDA NVPTX64 48 内核 + 深度融合 + **MLIR→NVVM→PTX 自动代码生成**源码精讲。
4. **[04-runtime-serving/](04-runtime-serving/)**（Ch18, Ch28, Ch31, Ch39）：纯 C99 商用运行时 `libaether_rt.a`、Paged KV Continuous Batching、64-bit NPU ISA/ISS 与 OpenAI SSE 服务。

- 附录：[APPENDIX_A_NEW_MODEL_PLAYBOOK.md](APPENDIX_A_NEW_MODEL_PLAYBOOK.md)（新模型接入操作手册）
- 可运行前端脚本已统一迁至：[benchmarks/examples/frontend/](../../benchmarks/examples/frontend/)
