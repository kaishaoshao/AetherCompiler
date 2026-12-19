# 04. 双参考解释器、`.aetherbc` 芯片选型分析器与六维验证门禁

> **核心价值**：在未知 NPU 中后端与芯片硬件尚未就绪的阶段，提供**双引擎数值对拍、零源码 `.aetherbc` 芯片微架构选型评估、Clang-19 ASan+UBSan 内存安全与 200 轮随机差分 Fuzz** 的全栈商业质量防线。

---

## 1. 双参考解释器（严格消费 Layer 1 `aether` IR）

1. **`AetherTorchInterpreter`**（[torch_backend.py](../../src/frontend/python/aether/interpreter/torch_backend.py)）：
   - 高性能 PyTorch 后端，驱动全部 8 套真实开源模型权重（FP32/FP8/AWQ INT4/32-Expert MoE/Whisper/ViT/Mamba/SmolVLM）与原始框架做 Golden 逐层/端到端对拍（实测全系 `CosSim = 1.000000`）；
   - 支持 `aether.call` 递归执行、`aether.cond` / `aether.while`、`aether.assume` 运行时契约拦截与仿射 `AlgebraicDim` 符号反解。
2. **零依赖 `AetherInterpreter`**（[engine.py](../../src/frontend/python/aether/interpreter/engine.py)）+ **`PrecisionDebugger`**：
   - 基于纯 Python `RefTensor`，**无需安装 PyTorch 或 NumPy** 即可在轻量 CI 环境完整执行全部 Layer 1 基础算子、规约、LayerNorm、Concat/Slice、多卡集合通信、控制流与子图调用，并逐算子记录数值范围与余弦相似度。

---

## 2. 零源码 `.aetherbc` 芯片选型静态分析器（`aether-analyze`）

通过 C++ `inspect_bytecode` + [analyzer.py](../../src/frontend/python/aether/analysis/analyzer.py)，芯片架构师无需 Python 模型代码，直接输入 `.aetherbc` 与虚拟芯片画像（`VIRTUAL_NPU_EDGE` / `VIRTUAL_NPU_V0` / `VIRTUAL_NPU_CLUSTER_8X`）即可获得：
- **全算子 FLOPs 分项**：覆盖 `Matmul`、`Conv1d/Conv2d`、`GQA Attention`、`Mamba SSM`、`MoE Top-K`、`Norm/Softmax`、`Elementwise` 与 `Dequantize`；
- **精确 SSA Liveness 峰值激活显存（`PeakAct`）**：自动剥离 `broadcast_to/transpose/reshape/dequantize` 权重视图，准确判断工作集是否装入目标片上 SRAM（`FITS` vs `SPILL`）；
- **权重显存 + 持久化状态显存（KV Cache / Mamba O(1) State）分解**；
- **多卡互联通信量建模**：精确计算 Ring `AllReduce`（$2(P-1)/P \cdot B$）、`AllGather` / `AllToAll` 流量与三维度瓶颈分类（`Compute-Bound` / `HBM-Bandwidth-Bound` / `Interconnect-Bound`）。

*(8 套真实模型实测芯片选型数据详见 [Ch14 实战教程](../tutorials/01-frontend/ch14-01-aetherbc-codesign-analyzer-and-hardening.md)。)*

---

## 3. 六维商业自动化验证门禁（CI 实测状态）

| 门禁层级 | 工具与测试套件 | 当前实测结果 | 守护不变量 |
| :--- | :--- | :---: | :--- |
| **L1 C++ 契约与 FileCheck** | `ctest --test-dir build` | **22 / 22 PASSED** (`0.35s`) | 合法化、优化融合、`weight_plan`、控制流、约束归约、AMP、`AetherToLinalg`、8 项负向契约拦截 |
| **L2 C++ 内存安全门禁** | Clang-19 **ASan + UBSan** (`allow_user_poisoning=0`) | **22 / 22 PASSED** | 零 UAF、零缓冲区越界、零未定义行为（已接入 `.github/workflows/ci.yml`） |
| **L3 零依赖轻量门禁** | `.venv` 零 `PYTHONPATH` (`pytest`) | **33 passed, 16 skipped** (`0.66s`) | `scikit-build-core` 打包、`aether-compile`/`aether-analyze` CLI、200 轮随机差分 Fuzz、磁盘缓存 LRU/ABI、纯 Python 解释器 |
| **L4 全栈端到端门禁** | `venv-ta` 全量 `pytest` | **54 / 54 PASSED** | 8 套真实开源权重 Golden `CosSim=1.000000`、分布式 TP/EP、权重打包、复合 SymInt、`torch`/`ONNX` 自动切图 Fallback |
