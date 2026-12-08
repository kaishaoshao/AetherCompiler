# 0.1 节：为什么采用 Modular 风格及七层模块化架构

## 1. 这节课做什么

建立全书的架构心智模型：弄清楚在**“芯片 NPU 中后端架构尚未定型”**的前提下，为什么必须把所有模型统一下降到一个强类型、符号化的图契约层（`aether` 方言），以及代码库如何通过七层严格单向依赖防止中后端变动反噬前端。

```text
用户模型 (aether.nn / aether.graph / 未来 torch.export & ONNX)
   │
   ▼  Layer 5~4 (Python SDK + nanobind _core)
aether_r 方言 (Layer 2: 宽松前端层，接受广播 / 负轴 / -1 Reshape)
   │
   ▼  Layer 3 (Frontend Pass Pipeline: LegalizeRelaxedOps + CSE + ValidateDevices)
aether 方言 + aether_sh (Layer 1 & 0: 唯一稳定契约 / .aetherbc Bytecode)
   ├──────────────────────────────┐
   ▼ 当前无芯片闭环                ▼ 未来未知 NPU 中后端
aether.interpreter             NPU Layout / Fusion / Tiling / CodeGen
(PyTorch/NumPy/RefTensor)      (仅消费 .aetherbc，前端零修改)
```

## 2. 三个必须死守的分层规则

1. **为什么拆出 `aether_sh`（Layer 0）**：符号形状代数是纯数学设施，既服务于 `aether` 的类型检查，也服务于 `aether_r` 的广播/reshape 推导；独立成 Layer 0 可以彻底避免循环依赖，也不依赖任何第三方语言运行时（如 Mojo/KGEN）。
2. **为什么拆出 `aether_r`（Layer 2）**：如果让每个前端（手写 Graph API、PyTorch Importer、ONNX Importer）自己展开广播和 `-1` Reshape，同一套边界逻辑会被写三遍且必然出现精度分叉。把所有“脏活”集中到 `aether_r → aether` 的单一 `LegalizeRelaxedOpsPass`，是 Modular (`RMO → MO`) 最值得学习的工程设计。
3. **为什么前端不写死硬件存储/Layout**：`!aether.tensor` 仅携带逻辑 `DeviceRefAttr`（如 `#aether.device<"npu", 0>`）和一个默认为空的 `metadata` 扩展字典。芯片架构定型前不作任何硬件臆测；定型后中后端可直接在 `metadata` 上附加 Layout/Tiling 注解，前端代码零重构。

## 3. 阅读延伸

完整模块依赖矩阵与“四留四不留”边界规范见 [docs/frontend/00_ARCHITECTURE_AND_LAYERING.md](../../docs/frontend/00_ARCHITECTURE_AND_LAYERING.md)。
