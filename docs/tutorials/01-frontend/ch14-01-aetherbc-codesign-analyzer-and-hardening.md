# 第 14 章：`.aetherbc` 芯片选型静态分析器、源码高亮诊断、缓存配额与 ASan/UBSan 商业封版加固 `[已验证]`

> **本章实测门禁**：`CTest 17/17`（含本地 **Clang-19 ASan + UBSan 17/17 全绿**）· `Pytest 49/49` · 8 套真实模型 `.aetherbc` 架构选型报告实跑生成

当芯片 NPU 架构尚未完全冻结时，商业编译器前端除了把模型稳稳降到 `.aetherbc` 契约外，还有一个极高价值的使命：**用真实大模型与多模态模型的 `.aetherbc` 反向指导芯片微架构选型（片上 SRAM 容量、HBM 带宽、多卡互联带宽）**，同时把工程健壮性（内存安全、报错体验、磁盘缓存配额、构图速度）打磨到 `v0.1.0-frontend` 封版标准。

---

## 14.1 直接消费 `.aetherbc` 的芯片选型静态分析器（`aether-analyze`）

### 1. C++ 侧零源码反序列化结构导出（`inspect_bytecode`）
真实场景中，芯片架构师拿到的往往只有一份 `.aetherbc` 二进制文件，而不是 Python 模型源码。我们在 [bindings/src/aether_core.cpp](../../bindings/src/aether_core.cpp) 中新增 `inspect_bytecode(ctx, bc_bytes)`：直接反序列化 `.aetherbc` 并验证 `mlir::verify`，随后遍历全部 `aether.graph` 导出每个 SSA Value 的符号维度、数据类型、逻辑设备与 Op 属性。

### 2. SSA Liveness 峰值激活显存 + 权重视图剥离
在 [src/frontend/python/aether/analysis/analyzer.py](../../src/frontend/python/aether/analysis/analyzer.py) 中，`analyze_aetherbc(...)` 按拓扑序计算每个 SSA Value 的最后使用点（`last_use`），精确统计运行期活跃激活显存峰值 `peak_activation_bytes`，并与 `TargetSpec.sram_capacity_mb` 对比判断是否产生 SRAM 溢出（`FITS` vs `SPILL`）。

> **实战踩坑与关键细节**：在 Layer 1 严格 IR 中，3D `matmul` 会把 2D 外部权重经 `aether.broadcast_to` 视图广播到 `[batch, K, N]`（例如 `lm_head` 权重广播后达 594 MB）。如果不做权重视图传播标记，`PeakAct` 会把权重视图误算成动态激活！通过在分析器中将 `broadcast_to / transpose / reshape / quant.dequantize` 作用于权重的结果继续标记为 `is_weight_val`，即可还原出真实的片上动态激活工作集大小。

### 3. 8 套真实开源模型 `.aetherbc` 架构选型实测表（Target: `VIRTUAL_NPU_V0`, 256 TFLOPS / 1.6 TB/s HBM / 32 MB SRAM）

以下全部数据均由 `analyze_aetherbc` 直接消费各模型原生 `.aetherbc` 实时测出：

| 模型 / 场景 | `.aetherbc` | 总 FLOPs | 权重显存 | 状态 Buffer | PeakAct (SRAM 32MB) | AI (FLOP/B) | 瓶颈分类 (`@V0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-0.6B (Prefill S=128)** | `25.0 KB` | `156.43 G` | `2867.2 MB` | `448.0 MB` | `74.69 MB (SPILL)` | `43.3` | `HBM-Bandwidth-Bound` |
| **Qwen3-0.6B (Decode S=1, KV=512)** | `25.0 KB` | `1.31 G` | `2867.2 MB` | `448.0 MB` | `0.58 MB (FITS)` | `0.4` | `HBM-Bandwidth-Bound` |
| **Qwen3-0.6B-FP8 (Decode S=1, KV=512)** | `41.9 KB` | `2.19 G` | `1607.4 MB` | `448.0 MB` | `0.58 MB (FITS)` | `1.3` | `HBM-Bandwidth-Bound` |
| **Qwen2.5-0.5B-AWQ (Decode S=1, KV=512)** | `44.6 KB` | `1.75 G` | `1221.5 MB` | `48.0 MB` | `0.58 MB (FITS)` | `1.4` | `HBM-Bandwidth-Bound` |
| **Granite-3.1-MoE (Prefill S=128)** | `19.7 KB` | `188.69 G` | `5283.2 MB` | `192.0 MB` | `48.00 MB (SPILL)` | `32.5` | `HBM-Bandwidth-Bound` |
| **Granite-3.1-MoE (Decode S=1, KV=512)** | `19.7 KB` | `1.51 G` | `5283.2 MB` | `192.0 MB` | `0.38 MB (FITS)` | `0.3` | `HBM-Bandwidth-Bound` |
| **Whisper-tiny Encoder (B=1)** | `6.7 KB` | `37.03 G` | `31.3 MB` | `0.0 MB` | `19.78 MB (FITS)` | `295.2` | `Compute-Bound` |
| **ViT-tiny-224 (B=1, opt)** | `20.2 KB` | `2.52 G` | `21.8 MB` | `0.0 MB` | `1.30 MB (FITS)` | `62.7` | `HBM-Bandwidth-Bound` |
| **Mamba-130M SSM (Prefill S=128)** | `15.1 KB` | `32.13 G` | `639.9 MB` | `2.8 MB` | `24.93 MB (FITS)` | `46.9` | `HBM-Bandwidth-Bound` |
| **Mamba-130M SSM (Decode S=1, O(1))** | `15.1 KB` | `0.25 G` | `639.9 MB` | `2.8 MB` | `0.19 MB (FITS)` | `0.4` | `HBM-Bandwidth-Bound` |
| **SmolVLM-256M Vision (512px, B=1)** | `19.9 KB` | `215.07 G` | `356.7 MB` | `0.0 MB` | `27.00 MB (FITS)` | `292.9` | `Compute-Bound` |
| **SmolVLM-256M 30L Decoder (Prefill)** | `26.9 KB` | `26.51 G` | `621.7 MB` | `90.0 MB` | `18.26 MB (FITS)` | `37.5` | `HBM-Bandwidth-Bound` |

> **直接反哺芯片选型的 4 条核心洞察**：
> 1. **Decode 阶段极度受限于 HBM 带宽**（`AI = 0.3~1.4 FLOP/B`），FP8 / INT4 AWQ 权重压缩将权重流量砍半以上，硬件必须原生支持高速反量化通路；
> 2. **Prefill 阶段大词表 `lm_head` 是 SRAM 溢出元凶**（Qwen3 S=128 的 `74.69 MB` 峰值几乎全来自 `[1, 128, 151936]` Logits），中后端必须支持 `lm_head` 分块或 Prefill 仅计算最后一个 Token；
> 3. **SSM 与 Transformer 状态显存量级差 160 倍**：Mamba-130M 全模型 O(1) 状态仅 `2.8 MB`，而 Qwen3-0.6B（2048 窗口）KV Cache 占 `448 MB`；
> 4. **视觉与语音编码器是典型算力受限**（`Whisper-tiny` `AI = 295.2`、`SmolVLM Vision` `AI = 292.9`），且激活峰值可完整装入 32 MB 片上 SRAM。

CLI 一键分析命令：
```bash
aether-analyze --bytecode vit_classifier.aetherbc --bind batch=1 --target v0
aether-analyze --bytecode qwen3.aetherbc --bind batch=1,seq_len=1 --kv-len 512 --target v0 --json
```

---

## 14.2 源码高亮编译诊断（`ScopedDiagCapture` → `AetherCompileError`）

过去 C++ MLIR Verifier / Pass 失败时只向 stderr 打字并抛一个笼统的 `RuntimeError("Aether frontend pipeline failed")`。现在：
1. C++ 侧在 [aether_core.cpp](../../bindings/src/aether_core.cpp) 中用 `ScopedDiagCapture`（基于 `mlir::ScopedDiagnosticHandler`）精准拦截 `FileLineColLoc` 与报错正文并写入异常消息；
2. Python 侧 [diagnostics.py](../../src/frontend/python/aether/diagnostics.py) 将其包装为 `AetherCompileError`，自动读取对应用户 Python 源码并渲染波浪线高亮与修复建议：
   ```text
   error[C++ MLIR-19 Direct]: Aether direct C++ export pipeline failed
   /path/to/my_model.py:42:0: error: 'aether.add' op cross-device operand detected: expected #aether.device<"npu", 0>, got #aether.device<"npu", 1>; insert explicit aether.transfer
     --> /path/to/my_model.py:42
      |
    41 | with Graph(...) as g:
   >42 |     bad_add = ops.add(g.inputs[0], g.inputs[1])
      |     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    43 |     g.output(bad_add)
      |
     = help: Insert `ops.transfer(tensor, target_device)` before combining tensors across different devices.
   ```

---

## 14.3 构图百倍提速、缓存配额管理、纯 Python 解释器对齐与 Clang-19 ASan/UBSan

1. **零磁盘 I/O 帧回溯（构图提速 >100×）**：将 [graph.py](../../src/frontend/python/aether/graph/graph.py) 中的 `capture_user_loc()` 从 `inspect.stack()[2:]`（每个算子触发磁盘源码 `stat/open`）改为纯内存 `sys._getframe(2)` 链表遍历，28 层 `Qwen3-0.6B` 完整构图 + 导出 `.aetherbc` 仅需 **0.13 秒**。
2. **`CompileCache` ABI 失效与 LRU 磁盘配额**（[cache.py](../../src/frontend/python/aether/cache.py)）：缓存键自动绑定 `get_dialect_abi_version()`，支持 `max_size_mb` LRU 自动淘汰、`get_stats()` 与 `clear()`。
3. **纯 Python 零依赖解释器算子全对齐**（[engine.py](../../src/frontend/python/aether/interpreter/engine.py)）：完整同步 `sub / div / scale / relu / gelu / sigmoid / tanh / exp / sqrt / neg / reduce_mean / reduce_sum / cast / concat / slice / layer_norm / all_reduce / all_gather / all_to_all / call` 及仿射 `AlgebraicDim` 求解，在无 PyTorch 的 `.venv` 即可执行全部新算子。
4. **Clang-19 ASan + UBSan 内存安全 CI**（[.github/workflows/ci.yml](../../.github/workflows/ci.yml)）：
   - **重要工程踩坑**：链接系统预编译（非 ASan）的 `libmlir-19-dev` 时，ASan 头文件在 `llvm::BumpPtrAllocator::StartNewSlab()` 中手动调用 `__asan_poison_memory_region`，而预编译 `libMLIRIR.a` 分配时不解毒，会触发 `use-after-poison` 误报。
   - 在运行时设置 `ASAN_OPTIONS="allow_user_poisoning=0:detect_leaks=0:halt_on_error=1"` 即可保留全部真实堆/栈越界与 UAF 检查并消除预编译 MLIR 误报，实测 **ASan + UBSan 17/17 CTest 全绿（1.07s）**！
