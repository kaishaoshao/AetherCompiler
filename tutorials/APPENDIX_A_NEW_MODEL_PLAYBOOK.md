# 附录 A：AetherCompiler Frontend 工程师 30 分钟扩展速查手册（Developer Playbook）

本手册面向新加入编译器前端或模型团队的工程师，提供 4 类日常扩展任务的标准化 SOP 清单。

---

## 场景 1：30 分钟接入一个新模型（白盒 `aether.nn` 路线）

1. **检查权重 Schema**（不修改仓库，权重放 `/home/kaikai/learn/models/<name>`）：
   ```python
   from safetensors import safe_open
   with safe_open("model.safetensors", framework="pt") as f:
       for k in list(f.keys())[:30]: print(k, f.get_slice(k).get_shape(), f.get_slice(k).get_dtype())
   ```
2. **优先复用公共积木（`python/aether/nn/blocks.py` & `quant.py`）**：
   - 视觉 Patch：`PatchEmbedding2d`
   - 双向/因果 MHA：`BidirectionalMHA`
   - SwiGLU MLP：`SwiGLUMLP`（可任意注入 `Linear` / `FP8BlockLinear` / `AWQInt4Linear`）
   - NeoX RoPE + KV Cache GQA：直接复用 `aether.granite_rope_gqa`（传入 `attention_multiplier`）或 `aether.qwen3_qk_norm_rope_gqa`
3. **在 `python/aether/models/<my_model>/` 新建 4 件套**：
   - `config.py`：解析 `config.json`
   - `model.py`：组合积木；仅在该架构特有大融合算子处调用 `ops.custom("aether.<op>", ...)`
   - `custom_ops.py`（仅需新 custom op 时）：用 `@register_torch_custom_ref` 写 30 行 PyTorch 参考实现
   - `weight_adapter.py`：封装 `WeightRegistry.from_safetensors_dir(..., transpose_2d_pred=..., aliases=...)`
4. **验收门禁（3 步必跑）**：
   - `compiled.export_native_mlir(run_pipeline=True, verify_roundtrip=True)` → 确认通过 C++ MLIR-19 `mlir::verify` & `.aetherbc` 往返；
   - `reg.verify_against_ir(compiled.ir)` → 确认 100% 外部权重名与静态形状严格匹配；
   - `torch_compare(actual, golden)` → 确认 `Cosine Sim > 0.999999`。

---

## 场景 2：新增一个通用 Layer 1 基础算子（跨多模型复用时才加）

严格按从底向上 5 步同步，避免任何双轨漂移：
1. `compiler/include/aether/Dialect/Aether/AetherOps.td`：定义 Op 与属性；
2. `compiler/lib/Dialect/Aether/AetherDialect.cpp`：编写 `verify()` 强契约检查；
3. `bindings/src/aether_core.cpp`：暴露 `emit_<op>` 到 `nanobind`；
4. `python/aether/graph/ops.py` + `native_bridge.py`：添加 Python Builder 与 C++ 桥接分支；
5. `python/aether/interpreter/torch_backend.py`：添加 PyTorch 参考执行分支 + 补 `FileCheck` & `pytest` 用例。

---

## 场景 3：新增一个 L3 硬件无关优化 Pass

1. 在 `compiler/include/aether/Transforms/Passes.td` 声明 Pass；
2. 在 `compiler/lib/Transforms/FrontendOptPasses.cpp` 实现模式重写（**牢记**：擦除 Op 前先重设 `OpBuilder` 插入点，匹配权重时用 `unwrapExternalWeight` 穿透 `broadcast_to`！）；
3. 在 `FrontendPipeline.cpp` 按需挂入 `--aether-frontend-pipeline` 或 `--aether-opt-pipeline`；
4. 在 `tests/mlir/opt_<name>.mlir` 与 `tests/CMakeLists.txt` 添加 `FileCheck` 测试并运行 `ctest`。

---

## 场景 4：为新 NPU 芯片对接中后端 Lowering

1. 复制 `compiler/lib/Conversion/AetherToLinalg/` 为 `compiler/lib/Conversion/AetherToMyNPU/`；
2. 严守**单向依赖**：绝不让 `Dialect/`、`Transforms/` 或 `bindings/` 依赖你的新 Conversion 库；
3. 在 `tests/mlir/conversion/` 下添加芯片专属 Lowering `FileCheck` 测试。
