# 附录 A：AetherCompiler Frontend 工程师 30 分钟扩展速查手册（Developer Playbook）

本手册面向新加入编译器前端或模型团队的工程师，提供 5 类日常开发、扩展与交付任务的标准化 SOP 清单。

---

## 场景 1：30 分钟接入一个新模型（白盒 `aether.nn` 路线）

1. **检查权重 Schema**（不修改仓库，权重放 `/home/kaikai/learn/models/<name>`）：
   ```python
   from safetensors import safe_open
   with safe_open("model.safetensors", framework="pt") as f:
       for k in list(f.keys())[:30]: print(k, f.get_slice(k).get_shape(), f.get_slice(k).get_dtype())
   ```
2. **优先复用公共积木（`src/frontend/python/aether/nn/blocks.py` & `quant.py`）**：
   - 视觉 Patch：`PatchEmbedding2d`
   - 双向/因果 MHA：`BidirectionalMHA`
   - SwiGLU MLP：`SwiGLUMLP`（可任意注入 `Linear` / `FP8BlockLinear` / `AWQInt4Linear`）
   - NeoX RoPE + KV Cache GQA：直接复用 `aether.granite_rope_gqa`（传入 `attention_multiplier`）或 `aether.qwen3_qk_norm_rope_gqa`
3. **在 `src/frontend/python/aether/models/<my_model>/` 新建 4 件套**：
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
1. `src/frontend/include/aether/Dialect/Aether/AetherOps.td`：定义 Op 与属性；
2. `src/frontend/lib/Dialect/Aether/AetherDialect.cpp`：编写 `verify()` 强契约检查；
3. `bindings/src/aether_core.cpp`：暴露 `emit_<op>` 到 `nanobind`；
4. `src/frontend/python/aether/graph/ops.py` + `native_bridge.py`：添加 Python Builder 与 C++ 桥接分支；
5. `src/frontend/python/aether/interpreter/torch_backend.py`：添加 PyTorch 参考执行分支 + 补 `FileCheck` & `pytest` 用例。

---

## 场景 3：新增一个 L3 硬件无关优化 Pass

1. 在 `src/frontend/include/aether/Transforms/Passes.td` 声明 Pass；
2. 在 `src/frontend/lib/Transforms/FrontendOptPasses.cpp` 实现模式重写（**牢记**：擦除 Op 前先重设 `OpBuilder` 插入点，匹配权重时用 `unwrapExternalWeight` 穿透 `broadcast_to`！）；
3. 在 `FrontendPipeline.cpp` 按需挂入 `--aether-frontend-pipeline` 或 `--aether-opt-pipeline`；
4. 在 `tests/mlir/opt_<name>.mlir` 与 `tests/CMakeLists.txt` 添加 `FileCheck` 测试并运行 `ctest`。

---

## 场景 4：为新 NPU 芯片对接中后端 Lowering

1. 复制 `src/midend/lib/Conversion/` 为 `src/backends/npu/lib/`；
2. 严守**单向依赖**：绝不让 `Dialect/`、`Transforms/` 或 `bindings/` 依赖你的新 Conversion 库；
3. 在 `tests/mlir/conversion/` 下添加芯片专属 Lowering `FileCheck` 测试。

---

## 场景 5：本地一键打包安装、磁盘缓存复用与 CI 门禁

1. **零 `PYTHONPATH` 本地 Editable 安装**（自动编译并安装 `aether._core` 与 `aether-compile` 命令行入口）：
   ```bash
   CC=clang-19 CXX=clang++-19 CMAKE_ARGS="-DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir" \
     .venv/bin/pip install --no-build-isolation --no-deps -e .
   ```
2. **启用 SHA-256 `.aetherbc` 磁盘编译缓存**：
   - Python API：`compiled.export_native_mlir(opt_pipeline=True, cache_dir="~/.cache/aether_compiler")` 或 `CompileCache(cache_dir).get_or_compile(compiled.ir, ...)`；
   - CLI 命令：`aether-compile --model <kind> --model-dir <dir> --out-dir <out> --cache-dir ~/.cache/aether_compiler`；
   - 缓存键自动覆盖图结构摘要、`run_pipeline`、`opt_pipeline`、`specialize` 与契约版本，采用临时文件 + `os.replace` 原子写盘，并在命中时默认执行 C++ `verify_bytecode` 完整性校验。
3. **提交前本地复现 CI 门禁**（与 `.github/workflows/ci.yml` 完全对齐）：
   - `ctest --test-dir build --output-on-failure`（确保 15/15 全绿）；
   - `.venv/bin/python3 -m pytest -v tests/python/`（确认无 `PYTHONPATH` 下原生扩展与缓存测试全绿）。
