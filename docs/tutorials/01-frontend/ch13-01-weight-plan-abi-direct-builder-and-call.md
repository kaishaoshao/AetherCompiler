# 第 13 章：商业级前后端 ABI 版本化、权重预打包契约、单源直连构图与 `aether.call` 子图模块化 `[已验证]`

> **本章实测门禁**：`CTest 17/17` · `Pytest 45/45`（含 `test_route_a_contract_packer_importers.py` 5/5 + `test_route_c_direct_builder_and_call.py` 2/2）

完成前 12 章后，AetherCompiler Frontend 已经跑通了 8 套跨模态真实模型。但在真正交付给商业客户和独立演进的 NPU Runtime 团队前，还有 **4 个最容易在生产环境踩坑的硬工程问题**：

1. **L3 权重融合后的“最后一公里”断链**：开启 `--opt-pipeline` 把 `gate_proj` + `up_proj` 融成 `fused::...` 后，Runtime 加载原始 SafeTensors 时去哪找这个新权重？
2. **前后端独立发版的 ABI 演进**：前端升级加了新属性后，旧版 `.aetherbc` 字节码怎么兼容？
3. **生态导入的动态符号与算子覆盖**：PyTorch `torch.export` 遇到 `batch * 2`、`seq_len // 2` 等复合 `SymInt` 时如何映射为 `aether_sh.expr`？ONNX 如何覆盖 36+ 高频算子？
4. **单源直连构图与深层模型 IR 膨胀**：如何像 Modular MAX 一样在 Python 构图时**直接驱动 C++ MLIR-19 `OpBuilder`**（零二次翻译），并用 `aether.call` 折叠重复层避免 80 层大模型 IR 线性膨胀？

本章结合仓库真实源码逐段精讲上述 4 项商业级硬化改造。

---

## 13.1 权重离线重排契约（`aether.weight_plan` + `apply_weight_plan`）

### 核心痛点与设计原则
当 `FoldExternalWeightTransposePass`（折掉 `transB=1`）与 `FuseHorizontalMatmulPass`（将共享激活的多个 `matmul` 水平合并为 1 次大 GEMM + `slice`）依次执行时，它们会派生出新的逻辑权重名（例如先 `w#transpose_1_0`，再 `fused::w1#transpose_1_0|w2#transpose_1_0`）。

为了彻底打通「前端图优化 → 离线权重预打包 → NPU Runtime 加载」，我们在 `src/frontend/lib/Transforms/FrontendOptPasses.cpp` 中把每一步权重变换按拓扑顺序写入 `ModuleOp` 的标准 MLIR 属性 `aether.weight_plan`：

```cpp
// src/frontend/lib/Transforms/FrontendOptPasses.cpp
static void appendWeightPlanEntry(ModuleOp module, DictionaryAttr entry) {
  if (!module) return;
  MLIRContext *ctx = module.getContext();
  Builder b(ctx);
  auto dstAttr = entry.getAs<StringAttr>("dst");
  SmallVector<Attribute> entries;
  if (auto existing = module->getAttrOfType<ArrayAttr>("aether.weight_plan")) {
    for (Attribute a : existing) {
      if (auto d = llvm::dyn_cast<DictionaryAttr>(a)) {
        if (dstAttr && d.getAs<StringAttr>("dst") == dstAttr)
          return; // 按派生目标名幂等去重
      }
      entries.push_back(a);
    }
  }
  entries.push_back(entry);
  module->setAttr("aether.weight_plan", b.getArrayAttr(entries));
}
```

> **工程关键点**：
> - 因为 `aether.weight_plan` 是标准 MLIR `ArrayAttr<DictionaryAttr>`，它**天然随 `.aetherbc` 字节码无损序列化与反序列化**，无需维护旁路二进制协议！
> - `FoldExternalWeightTransposePass` 在 `FuseHorizontalMatmulPass` 之前执行，因此 `aether.weight_plan` 自动形成拓扑 DAG（先 `transpose`，再 `concat`）。

在 Python 侧，[packer.py](../../src/frontend/python/aether/weights/packer.py) 可直接从 `.aetherbc` 提取计划并对原始 SafeTensors/PyTorch/NumPy 权重执行离线打包：

```python
from aether import apply_weight_plan, extract_weight_plan

# 1. 直接从 .aetherbc 二进制契约中提取 L3 权重派生计划（无需源码或 Python IR）
plan = extract_weight_plan("swiglu_fused.aetherbc")
# -> [
#      {"dst": "mlp.gate.weight#transpose_1_0", "op": "transpose", "perm": [1, 0], "sources": ["mlp.gate.weight"]},
#      {"dst": "mlp.up.weight#transpose_1_0",   "op": "transpose", "perm": [1, 0], "sources": ["mlp.up.weight"]},
#      {"dst": "fused::mlp.gate.weight#transpose_1_0|mlp.up.weight#transpose_1_0",
#       "op": "concat", "axis": 1,
#       "sources": ["mlp.gate.weight#transpose_1_0", "mlp.up.weight#transpose_1_0"]},
#    ]

# 2. 按拓扑顺序重排权重，并可选择 drop_consumed=True 释放被合并的旧权重
packed_weights = apply_weight_plan(raw_weights, plan, drop_consumed=True)
```

同时，`aether-compile --opt-pipeline` 会在输出目录自动生成 `<name>.weights_plan.json`，并在 `<name>.manifest.json` 中记录 `weight_plan_entries` 与 `dialect_abi`。

---

## 13.2 MLIR 方言 ABI 版本化（`BytecodeDialectInterface`）与算子绑定完备性门禁

为了让前端与中后端能够独立升级而不破坏存量 `.aetherbc` 文件，我们在 `AetherDialect` 与 `AetherSHDialect` 中注册了标准的 `mlir::BytecodeDialectInterface`：

```cpp
// src/frontend/lib/Dialect/Aether/AetherDialect.cpp
struct AetherDialectVersion : public DialectVersion {
  uint64_t majorVersion = 1;
  uint64_t minorVersion = 0;
};

struct AetherBytecodeInterface : public BytecodeDialectInterface {
  explicit AetherBytecodeInterface(Dialect *dialect)
      : BytecodeDialectInterface(dialect) {}

  void writeVersion(DialectBytecodeWriter &writer) const final {
    writer.writeVarInt(1); // major
    writer.writeVarInt(0); // minor
  }

  std::unique_ptr<DialectVersion>
  readVersion(DialectBytecodeReader &reader) const final {
    auto ver = std::make_unique<AetherDialectVersion>();
    if (failed(reader.readVarInt(ver->majorVersion)) ||
        failed(reader.readVarInt(ver->minorVersion)))
      return nullptr;
    return ver;
  }

  LogicalResult upgradeFromVersion(Operation *topLevelOp,
                                   const DialectVersion &version) const final {
    const auto &ver = static_cast<const AetherDialectVersion &>(version);
    if (ver.majorVersion > 1)
      return topLevelOp->emitError("Unsupported future aether dialect ABI version: ")
             << ver.majorVersion << "." << ver.minorVersion;
    return success();
  }
};
```

> **踩坑备忘**：在 MLIR-19 中，`DialectInterfaceBase` 的构造函数为 `protected`，因此子类必须写 `explicit AetherBytecodeInterface(Dialect *dialect) : BytecodeDialectInterface(dialect) {}`，不能使用 `using BytecodeDialectInterface::BytecodeDialectInterface;`（否则 `std::make_unique` 在 `addInterfaces<...>()` 内报访问权限错误）。

此外，本次补齐了 `aether.collective.all_to_all`（以及 `sigmoid/tanh/exp/sqrt/neg/reduce_mean/reduce_sum`）全链路，并在 `tests/python/test_route_a_contract_packer_importers.py` 加入了**自动化 `AetherOps.td` ↔ `bindings/src/aether_core.cpp` 100% 绑定完备性检查**，从根源上杜绝“方言加了 Op 却忘绑 `nanobind`”的漂移。

---

## 13.3 工业导入器升级：`torch.export` 复合 `SymInt` AST 与 36 算子 ONNX 导入器

1. **`torch.export` 复合 `SymInt` AST 递归映射**（[torch_export.py](../../src/frontend/python/aether/importers/torch_export.py)）：
   - 过去直接对 `SymInt` 调用 `str(s)`，遇到 `x.reshape(b * 2, s // 2, d)` 会生成非法符号名字符串；
   - 现通过 `_sympy_to_dim(expr)` 递归解析 SymPy AST（`Add / Mul / FloorDiv / Mod / Min / Max / Symbol / Integer`），精确映射为 L0 `AlgebraicDim` / `#aether_sh.expr<...>`；
   - 同步在 `AetherTorchInterpreter._bind_symbols` 增加仿射反解（例如 `mul(s18, 2) == 8 → s18 = 4`），支持直接对 `torch.export.Dim` 派生维度做动态执行验证。
2. **ONNX 导入器扩容至 36 个高频工业算子**（[onnx_importer.py](../../src/frontend/python/aether/importers/onnx_importer.py)）：
   - 新增 `Sigmoid / Silu / Tanh / Exp / Sqrt / Neg / Pow / Clip / Cast / ReduceMean / ReduceSum / Unsqueeze / Squeeze / Split / Identity / Dropout / Shape`，并自动前置调用 `onnx.shape_inference.infer_shapes`。

---

## 13.4 真单源直连 C++ MLIR-19 构图与 `aether.call` 子图模块化

### 1. 真单源直连构图（消除 Python IR → C++ 二次翻译）
在 [graph.py](../../src/frontend/python/aether/graph/graph.py) 中，`Graph(..., native_direct=True)`（默认开启）在创建时即实例化 C++ `aether._core.GraphBuilder`。后续每次 `add_weight()` 和 `emit_op()` 通过共享单源分派表 `emit_op_to_native_builder()` 直接向 C++ `mlir::OpBuilder` 发射节点。

导出时，[aether_core.cpp](../../bindings/src/aether_core.cpp) 新增 `PyGraphBuilder::exportArtifact(...)`：

```cpp
// bindings/src/aether_core.cpp
nb::tuple exportArtifact(bool runPipeline, bool optPipeline,
                         const std::string &specializeSpec,
                         bool doInlineCalls, bool verifyRoundtrip) const {
  // 在 C++ 侧微秒级克隆 ModuleOp，确保原构图会话不可变（同一模型可反复导出动态版/静态特化版/L3融合版）
  OwningOpRef<ModuleOp> cloned = module.get().clone();
  PassManager pm(&pyCtx->ctx);
  if (doInlineCalls) pm.addPass(aether::createInlineCalls());
  if (optPipeline) aether::buildOptPipeline(pm);
  else if (runPipeline) aether::buildFrontendPipeline(pm);
  if (!specializeSpec.empty()) {
    aether::SpecializeShapesOptions opts;
    opts.bindings = specializeSpec;
    pm.addPass(aether::createSpecializeShapes(opts));
  }
  ...
}
```

### 2. `aether.call` 子图模块化与 `--aether-inline-calls`
对于深层重复结构，现可通过 `with g.subgraph("shared_block", [...])` 定义一次子图，再在主图用 `ops.call("shared_block", [...])` 多次复用：

```python
with Graph("modular_16layer_net", [x_ty]) as g:
    with g.subgraph("shared_swiglu_block", [x_ty]) as sg:
        ...
        sg.output(out)

    cur = g.inputs[0]
    for _ in range(16):
        (cur,) = ops.call("shared_swiglu_block", [cur])
    g.output(cur)

compiled = CompiledModel(g.build_ir(run_pipeline=True))
art_modular = compiled.export_native_mlir(inline_calls=False)  # 1,480 B（保留 16 次 aether.call）
art_inlined = compiled.export_native_mlir(inline_calls=True)   # 2,338 B（一键内联展开，体积大 1.58x）
```

> **实测数据**：16 层共享 SwiGLU 块保留 `aether.call` 时 `.aetherbc` 仅 **1,480 字节**，一键 `inline_calls=True` 展开后为 **2,338 字节**（`1.58×` 压缩，且随层数增加线性扩大）；`inline_calls=True` 与 `opt_pipeline=True` 可无缝串联，且 `AetherTorchInterpreter` 递归执行 `aether.call` 与 PyTorch Golden 实测 **`CosSim = 1.000000`**。

---

## 本章实测命令

```bash
ctest --test-dir build --output-on-failure          # 17/17 PASSED (含 mlir_pos_call_and_inline & mlir_neg_verify_invalid_call)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v \
  tests/python/test_route_a_contract_packer_importers.py \
  tests/python/test_route_c_direct_builder_and_call.py
```
