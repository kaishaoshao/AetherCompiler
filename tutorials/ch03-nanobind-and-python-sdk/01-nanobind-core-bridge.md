# 3.1 节：`aether._core`（`nanobind` C++ 桥接与 `FileLineColLoc` 透传分函数精讲）

## 1. 这节课做什么

实现 Layer 4 语言桥接层 `bindings/src/aether_core.cpp`，绕开缓慢的官方 MLIR Python C-API，直接用 **`nanobind`** 把 C++ `MLIRContext`、`OpBuilder`、前端优化流水线与 `.aetherbc` 序列化导出为单一二进制扩展 `aether._core`。

## 2. 文件职责对照表

| 文件 | 职责 |
| :--- | :--- |
| `bindings/CMakeLists.txt` | 用 `nanobind_add_module(_core STABLE_ABI ...)` 编译扩展并链接 L0–L3 静态库。 |
| `bindings/src/aether_core.cpp` | 实现 `PyContext`、`PyGraphBuilder` 与 `NB_MODULE(_core, m)` 导出表。 |

## 3. 分函数深度精讲（`bindings/src/aether_core.cpp`）

### 3.1 `PyContext::PyContext()`
- **职责**：每个 Python `Context()` 对象独占一个 `mlir::MLIRContext`，构造时预加载 `AetherSHDialect`、`AetherDialect`、`AetherRDialect`。
- **生命周期安全**：在 `NB_MODULE` 中为 `GraphBuilder` 的构造函数加上 `nb::keep_alive<1, 2>()`，确保只要 `GraphBuilder` 存活，其引用的 `PyContext` 就绝不会被 Python GC 提前销毁（防止 C++ 悬空指针崩溃）。

### 3.2 `parseElementType(ctx, dtype)` & `buildShapeAttr(ctx, dims)`
- **`parseElementType`**：把 Python 侧统一字符串（`"f32"`, `"bf16"`, `"i64"` 等）映射为 MLIR 内置元素类型。
- **`buildShapeAttr`**：遍历字符串维度列表：若全为合法十进制整数（含 `-1`）构造 `ConstDimAttr`，否则构造 `SymDimAttr`，最终打包为 `#aether_sh.shape<[...]> `。

### 3.3 `PyGraphBuilder::makeLoc(file, line)`
- **商业调试关键**：直接调用 `mlir::FileLineColLoc::get(&pyCtx->ctx, file, line, 0)`，把 Python 调用栈抓到的用户源码路径和行号挂在每一条 MLIR `Operation` 上。哪怕错误发生在第 3 步 C++ `ValidateDevicesPass` 中，报错信息依然能精准指出用户的哪一行 Python 代码写错了设备！

### 3.4 `addInputTensor()` / `emitConstantExternal()` / `emitRelaxedAdd()` / `emitRelaxedMatmul()`
- **句柄索引模式**：内部用 `std::vector<mlir::Value> values` 管理 SSA 值，向 Python 返回轻量的整数句柄 `size_t`——避免了在每次构图调用时频繁分配/回收 Python 包装对象，大幅提升大型 LLM（上千个 Op）的构图速度。

### 3.5 `finalizeOutputs()` / `runFrontendPipeline()` / `toBytecode()` / `contentDigest()`
- **`finalizeOutputs`**：插入终结符 `aether.output` 并同步回写 `aether.graph` 的 `function_type` 签名；
- **`runFrontendPipeline`**：直接构造 `mlir::PassManager` 运行 `aether::buildFrontendPipeline(pm)`，结束后强制运行 `mlir::verify(*module)`；
- **`toBytecode` & `contentDigest`**：直接复用 Layer 1 `aether::contract` 函数，向 Python 返回 `bytes` 与 64 位 SHA-256 字符串。
