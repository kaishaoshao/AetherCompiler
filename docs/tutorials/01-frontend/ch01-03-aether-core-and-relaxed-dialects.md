# 1.3 节：Layer 1 `aether` 核心强类型方言与 Layer 2 `aether_r` 宽松方言（完整代码 + 分函数精讲）

## 1. 这节课做什么

构建前后端唯一的稳定契约层 **`aether`**（强类型、无隐式广播、显式设备/权重/副作用 Chain）以及前端缓冲层 **`aether_r`**（接住所有广播、负轴、`-1` Reshape）：

```text
Layer 2 (aether_r): aether_r.add / mul / matmul / reshape(-1) / transpose(负轴)
                        │  (Ch02 LegalizeRelaxedOps 彻底消除)
                        ▼
Layer 1 (aether):   !aether.tensor<shape, dtype, device, {metadata}>
                    !aether.buffer<...> + !aether.chain + !aether.opaque
                    aether.graph / constant.external / add / mul / silu / matmul / rms_norm / custom ...
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `src/frontend/include/aether/Dialect/Aether/AetherTypes.td` | 定义 `DeviceRefAttr`、`TensorType`、`BufferType`、`ChainType`、`OpaqueType`。 |
| `src/frontend/include/aether/Dialect/Aether/AetherOps.td` | 定义 18 个 Phase 1 强契约核心算子（含 Trait 与 `hasVerifier = 1`）。 |
| `src/frontend/lib/Dialect/Aether/AetherDialect.cpp` | 实现方言初始化与 6 个强校验 `verify()` 函数。 |
| `src/frontend/include/aether/Dialect/AetherR/AetherROps.td` | 定义 5 个 Phase 1 宽松前端算子。 |

### A. 核心类型定义：`src/frontend/include/aether/Dialect/Aether/AetherTypes.td`

```tablegen
def Aether_Dialect : Dialect {
  let name = "aether";
  let cppNamespace = "::aether";
  // 声明依赖 L0 aether_sh，确保加载 aether 时自动加载符号形状方言。
  let dependentDialects = ["::aether::sh::AetherSHDialect"];
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

// 逻辑设备标识: #aether.device<"npu", 0>（不写死任何具体芯片型号或总线拓扑）
def Aether_DeviceRefAttr : AttrDef<Aether_Dialect, "DeviceRef"> {
  let mnemonic = "device";
  let parameters = (ins StringRefParameter<"device kind">:$kind, "int32_t":$id);
  let assemblyFormat = "`<` $kind `,` $id `>`";
}

// 核心不可变张量：保留可选 metadata 字典槽，给未来未知 NPU 中后端留出零侵入扩展点。
def Aether_TensorType : TypeDef<Aether_Dialect, "Tensor"> {
  let mnemonic = "tensor";
  let parameters = (ins
    "aether::sh::ShapeAttr":$shape,
    "mlir::Type":$elementType,
    "aether::DeviceRefAttr":$device,
    // 【关键坑点】默认值必须显式写 DictionaryAttr::get($_ctxt)，不能写 "{}"！
    // 否则 C++ 默认构造出的空 DictionaryAttr 为 nullptr，会导致打印/比较崩溃。
    DefaultValuedParameter<"mlir::DictionaryAttr", "mlir::DictionaryAttr::get($_ctxt)">:$metadata
  );
  // metadata 为空时自动省略打印，让 IR 保持极度干净可读。
  let assemblyFormat = "`<` $shape `,` $elementType `,` $device (`,` $metadata^)? `>`";
}

// 可变内存缓冲区（用于 LLM KV Cache 原地切片更新）
def Aether_BufferType : TypeDef<Aether_Dialect, "Buffer"> {
  let mnemonic = "buffer";
  let parameters = (ins
    "aether::sh::ShapeAttr":$shape,
    "mlir::Type":$elementType,
    "aether::DeviceRefAttr":$device,
    DefaultValuedParameter<"mlir::DictionaryAttr", "mlir::DictionaryAttr::get($_ctxt)">:$metadata
  );
  let assemblyFormat = "`<` $shape `,` $elementType `,` $device (`,` $metadata^)? `>`";
}

// 显式副作用序令牌：无参数零开销类型，用于串联 Buffer 写入与带状态 Custom Op。
def Aether_ChainType : TypeDef<Aether_Dialect, "Chain"> {
  let mnemonic = "chain";
}
```

### B. 关键算子定义片段：`src/frontend/include/aether/Dialect/Aether/AetherOps.td`

```tablegen
// 顶层计算图：
// - IsolatedFromAbove: 禁止图内部直接捕获外部 SSA 值，保证每张图是完全自包含的可独立编译单元；
// - SingleBlockImplicitTerminator<"OutputOp">: 规定图体内为单 Block，且必须以 aether.output 结尾。
def Aether_GraphOp : Aether_Op<"graph", [
    IsolatedFromAbove, Symbol, SingleBlockImplicitTerminator<"OutputOp">
]> {
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<FunctionType>:$function_type, StrArrayAttr:$sym_params);
  let regions = (region SizedRegion<1>:$body);
}

// 外部大权重引用：绝不把百 GB 权重塞进 DenseElementsAttr！只记录唯一权重名。
def Aether_ConstantExternalOp : Aether_Op<"constant.external", [Pure]> {
  let arguments = (ins StrAttr:$weight_name);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$weight_name attr-dict `:` type($result)";
}

// 【精髓】挂上 SameOperandsAndResultType Trait，一次性锁死：
//   1) 形状严格相等（禁止隐式广播）  2) 精度相同  3) 同设备！
def Aether_AddOp : Aether_Op<"add", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

// 一等自定义算子（注意：故意不加 [Pure]，因为可能原地修改 KV Cache Buffer！）
def Aether_CustomOp : Aether_Op<"custom"> {
  let arguments = (ins
    StrAttr:$symbol,
    Variadic<AnyType>:$operands,
    DefaultValuedAttr<DictionaryAttr, "{}">:$parameters
  );
  let results = (outs Variadic<AnyType>:$results);
}
```

### C. Verifier 完整实现：`src/frontend/lib/Dialect/Aether/AetherDialect.cpp`

```cpp
// 1. CastOp::verify — 禁止 cast 顺带改形状或偷偷跨设备拷贝
LogicalResult CastOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto outTy = cast<TensorType>(getResult().getType());
  if (inTy.getShape() != outTy.getShape())
    return emitOpError("aether.cast requires identical input and result shapes");
  if (inTy.getDevice() != outTy.getDevice())
    return emitOpError("aether.cast cannot cross devices; insert aether.transfer");
  return success();
}

// 2. MatmulOp::verify — 校验同设备、Rank>=2、缩并维 K 指针级相等、输出 M/N 匹配
LogicalResult MatmulOp::verify() {
  auto lhsTy = cast<TensorType>(getLhs().getType());
  auto rhsTy = cast<TensorType>(getRhs().getType());
  auto resTy = cast<TensorType>(getResult().getType());

  if (lhsTy.getDevice() != rhsTy.getDevice() || lhsTy.getDevice() != resTy.getDevice())
    return emitOpError("aether.matmul operands and result must reside on the same device");

  auto lDims = lhsTy.getShape().getDims();
  auto rDims = rhsTy.getShape().getDims();
  auto oDims = resTy.getShape().getDims();
  if (lDims.size() < 2 || rDims.size() < 2)
    return emitOpError("aether.matmul requires rank >= 2 operands (use aether_r.matmul for 1D)");

  // 即使 K 是符号维 #aether_sh.sym<"hidden">，也能 O(1) 捕获 lhs K != rhs K 错误！
  Attribute kLhs = lDims[lDims.size() - 1];
  Attribute kRhs = rDims[rDims.size() - 2];
  if (kLhs != kRhs)
    return emitOpError("aether.matmul contraction dimension mismatch: lhs K=")
           << kLhs << " vs rhs K=" << kRhs;

  if (oDims.size() < 2 ||
      oDims[oDims.size() - 2] != lDims[lDims.size() - 2] ||
      oDims[oDims.size() - 1] != rDims[rDims.size() - 1])
    return emitOpError("aether.matmul output M/N dimensions do not match operands");
  return success();
}

// 3. RMSNormOp::verify — 输出类型与输入全等，且 1D weight 长度 == 输入最后一维
LogicalResult RMSNormOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto wTy = cast<TensorType>(getWeight().getType());
  auto resTy = cast<TensorType>(getResult().getType());
  if (inTy != resTy)
    return emitOpError("aether.rms_norm requires input and result types to match");
  if (wTy.getShape().getRank() != 1)
    return emitOpError("aether.rms_norm weight must be rank-1");
  auto inDims = inTy.getShape().getDims();
  if (inDims.empty() || inDims.back() != wTy.getShape().getDims()[0])
    return emitOpError("aether.rms_norm weight size must match input last dimension");
  return success();
}

// 4. SoftmaxOp::verify — 轴必须归一化在 [0, rank)，禁止负轴进入 Layer 1
LogicalResult SoftmaxOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  int64_t axis = getAxis();
  int64_t rank = static_cast<int64_t>(inTy.getShape().getRank());
  if (axis < 0 || axis >= rank)
    return emitOpError("aether.softmax axis must be normalized in [0, rank)");
  return success();
}

// 5. ReshapeOp::verify — 严禁任何负数（特别是 -1）维度残留
LogicalResult ReshapeOp::verify() {
  auto resTy = cast<TensorType>(getResult().getType());
  for (Attribute dim : resTy.getShape().getDims()) {
    if (auto c = dyn_cast<aether::sh::ConstDimAttr>(dim)) {
      if (c.getValue() < 0)
        return emitOpError("aether.reshape forbids negative/inferred (-1) dims; use aether_r.reshape");
    }
  }
  return success();
}

// 6. TransposeOp::verify — 校验 perm 长度 == rank 且是 [0, rank) 的无重复排列
LogicalResult TransposeOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto perm = getPerm();
  size_t rank = inTy.getShape().getRank();
  if (perm.size() != rank)
    return emitOpError("aether.transpose permutation length must equal input rank");
  SmallVector<bool> seen(rank, false);
  for (int64_t p : perm) {
    if (p < 0 || static_cast<size_t>(p) >= rank || seen[p])
      return emitOpError("aether.transpose requires a valid non-negative permutation of [0, rank)");
    seen[p] = true;
  }
  return success();
}
```

---

## 3. 难点与工程注意事项

1. **为什么 `aether.custom` 与 `aether.buffer.slice_store` 严禁标注 `[Pure]`？**
   - MLIR 的 `CSE` 和 `DCE` 依赖 `Pure`（即 `NoMemoryEffect`）判断算子是否可合并或删除。如果误给 `custom` 标了 `[Pure]`，而它又原地修改了 KV Cache Buffer，或者连续调用两次带相同符号名的有状态算子，CSE/DCE 就会把它静默删掉或合并，造成极难排查的大模型推理错乱！
2. **为什么 `AetherOps.td` 的 `verify()` 要故意做得很“苛刻”？**
   - 商业编译器最重要的工程铁律是 **Fail Fast（尽早暴露错误）**。在前端构造阶段多写 20 行 `verify()`，就能挡住 90% 的非法 IR 流入下游中后端；这也是为什么 `tests/mlir/verify_invalid_*.mlir` 里专门写了 4 份负向测试来反向验证 Verifier 自身没漏检。
3. **为什么 `aether_r`（Layer 2）故意几乎不写复杂 Verifier？**
   - `aether_r` 是“非优化接收层”，它的存在就是让 PyTorch/ONNX 导入器和 Python SDK 可以轻松发射带广播/负轴/`-1` 的图，然后把全部检查与展开逻辑**唯一集中到 Ch02 的 `LegalizeRelaxedOpsPass`**，避免逻辑分散在多个前端里。

---

## 4. 验证步骤

```bash
# 安装 libmlir-19-dev 并编译后，运行 4 份 Verifier 负向门禁测试
ctest --test-dir build -R "mlir_neg_verify_invalid" --output-on-failure
```
