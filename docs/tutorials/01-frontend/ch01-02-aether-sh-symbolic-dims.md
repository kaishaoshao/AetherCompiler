# 1.2 节：Layer 0 `aether_sh` 符号维度方言与规范化求解（完整代码 + 分函数精讲）

## 1. 这节课做什么

实现完全独立、零上游语言依赖的 Layer 0 符号形状方言 **`aether_sh`**，把动态形状从 MLIR 内置的匿名 `?`（`ShapedType::kDynamic`）升级为可命名、可代数推导、可 $O(1)$ 判等的符号形状系统：

```text
传统 MLIR builtin.tensor:  tensor<?x?x256xbf16>              (两个 ? 无法证明是否相等！)
Aether Layer 0 aether_sh:  #aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>
                           #aether_sh.expr<"add", #aether_sh.sym<"past">, #aether_sh.sym<"seq">>
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `src/frontend/include/aether/Dialect/AetherSH/AetherSHAttrs.td` | 用 TableGen 声明 `aether_sh` 方言及 4 个属性（`ConstDim` / `SymDim` / `ExprDim` / `Shape`）。 |
| `src/frontend/include/aether/Dialect/AetherSH/AetherSHDialect.h` | 展开 TableGen 生成的 C++ 头文件声明，对外暴露属性类。 |
| `src/frontend/lib/Dialect/AetherSH/AetherSHDialect.cpp` | 实现方言注册、`getCanonical` 规范化、`broadcastShapes` 符号广播与 `getNumElementsExpr`。 |

### A. TableGen 定义：`src/frontend/include/aether/Dialect/AetherSH/AetherSHAttrs.td`

```tablegen
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"

def AetherSH_Dialect : Dialect {
  let name = "aether_sh";
  let summary = "Aether self-contained symbolic shape dialect (Layer 0)";
  let cppNamespace = "::aether::sh";
  // 开启默认属性解析/打印器：MLIR 自动根据下面各 Attr 的 assemblyFormat 生成 parse/print 代码。
  let useDefaultAttributePrinterParser = 1;
}

class AetherSH_Attr<string name, string attrMnemonic>
    : AttrDef<AetherSH_Dialect, name> {
  let mnemonic = attrMnemonic;
}

// 1. 静态维度: #aether_sh.const<4096>
def AetherSH_ConstDimAttr : AetherSH_Attr<"ConstDim", "const"> {
  let parameters = (ins "int64_t":$value);
  let assemblyFormat = "`<` $value `>`";
}

// 2. 命名符号维度: #aether_sh.sym<"batch">
def AetherSH_SymDimAttr : AetherSH_Attr<"SymDim", "sym"> {
  let parameters = (ins StringRefParameter<"symbol name">:$name);
  let assemblyFormat = "`<` $name `>`";
}

// 3. 二元符号代数表达式: #aether_sh.expr<"add", #aether_sh.sym<"past">, #aether_sh.sym<"seq">>
def AetherSH_ExprDimAttr : AetherSH_Attr<"ExprDim", "expr"> {
  let parameters = (ins
    StringRefParameter<"operator kind">:$kind,
    // 注意：lhs/rhs 使用通用 mlir::Attribute，以支持 ConstDim / SymDim / 嵌套 ExprDim 任意组合。
    "mlir::Attribute":$lhs,
    "mlir::Attribute":$rhs
  );
  let assemblyFormat = "`<` $kind `,` $lhs `,` $rhs `>`";
  let extraClassDeclaration = [{
    static mlir::Attribute getCanonical(mlir::MLIRContext *ctx,
                                        llvm::StringRef kind,
                                        mlir::Attribute lhs,
                                        mlir::Attribute rhs);
  }];
}

// 4. 静态 Rank 的符号形状: #aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<4096>]>
def AetherSH_ShapeAttr : AetherSH_Attr<"Shape", "shape"> {
  let parameters = (ins ArrayRefParameter<"mlir::Attribute">:$dims);
  let assemblyFormat = "`<` `[` $dims `]` `>`";
  let extraClassDeclaration = [{
    size_t getRank() const { return getDims().size(); }
    bool isStatic() const;
    static mlir::FailureOr<ShapeAttr> broadcastShapes(ShapeAttr lhs, ShapeAttr rhs);
    mlir::Attribute getNumElementsExpr() const;
  }];
}
```

### B. C++ 完整实现：`src/frontend/lib/Dialect/AetherSH/AetherSHDialect.cpp`

```cpp
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

// 展开 TableGen 生成的方言与属性存储/解析/打印实现。
#include "aether/Dialect/AetherSH/AetherSHDialect.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"

using namespace mlir;
using namespace aether::sh;

// 函数 1：向 MLIRContext 注册本方言拥有的全部自定义属性。
void AetherSHDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"
      >();
}

static bool isCommutativeOp(StringRef kind) {
  return kind == "add" || kind == "mul" || kind == "min" || kind == "max";
}

// 函数 2：构造期表达式规范化（常量折叠 + 交换律规范序 + 单位元/零元消除）。
Attribute ExprDimAttr::getCanonical(MLIRContext *ctx, StringRef kind,
                                    Attribute lhs, Attribute rhs) {
  auto cLhs = dyn_cast<ConstDimAttr>(lhs);
  auto cRhs = dyn_cast<ConstDimAttr>(rhs);

  // [阶段 1] 常量折叠：两端均为静态整数时编译期直接求值，避免生成无意义的 expr 节点。
  if (cLhs && cRhs) {
    int64_t a = cLhs.getValue();
    int64_t b = cRhs.getValue();
    if (kind == "add") return ConstDimAttr::get(ctx, a + b);
    if (kind == "sub") return ConstDimAttr::get(ctx, a - b);
    if (kind == "mul") return ConstDimAttr::get(ctx, a * b);
    // 注意防呆：除数 b == 0 时绝不执行 C++ 整数除法（防 SIGFPE），保留原表达式留待报错。
    if (kind == "floordiv" && b != 0) return ConstDimAttr::get(ctx, a / b);
    if (kind == "ceildiv" && b > 0) return ConstDimAttr::get(ctx, (a + b - 1) / b);
    if (kind == "mod" && b != 0) return ConstDimAttr::get(ctx, a % b);
    if (kind == "min") return ConstDimAttr::get(ctx, std::min(a, b));
    if (kind == "max") return ConstDimAttr::get(ctx, std::max(a, b));
  }

  // [阶段 2] 交换律规范序：
  //   规则 A: 若一侧是常量、一侧是符号/表达式，强制把常量挪到 rhs（方便阶段 3 统一检查 cRhs）。
  //   规则 B: 若两侧都是 SymDimAttr，按字典序排列（使 add(seq, batch) 与 add(batch, seq) 同指针！）。
  if (isCommutativeOp(kind)) {
    if (cLhs && !cRhs) {
      std::swap(lhs, rhs);
      std::swap(cLhs, cRhs);
    } else if (auto sLhs = dyn_cast<SymDimAttr>(lhs)) {
      if (auto sRhs = dyn_cast<SymDimAttr>(rhs)) {
        if (sRhs.getName() < sLhs.getName()) std::swap(lhs, rhs);
      }
    }
  }

  // [阶段 3] 单位元与零元消除（因阶段 2 已把常量统一挪到右侧，这里只需检查 cRhs）：
  if (cRhs) {
    int64_t b = cRhs.getValue();
    if ((kind == "add" || kind == "sub") && b == 0) return lhs;
    if (kind == "mul" && b == 1) return lhs;
    if (kind == "mul" && b == 0) return ConstDimAttr::get(ctx, 0);
    if ((kind == "floordiv" || kind == "ceildiv") && b == 1) return lhs;
  }

  // 兜底：无法再化简时构造唯一化的 ExprDimAttr。
  return ExprDimAttr::get(ctx, kind, lhs, rhs);
}

// 函数 3：判断是否全部为非负静态维度（排除 -1 等未推导占位符）。
bool ShapeAttr::isStatic() const {
  return llvm::all_of(getDims(), [](Attribute d) {
    auto c = dyn_cast<ConstDimAttr>(d);
    return c && c.getValue() >= 0;
  });
}

// 函数 4：符号广播形状推导（遵循 NumPy 右对齐广播规则）。
FailureOr<ShapeAttr> ShapeAttr::broadcastShapes(ShapeAttr lhs, ShapeAttr rhs) {
  auto lDims = lhs.getDims();
  auto rDims = rhs.getDims();
  size_t outRank = std::max(lDims.size(), rDims.size());
  SmallVector<Attribute> outDims(outRank);

  // 从最内维（右端）向左逐维对齐，i 表示距离最内维的偏移量。
  for (size_t i = 0; i < outRank; ++i) {
    size_t outIdx = outRank - 1 - i;
    bool hasL = i < lDims.size();
    bool hasR = i < rDims.size();
    if (!hasL) { outDims[outIdx] = rDims[rDims.size() - 1 - i]; continue; }
    if (!hasR) { outDims[outIdx] = lDims[lDims.size() - 1 - i]; continue; }

    Attribute ld = lDims[lDims.size() - 1 - i];
    Attribute rd = rDims[rDims.size() - 1 - i];

    // 【核心亮点】借助 MLIR Attribute Uniquing，静态相同 (256==256) 与符号相同
    // (sym<"batch">==sym<"batch">) 以及规范化后的表达式相同，全都是 O(1) 指针比较！
    if (ld == rd) { outDims[outIdx] = ld; continue; }

    // 单侧为静态 1 时，广播到另一侧（支持 [batch, 1] 与 [batch, seq] 广播为 [batch, seq]）。
    auto lc = dyn_cast<ConstDimAttr>(ld);
    auto rc = dyn_cast<ConstDimAttr>(rd);
    if (lc && lc.getValue() == 1) { outDims[outIdx] = rd; continue; }
    if (rc && rc.getValue() == 1) { outDims[outIdx] = ld; continue; }

    // 两个不同非 1 维度（如 4 vs 8，或未证明相等的两个符号 M vs N）返回 failure()。
    return failure();
  }
  return ShapeAttr::get(lhs.getContext(), outDims);
}

// 函数 5：计算张量总元素数的符号乘积表达式（供 LegalizeReshapePattern 消除 -1）。
Attribute ShapeAttr::getNumElementsExpr() const {
  MLIRContext *ctx = getContext();
  Attribute acc = ConstDimAttr::get(ctx, 1);
  for (Attribute d : getDims())
    acc = ExprDimAttr::getCanonical(ctx, "mul", acc, d);
  return acc;
}
```

---

## 3. 难点与工程注意事项

1. **为什么 `ExprDimAttr::getCanonical` 要把常量统一换到右侧？**
   - 如果不做交换律规范序，单位元消除要写两套对称分支（`0 + x` 和 `x + 0`，`1 * x` 和 `x * 1`），而且 `add(seq, batch)` 与 `add(batch, seq)` 在 MLIR 上下文里会分配出两个不同的指针，导致下游 `if (ld == rd)` 误判它们不相等！统一规范序后，既精简代码又天然享受 MLIR 指针唯一化红利。
2. **注意 `cLhs` 和 `cRhs` 交换时的联动细节**：
   - 看第 51 行 `std::swap(lhs, rhs); std::swap(cLhs, cRhs);`——如果只交换了 `lhs/rhs` 忘了同步交换 `cLhs/cRhs`，阶段 3 的 `if (cRhs)` 就会拿到旧的 `nullptr`，导致 `0 + x` 无法化简为 `x`！
3. **`isStatic()` 为什么要额外判断 `c.getValue() >= 0`？**
   - 在 Layer 2 `aether_r.reshape` 中允许用 `#aether_sh.const<-1>` 表示待推导维度。虽然 `-1` 类型上也是 `ConstDimAttr`，但它绝不是合法静态维，必须用 `>= 0` 排除。
4. **后续 Phase 2 扩展方向**：
   - 当遇到两个不同命名符号 `M` 和 `N` 广播时，当前 Phase 1 保守返回 `failure()`；Phase 2 可在此插入运行期断言 `aether_sh.assert_broadcastable` 并推导 `ExprDimAttr("max", M, N)`，完全不需要改写现有 `ShapeAttr` 结构。

---

## 4. 验证步骤

```bash
# 运行 Python 镜像符号代数与广播单测（与 C++ 规则 100% 一致）
PYTHONPATH=python python3 -m pytest -v tests/python/test_frontend_end_to_end.py -k "symbolic_dim or broadcast_shapes"
```
