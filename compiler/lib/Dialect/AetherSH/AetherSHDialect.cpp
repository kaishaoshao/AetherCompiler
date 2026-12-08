#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "aether/Dialect/AetherSH/AetherSHDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"

using namespace mlir;
using namespace aether::sh;

void AetherSHDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"
      >();
}

static bool isCommutativeOp(StringRef kind) {
  return kind == "add" || kind == "mul" || kind == "min" || kind == "max";
}

Attribute ExprDimAttr::getCanonical(MLIRContext *ctx, StringRef kind,
                                    Attribute lhs, Attribute rhs) {
  auto cLhs = dyn_cast<ConstDimAttr>(lhs);
  auto cRhs = dyn_cast<ConstDimAttr>(rhs);

  // 1. 常量折叠：两端均为静态维度时直接求值
  if (cLhs && cRhs) {
    int64_t a = cLhs.getValue();
    int64_t b = cRhs.getValue();
    if (kind == "add") return ConstDimAttr::get(ctx, a + b);
    if (kind == "sub") return ConstDimAttr::get(ctx, a - b);
    if (kind == "mul") return ConstDimAttr::get(ctx, a * b);
    if (kind == "floordiv" && b != 0) return ConstDimAttr::get(ctx, a / b);
    if (kind == "ceildiv" && b > 0) return ConstDimAttr::get(ctx, (a + b - 1) / b);
    if (kind == "mod" && b != 0) return ConstDimAttr::get(ctx, a % b);
    if (kind == "min") return ConstDimAttr::get(ctx, std::min(a, b));
    if (kind == "max") return ConstDimAttr::get(ctx, std::max(a, b));
  }

  // 2. 交换律规范序：符号在前、常量在后；同为符号时按字典序排列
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

  // 3. 单位元与零元消除
  if (cRhs) {
    int64_t b = cRhs.getValue();
    if ((kind == "add" || kind == "sub") && b == 0) return lhs;
    if (kind == "mul" && b == 1) return lhs;
    if (kind == "mul" && b == 0) return ConstDimAttr::get(ctx, 0);
    if ((kind == "floordiv" || kind == "ceildiv") && b == 1) return lhs;
  }

  return ExprDimAttr::get(ctx, kind, lhs, rhs);
}

bool ShapeAttr::isStatic() const {
  return llvm::all_of(getDims(), [](Attribute d) {
    auto c = dyn_cast<ConstDimAttr>(d);
    return c && c.getValue() >= 0;
  });
}

FailureOr<ShapeAttr> ShapeAttr::broadcastShapes(ShapeAttr lhs, ShapeAttr rhs) {
  auto lDims = lhs.getDims();
  auto rDims = rhs.getDims();
  size_t outRank = std::max(lDims.size(), rDims.size());
  SmallVector<Attribute> outDims(outRank);

  for (size_t i = 0; i < outRank; ++i) {
    size_t outIdx = outRank - 1 - i;
    bool hasL = i < lDims.size();
    bool hasR = i < rDims.size();
    if (!hasL) {
      outDims[outIdx] = rDims[rDims.size() - 1 - i];
      continue;
    }
    if (!hasR) {
      outDims[outIdx] = lDims[lDims.size() - 1 - i];
      continue;
    }

    Attribute ld = lDims[lDims.size() - 1 - i];
    Attribute rd = rDims[rDims.size() - 1 - i];
    // 指针相等即符号/静态严格相等
    if (ld == rd) {
      outDims[outIdx] = ld;
      continue;
    }
    auto lc = dyn_cast<ConstDimAttr>(ld);
    auto rc = dyn_cast<ConstDimAttr>(rd);
    if (lc && lc.getValue() == 1) {
      outDims[outIdx] = rd;
      continue;
    }
    if (rc && rc.getValue() == 1) {
      outDims[outIdx] = ld;
      continue;
    }
    return failure();
  }
  return ShapeAttr::get(lhs.getContext(), outDims);
}

Attribute ShapeAttr::getNumElementsExpr() const {
  MLIRContext *ctx = getContext();
  Attribute acc = ConstDimAttr::get(ctx, 1);
  for (Attribute d : getDims())
    acc = ExprDimAttr::getCanonical(ctx, "mul", acc, d);
  return acc;
}
