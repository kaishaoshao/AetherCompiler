#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "aether/Dialect/AetherSH/AetherSHDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"

using namespace mlir;
using namespace aether::sh;

namespace {
struct AetherSHDialectVersion : public DialectVersion {
  uint64_t majorVersion = 1;
  uint64_t minorVersion = 0;
};

struct AetherSHBytecodeInterface : public BytecodeDialectInterface {
  explicit AetherSHBytecodeInterface(Dialect *dialect) : BytecodeDialectInterface(dialect) {}

  void writeVersion(DialectBytecodeWriter &writer) const final {
    writer.writeVarInt(1); // major
    writer.writeVarInt(0); // minor
  }

  std::unique_ptr<DialectVersion>
  readVersion(DialectBytecodeReader &reader) const final {
    auto ver = std::make_unique<AetherSHDialectVersion>();
    if (failed(reader.readVarInt(ver->majorVersion)) ||
        failed(reader.readVarInt(ver->minorVersion)))
      return nullptr;
    return ver;
  }

  LogicalResult upgradeFromVersion(Operation *topLevelOp,
                                   const DialectVersion &version) const final {
    const auto &ver = static_cast<const AetherSHDialectVersion &>(version);
    if (ver.majorVersion > 1)
      return topLevelOp->emitError("Unsupported future aether_sh ABI version: ")
             << ver.majorVersion << "." << ver.minorVersion;
    return success();
  }
};
} // namespace

void AetherSHDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aether/Dialect/AetherSH/AetherSHAttrDefs.cpp.inc"
      >();
  addInterfaces<AetherSHBytecodeInterface>();
}

static bool isCommutativeOp(StringRef kind) {
  return kind == "add" || kind == "mul" || kind == "min" || kind == "max";
}

static Attribute tryCancelFactor(MLIRContext *ctx, Attribute expr,
                                 Attribute divisor) {
  if (expr == divisor)
    return ConstDimAttr::get(ctx, 1);
  if (auto cExpr = llvm::dyn_cast<ConstDimAttr>(expr)) {
    if (auto cDiv = llvm::dyn_cast<ConstDimAttr>(divisor)) {
      if (cDiv.getValue() != 0 && (cExpr.getValue() % cDiv.getValue() == 0))
        return ConstDimAttr::get(ctx, cExpr.getValue() / cDiv.getValue());
    }
    return nullptr;
  }
  if (auto e = llvm::dyn_cast<ExprDimAttr>(expr)) {
    if (e.getKind() == "mul") {
      if (Attribute left = tryCancelFactor(ctx, e.getLhs(), divisor))
        return ExprDimAttr::getCanonical(ctx, "mul", left, e.getRhs());
      if (Attribute right = tryCancelFactor(ctx, e.getRhs(), divisor))
        return ExprDimAttr::getCanonical(ctx, "mul", e.getLhs(), right);
    }
  }
  return nullptr;
}

Attribute ExprDimAttr::getCanonical(MLIRContext *ctx, StringRef kind,
                                    Attribute lhs, Attribute rhs) {
  auto cLhs = llvm::dyn_cast<ConstDimAttr>(lhs);
  auto cRhs = llvm::dyn_cast<ConstDimAttr>(rhs);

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
    } else if (auto sLhs = llvm::dyn_cast<SymDimAttr>(lhs)) {
      if (auto sRhs = llvm::dyn_cast<SymDimAttr>(rhs)) {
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

  // 4. 结合律常量合并：mul(mul(x, c1), c2) -> mul(x, c1 * c2)
  if (kind == "mul") {
    if (auto eLhs = llvm::dyn_cast<ExprDimAttr>(lhs)) {
      if (eLhs.getKind() == "mul") {
        if (auto cInner = llvm::dyn_cast<ConstDimAttr>(eLhs.getRhs())) {
          if (cRhs) {
            return ExprDimAttr::getCanonical(
                ctx, "mul", eLhs.getLhs(),
                ConstDimAttr::get(ctx, cInner.getValue() * cRhs.getValue()));
          }
          Attribute innerMul =
              ExprDimAttr::getCanonical(ctx, "mul", eLhs.getLhs(), rhs);
          return ExprDimAttr::getCanonical(ctx, "mul", innerMul, cInner);
        }
      }
    }
  }
  if (kind == "add" && cRhs) {
    if (auto eLhs = llvm::dyn_cast<ExprDimAttr>(lhs)) {
      if (eLhs.getKind() == "add") {
        if (auto cInner = llvm::dyn_cast<ConstDimAttr>(eLhs.getRhs())) {
          return ExprDimAttr::getCanonical(
              ctx, "add", eLhs.getLhs(),
              ConstDimAttr::get(ctx, cInner.getValue() + cRhs.getValue()));
        }
      }
    }
  }

  // 5. 符号公因子消元：floordiv(mul(batch, 144), batch) -> 144
  if (kind == "floordiv") {
    if (Attribute cancelled = tryCancelFactor(ctx, lhs, rhs))
      return cancelled;
  }

  return ExprDimAttr::get(ctx, kind, lhs, rhs);
}

bool ShapeAttr::isStatic() const {
  return llvm::all_of(getDims(), [](Attribute d) {
    auto c = llvm::dyn_cast<ConstDimAttr>(d);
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
    auto lc = llvm::dyn_cast<ConstDimAttr>(ld);
    auto rc = llvm::dyn_cast<ConstDimAttr>(rd);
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

Attribute ShapeAttr::parse(AsmParser &parser, Type odsType) {
  if (parser.parseLess())
    return {};
  SmallVector<Attribute> dims;
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() -> ParseResult {
        Attribute d;
        if (parser.parseAttribute(d))
          return failure();
        dims.push_back(d);
        return success();
      }))
    return {};
  if (parser.parseGreater())
    return {};
  return ShapeAttr::get(parser.getContext(), dims);
}

void ShapeAttr::print(AsmPrinter &printer) const {
  printer << "<[";
  llvm::interleaveComma(getDims(), printer, [&](Attribute d) { printer.printAttribute(d); });
  printer << "]>";
}
