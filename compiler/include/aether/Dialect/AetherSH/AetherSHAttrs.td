//===----------------------------------------------------------------------===//
// Layer 0: AetherSH (Symbolic Shape) Dialect & Attributes
// Zero dependency on any other Aether dialect.
//===----------------------------------------------------------------------===//

#ifndef AETHER_DIALECT_AETHERSH_AETHERSHATTRS_TD
#define AETHER_DIALECT_AETHERSH_AETHERSHATTRS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"

def AetherSH_Dialect : Dialect {
  let name = "aether_sh";
  let summary = "Aether self-contained symbolic shape dialect (Layer 0)";
  let cppNamespace = "::aether::sh";
  let useDefaultAttributePrinterParser = 1;
}

class AetherSH_Attr<string name, string attrMnemonic>
    : AttrDef<AetherSH_Dialect, name> {
  let mnemonic = attrMnemonic;
}

// 静态常量维度: #aether_sh.const<4096>
def AetherSH_ConstDimAttr : AetherSH_Attr<"ConstDim", "const"> {
  let summary = "Static integer tensor dimension";
  let parameters = (ins "int64_t":$value);
  let assemblyFormat = "`<` $value `>`";
}

// 命名符号维度: #aether_sh.sym<"batch">
def AetherSH_SymDimAttr : AetherSH_Attr<"SymDim", "sym"> {
  let summary = "Named symbolic tensor dimension";
  let parameters = (ins StringRefParameter<"symbol name">:$name);
  let assemblyFormat = "`<` $name `>`";
}

// 代数表达式维度: #aether_sh.expr<"add", #aether_sh.sym<"past">, #aether_sh.sym<"seq">>
def AetherSH_ExprDimAttr : AetherSH_Attr<"ExprDim", "expr"> {
  let summary = "Algebraic binary expression over symbolic dimensions";
  let parameters = (ins
    StringRefParameter<"operator kind">:$kind,
    "mlir::Attribute":$lhs,
    "mlir::Attribute":$rhs
  );
  let assemblyFormat = "`<` $kind `,` $lhs `,` $rhs `>`";
  let extraClassDeclaration = [{
    /// 构造期自动常量折叠、单位元消除与交换律规范化，确保语义等价表达式拥有唯一指针。
    static mlir::Attribute getCanonical(mlir::MLIRContext *ctx,
                                        llvm::StringRef kind,
                                        mlir::Attribute lhs,
                                        mlir::Attribute rhs);
  }];
}

// 张量形状属性: #aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<4096>]>
def AetherSH_ShapeAttr : AetherSH_Attr<"Shape", "shape"> {
  let summary = "Statically-ranked symbolic tensor shape";
  let parameters = (ins ArrayRefParameter<"mlir::Attribute">:$dims);
  let assemblyFormat = "`<` `[` $dims `]` `>`";
  let extraClassDeclaration = [{
    size_t getRank() const { return getDims().size(); }
    bool isStatic() const;
    /// 计算两个符号形状的广播输出形状（右对齐，支持静态 1 与同名符号匹配）。
    static mlir::FailureOr<ShapeAttr> broadcastShapes(ShapeAttr lhs, ShapeAttr rhs);
    /// 计算张量总元素数的符号乘积表达式（用于消除 reshape 中的 -1）。
    mlir::Attribute getNumElementsExpr() const;
  }];
}

#endif // AETHER_DIALECT_AETHERSH_AETHERSHATTRS_TD
