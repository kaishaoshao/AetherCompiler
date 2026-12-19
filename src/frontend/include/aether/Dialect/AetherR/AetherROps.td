//===----------------------------------------------------------------------===//
// Layer 2: AetherR (Relaxed Frontend Dialect)
// Accepts broadcasting, -1 reshape, negative axes, and polymorphic matmul.
// Lowered completely into strict `aether` dialect by LegalizeRelaxedOpsPass.
//===----------------------------------------------------------------------===//

#ifndef AETHER_DIALECT_AETHERR_AETHERROPS_TD
#define AETHER_DIALECT_AETHERR_AETHERROPS_TD

include "aether/Dialect/Aether/AetherTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AetherR_Dialect : Dialect {
  let name = "aether_r";
  let summary = "Aether relaxed frontend dialect (Layer 2, non-optimizing)";
  let cppNamespace = "::aether::r";
  let dependentDialects = ["::aether::AetherDialect", "::aether::sh::AetherSHDialect"];
}

class AetherR_Op<string mnemonic, list<Trait> traits = []>
    : Op<AetherR_Dialect, mnemonic, traits>;

def AetherR_AddOp : AetherR_Op<"add", [Pure]> {
  let summary = "Relaxed broadcasting addition (lowers to broadcast_to + aether.add)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
}

def AetherR_MulOp : AetherR_Op<"mul", [Pure]> {
  let summary = "Relaxed broadcasting multiplication (lowers to broadcast_to + aether.mul)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
}

def AetherR_MatmulOp : AetherR_Op<"matmul", [Pure]> {
  let summary = "Relaxed rank-polymorphic matmul with batch broadcasting";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
}

def AetherR_ReshapeOp : AetherR_Op<"reshape", [Pure]> {
  let summary = "Relaxed reshape allowing a single -1 inferred dimension";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def AetherR_TransposeOp : AetherR_Op<"transpose", [Pure]> {
  let summary = "Relaxed transpose allowing negative axis indices";
  let arguments = (ins Aether_TensorType:$input, DenseI64ArrayAttr:$perm);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

#endif // AETHER_DIALECT_AETHERR_AETHERROPS_TD
