#include "aether/Dialect/Aether/AetherDialect.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "aether/Dialect/Aether/AetherDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "aether/Dialect/Aether/AetherAttrDefs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "aether/Dialect/Aether/AetherTypeDefs.cpp.inc"

#define GET_OP_CLASSES
#include "aether/Dialect/Aether/AetherOps.cpp.inc"

using namespace mlir;
using namespace aether;

void AetherDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "aether/Dialect/Aether/AetherAttrDefs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "aether/Dialect/Aether/AetherTypeDefs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "aether/Dialect/Aether/AetherOps.cpp.inc"
      >();
}

LogicalResult CastOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto outTy = cast<TensorType>(getResult().getType());
  if (inTy.getShape() != outTy.getShape())
    return emitOpError("aether.cast requires identical input and result shapes");
  if (inTy.getDevice() != outTy.getDevice())
    return emitOpError("aether.cast cannot cross devices; insert aether.transfer");
  return success();
}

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

  // 校验缩并维 K 严格相等（利用 aether_sh 属性唯一化指针直接比较）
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

LogicalResult SoftmaxOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  int64_t axis = getAxis();
  int64_t rank = static_cast<int64_t>(inTy.getShape().getRank());
  if (axis < 0 || axis >= rank)
    return emitOpError("aether.softmax axis must be normalized in [0, rank)");
  return success();
}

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
