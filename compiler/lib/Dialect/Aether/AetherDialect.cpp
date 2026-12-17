#include "aether/Dialect/Aether/AetherDialect.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/SmallSet.h"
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

namespace {
struct AetherDialectVersion : public DialectVersion {
  uint64_t majorVersion = 1;
  uint64_t minorVersion = 0;
};

struct AetherBytecodeInterface : public BytecodeDialectInterface {
  explicit AetherBytecodeInterface(Dialect *dialect) : BytecodeDialectInterface(dialect) {}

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
} // namespace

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
  addInterfaces<AetherBytecodeInterface>();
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

LogicalResult GroupedMatmulOp::verify() {
  auto lhsTy = cast<TensorType>(getLhs().getType());
  auto rhsTy = cast<TensorType>(getRhs().getType());
  auto offTy = cast<TensorType>(getExpertOffsets().getType());
  auto resTy = cast<TensorType>(getResult().getType());

  if (lhsTy.getDevice() != rhsTy.getDevice() ||
      lhsTy.getDevice() != offTy.getDevice() ||
      lhsTy.getDevice() != resTy.getDevice())
    return emitOpError("aether.grouped_matmul operands and result must reside on the same device");

  auto lDims = lhsTy.getShape().getDims();
  auto rDims = rhsTy.getShape().getDims();
  auto oDims = offTy.getShape().getDims();
  auto resDims = resTy.getShape().getDims();
  if (lDims.size() != 2)
    return emitOpError("aether.grouped_matmul requires rank-2 lhs [M, K]");
  if (rDims.size() != 3)
    return emitOpError("aether.grouped_matmul requires rank-3 rhs [E, K, N]");
  if (oDims.size() != 1)
    return emitOpError("aether.grouped_matmul requires rank-1 expert_offsets [E+1]");
  if (resDims.size() != 2)
    return emitOpError("aether.grouped_matmul requires rank-2 result [M, N]");

  if (lhsTy.getElementType() != rhsTy.getElementType() ||
      lhsTy.getElementType() != resTy.getElementType())
    return emitOpError("aether.grouped_matmul requires lhs, rhs, and result element types to match");
  if (!offTy.getElementType().isInteger(32) && !offTy.getElementType().isInteger(64))
    return emitOpError("aether.grouped_matmul expert_offsets must be i32 or i64");

  if (lDims[1] != rDims[1])
    return emitOpError("aether.grouped_matmul contraction dim K mismatch: ")
           << lDims[1] << " vs " << rDims[1];
  if (resDims[0] != lDims[0] || resDims[1] != rDims[2])
    return emitOpError("aether.grouped_matmul result shape must be [M, N]");
  if (auto eConst = llvm::dyn_cast<aether::sh::ConstDimAttr>(rDims[0])) {
    if (auto offConst = llvm::dyn_cast<aether::sh::ConstDimAttr>(oDims[0])) {
      if (offConst.getValue() != eConst.getValue() + 1)
        return emitOpError("aether.grouped_matmul expert_offsets length must equal E + 1 (")
               << (eConst.getValue() + 1) << "), got " << offConst.getValue();
    }
  }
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

LogicalResult LayerNormOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto wTy = cast<TensorType>(getWeight().getType());
  auto resTy = cast<TensorType>(getResult().getType());

  if (inTy != resTy)
    return emitOpError("aether.layer_norm requires input and result types to match");
  if (wTy.getShape().getRank() != 1)
    return emitOpError("aether.layer_norm weight must be rank-1");
  auto inDims = inTy.getShape().getDims();
  if (inDims.empty() || inDims.back() != wTy.getShape().getDims()[0])
    return emitOpError("aether.layer_norm weight size must match input last dimension");
  if (Value b = getBias()) {
    auto bTy = cast<TensorType>(b.getType());
    if (bTy.getShape().getRank() != 1 || inDims.back() != bTy.getShape().getDims()[0])
      return emitOpError("aether.layer_norm bias size must match input last dimension");
  }
  return success();
}

LogicalResult Conv1dOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto wTy = cast<TensorType>(getWeight().getType());
  auto resTy = cast<TensorType>(getResult().getType());
  if (inTy.getShape().getRank() != 3 || wTy.getShape().getRank() != 3 ||
      resTy.getShape().getRank() != 3)
    return emitOpError("aether.conv1d requires rank-3 [B, C, L] input/result and [C_out, C_in/G, K] weight");
  if (inTy.getDevice() != wTy.getDevice() || inTy.getDevice() != resTy.getDevice())
    return emitOpError("aether.conv1d operands and result must reside on the same device");
  if (getStride() <= 0 || getDilation() <= 0 || getGroups() <= 0)
    return emitOpError("aether.conv1d stride, dilation, and groups must be positive");
  return success();
}

LogicalResult Conv2dOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  auto wTy = cast<TensorType>(getWeight().getType());
  auto resTy = cast<TensorType>(getResult().getType());
  if (inTy.getShape().getRank() != 4 || wTy.getShape().getRank() != 4 ||
      resTy.getShape().getRank() != 4)
    return emitOpError("aether.conv2d requires rank-4 [B, C, H, W] input/result and [C_out, C_in/G, KH, KW] weight");
  if (inTy.getDevice() != wTy.getDevice() || inTy.getDevice() != resTy.getDevice())
    return emitOpError("aether.conv2d operands and result must reside on the same device");
  if (getStride().size() != 2 || getPadding().size() != 2 || getDilation().size() != 2)
    return emitOpError("aether.conv2d stride, padding, and dilation must be 2-element arrays");
  if (getGroups() <= 0)
    return emitOpError("aether.conv2d groups must be positive");
  return success();
}

LogicalResult QuantDequantizeOp::verify() {
  auto qwTy = cast<TensorType>(getQweight().getType());
  auto scTy = cast<TensorType>(getScales().getType());
  auto resTy = cast<TensorType>(getResult().getType());
  if (qwTy.getDevice() != scTy.getDevice() || qwTy.getDevice() != resTy.getDevice())
    return emitOpError("aether.quant.dequantize operands and result must reside on the same device");
  if (Value z = getZeros()) {
    if (cast<TensorType>(z.getType()).getDevice() != qwTy.getDevice())
      return emitOpError("aether.quant.dequantize zeros must reside on the same device");
  }
  int64_t bits = getBits();
  if (bits != 4 && bits != 8)
    return emitOpError("aether.quant.dequantize supports bits in {4, 8}, got ") << bits;
  if (getScheme().empty())
    return emitOpError("aether.quant.dequantize requires non-empty scheme");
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

LogicalResult ConcatOp::verify() {
  if (getInputs().empty())
    return emitOpError("aether.concat requires at least one input");
  auto firstTy = cast<TensorType>(getInputs().front().getType());
  int64_t rank = static_cast<int64_t>(firstTy.getShape().getRank());
  int64_t axis = getAxis();
  if (axis < 0 || axis >= rank)
    return emitOpError("aether.concat axis out of range [0, rank)");
  for (Value v : getInputs()) {
    auto ty = cast<TensorType>(v.getType());
    if (ty.getDevice() != firstTy.getDevice())
      return emitOpError("aether.concat inputs must reside on the same device");
    if (static_cast<int64_t>(ty.getShape().getRank()) != rank)
      return emitOpError("aether.concat inputs must have identical rank");
  }
  return success();
}

LogicalResult SliceOp::verify() {
  auto inTy = cast<TensorType>(getInput().getType());
  int64_t rank = static_cast<int64_t>(inTy.getShape().getRank());
  int64_t axis = getAxis();
  if (axis < 0 || axis >= rank)
    return emitOpError("aether.slice axis out of range [0, rank)");
  int64_t start = static_cast<int64_t>(getStart());
  int64_t end = static_cast<int64_t>(getEnd());
  if (start < 0 || end <= start)
    return emitOpError("aether.slice requires 0 <= start < end");
  return success();
}

static LogicalResult verifyCollectiveLanes(Operation *op, ValueRange inputs,
                                           ResultRange results) {
  if (inputs.size() < 2)
    return op->emitOpError("collective requires at least 2 device lanes");
  if (inputs.size() != results.size())
    return op->emitOpError("collective input lane count must match result lane count");
  SmallVector<DeviceRefAttr> seenDevices;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto inTy = cast<aether::TensorType>(inputs[i].getType());
    auto outTy = cast<aether::TensorType>(results[i].getType());
    if (inTy.getDevice() != outTy.getDevice())
      return op->emitOpError("collective lane ") << i << " input/result device mismatch";
    if (llvm::is_contained(seenDevices, inTy.getDevice()))
      return op->emitOpError("collective contains duplicate device lane: ") << inTy.getDevice();
    seenDevices.push_back(inTy.getDevice());
  }
  return success();
}

LogicalResult AllReduceOp::verify() {
  if (failed(verifyCollectiveLanes(getOperation(), getInputs(), getResults())))
    return failure();
  StringRef rop = getReduceOp();
  if (rop != "sum" && rop != "mean" && rop != "max")
    return emitOpError("aether.collective.all_reduce supports sum/mean/max, got ") << rop;
  auto shape0 = cast<TensorType>(getInputs().front().getType()).getShape();
  for (size_t i = 0; i < getInputs().size(); ++i) {
    if (cast<TensorType>(getInputs()[i].getType()).getShape() != shape0 ||
        cast<TensorType>(getResults()[i].getType()).getShape() != shape0)
      return emitOpError("aether.collective.all_reduce requires identical shapes across all lanes");
  }
  return success();
}

LogicalResult AllGatherOp::verify() {
  if (failed(verifyCollectiveLanes(getOperation(), getInputs(), getResults())))
    return failure();
  auto rank = static_cast<int64_t>(cast<aether::TensorType>(getInputs().front().getType()).getShape().getRank());
  if (static_cast<int64_t>(getAxis()) < 0 || static_cast<int64_t>(getAxis()) >= rank)
    return emitOpError("aether.collective.all_gather axis out of range");
  return success();
}

LogicalResult AllToAllOp::verify() {
  if (failed(verifyCollectiveLanes(getOperation(), getInputs(), getResults())))
    return failure();
  auto rank = static_cast<int64_t>(cast<aether::TensorType>(getInputs().front().getType()).getShape().getRank());
  if (static_cast<int64_t>(getSplitAxis()) < 0 || static_cast<int64_t>(getSplitAxis()) >= rank ||
      static_cast<int64_t>(getConcatAxis()) < 0 || static_cast<int64_t>(getConcatAxis()) >= rank)
    return emitOpError("aether.collective.all_to_all split/concat axis out of range");
  return success();
}

static LogicalResult verifyReduceOp(Operation *op, aether::TensorType inTy,
                                    aether::TensorType outTy, int64_t axis,
                                    bool keepdims) {
  if (inTy.getDevice() != outTy.getDevice())
    return op->emitOpError("reduce op cannot cross devices");
  if (inTy.getElementType() != outTy.getElementType())
    return op->emitOpError("reduce op requires matching element type");
  auto inDims = inTy.getShape().getDims();
  int64_t rank = static_cast<int64_t>(inDims.size());
  if (axis < 0 || axis >= rank)
    return op->emitOpError("reduce axis ") << axis << " out of range [0, " << rank << ")";
  SmallVector<Attribute> expected;
  for (int64_t i = 0; i < rank; ++i) {
    if (i == axis) {
      if (keepdims)
        expected.push_back(sh::ConstDimAttr::get(op->getContext(), 1));
    } else {
      expected.push_back(inDims[i]);
    }
  }
  auto expectedShape = sh::ShapeAttr::get(op->getContext(), expected);
  if (outTy.getShape() != expectedShape)
    return op->emitOpError("reduce output shape mismatch: expected ")
           << expectedShape << ", got " << outTy.getShape();
  return success();
}

LogicalResult ReduceMeanOp::verify() {
  return verifyReduceOp(getOperation(), cast<TensorType>(getInput().getType()),
                        cast<TensorType>(getResult().getType()), getAxis(),
                        getKeepdims());
}

LogicalResult ReduceSumOp::verify() {
  return verifyReduceOp(getOperation(), cast<TensorType>(getInput().getType()),
                        cast<TensorType>(getResult().getType()), getAxis(),
                        getKeepdims());
}

static bool isScalarBoolTensor(Type ty) {
  auto t = llvm::dyn_cast<aether::TensorType>(ty);
  if (!t) return false;
  auto intTy = llvm::dyn_cast<IntegerType>(t.getElementType());
  if (!intTy || intTy.getWidth() != 1) return false;
  auto dims = t.getShape().getDims();
  if (dims.empty()) return true; // rank-0 scalar bool
  int64_t total = 1;
  for (Attribute d : dims) {
    auto c = llvm::dyn_cast<sh::ConstDimAttr>(d);
    if (!c || c.getValue() <= 0) return false;
    total *= c.getValue();
  }
  return total == 1;
}

LogicalResult YieldOp::verify() {
  Operation *parent = getOperation()->getParentOp();
  if (!parent || !isa<CondOp, WhileOp>(parent))
    return emitOpError("aether.yield must be nested inside aether.cond or aether.while");
  return success();
}

LogicalResult CondOp::verify() {
  if (!isScalarBoolTensor(getPred().getType()))
    return emitOpError("aether.cond predicate must be a scalar i1/bool aether.tensor");
  if (getThenRegion().empty() || getElseRegion().empty())
    return emitOpError("aether.cond requires non-empty then and else regions");
  auto thenYield = dyn_cast_or_null<YieldOp>(getThenRegion().front().getTerminator());
  auto elseYield = dyn_cast_or_null<YieldOp>(getElseRegion().front().getTerminator());
  if (!thenYield || !elseYield)
    return emitOpError("aether.cond branches must terminate with aether.yield");
  if (thenYield.getOperands().size() != getResults().size() ||
      elseYield.getOperands().size() != getResults().size())
    return emitOpError("aether.cond branch yield count must match result count");
  for (size_t i = 0; i < getResults().size(); ++i) {
    Type resTy = getResults()[i].getType();
    if (thenYield.getOperands()[i].getType() != resTy)
      return emitOpError("aether.cond then-branch yield ") << i << " type mismatch: expected "
             << resTy << ", got " << thenYield.getOperands()[i].getType();
    if (elseYield.getOperands()[i].getType() != resTy)
      return emitOpError("aether.cond else-branch yield ") << i << " type mismatch: expected "
             << resTy << ", got " << elseYield.getOperands()[i].getType();
  }
  return success();
}

LogicalResult WhileOp::verify() {
  if (getInits().size() != getResults().size())
    return emitOpError("aether.while init count must match result count");
  for (size_t i = 0; i < getInits().size(); ++i) {
    if (getInits()[i].getType() != getResults()[i].getType())
      return emitOpError("aether.while init/result ") << i << " type mismatch";
  }
  if (getCondRegion().empty() || getBodyRegion().empty())
    return emitOpError("aether.while requires non-empty cond and body regions");
  Block &condBlk = getCondRegion().front();
  Block &bodyBlk = getBodyRegion().front();
  if (condBlk.getNumArguments() != getInits().size() ||
      bodyBlk.getNumArguments() != getInits().size())
    return emitOpError("aether.while region block argument count must match init count");
  for (size_t i = 0; i < getInits().size(); ++i) {
    if (condBlk.getArgument(i).getType() != getInits()[i].getType())
      return emitOpError("aether.while cond block arg ") << i << " type mismatch";
    if (bodyBlk.getArgument(i).getType() != getInits()[i].getType())
      return emitOpError("aether.while body block arg ") << i << " type mismatch";
  }
  auto condYield = dyn_cast_or_null<YieldOp>(condBlk.getTerminator());
  if (!condYield || condYield.getOperands().size() != 1 ||
      !isScalarBoolTensor(condYield.getOperands()[0].getType()))
    return emitOpError("aether.while cond region must yield a single scalar i1/bool tensor");
  auto bodyYield = dyn_cast_or_null<YieldOp>(bodyBlk.getTerminator());
  if (!bodyYield || bodyYield.getOperands().size() != getResults().size())
    return emitOpError("aether.while body region yield count must match result count");
  for (size_t i = 0; i < getResults().size(); ++i) {
    if (bodyYield.getOperands()[i].getType() != getResults()[i].getType())
      return emitOpError("aether.while body yield ") << i << " type mismatch";
  }
  return success();
}

LogicalResult AssumeOp::verify() {
  if (getSymbol().empty())
    return emitOpError("aether.assume requires a non-empty symbol name");
  StringRef pred = getPredicate();
  if (pred != "ge" && pred != "le" && pred != "gt" && pred != "lt" &&
      pred != "eq" && pred != "divisible_by")
    return emitOpError("aether.assume unsupported predicate: ") << pred;
  if (pred == "divisible_by" && getRhs() <= 0)
    return emitOpError("aether.assume divisible_by requires positive divisor, got ") << getRhs();
  return success();
}

LogicalResult PagedKVWriteOp::verify() {
  auto kTy = cast<TensorType>(getKey().getType());
  auto vTy = cast<TensorType>(getValue().getType());
  auto kcTy = cast<BufferType>(getKCache().getType());
  auto vcTy = cast<BufferType>(getVCache().getType());
  auto slotTy = cast<TensorType>(getSlotMapping().getType());

  if (kTy != vTy)
    return emitOpError("aether.paged_kv_write requires identical key and value types");
  if (kcTy != vcTy)
    return emitOpError("aether.paged_kv_write requires identical k_cache and v_cache buffer types");
  if (kTy.getDevice() != kcTy.getDevice() || kTy.getDevice() != slotTy.getDevice())
    return emitOpError("aether.paged_kv_write operands must reside on the same device");
  if (kTy.getShape().getRank() != 3)
    return emitOpError("aether.paged_kv_write requires rank-3 key/value [num_tokens, n_kv, head_dim]");
  if (kcTy.getShape().getRank() != 4)
    return emitOpError("aether.paged_kv_write requires rank-4 k_cache/v_cache [num_blocks, block_size, n_kv, head_dim]");
  if (slotTy.getShape().getRank() != 1)
    return emitOpError("aether.paged_kv_write requires rank-1 slot_mapping [num_tokens]");
  if (!slotTy.getElementType().isInteger(32) && !slotTy.getElementType().isInteger(64))
    return emitOpError("aether.paged_kv_write slot_mapping must be i32 or i64");
  if (kTy.getElementType() != kcTy.getElementType())
    return emitOpError("aether.paged_kv_write key/value and cache element types must match");
  auto kDims = kTy.getShape().getDims();
  auto cDims = kcTy.getShape().getDims();
  if (slotTy.getShape().getDims()[0] != kDims[0])
    return emitOpError("aether.paged_kv_write slot_mapping length must match num_tokens");
  if (kDims[1] != cDims[2] || kDims[2] != cDims[3])
    return emitOpError("aether.paged_kv_write [n_kv, head_dim] must match cache dims [2, 3]");
  return success();
}

LogicalResult PagedAttentionOp::verify() {
  auto qTy = cast<TensorType>(getQuery().getType());
  auto resTy = cast<TensorType>(getResult().getType());
  auto kcTy = cast<BufferType>(getKCache().getType());
  auto vcTy = cast<BufferType>(getVCache().getType());
  auto btTy = cast<TensorType>(getBlockTables().getType());
  auto clTy = cast<TensorType>(getContextLens().getType());
  auto cuTy = cast<TensorType>(getCuSeqlensQ().getType());

  if (qTy != resTy)
    return emitOpError("aether.paged_attention requires query and result types to match");
  if (kcTy != vcTy)
    return emitOpError("aether.paged_attention requires identical k_cache and v_cache buffer types");
  if (qTy.getDevice() != kcTy.getDevice() || qTy.getDevice() != btTy.getDevice() ||
      qTy.getDevice() != clTy.getDevice() || qTy.getDevice() != cuTy.getDevice())
    return emitOpError("aether.paged_attention operands must reside on the same device");
  if (qTy.getShape().getRank() != 3)
    return emitOpError("aether.paged_attention requires rank-3 query [num_tokens, n_heads, head_dim]");
  if (kcTy.getShape().getRank() != 4)
    return emitOpError("aether.paged_attention requires rank-4 k_cache/v_cache [num_blocks, block_size, n_kv, head_dim]");
  if (btTy.getShape().getRank() != 2 || clTy.getShape().getRank() != 1 || cuTy.getShape().getRank() != 1)
    return emitOpError("aether.paged_attention requires block_tables[S, max_blk], context_lens[S], cu_seqlens_q[S+1]");
  auto isInt32Or64 = [](Type t) { return t.isInteger(32) || t.isInteger(64); };
  if (!isInt32Or64(btTy.getElementType()) || !isInt32Or64(clTy.getElementType()) ||
      !isInt32Or64(cuTy.getElementType()))
    return emitOpError("aether.paged_attention index tables must be i32 or i64");
  if (qTy.getElementType() != kcTy.getElementType())
    return emitOpError("aether.paged_attention query and cache element types must match");

  auto qDims = qTy.getShape().getDims();
  auto cDims = kcTy.getShape().getDims();
  if (qDims[2] != cDims[3])
    return emitOpError("aether.paged_attention head_dim mismatch between query and cache");
  if (auto nq = llvm::dyn_cast<aether::sh::ConstDimAttr>(qDims[1])) {
    if (auto nkv = llvm::dyn_cast<aether::sh::ConstDimAttr>(cDims[2])) {
      if (nkv.getValue() <= 0 || nq.getValue() % nkv.getValue() != 0)
        return emitOpError("aether.paged_attention num_heads must be divisible by num_kv_heads");
    }
  }
  if (btTy.getShape().getDims()[0] != clTy.getShape().getDims()[0])
    return emitOpError("aether.paged_attention block_tables and context_lens num_seqs mismatch");
  if (auto ns = llvm::dyn_cast<aether::sh::ConstDimAttr>(clTy.getShape().getDims()[0])) {
    if (auto cu = llvm::dyn_cast<aether::sh::ConstDimAttr>(cuTy.getShape().getDims()[0])) {
      if (cu.getValue() != ns.getValue() + 1)
        return emitOpError("aether.paged_attention cu_seqlens_q length must equal num_seqs + 1 (")
               << (ns.getValue() + 1) << "), got " << cu.getValue();
    }
  }
  return success();
}

LogicalResult CallOp::verify() {
  Operation *symTableOp = SymbolTable::getNearestSymbolTable(getOperation());
  if (!symTableOp)
    return emitOpError("aether.call requires an enclosing symbol table module");
  auto calleeOp = SymbolTable::lookupSymbolIn(symTableOp, getCalleeAttr());
  auto calleeGraph = dyn_cast_or_null<GraphOp>(calleeOp);
  if (!calleeGraph)
    return emitOpError("aether.call references unknown aether.graph @") << getCallee();
  auto fnTy = calleeGraph.getFunctionType();
  if (getOperands().size() != fnTy.getNumInputs())
    return emitOpError("aether.call operand count mismatch: expected ")
           << fnTy.getNumInputs() << ", got " << getOperands().size();
  if (getResults().size() != fnTy.getNumResults())
    return emitOpError("aether.call result count mismatch: expected ")
           << fnTy.getNumResults() << ", got " << getResults().size();
  for (size_t i = 0; i < fnTy.getNumInputs(); ++i) {
    if (getOperands()[i].getType() != fnTy.getInput(i))
      return emitOpError("aether.call operand ") << i << " type mismatch: expected "
             << fnTy.getInput(i) << ", got " << getOperands()[i].getType();
  }
  for (size_t i = 0; i < fnTy.getNumResults(); ++i) {
    if (getResults()[i].getType() != fnTy.getResult(i))
      return emitOpError("aether.call result ") << i << " type mismatch: expected "
             << fnTy.getResult(i) << ", got " << getResults()[i].getType();
  }
  return success();
}
