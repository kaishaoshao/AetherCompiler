#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "aether/Contract/Bytecode.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace mlir;

namespace {

/// 持有线程隔离的 MLIRContext 并预加载 L0/L1/L2 全部方言。
struct AetherPyContext {
  MLIRContext ctx;

  AetherPyContext() {
    ctx.getOrLoadDialect<aether::sh::AetherSHDialect>();
    ctx.getOrLoadDialect<aether::AetherDialect>();
    ctx.getOrLoadDialect<aether::r::AetherRDialect>();
  }
};

/// 将字符串 dtype 映射为标准 MLIR Element Type（含 FP8 E4M3FN 与量化整型）。
static Type parseElementType(MLIRContext *ctx, const std::string &dtype) {
  Builder b(ctx);
  if (dtype == "f32") return b.getF32Type();
  if (dtype == "f16") return b.getF16Type();
  if (dtype == "bf16") return b.getBF16Type();
  if (dtype == "f8e4m3fn" || dtype == "fp8") return Float8E4M3FNType::get(ctx);
  if (dtype == "i64") return b.getI64Type();
  if (dtype == "i32") return b.getI32Type();
  if (dtype == "i8") return b.getI8Type();
  if (dtype == "u8") return IntegerType::get(ctx, 8, IntegerType::Unsigned);
  if (dtype == "bool") return b.getI1Type();
  throw std::invalid_argument("Unsupported dtype: " + dtype);
}

/// 递归解析静态整数、符号名或代数表达式字符串（如 "mul(batch, 144)"）。
static Attribute parseDimExpr(MLIRContext *ctx, StringRef text) {
  text = text.trim();
  if (text.empty())
    throw std::invalid_argument("Empty dimension expression");

  // 1. 静态整数
  int64_t val = 0;
  if (!text.getAsInteger(10, val))
    return aether::sh::ConstDimAttr::get(ctx, val);

  // 2. 代数表达式 op(lhs, rhs)
  size_t open = text.find('(');
  if (open != StringRef::npos && text.ends_with(")")) {
    StringRef op = text.take_front(open).trim();
    StringRef inner = text.slice(open + 1, text.size() - 1);
    int depth = 0;
    size_t comma = StringRef::npos;
    for (size_t i = 0; i < inner.size(); ++i) {
      if (inner[i] == '(') ++depth;
      else if (inner[i] == ')') --depth;
      else if (inner[i] == ',' && depth == 0) {
        comma = i;
        break;
      }
    }
    if (comma != StringRef::npos) {
      Attribute lhs = parseDimExpr(ctx, inner.take_front(comma));
      Attribute rhs = parseDimExpr(ctx, inner.drop_front(comma + 1));
      return aether::sh::ExprDimAttr::getCanonical(ctx, op, lhs, rhs);
    }
  }

  // 3. 符号维度名
  return aether::sh::SymDimAttr::get(ctx, text);
}

static aether::sh::ShapeAttr buildShapeAttr(MLIRContext *ctx,
                                            const std::vector<std::string> &dims) {
  SmallVector<Attribute> attrs;
  attrs.reserve(dims.size());
  for (const std::string &d : dims)
    attrs.push_back(parseDimExpr(ctx, d));
  return aether::sh::ShapeAttr::get(ctx, attrs);
}

/// 将 Python dict 转为 MLIR DictionaryAttr（支持 bool/int/float/str/list[int]）。
static DictionaryAttr dictToMLIRAttr(MLIRContext *ctx, const nb::dict &pyDict) {
  Builder b(ctx);
  SmallVector<NamedAttribute> named;
  for (auto item : pyDict) {
    std::string key = nb::cast<std::string>(item.first);
    nb::handle val = item.second;
    Attribute attr;
    if (PyBool_Check(val.ptr())) {
      attr = b.getBoolAttr(nb::cast<bool>(val));
    } else if (PyLong_Check(val.ptr())) {
      attr = b.getI64IntegerAttr(nb::cast<int64_t>(val));
    } else if (PyFloat_Check(val.ptr())) {
      attr = b.getF64FloatAttr(nb::cast<double>(val));
    } else if (PyUnicode_Check(val.ptr())) {
      attr = b.getStringAttr(nb::cast<std::string>(val));
    } else if (PyList_Check(val.ptr()) || PyTuple_Check(val.ptr())) {
      SmallVector<int64_t> ints;
      for (auto elem : nb::cast<nb::sequence>(val))
        ints.push_back(nb::cast<int64_t>(elem));
      attr = b.getDenseI64ArrayAttr(ints);
    } else {
      attr = b.getStringAttr(nb::cast<std::string>(nb::str(val)));
    }
    named.push_back(b.getNamedAttr(key, attr));
  }
  return b.getDictionaryAttr(named);
}

/// 面向 Python SDK 的完整原生 C++ MLIR-19 构图与编译桥接器（Single Source of Truth）。
struct PyGraphBuilder {
  AetherPyContext *pyCtx;
  OwningOpRef<ModuleOp> module;
  aether::GraphOp graphOp;
  OpBuilder builder;
  std::vector<Value> values;

  PyGraphBuilder(AetherPyContext *ctx, const std::string &name,
                 const std::vector<std::string> &symParams)
      : pyCtx(ctx), builder(&ctx->ctx) {
    Location loc = builder.getUnknownLoc();
    module = ModuleOp::create(loc);
    builder.setInsertionPointToEnd(module->getBody());

    SmallVector<Attribute> symAttrs;
    for (const auto &s : symParams)
      symAttrs.push_back(builder.getStringAttr(s));

    auto fnTy = builder.getFunctionType({}, {});
    graphOp = builder.create<aether::GraphOp>(
        loc, builder.getStringAttr(name), TypeAttr::get(fnTy),
        builder.getArrayAttr(symAttrs));
    Block *entry = new Block();
    graphOp.getBody().push_back(entry);
    builder.setInsertionPointToEnd(entry);
  }

  Location makeLoc(const std::string &file, int line) {
    return FileLineColLoc::get(&pyCtx->ctx, file, line, 0);
  }

  aether::TensorType makeTensorType(const std::vector<std::string> &dims,
                                    const std::string &dtype,
                                    const std::string &devKind, int devId) {
    auto shape = buildShapeAttr(&pyCtx->ctx, dims);
    auto elem = parseElementType(&pyCtx->ctx, dtype);
    auto dev = aether::DeviceRefAttr::get(&pyCtx->ctx, devKind, devId);
    return aether::TensorType::get(&pyCtx->ctx, shape, elem, dev);
  }

  aether::BufferType makeBufferType(const std::vector<std::string> &dims,
                                    const std::string &dtype,
                                    const std::string &devKind, int devId) {
    auto shape = buildShapeAttr(&pyCtx->ctx, dims);
    auto elem = parseElementType(&pyCtx->ctx, dtype);
    auto dev = aether::DeviceRefAttr::get(&pyCtx->ctx, devKind, devId);
    return aether::BufferType::get(&pyCtx->ctx, shape, elem, dev);
  }

  size_t pushValue(Value v) {
    values.push_back(v);
    return values.size() - 1;
  }

  // --- 图输入 ---
  size_t addInputTensor(const std::vector<std::string> &dims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto ty = makeTensorType(dims, dtype, devKind, devId);
    return pushValue(graphOp.getBody().front().addArgument(ty, makeLoc(file, line)));
  }

  size_t addInputBuffer(const std::vector<std::string> &dims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto ty = makeBufferType(dims, dtype, devKind, devId);
    return pushValue(graphOp.getBody().front().addArgument(ty, makeLoc(file, line)));
  }

  size_t addInputChain(const std::string &file, int line) {
    auto ty = aether::ChainType::get(&pyCtx->ctx);
    return pushValue(graphOp.getBody().front().addArgument(ty, makeLoc(file, line)));
  }

  // --- Layer 1 外部权重 & 逐元素算子 ---
  size_t emitConstantExternal(const std::string &weightName,
                              const std::vector<std::string> &dims,
                              const std::string &dtype,
                              const std::string &devKind, int devId,
                              const std::string &file, int line) {
    auto ty = makeTensorType(dims, dtype, devKind, devId);
    return pushValue(builder.create<aether::ConstantExternalOp>(
        makeLoc(file, line), ty, builder.getStringAttr(weightName)));
  }

  size_t emitAdd(size_t lhs, size_t rhs, const std::string &file, int line) {
    return pushValue(builder.create<aether::AddOp>(
        makeLoc(file, line), values.at(lhs), values.at(rhs)));
  }

  size_t emitSub(size_t lhs, size_t rhs, const std::string &file, int line) {
    return pushValue(builder.create<aether::SubOp>(
        makeLoc(file, line), values.at(lhs), values.at(rhs)));
  }

  size_t emitMul(size_t lhs, size_t rhs, const std::string &file, int line) {
    return pushValue(builder.create<aether::MulOp>(
        makeLoc(file, line), values.at(lhs), values.at(rhs)));
  }

  size_t emitDiv(size_t lhs, size_t rhs, const std::string &file, int line) {
    return pushValue(builder.create<aether::DivOp>(
        makeLoc(file, line), values.at(lhs), values.at(rhs)));
  }

  size_t emitScale(size_t x, float factor, const std::string &file, int line) {
    return pushValue(builder.create<aether::ScaleOp>(
        makeLoc(file, line), values.at(x), builder.getF32FloatAttr(factor)));
  }

  size_t emitSilu(size_t x, const std::string &file, int line) {
    return pushValue(builder.create<aether::SiluOp>(makeLoc(file, line), values.at(x)));
  }

  size_t emitRelu(size_t x, const std::string &file, int line) {
    return pushValue(builder.create<aether::ReluOp>(makeLoc(file, line), values.at(x)));
  }

  size_t emitGelu(size_t x, const std::string &approximate,
                  const std::string &file, int line) {
    return pushValue(builder.create<aether::GeluOp>(
        makeLoc(file, line), values.at(x), builder.getStringAttr(approximate)));
  }

  size_t emitCast(size_t x, const std::vector<std::string> &outDims,
                  const std::string &dtype, const std::string &devKind,
                  int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::CastOp>(makeLoc(file, line), outTy, values.at(x)));
  }

  // --- Layer 1 核心矩阵、归一化、卷积、量化 ---
  size_t emitMatmul(size_t lhs, size_t rhs,
                    const std::vector<std::string> &outDims,
                    const std::string &dtype, const std::string &devKind,
                    int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::MatmulOp>(
        makeLoc(file, line), outTy, values.at(lhs), values.at(rhs)));
  }

  size_t emitRMSNorm(size_t x, size_t w, float eps,
                     const std::string &file, int line) {
    return pushValue(builder.create<aether::RMSNormOp>(
        makeLoc(file, line), values.at(x).getType(), values.at(x), values.at(w),
        builder.getF32FloatAttr(eps)));
  }

  size_t emitLayerNorm(size_t x, size_t w, std::optional<size_t> b, float eps,
                       const std::string &file, int line) {
    Value biasVal = b.has_value() ? values.at(*b) : Value();
    return pushValue(builder.create<aether::LayerNormOp>(
        makeLoc(file, line), values.at(x).getType(), values.at(x), values.at(w),
        biasVal, builder.getF32FloatAttr(eps)));
  }

  size_t emitConv1d(size_t x, size_t w, std::optional<size_t> b,
                    int64_t stride, int64_t padding, int64_t dilation,
                    int64_t groups, const std::vector<std::string> &outDims,
                    const std::string &dtype, const std::string &devKind,
                    int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    Value biasVal = b.has_value() ? values.at(*b) : Value();
    return pushValue(builder.create<aether::Conv1dOp>(
        makeLoc(file, line), outTy, values.at(x), values.at(w), biasVal,
        builder.getI64IntegerAttr(stride), builder.getI64IntegerAttr(padding),
        builder.getI64IntegerAttr(dilation), builder.getI64IntegerAttr(groups)));
  }

  size_t emitConv2d(size_t x, size_t w, std::optional<size_t> b,
                    const std::vector<int64_t> &stride,
                    const std::vector<int64_t> &padding,
                    const std::vector<int64_t> &dilation, int64_t groups,
                    const std::vector<std::string> &outDims,
                    const std::string &dtype, const std::string &devKind,
                    int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    Value biasVal = b.has_value() ? values.at(*b) : Value();
    return pushValue(builder.create<aether::Conv2dOp>(
        makeLoc(file, line), outTy, values.at(x), values.at(w), biasVal,
        builder.getDenseI64ArrayAttr(stride),
        builder.getDenseI64ArrayAttr(padding),
        builder.getDenseI64ArrayAttr(dilation),
        builder.getI64IntegerAttr(groups)));
  }

  size_t emitQuantDequantize(size_t qweight, size_t scales,
                             std::optional<size_t> zeros,
                             const std::string &scheme, int64_t bits,
                             const std::vector<int64_t> &groupShape,
                             const std::vector<std::string> &outDims,
                             const std::string &dtype,
                             const std::string &devKind, int devId,
                             const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    Value zerosVal = zeros.has_value() ? values.at(*zeros) : Value();
    return pushValue(builder.create<aether::QuantDequantizeOp>(
        makeLoc(file, line), outTy, values.at(qweight), values.at(scales),
        zerosVal, builder.getStringAttr(scheme), builder.getI64IntegerAttr(bits),
        builder.getDenseI64ArrayAttr(groupShape)));
  }

  size_t emitSoftmax(size_t x, int64_t axis, const std::string &file, int line) {
    return pushValue(builder.create<aether::SoftmaxOp>(
        makeLoc(file, line), values.at(x), builder.getI64IntegerAttr(axis)));
  }

  size_t emitEmbedding(size_t indices, size_t table,
                       const std::vector<std::string> &outDims,
                       const std::string &dtype, const std::string &devKind,
                       int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::EmbeddingOp>(
        makeLoc(file, line), outTy, values.at(indices), values.at(table)));
  }

  // --- Layer 1 视图、广播、切片、拼接、迁移 ---
  size_t emitBroadcastTo(size_t x, const std::vector<std::string> &outDims,
                         const std::string &dtype, const std::string &devKind,
                         int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::BroadcastToOp>(
        makeLoc(file, line), outTy, values.at(x)));
  }

  size_t emitReshape(size_t x, const std::vector<std::string> &outDims,
                     const std::string &dtype, const std::string &devKind,
                     int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::ReshapeOp>(
        makeLoc(file, line), outTy, values.at(x)));
  }

  size_t emitTranspose(size_t x, const std::vector<int64_t> &perm,
                       const std::vector<std::string> &outDims,
                       const std::string &dtype, const std::string &devKind,
                       int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::TransposeOp>(
        makeLoc(file, line), outTy, values.at(x),
        builder.getDenseI64ArrayAttr(perm)));
  }

  size_t emitConcat(const std::vector<size_t> &inputs, int64_t axis,
                    const std::vector<std::string> &outDims,
                    const std::string &dtype, const std::string &devKind,
                    int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    SmallVector<Value> vals;
    vals.reserve(inputs.size());
    for (size_t id : inputs) vals.push_back(values.at(id));
    return pushValue(builder.create<aether::ConcatOp>(
        makeLoc(file, line), outTy, vals, builder.getI64IntegerAttr(axis)));
  }

  size_t emitSlice(size_t x, int64_t axis, int64_t start, int64_t end,
                   const std::vector<std::string> &outDims,
                   const std::string &dtype, const std::string &devKind,
                   int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::SliceOp>(
        makeLoc(file, line), outTy, values.at(x),
        builder.getI64IntegerAttr(axis), builder.getI64IntegerAttr(start),
        builder.getI64IntegerAttr(end)));
  }

  size_t emitTransfer(size_t x, const std::vector<std::string> &outDims,
                      const std::string &dtype, const std::string &devKind,
                      int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::TransferOp>(
        makeLoc(file, line), outTy, values.at(x)));
  }

  size_t emitRebind(size_t x, const std::vector<std::string> &outDims,
                    const std::string &dtype, const std::string &devKind,
                    int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::RebindOp>(
        makeLoc(file, line), outTy, values.at(x)));
  }

  // --- Chain / Buffer / Custom Op ---
  size_t emitChainCreate(const std::vector<size_t> &inputs,
                         const std::string &file, int line) {
    SmallVector<Value> vals;
    for (size_t id : inputs) vals.push_back(values.at(id));
    return pushValue(builder.create<aether::ChainCreateOp>(
        makeLoc(file, line), aether::ChainType::get(&pyCtx->ctx), vals));
  }

  size_t emitBufferSliceStore(size_t buf, size_t val, size_t startPos,
                              int64_t axis, size_t inChain,
                              const std::string &file, int line) {
    return pushValue(builder.create<aether::BufferSliceStoreOp>(
        makeLoc(file, line), aether::ChainType::get(&pyCtx->ctx),
        values.at(buf), values.at(val), values.at(startPos),
        builder.getI64IntegerAttr(axis), values.at(inChain)));
  }

  /// 发射通用 aether.custom 算子（支持张量/Chain 多输出与任意 dict 参数）。
  std::vector<size_t> emitCustom(
      const std::string &symbol,
      const std::vector<size_t> &operandIds,
      const nb::list &outSpecs,
      const nb::dict &parameters,
      const std::string &file, int line) {
    SmallVector<Value> ops;
    ops.reserve(operandIds.size());
    for (size_t id : operandIds) ops.push_back(values.at(id));

    SmallVector<Type> resTypes;
    for (auto specObj : outSpecs) {
      nb::tuple spec = nb::cast<nb::tuple>(specObj);
      std::string kind = nb::cast<std::string>(spec[0]);
      if (kind == "chain") {
        resTypes.push_back(aether::ChainType::get(&pyCtx->ctx));
      } else if (kind == "tensor") {
        auto dims = nb::cast<std::vector<std::string>>(spec[1]);
        auto dtype = nb::cast<std::string>(spec[2]);
        auto devKind = nb::cast<std::string>(spec[3]);
        int devId = nb::cast<int>(spec[4]);
        resTypes.push_back(makeTensorType(dims, dtype, devKind, devId));
      } else if (kind == "buffer") {
        auto dims = nb::cast<std::vector<std::string>>(spec[1]);
        auto dtype = nb::cast<std::string>(spec[2]);
        auto devKind = nb::cast<std::string>(spec[3]);
        int devId = nb::cast<int>(spec[4]);
        resTypes.push_back(makeBufferType(dims, dtype, devKind, devId));
      } else {
        throw std::invalid_argument("Unsupported custom outSpec kind: " + kind);
      }
    }

    auto op = builder.create<aether::CustomOp>(
        makeLoc(file, line), resTypes, builder.getStringAttr(symbol), ops,
        dictToMLIRAttr(&pyCtx->ctx, parameters));

    std::vector<size_t> ids;
    ids.reserve(op.getNumResults());
    for (Value r : op.getResults())
      ids.push_back(pushValue(r));
    return ids;
  }

  // --- Layer 2 宽松算子 (aether_r) ---
  size_t emitRelaxedAdd(size_t lhsId, size_t rhsId,
                        const std::vector<std::string> &outDims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::r::AddOp>(
        makeLoc(file, line), outTy, values.at(lhsId), values.at(rhsId)));
  }

  size_t emitRelaxedMul(size_t lhsId, size_t rhsId,
                        const std::vector<std::string> &outDims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::r::MulOp>(
        makeLoc(file, line), outTy, values.at(lhsId), values.at(rhsId)));
  }

  size_t emitRelaxedMatmul(size_t lhsId, size_t rhsId,
                           const std::vector<std::string> &outDims,
                           const std::string &dtype, const std::string &devKind,
                           int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::r::MatmulOp>(
        makeLoc(file, line), outTy, values.at(lhsId), values.at(rhsId)));
  }

  size_t emitRelaxedReshape(size_t x, const std::vector<std::string> &outDims,
                            const std::string &dtype,
                            const std::string &devKind, int devId,
                            const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::r::ReshapeOp>(
        makeLoc(file, line), outTy, values.at(x)));
  }

  size_t emitRelaxedTranspose(size_t x, const std::vector<int64_t> &perm,
                              const std::vector<std::string> &outDims,
                              const std::string &dtype,
                              const std::string &devKind, int devId,
                              const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    return pushValue(builder.create<aether::r::TransposeOp>(
        makeLoc(file, line), outTy, values.at(x),
        builder.getDenseI64ArrayAttr(perm)));
  }

  // --- 图终止、流水线执行、形状特化与序列化 ---
  void finalizeOutputs(const std::vector<size_t> &outIds,
                       const std::string &file, int line) {
    SmallVector<Value> outs;
    SmallVector<Type> outTypes;
    for (size_t id : outIds) {
      outs.push_back(values.at(id));
      outTypes.push_back(values.at(id).getType());
    }
    builder.create<aether::OutputOp>(makeLoc(file, line), outs);

    SmallVector<Type> inTypes(graphOp.getBody().front().getArgumentTypes().begin(),
                              graphOp.getBody().front().getArgumentTypes().end());
    graphOp.setFunctionTypeAttr(
        TypeAttr::get(builder.getFunctionType(inTypes, outTypes)));
  }


  std::vector<size_t> emitAllReduce(const std::vector<size_t> &inputs,
                                    const std::string &reduceOp,
                                    const std::string &file, int line) {
    SmallVector<Value> vals;
    SmallVector<Type> resTypes;
    for (size_t id : inputs) {
      vals.push_back(values.at(id));
      resTypes.push_back(values.at(id).getType());
    }
    auto op = builder.create<aether::AllReduceOp>(
        makeLoc(file, line), resTypes, vals, builder.getStringAttr(reduceOp));
    std::vector<size_t> ids;
    for (Value r : op.getResults()) ids.push_back(pushValue(r));
    return ids;
  }

  std::vector<size_t> emitAllGather(const std::vector<size_t> &inputs,
                                    int64_t axis,
                                    const nb::list &outSpecs,
                                    const std::string &file, int line) {
    SmallVector<Value> vals;
    for (size_t id : inputs) vals.push_back(values.at(id));
    SmallVector<Type> resTypes;
    for (auto specObj : outSpecs) {
      nb::tuple spec = nb::cast<nb::tuple>(specObj);
      resTypes.push_back(makeTensorType(
          nb::cast<std::vector<std::string>>(spec[0]),
          nb::cast<std::string>(spec[1]),
          nb::cast<std::string>(spec[2]),
          nb::cast<int>(spec[3])));
    }
    auto op = builder.create<aether::AllGatherOp>(
        makeLoc(file, line), resTypes, vals, builder.getI64IntegerAttr(axis));
    std::vector<size_t> ids;
    for (Value r : op.getResults()) ids.push_back(pushValue(r));
    return ids;
  }

  void runOptPipeline() {
    PassManager pm(&pyCtx->ctx);
    aether::buildOptPipeline(pm);
    if (failed(pm.run(*module)))
      throw std::runtime_error("Aether opt pipeline failed");
    if (failed(verify(*module)))
      throw std::runtime_error("Aether IR verification failed after opt pipeline");
  }

  void runFrontendPipeline() {
    PassManager pm(&pyCtx->ctx);
    aether::buildFrontendPipeline(pm);
    if (failed(pm.run(*module)))
      throw std::runtime_error("Aether frontend pipeline failed");
    if (failed(verify(*module)))
      throw std::runtime_error("Aether IR verification failed after pipeline");
  }

  void specializeShapes(const std::string &bindingsSpec) {
    PassManager pm(&pyCtx->ctx);
    aether::SpecializeShapesOptions opts;
    opts.bindings = bindingsSpec;
    pm.addPass(aether::createSpecializeShapes(opts));
    if (failed(pm.run(*module)))
      throw std::runtime_error("Aether shape specialization failed");
    if (failed(verify(*module)))
      throw std::runtime_error("Aether IR verification failed after specialization");
  }

  std::string dumpIR() const {
    std::string out;
    llvm::raw_string_ostream os(out);
    module.get().print(os);
    return out;
  }

  nb::bytes toBytecode() const {
    std::string out;
    llvm::raw_string_ostream os(out);
    if (failed(aether::contract::writeAetherBytecode(module.get(), os)))
      throw std::runtime_error("Failed to write .aetherbc bytecode");
    os.flush();
    return nb::bytes(out.data(), out.size());
  }

  std::string contentDigest() const {
    auto digest = aether::contract::computeContentDigest(module.get());
    if (failed(digest))
      throw std::runtime_error("Failed to compute Aether content digest");
    return *digest;
  }
};

static nb::tuple verifyBytecode(AetherPyContext *pyCtx, const nb::bytes &data) {
  llvm::StringRef ref(data.c_str(), data.size());
  auto mod = aether::contract::readAetherBytecode(&pyCtx->ctx, ref);
  if (!mod || failed(verify(*mod)))
    throw std::runtime_error("Invalid or corrupt .aetherbc bytecode");
  std::string irText;
  llvm::raw_string_ostream os(irText);
  mod->print(os);
  os.flush();
  auto digest = aether::contract::computeContentDigest(*mod);
  if (failed(digest))
    throw std::runtime_error("Failed to compute digest for reloaded bytecode");
  return nb::make_tuple(irText, *digest);
}

} // namespace

NB_MODULE(_core, m) {
  m.doc() = "Aether Frontend C++ MLIR-19 Core (nanobind Single Source of Truth)";

  nb::class_<AetherPyContext>(m, "Context").def(nb::init<>());

  nb::class_<PyGraphBuilder>(m, "GraphBuilder")
      .def(nb::init<AetherPyContext *, const std::string &, const std::vector<std::string> &>(),
           nb::keep_alive<1, 2>())
      .def("add_input_tensor", &PyGraphBuilder::addInputTensor)
      .def("add_input_buffer", &PyGraphBuilder::addInputBuffer)
      .def("add_input_chain", &PyGraphBuilder::addInputChain)
      .def("emit_constant_external", &PyGraphBuilder::emitConstantExternal)
      .def("emit_add", &PyGraphBuilder::emitAdd)
      .def("emit_sub", &PyGraphBuilder::emitSub)
      .def("emit_mul", &PyGraphBuilder::emitMul)
      .def("emit_div", &PyGraphBuilder::emitDiv)
      .def("emit_scale", &PyGraphBuilder::emitScale)
      .def("emit_silu", &PyGraphBuilder::emitSilu)
      .def("emit_relu", &PyGraphBuilder::emitRelu)
      .def("emit_gelu", &PyGraphBuilder::emitGelu)
      .def("emit_cast", &PyGraphBuilder::emitCast)
      .def("emit_matmul", &PyGraphBuilder::emitMatmul)
      .def("emit_rms_norm", &PyGraphBuilder::emitRMSNorm)
      .def("emit_layer_norm", &PyGraphBuilder::emitLayerNorm)
      .def("emit_conv1d", &PyGraphBuilder::emitConv1d)
      .def("emit_conv2d", &PyGraphBuilder::emitConv2d)
      .def("emit_quant_dequantize", &PyGraphBuilder::emitQuantDequantize)
      .def("emit_softmax", &PyGraphBuilder::emitSoftmax)
      .def("emit_embedding", &PyGraphBuilder::emitEmbedding)
      .def("emit_broadcast_to", &PyGraphBuilder::emitBroadcastTo)
      .def("emit_reshape", &PyGraphBuilder::emitReshape)
      .def("emit_transpose", &PyGraphBuilder::emitTranspose)
      .def("emit_concat", &PyGraphBuilder::emitConcat)
      .def("emit_slice", &PyGraphBuilder::emitSlice)
      .def("emit_transfer", &PyGraphBuilder::emitTransfer)
      .def("emit_rebind", &PyGraphBuilder::emitRebind)
      .def("emit_chain_create", &PyGraphBuilder::emitChainCreate)
      .def("emit_buffer_slice_store", &PyGraphBuilder::emitBufferSliceStore)
      .def("emit_custom", &PyGraphBuilder::emitCustom)
      .def("emit_relaxed_add", &PyGraphBuilder::emitRelaxedAdd)
      .def("emit_relaxed_mul", &PyGraphBuilder::emitRelaxedMul)
      .def("emit_relaxed_matmul", &PyGraphBuilder::emitRelaxedMatmul)
      .def("emit_relaxed_reshape", &PyGraphBuilder::emitRelaxedReshape)
      .def("emit_relaxed_transpose", &PyGraphBuilder::emitRelaxedTranspose)
      .def("finalize_outputs", &PyGraphBuilder::finalizeOutputs)
      .def("emit_all_reduce", &PyGraphBuilder::emitAllReduce)
      .def("emit_all_gather", &PyGraphBuilder::emitAllGather)
      .def("run_frontend_pipeline", &PyGraphBuilder::runFrontendPipeline)
      .def("run_opt_pipeline", &PyGraphBuilder::runOptPipeline)
      .def("specialize_shapes", &PyGraphBuilder::specializeShapes)
      .def("dump_ir", &PyGraphBuilder::dumpIR)
      .def("to_bytecode", &PyGraphBuilder::toBytecode)
      .def("content_digest", &PyGraphBuilder::contentDigest);

  m.def("verify_bytecode", &verifyBytecode);
}
