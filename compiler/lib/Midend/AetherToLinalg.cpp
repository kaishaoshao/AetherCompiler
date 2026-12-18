//===----------------------------------------------------------------------===//
// Reference Midend Lowering Template: Layer 1 `aether` -> MLIR `func + linalg + scf`
//
// 文件隔离原则（Strict Layer Isolation）：
//   - 本目录只消费 Layer 1 `aether` 稳定契约（含 `.aetherbc`），严禁被 L0-L3 前端库反向依赖；
//   - 未来 NPU 中后端团队可直接复制本目录为 `Conversion/AetherToMyNPU/` 快速对接。
//
// 支持的工业级中后端 Lowering 能力：
//   1. External Weight Hoisting：`aether.constant.external` 自动提升为 `func.func` 末尾参数，
//      并在函数属性记录 `aether.weight_args` / `aether.num_user_inputs` 供 Runtime 零拷贝绑定；
//   2. 3D 融合专家 `aether.grouped_matmul` -> `scf.for + scf.if + extract_slice + linalg.matmul + insert_slice`
//      （100% 原地可 bufferize，零循环内堆分配，原生跳过空专家）；
//   3. `aether.quant.dequantize` (`fp8_block` / `fp8_ue8m0`) -> `linalg.generic`
//      （UE8M0 采用零 libm 依赖的 IEEE-754 单指令 `bitcast<f32>(zext(e) << 23)` 精确解码 2^(e-127)）；
//   4. `aether.rms_norm`, `aether.matmul` (2D & 3D batch), `aether.broadcast_to`, `aether.slice`,
//      `aether.transpose`, `aether.cast`, `aether.silu`, `aether.relu`, `aether.scale`,
//      `aether.add/sub/mul/div`, `aether.assume`（编译期已验证，中后端零开销擦除）。
//===----------------------------------------------------------------------===//

#include "aether/Midend/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/MapVector.h"

namespace aether {
namespace midend {
#define GEN_PASS_DEF_CONVERTAETHERTOLINALG
#define GEN_PASS_REGISTRATION
#include "aether/Midend/Passes.h.inc"
} // namespace midend
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

/// 将 Aether 标量元素类型映射为标准 MLIR / LLVM 兼容的无符号标量类型。
static Type convertElementType(Type elemTy) {
  MLIRContext *ctx = elemTy.getContext();
  if (llvm::isa<aether::Float8E8M0FNUType, aether::Float4E2M1FNType, Float8E4M3FNType>(elemTy))
    return IntegerType::get(ctx, 8);
  if (auto intTy = llvm::dyn_cast<IntegerType>(elemTy)) {
    if (!intTy.isSignless())
      return IntegerType::get(ctx, intTy.getWidth());
  }
  return elemTy;
}

/// 将 `!aether.tensor<#aether_sh.shape<...>, T, dev>` 转换为标准 `tensor<...xT>`。
/// 静态常量维保留为具体整数，符号维 / 代数维映射为标准 MLIR 动态维 `?`。
static RankedTensorType convertAetherTensorType(aether::TensorType ty) {
  SmallVector<int64_t> shape;
  for (Attribute d : ty.getShape().getDims()) {
    if (auto c = llvm::dyn_cast<aether::sh::ConstDimAttr>(d))
      shape.push_back(c.getValue());
    else
      shape.push_back(ShapedType::kDynamic);
  }
  return RankedTensorType::get(shape, convertElementType(ty.getElementType()));
}

/// 将可变设备状态 `!aether.buffer<#aether_sh.shape<...>, T, dev>` 映射为原地可变 `memref<...xT>`。
static MemRefType convertAetherBufferType(aether::BufferType ty) {
  SmallVector<int64_t> shape;
  for (Attribute d : ty.getShape().getDims()) {
    if (auto c = llvm::dyn_cast<aether::sh::ConstDimAttr>(d))
      shape.push_back(c.getValue());
    else
      shape.push_back(ShapedType::kDynamic);
  }
  return MemRefType::get(shape, convertElementType(ty.getElementType()));
}

static Value createEmptyLike(OpBuilder &b, Location loc, RankedTensorType outTy,
                             Value shapeSource, ArrayRef<int64_t> srcDimOrder = {}) {
  SmallVector<Value> dynDims;
  for (int64_t i = 0; i < outTy.getRank(); ++i) {
    if (outTy.isDynamicDim(i)) {
      int64_t srcDim = srcDimOrder.empty() ? i : srcDimOrder[i];
      dynDims.push_back(b.create<tensor::DimOp>(loc, shapeSource, srcDim));
    }
  }
  return b.create<tensor::EmptyOp>(loc, outTy, dynDims);
}

/// 预处理：
///   1. 剥离纯图中的 `!aether.chain` 副作用序令牌（上游 `mlir-opt` 不认识 `!aether.chain`）；
///   2. 将 `aether.graph` 内的全部 `aether.constant.external` 提升为函数末尾输入参数，
///      并通过 `aether.weight_args` + `aether.num_user_inputs` 暴露给下游中后端 Runtime！
static void hoistExternalWeightsToGraphArgs(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  Builder b(ctx);
  module.walk([&](aether::GraphOp graphOp) {
    if (graphOp.getBody().empty())
      return;
    Block &entry = graphOp.getBody().front();

    // Step A: 先剥离 aether.output 中的 !aether.chain，使尾部控制流链结果变为 dead
    if (auto outOp = llvm::dyn_cast<aether::OutputOp>(entry.getTerminator())) {
      SmallVector<Value> nonChainOuts;
      for (Value v : outOp.getOperands()) {
        if (!llvm::isa<aether::ChainType>(v.getType()))
          nonChainOuts.push_back(v);
      }
      if (nonChainOuts.size() != outOp.getNumOperands()) {
        OpBuilder ob(outOp);
        ob.create<aether::OutputOp>(outOp.getLoc(), nonChainOuts);
        outOp.erase();
      }
    }

    // Step B0: 按逆程序序（从后往前）剥离 aether.cond / aether.while 中的 !aether.chain，
    // 保证消费者先丢弃 chain 操作数，再重写生产者，绝不产生悬空 use！
    SmallVector<Operation *> cfOps;
    graphOp.walk([&](Operation *op) {
      if (llvm::isa<aether::CondOp, aether::WhileOp>(op))
        cfOps.push_back(op);
    });
    for (auto it = cfOps.rbegin(); it != cfOps.rend(); ++it) {
      Operation *op = *it;
      if (auto condOp = llvm::dyn_cast<aether::CondOp>(op)) {
        SmallVector<unsigned> keepIdx;
        SmallVector<Type> keepTypes;
        bool allDeadChains = true;
        for (unsigned i = 0; i < condOp.getNumResults(); ++i) {
          if (llvm::isa<aether::ChainType>(condOp.getResult(i).getType())) {
            if (!condOp.getResult(i).use_empty()) allDeadChains = false;
          } else {
            keepIdx.push_back(i);
            keepTypes.push_back(condOp.getResult(i).getType());
          }
        }
        if (allDeadChains && keepIdx.size() != condOp.getNumResults()) {
          OpBuilder ob(condOp);
          auto newCond = ob.create<aether::CondOp>(condOp.getLoc(), keepTypes, condOp.getPred());
          auto moveRegion = [&](Region &srcReg, Region &dstReg) {
            dstReg.takeBody(srcReg);
            if (!dstReg.empty()) {
              if (auto y = llvm::dyn_cast<aether::YieldOp>(dstReg.front().getTerminator())) {
                SmallVector<Value> newYields;
                for (unsigned idx : keepIdx)
                  newYields.push_back(y.getOperand(idx));
                OpBuilder yb(y);
                yb.create<aether::YieldOp>(y.getLoc(), newYields);
                y.erase();
              }
            }
          };
          moveRegion(condOp.getThenRegion(), newCond.getThenRegion());
          moveRegion(condOp.getElseRegion(), newCond.getElseRegion());
          for (unsigned newI = 0; newI < keepIdx.size(); ++newI)
            condOp.getResult(keepIdx[newI]).replaceAllUsesWith(newCond.getResult(newI));
          condOp.erase();
        }
      } else if (auto whileOp = llvm::dyn_cast<aether::WhileOp>(op)) {
        SmallVector<unsigned> keepIdx;
        SmallVector<Type> keepTypes;
        SmallVector<Value> keepInits;
        bool allDeadChains = true;
        for (unsigned i = 0; i < whileOp.getNumResults(); ++i) {
          if (llvm::isa<aether::ChainType>(whileOp.getResult(i).getType())) {
            if (!whileOp.getResult(i).use_empty()) allDeadChains = false;
          } else {
            keepIdx.push_back(i);
            keepTypes.push_back(whileOp.getResult(i).getType());
            keepInits.push_back(whileOp.getInits()[i]);
          }
        }
        if (allDeadChains && keepIdx.size() != whileOp.getNumResults()) {
          OpBuilder ob(whileOp);
          auto newWhile = ob.create<aether::WhileOp>(whileOp.getLoc(), keepTypes, keepInits);
          newWhile.getCondRegion().takeBody(whileOp.getCondRegion());
          newWhile.getBodyRegion().takeBody(whileOp.getBodyRegion());
          auto stripBlockArgs = [&](Region &reg, bool stripYield) {
            if (reg.empty()) return;
            Block &blk = reg.front();
            if (stripYield) {
              if (auto y = llvm::dyn_cast<aether::YieldOp>(blk.getTerminator())) {
                SmallVector<Value> newYields;
                for (unsigned idx : keepIdx)
                  newYields.push_back(y.getOperand(idx));
                OpBuilder yb(y);
                yb.create<aether::YieldOp>(y.getLoc(), newYields);
                y.erase();
              }
            }
            for (int i = static_cast<int>(blk.getNumArguments()) - 1; i >= 0; --i) {
              if (llvm::isa<aether::ChainType>(blk.getArgument(i).getType()) &&
                  blk.getArgument(i).use_empty())
                blk.eraseArgument(i);
            }
          };
          stripBlockArgs(newWhile.getCondRegion(), false);
          stripBlockArgs(newWhile.getBodyRegion(), true);
          for (unsigned newI = 0; newI < keepIdx.size(); ++newI)
            whileOp.getResult(keepIdx[newI]).replaceAllUsesWith(newWhile.getResult(newI));
          whileOp.erase();
        }
      }
    }

    // Step A1.5: 收集 L0 `aether.assume(sym <= N / == N)` 符号上界与参数符号维映射，
    // 透传给下游 `--aether-static-memory-plan`，使动态 Shape 图也能实现 0-malloc 静态工作区！
    {
      llvm::StringMap<int64_t> symBounds;
      graphOp.walk([&](aether::AssumeOp assumeOp) {
        StringRef pred = assumeOp.getPredicate();
        int64_t rhs = assumeOp.getRhs();
        if ((pred == "<=" || pred == "==" || pred == "le" || pred == "eq") && rhs > 0) {
          auto it = symBounds.find(assumeOp.getSymbol());
          if (it == symBounds.end())
            symBounds[assumeOp.getSymbol()] = rhs;
          else
            it->second = std::min(it->second, rhs);
        }
      });
      if (!symBounds.empty()) {
        NamedAttrList boundAttrs;
        for (const auto &kv : symBounds)
          boundAttrs.set(kv.getKey(), b.getI64IntegerAttr(kv.getValue()));
        graphOp->setAttr("aether.sym_upper_bounds", b.getDictionaryAttr(boundAttrs));
      }
    }

    // Step A2: 擦除已无使用的 !aether.chain Graph 参数并同步函数签名
    if (auto outOp = llvm::dyn_cast<aether::OutputOp>(entry.getTerminator())) {
      SmallVector<Type> nonChainOutTypes(outOp.getOperandTypes().begin(), outOp.getOperandTypes().end());
      for (int i = static_cast<int>(entry.getNumArguments()) - 1; i >= 0; --i) {
        BlockArgument arg = entry.getArgument(i);
        if (llvm::isa<aether::ChainType>(arg.getType())) {
          if (!arg.use_empty()) {
            OpBuilder cb = OpBuilder::atBlockBegin(&entry);
            auto initCh = cb.create<aether::ChainCreateOp>(graphOp.getLoc(), arg.getType(), ValueRange{});
            arg.replaceAllUsesWith(initCh.getResult());
          }
          entry.eraseArgument(i);
        }
      }
      SmallVector<Type> nonChainInTypes;
      for (BlockArgument arg : entry.getArguments())
        nonChainInTypes.push_back(arg.getType());
      graphOp.setFunctionTypeAttr(
          TypeAttr::get(b.getFunctionType(nonChainInTypes, nonChainOutTypes)));
    }

    // Step B: 收集并提升全部 aether.constant.external 为函数末尾输入参数
    llvm::MapVector<StringRef, SmallVector<aether::ConstantExternalOp>> grouped;
    graphOp.walk([&](aether::ConstantExternalOp ext) {
      grouped[ext.getWeightName()].push_back(ext);
    });
    if (grouped.empty())
      return;

    auto origFnTy = graphOp.getFunctionType();
    int64_t numUserInputs = static_cast<int64_t>(origFnTy.getNumInputs());
    SmallVector<Type> newInputs(origFnTy.getInputs().begin(), origFnTy.getInputs().end());
    SmallVector<Attribute> weightNames;

    for (auto &[wname, ops] : grouped) {
      Type wTy = ops.front().getResult().getType();
      BlockArgument arg = entry.addArgument(wTy, ops.front().getLoc());
      newInputs.push_back(wTy);
      weightNames.push_back(b.getStringAttr(wname));
      for (auto ext : ops) {
        ext.getResult().replaceAllUsesWith(arg);
        ext.erase();
      }
    }

    graphOp.setFunctionTypeAttr(TypeAttr::get(b.getFunctionType(newInputs, origFnTy.getResults())));
    graphOp->setAttr("aether.weight_args", b.getArrayAttr(weightNames));
    graphOp->setAttr("aether.num_user_inputs", b.getI64IntegerAttr(numUserInputs));
  });
}

struct LowerGraphOp : public OpConversionPattern<aether::GraphOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::GraphOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto origFnTy = op.getFunctionType();
    SmallVector<Type> newInputs, newOutputs;
    for (Type t : origFnTy.getInputs())
      newInputs.push_back(getTypeConverter()->convertType(t));
    for (Type t : origFnTy.getResults())
      newOutputs.push_back(getTypeConverter()->convertType(t));

    auto newFnTy = rewriter.getFunctionType(newInputs, newOutputs);
    auto funcOp = rewriter.create<func::FuncOp>(op.getLoc(), op.getSymName(), newFnTy);
    funcOp->setAttr("aether.sym_params", op.getSymParamsAttr());
    if (auto wa = op->getAttr("aether.weight_args"))
      funcOp->setAttr("aether.weight_args", wa);
    if (auto nui = op->getAttr("aether.num_user_inputs"))
      funcOp->setAttr("aether.num_user_inputs", nui);
    if (auto sub = op->getAttr("aether.sym_upper_bounds"))
      funcOp->setAttr("aether.sym_upper_bounds", sub);
    // 记录每个函数参数的符号维名称 ("argIdx:axis=symName") 供静态内存规划解析动态维上界
    SmallVector<Attribute> argSymDims;
    for (unsigned aIdx = 0; aIdx < origFnTy.getNumInputs(); ++aIdx) {
      if (auto aty = llvm::dyn_cast<aether::TensorType>(origFnTy.getInput(aIdx))) {
        auto dims = aty.getShape().getDims();
        for (unsigned ax = 0; ax < dims.size(); ++ax) {
          if (auto sym = llvm::dyn_cast<aether::sh::SymDimAttr>(dims[ax])) {
            std::string entryStr = std::to_string(aIdx) + ":" + std::to_string(ax) + "=" + sym.getName().str();
            argSymDims.push_back(rewriter.getStringAttr(entryStr));
          }
        }
      }
    }
    if (!argSymDims.empty())
      funcOp->setAttr("aether.arg_sym_dims", rewriter.getArrayAttr(argSymDims));

    rewriter.inlineRegionBefore(op.getBody(), funcOp.getBody(), funcOp.end());
    TypeConverter::SignatureConversion sigConv(origFnTy.getNumInputs());
    for (size_t i = 0; i < newInputs.size(); ++i)
      sigConv.addInputs(i, newInputs[i]);
    if (failed(rewriter.convertRegionTypes(&funcOp.getBody(), *getTypeConverter(), &sigConv)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

struct LowerOutputOp : public OpConversionPattern<aether::OutputOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::OutputOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

struct LowerAssumeOp : public OpConversionPattern<aether::AssumeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AssumeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename AetherOp, typename FloatArithOp, typename IntArithOp>
struct LowerBinaryElemOp : public OpConversionPattern<AetherOp> {
  using OpConversionPattern<AetherOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(AetherOp op, typename AetherOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getLhs());
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(3, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    bool isInt = isa<IntegerType>(outTy.getElementType());

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = isInt ? Value(nb.create<IntArithOp>(loc, args[0], args[1]))
                            : Value(nb.create<FloatArithOp>(loc, args[0], args[1]));
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerScaleOp : public OpConversionPattern<aether::ScaleOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ScaleOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value factor = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), op.getFactor().convertToDouble()));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = nb.create<arith::MulFOp>(loc, args[0], factor);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerReluOp : public OpConversionPattern<aether::ReluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value zero = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = nb.create<arith::MaximumFOp>(loc, args[0], zero);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerSiluOp : public OpConversionPattern<aether::SiluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SiluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    Value one = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), 1.0));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value neg = nb.create<arith::NegFOp>(loc, args[0]);
          Value expv = nb.create<math::ExpOp>(loc, neg);
          Value denom = nb.create<arith::AddFOp>(loc, one, expv);
          Value res = nb.create<arith::DivFOp>(loc, args[0], denom);
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerCastOp : public OpConversionPattern<aether::CastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CastOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput());
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);

    Type srcElem = inTy.getElementType();
    Type dstElem = outTy.getElementType();
    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value v = args[0];
          Value res = v;
          if (dstElem.isInteger(1)) {
            if (isa<FloatType>(srcElem)) {
              Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(srcElem, 0.0));
              res = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, v, zero);
            } else if (isa<IntegerType>(srcElem)) {
              Value zero = nb.create<arith::ConstantOp>(loc, nb.getIntegerAttr(srcElem, 0));
              res = nb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, v, zero);
            }
          } else if (isa<FloatType>(srcElem) && isa<FloatType>(dstElem)) {
            if (srcElem.getIntOrFloatBitWidth() < dstElem.getIntOrFloatBitWidth())
              res = nb.create<arith::ExtFOp>(loc, dstElem, v);
            else if (srcElem.getIntOrFloatBitWidth() > dstElem.getIntOrFloatBitWidth())
              res = nb.create<arith::TruncFOp>(loc, dstElem, v);
          } else if (isa<IntegerType>(srcElem) && isa<FloatType>(dstElem)) {
            res = srcElem.isInteger(1) ? Value(nb.create<arith::UIToFPOp>(loc, dstElem, v))
                                       : Value(nb.create<arith::SIToFPOp>(loc, dstElem, v));
          } else if (isa<FloatType>(srcElem) && isa<IntegerType>(dstElem)) {
            res = nb.create<arith::FPToSIOp>(loc, dstElem, v);
          } else if (isa<IntegerType>(srcElem) && isa<IntegerType>(dstElem)) {
            unsigned sw = srcElem.getIntOrFloatBitWidth();
            unsigned dw = dstElem.getIntOrFloatBitWidth();
            if (sw < dw)
              res = sw == 1 ? Value(nb.create<arith::ExtUIOp>(loc, dstElem, v))
                            : Value(nb.create<arith::ExtSIOp>(loc, dstElem, v));
            else if (sw > dw)
              res = nb.create<arith::TruncIOp>(loc, dstElem, v);
          }
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerBroadcastToOp : public OpConversionPattern<aether::BroadcastToOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::BroadcastToOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, adaptor.getInput());
      return success();
    }
    int64_t inRank = inTy.getRank();
    int64_t outRank = outTy.getRank();
    if (inRank > outRank)
      return rewriter.notifyMatchFailure(op, "broadcast_to input rank exceeds output rank");

    // 仅支持静态输出维或从输入同维继承的动态维
    SmallVector<Value> dynDims;
    int64_t offset = outRank - inRank;
    for (int64_t i = 0; i < outRank; ++i) {
      if (outTy.isDynamicDim(i)) {
        int64_t inIdx = i - offset;
        if (inIdx < 0 || inTy.getDimSize(inIdx) == 1)
          return rewriter.notifyMatchFailure(op, "cannot infer dynamic broadcast dim without runtime value");
        dynDims.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getInput(), inIdx));
      }
    }
    Value init = rewriter.create<tensor::EmptyOp>(op.getLoc(), outTy, dynDims);

    SmallVector<AffineExpr> inExprs;
    for (int64_t i = 0; i < inRank; ++i) {
      if (inTy.getDimSize(i) == 1 && outTy.getDimSize(i + offset) != 1)
        inExprs.push_back(rewriter.getAffineConstantExpr(0));
      else
        inExprs.push_back(rewriter.getAffineDimExpr(i + offset));
    }
    auto inMap = AffineMap::get(outRank, 0, inExprs, rewriter.getContext());
    auto outMap = rewriter.getMultiDimIdentityMap(outRank);
    SmallVector<AffineMap> maps = {inMap, outMap};
    SmallVector<utils::IteratorType> iters(outRank, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getInput()}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          nb.create<linalg::YieldOp>(loc, args[0]);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerSliceOp : public OpConversionPattern<aether::SliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SliceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    int64_t axis = op.getAxis();
    int64_t start = op.getStart();
    int64_t end = op.getEnd();

    SmallVector<OpFoldResult> offsets, sizes, strides;
    for (int64_t i = 0; i < rank; ++i) {
      strides.push_back(rewriter.getIndexAttr(1));
      if (i == axis) {
        offsets.push_back(rewriter.getIndexAttr(start));
        sizes.push_back(rewriter.getIndexAttr(end - start));
      } else {
        offsets.push_back(rewriter.getIndexAttr(0));
        if (inTy.isDynamicDim(i))
          sizes.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getInput(), i).getResult());
        else
          sizes.push_back(rewriter.getIndexAttr(inTy.getDimSize(i)));
      }
    }
    auto slice = rewriter.create<tensor::ExtractSliceOp>(
        op.getLoc(), outTy, adaptor.getInput(), offsets, sizes, strides);
    rewriter.replaceOp(op, slice.getResult());
    return success();
  }
};

struct LowerRMSNormOp : public OpConversionPattern<aether::RMSNormOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::RMSNormOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto inTy = cast<RankedTensorType>(adaptor.getInput().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    if (rank < 2)
      return rewriter.notifyMatchFailure(op, "rms_norm reference lowering expects rank >= 2");

    Type elemTy = outTy.getElementType();
    Type f32Ty = rewriter.getF32Type();
    SmallVector<int64_t> redShape(inTy.getShape().drop_back());
    auto redTy = RankedTensorType::get(redShape, f32Ty);

    SmallVector<Value> redDynDims;
    for (int64_t i = 0; i < rank - 1; ++i) {
      if (inTy.isDynamicDim(i))
        redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getInput(), i));
    }
    Value redEmpty = rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims);
    Value zeroF32 = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value redInit = rewriter.create<linalg::FillOp>(loc, zeroF32, redEmpty).getResult(0);

    SmallVector<AffineExpr> redExprs;
    for (int64_t i = 0; i < rank - 1; ++i)
      redExprs.push_back(rewriter.getAffineDimExpr(i));
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());
    SmallVector<utils::IteratorType> redIters(rank - 1, utils::IteratorType::parallel);
    redIters.push_back(utils::IteratorType::reduction);

    auto sumSq = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{adaptor.getInput()}, ValueRange{redInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty)
            x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value sq = nb.create<arith::MulFOp>(nloc, x, x);
          Value acc = nb.create<arith::AddFOp>(nloc, args[1], sq);
          nb.create<linalg::YieldOp>(nloc, acc);
        });

    Value dIdx = rewriter.create<tensor::DimOp>(loc, adaptor.getInput(), rank - 1);
    Value dI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), dIdx);
    Value dF32 = rewriter.create<arith::SIToFPOp>(loc, f32Ty, dI64);
    Value epsF32 = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32FloatAttr(op.getEps().convertToFloat()));

    Value outEmpty = createEmptyLike(rewriter, loc, outTy, adaptor.getInput());
    auto wMap = AffineMap::get(rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);

    auto normed = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{adaptor.getInput(), sumSq.getResult(0), adaptor.getWeight()},
        ValueRange{outEmpty}, ArrayRef<AffineMap>{inMap, redMap, wMap, inMap}, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          Value w = args[2];
          if (x.getType() != f32Ty)
            x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          if (w.getType() != f32Ty)
            w = nb.create<arith::ExtFOp>(nloc, f32Ty, w);
          Value meanSq = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value denom = nb.create<arith::AddFOp>(nloc, meanSq, epsF32);
          Value invRms = nb.create<math::RsqrtOp>(nloc, denom);
          Value scaled = nb.create<arith::MulFOp>(nloc, nb.create<arith::MulFOp>(nloc, x, invRms), w);
          if (elemTy != f32Ty)
            scaled = nb.create<arith::TruncFOp>(nloc, elemTy, scaled);
          nb.create<linalg::YieldOp>(nloc, scaled);
        });
    normed->setAttr("aether.semantic_op", rewriter.getStringAttr("rms_norm"));
    normed->setAttr("aether.norm_eps", rewriter.getF32FloatAttr(op.getEps().convertToFloat()));
    rewriter.replaceOp(op, normed.getResults());
    return success();
  }
};


/// 无分支精确 FP8 E4M3FN (1s, 4e bias=7, 3m) 字节 -> f32 解码（零 libm 依赖，可自动向量化为 RVV 1.0）。
static Value decodeFP8E4M3FNToF32(OpBuilder &b, Location loc, Value byteI8) {
  Type i32Ty = b.getI32Type();
  Type f32Ty = b.getF32Type();
  Value u32 = b.create<arith::ExtUIOp>(loc, i32Ty, byteI8);
  Value c7 = b.create<arith::ConstantIntOp>(loc, 7, 32);
  Value c3 = b.create<arith::ConstantIntOp>(loc, 3, 32);
  Value c15 = b.create<arith::ConstantIntOp>(loc, 15, 32);
  Value c0 = b.create<arith::ConstantIntOp>(loc, 0, 32);
  Value c120 = b.create<arith::ConstantIntOp>(loc, 120, 32);
  Value c20 = b.create<arith::ConstantIntOp>(loc, 20, 32);
  Value c23 = b.create<arith::ConstantIntOp>(loc, 23, 32);
  Value c31 = b.create<arith::ConstantIntOp>(loc, 31, 32);

  Value signBit = b.create<arith::ShRUIOp>(loc, u32, c7);
  Value expRaw = b.create<arith::AndIOp>(loc, b.create<arith::ShRUIOp>(loc, u32, c3), c15);
  Value mantRaw = b.create<arith::AndIOp>(loc, u32, c7);

  // Normal path (exp > 0): (sign << 31) | ((exp + 120) << 23) | (mant << 20)
  Value signShift = b.create<arith::ShLIOp>(loc, signBit, c31);
  Value expShift = b.create<arith::ShLIOp>(loc, b.create<arith::AddIOp>(loc, expRaw, c120), c23);
  Value mantShift = b.create<arith::ShLIOp>(loc, mantRaw, c20);
  Value normBits = b.create<arith::OrIOp>(loc, signShift, b.create<arith::OrIOp>(loc, expShift, mantShift));
  Value normF = b.create<arith::BitcastOp>(loc, f32Ty, normBits);

  // Subnormal / zero path (exp == 0): +/- mant * 2^-9
  Value mantF = b.create<arith::SIToFPOp>(loc, f32Ty, mantRaw);
  Value subScale = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0f / 512.0f));
  Value subMag = b.create<arith::MulFOp>(loc, mantF, subScale);
  Value subNeg = b.create<arith::NegFOp>(loc, subMag);
  Value isNeg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, signBit, c0);
  Value subF = b.create<arith::SelectOp>(loc, isNeg, subNeg, subMag);

  Value isNormal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, expRaw, c0);
  return b.create<arith::SelectOp>(loc, isNormal, normF, subF);
}

/// 路线 A 核心 Pass：Zero-Materialization 融合反量化矩阵乘（`quant.dequantize` + `matmul`）！
///
/// 消除中间 `[K, N]` FP32 权重张量物化（例如 Qwen3-0.6B-FP8 单矩阵直接省去 12 MB 内存写读），
/// 按量化块 `[gk, gn]` 提早加载并解码 1 次 scale（128x128 块内复用 16,384 次），
/// 最内层 `n` 维连续步长 1 访存，便于 LLVM-19 向量化至 RVV 1.0 `vfmacc.vf`！
struct LowerFusedDequantMatmulOp : public OpConversionPattern<aether::MatmulOp> {
  LowerFusedDequantMatmulOp(TypeConverter &converter, MLIRContext *ctx)
      : OpConversionPattern<aether::MatmulOp>(converter, ctx, /*benefit=*/10) {}

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto deqOp = op.getRhs().getDefiningOp<aether::QuantDequantizeOp>();
    if (!deqOp || !deqOp->hasOneUse())
      return failure();

    StringRef scheme = deqOp.getScheme();
    if (scheme != "fp8_block" && scheme != "fp8_ue8m0" && scheme != "symmetric_int8")
      return failure();

    auto lhsTy = cast<RankedTensorType>(adaptor.getLhs().getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (lhsTy.getRank() != 2 || outTy.getRank() != 2 || !outTy.getElementType().isF32())
      return failure();

    auto origQwTy = cast<aether::TensorType>(deqOp.getQweight().getType());
    bool isFP8Weight = llvm::isa<Float8E4M3FNType>(origQwTy.getElementType());
    bool isUE8M0Scale = (scheme == "fp8_ue8m0");

    // 获取转换后的 qweight 与 scales SSA 值（via type converter materialization）
    Value qw = rewriter.getRemappedValue(deqOp.getQweight());
    Value sc = rewriter.getRemappedValue(deqOp.getScales());
    if (!qw || !sc)
      return failure();
    auto qwTy = cast<RankedTensorType>(qw.getType());
    auto scTy = cast<RankedTensorType>(sc.getType());
    if (qwTy.getRank() != 2)
      return failure();

    int64_t gk = 1, gn = 1;
    auto gs = deqOp.getGroupShape();
    if (gs.size() >= 2) {
      gk = std::max<int64_t>(1, gs[0]);
      gn = std::max<int64_t>(1, gs[1]);
    } else if (gs.size() == 1) {
      gk = std::max<int64_t>(1, gs[0]);
    }

    Location loc = op.getLoc();
    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cGk = rewriter.create<arith::ConstantIndexOp>(loc, gk);
    Value cGn = rewriter.create<arith::ConstantIndexOp>(loc, gn);

    Value mDim = lhsTy.isDynamicDim(0)
                     ? Value(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, lhsTy.getDimSize(0)));
    Value kDim = qwTy.isDynamicDim(0)
                     ? Value(rewriter.create<tensor::DimOp>(loc, qw, 0))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, qwTy.getDimSize(0)));
    Value nDim = qwTy.isDynamicDim(1)
                     ? Value(rewriter.create<tensor::DimOp>(loc, qw, 1))
                     : Value(rewriter.create<arith::ConstantIndexOp>(loc, qwTy.getDimSize(1)));

    // 分配输出缓冲（零中间 [K, N] FP32 权重分配！）
    auto outMemTy = MemRefType::get(outTy.getShape(), rewriter.getF32Type());
    SmallVector<Value> dynDims;
    if (outTy.isDynamicDim(0)) dynDims.push_back(mDim);
    if (outTy.isDynamicDim(1)) dynDims.push_back(nDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    {
      auto initM = rewriter.create<scf::ForOp>(loc, c0, mDim, c1);
      bool singleM = !outTy.isDynamicDim(0) && outTy.getDimSize(0) == 1;
      if (!singleM) initM->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());
      OpBuilder::InsertionGuard gInit(rewriter);
      rewriter.setInsertionPointToStart(initM.getBody());
      auto initN = rewriter.create<scf::ForOp>(loc, c0, nDim, c1);
      if (singleM) initN->setAttr("aether.fp8_zero_init", rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(initN.getBody());
      rewriter.create<memref::StoreOp>(loc, zeroF, outBuf,
                                       ValueRange{initM.getInductionVar(), initN.getInductionVar()});
    }

    // 栈上 1 行微型解码缓冲（<= 512 字节常驻 L1D，零 .bss / 零 [K, N] 权重物化）：
    // 每个 k 仅解码 1 次权重行，随后所有 m 行纯 FP32 Broadcast-FMA 复用（减少 M 倍位解码开销！）
    int64_t tileN = std::min<int64_t>(gn, 128);
    Value cTileN = rewriter.create<arith::ConstantIndexOp>(loc, tileN);
    auto wRowTy = MemRefType::get({tileN}, rewriter.getF32Type());
    Value wRow = rewriter.create<memref::AllocaOp>(loc, wRowTy);

    auto kbLoop = rewriter.create<scf::ForOp>(loc, c0, kDim, cGk);
    if (isFP8Weight && !isUE8M0Scale && scTy.getElementType().isF32() && scTy.getRank() == 2) {
      kbLoop->setAttr("aether.fused_dequant_gemm", rewriter.getStringAttr("fp8_e4m3_block"));
      kbLoop->setAttr("aether.fused_dequant_gk", rewriter.getI64IntegerAttr(gk));
      kbLoop->setAttr("aether.fused_dequant_gn", rewriter.getI64IntegerAttr(gn));
    }
    {
      OpBuilder::InsertionGuard gKb(rewriter);
      rewriter.setInsertionPointToStart(kbLoop.getBody());
      Value k0 = kbLoop.getInductionVar();
      Value kEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, k0, cGk), kDim);
      Value kbIdx = rewriter.create<arith::DivSIOp>(loc, k0, cGk);

      auto nbLoop = rewriter.create<scf::ForOp>(loc, c0, nDim, cGn);
      rewriter.setInsertionPointToStart(nbLoop.getBody());
      Value n0 = nbLoop.getInductionVar();
      Value nEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, n0, cGn), nDim);
      Value nbIdx = rewriter.create<arith::DivSIOp>(loc, n0, cGn);

      // 提早加载并解码当前 [gk, gn] 量化块的缩放因子（16384x 复用！）
      Value scRaw;
      if (scTy.getRank() == 2)
        scRaw = rewriter.create<tensor::ExtractOp>(loc, sc, ValueRange{kbIdx, nbIdx});
      else
        scRaw = rewriter.create<tensor::ExtractOp>(loc, sc, ValueRange{nbIdx});

      Value scF32 = scRaw;
      if (isUE8M0Scale) {
        Value u32 = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), scRaw);
        Value c23 = rewriter.create<arith::ConstantIntOp>(loc, 23, 32);
        Value shifted = rewriter.create<arith::ShLIOp>(loc, u32, c23);
        scF32 = rewriter.create<arith::BitcastOp>(loc, rewriter.getF32Type(), shifted);
      } else if (isa<FloatType>(scRaw.getType()) && !scRaw.getType().isF32()) {
        scF32 = rewriter.create<arith::ExtFOp>(loc, rewriter.getF32Type(), scRaw);
      }

      auto nChunkLoop = rewriter.create<scf::ForOp>(loc, n0, nEnd, cTileN);
      rewriter.setInsertionPointToStart(nChunkLoop.getBody());
      Value nChunk = nChunkLoop.getInductionVar();
      Value nChunkEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, nChunk, cTileN), nEnd);
      Value nChunkLen = rewriter.create<arith::SubIOp>(loc, nChunkEnd, nChunk);

      auto kLoop = rewriter.create<scf::ForOp>(loc, k0, kEnd, c1);
      rewriter.setInsertionPointToStart(kLoop.getBody());
      Value k = kLoop.getInductionVar();

      // Phase 1: 解码当前 1 行 tileN 个 FP8/INT8 权重到 512B 栈上 L1 缓冲（所有 M 行共享，零重复解码！）
      {
        auto decLoop = rewriter.create<scf::ForOp>(loc, c0, nChunkLen, c1);
        OpBuilder::InsertionGuard gDec(rewriter);
        rewriter.setInsertionPointToStart(decLoop.getBody());
        Value nOff = decLoop.getInductionVar();
        Value n = rewriter.create<arith::AddIOp>(loc, nChunk, nOff);
        Value qwRaw = rewriter.create<tensor::ExtractOp>(loc, qw, ValueRange{k, n});
        Value wF32;
        if (isFP8Weight)
          wF32 = decodeFP8E4M3FNToF32(rewriter, loc, qwRaw);
        else if (isa<IntegerType>(qwRaw.getType()))
          wF32 = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF32Type(), qwRaw);
        else
          wF32 = qwRaw;
        Value wScaled = rewriter.create<arith::MulFOp>(loc, wF32, scF32);
        rewriter.create<memref::StoreOp>(loc, wScaled, wRow, ValueRange{nOff});
      }

      // Phase 2: 纯 FP32 Broadcast-FMA（无任何整型解码干扰，stride-1 连续向量化至 RVV vfmacc.vf！）
      {
        auto mLoop = rewriter.create<scf::ForOp>(loc, c0, mDim, c1);
        OpBuilder::InsertionGuard gM(rewriter);
        rewriter.setInsertionPointToStart(mLoop.getBody());
        Value m = mLoop.getInductionVar();
        Value xVal = rewriter.create<tensor::ExtractOp>(loc, adaptor.getLhs(), ValueRange{m, k});

        auto fmaLoop = rewriter.create<scf::ForOp>(loc, c0, nChunkLen, c1);
        rewriter.setInsertionPointToStart(fmaLoop.getBody());
        Value nOff = fmaLoop.getInductionVar();
        Value n = rewriter.create<arith::AddIOp>(loc, nChunk, nOff);
        Value wVal = rewriter.create<memref::LoadOp>(loc, wRow, ValueRange{nOff});
        Value oldC = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{m, n});
        Value prod = rewriter.create<arith::MulFOp>(loc, xVal, wVal);
        Value newC = rewriter.create<arith::AddFOp>(loc, oldC, prod);
        rewriter.create<memref::StoreOp>(loc, newC, outBuf, ValueRange{m, n});
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};


/// 硬件无关中端通用优化：Online-Softmax Tiled FlashAttention 融合！
///
/// 匹配标准 Attention 子图：
///   scores = aether.matmul(Q, K^T)          // [H?, Sq, D] x [H?, D, Sk] -> [H?, Sq, Sk]
///   [scaled = aether.scale(scores, factor)] // 可选缩放因子
///   [masked = aether.add(scaled, mask)]     // 可选加性 Mask（如 Causal Mask）
///   probs   = aether.softmax(masked, axis=-1)
///   out     = aether.matmul(probs, V)       // [H?, Sq, Sk] x [H?, Sk, Dv] -> [H?, Sq, Dv]
///
/// 彻底消除 O(Sq * Sk) 巨型 Score / Prob 矩阵落盘，仅在片上/栈上常驻
/// sTile[Br, Bc] + mVec[Br] + lVec[Br]（例如 Br=Bc=32 仅占 4.25 KB！），
/// 通过 Dao et al. Online-Softmax 数值稳定递推在单次遍历内完成全图 Attention，
/// 面向未来任意自研 NPU / RISC-V / x86 后端均直接节省 >99% Attention 峰值 SRAM！
struct FlashAttentionTelemetry {
  llvm::DenseMap<Operation *, int64_t> opCounts;
  llvm::DenseMap<Operation *, int64_t> savedScoreBytes;
};

struct LowerFlashAttentionOp : public OpConversionPattern<aether::MatmulOp> {
  int64_t br;
  int64_t bc;
  FlashAttentionTelemetry *telemetry;

  LowerFlashAttentionOp(TypeConverter &converter, MLIRContext *ctx,
                        int64_t brTile, int64_t bcTile,
                        FlashAttentionTelemetry *tel)
      : OpConversionPattern<aether::MatmulOp>(converter, ctx, /*benefit=*/15),
        br(std::max<int64_t>(1, brTile)),
        bc(std::max<int64_t>(1, bcTile)),
        telemetry(tel) {}

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // 1. 匹配外层 out = matmul(probs, V) 的左操作数为单消费者 aether.softmax(axis=-1)
    auto softmaxOp = op.getLhs().getDefiningOp<aether::SoftmaxOp>();
    if (!softmaxOp || !softmaxOp->hasOneUse())
      return failure();

    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    auto vTy = cast<RankedTensorType>(adaptor.getRhs().getType());
    int64_t rank = outTy.getRank();
    if ((rank != 2 && rank != 3) || !outTy.getElementType().isF32() || !vTy.getElementType().isF32())
      return failure();

    int64_t smAxis = softmaxOp.getAxis();
    if (smAxis < 0) smAxis += rank;
    if (smAxis != rank - 1)
      return failure();

    // 2. 向回追踪可选的 aether.add(mask) 与 aether.scale(factor) -> 内层 qk = aether.matmul(Q, Kt)
    Value cur = softmaxOp.getInput();
    Value origMask;
    float scaleFactor = 1.0f;

    // 支持 add(scale(qk), mask) 或 scale(add(qk, mask)) 或仅 scale / 仅 add / 无修饰
    for (int step = 0; step < 2; ++step) {
      if (auto scOp = cur.getDefiningOp<aether::ScaleOp>()) {
        if (!scOp->hasOneUse())
          return failure();
        scaleFactor *= static_cast<float>(scOp.getFactor().convertToDouble());
        cur = scOp.getInput();
      } else if (auto addOp = cur.getDefiningOp<aether::AddOp>()) {
        if (!addOp->hasOneUse() || origMask)
          return failure();
        // 判断哪一侧来自 matmul/scale 链
        auto isQKBranch = [](Value v) -> bool {
          if (v.getDefiningOp<aether::MatmulOp>()) return true;
          if (auto s = v.getDefiningOp<aether::ScaleOp>())
            return s.getInput().getDefiningOp<aether::MatmulOp>() != nullptr;
          return false;
        };
        if (isQKBranch(addOp.getLhs())) {
          origMask = addOp.getRhs();
          cur = addOp.getLhs();
        } else if (isQKBranch(addOp.getRhs())) {
          origMask = addOp.getLhs();
          cur = addOp.getRhs();
        } else {
          return failure();
        }
      }
    }

    auto qkOp = cur.getDefiningOp<aether::MatmulOp>();
    if (!qkOp || !qkOp->hasOneUse())
      return failure();

    Value qVal = rewriter.getRemappedValue(qkOp.getLhs());
    Value ktVal = rewriter.getRemappedValue(qkOp.getRhs());
    Value vVal = adaptor.getRhs();
    if (!qVal || !ktVal)
      return failure();

    auto qTy = dyn_cast<RankedTensorType>(qVal.getType());
    auto ktTy = dyn_cast<RankedTensorType>(ktVal.getType());
    if (!qTy || !ktTy || qTy.getRank() != rank || ktTy.getRank() != rank ||
        !qTy.getElementType().isF32() || !ktTy.getElementType().isF32())
      return failure();

    Value maskVal;
    RankedTensorType maskTy;
    if (origMask) {
      if (auto bcMask = origMask.getDefiningOp<aether::BroadcastToOp>()) {
        if (bcMask->hasOneUse())
          origMask = bcMask.getInput();
      }
      maskVal = rewriter.getRemappedValue(origMask);
      if (!maskVal)
        return failure();
      maskTy = dyn_cast<RankedTensorType>(maskVal.getType());
      if (!maskTy || !maskTy.getElementType().isF32() ||
          (maskTy.getRank() != 2 && maskTy.getRank() != rank))
        return failure();
    }

    Location loc = op.getLoc();
    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cBr = rewriter.create<arith::ConstantIndexOp>(loc, br);
    Value cBc = rewriter.create<arith::ConstantIndexOp>(loc, bc);

    auto getDimVal = [&](Value t, RankedTensorType ty, int64_t axis) -> Value {
      if (ty.isDynamicDim(axis))
        return rewriter.create<tensor::DimOp>(loc, t, axis);
      return rewriter.create<arith::ConstantIndexOp>(loc, ty.getDimSize(axis));
    };

    const bool hasHead = (rank == 3);
    Value hDim = hasHead ? getDimVal(qVal, qTy, 0) : Value();
    Value sqDim = getDimVal(qVal, qTy, hasHead ? 1 : 0);
    Value dDim = getDimVal(qVal, qTy, hasHead ? 2 : 1);
    Value skDim = getDimVal(ktVal, ktTy, hasHead ? 2 : 1);
    Value dvDim = getDimVal(vVal, vTy, hasHead ? 2 : 1);

    // 仅分配最终输出张量 outBuf([H?, Sq, Dv])，绝不分配 [H?, Sq, Sk]！
    auto outMemTy = MemRefType::get(outTy.getShape(), rewriter.getF32Type());
    SmallVector<Value> dynDims;
    if (hasHead && outTy.isDynamicDim(0)) dynDims.push_back(hDim);
    if (outTy.isDynamicDim(hasHead ? 1 : 0)) dynDims.push_back(sqDim);
    if (outTy.isDynamicDim(hasHead ? 2 : 1)) dynDims.push_back(dvDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    // 片上/栈上微型瓦片缓冲：sTile[Br, Bc] + mVec[Br] + lVec[Br] (Br=Bc=32 时仅 4.25 KB!)
    Value sTile = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br, bc}, rewriter.getF32Type()));
    Value mVec = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br}, rewriter.getF32Type()));
    Value lVec = rewriter.create<memref::AllocaOp>(loc, MemRefType::get({br}, rewriter.getF32Type()));

    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value negInfF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-1.0e30f));
    Value scaleC = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(scaleFactor));

    auto emitHeadBody = [&](Value hIdx) {
      auto qBlkLoop = rewriter.create<scf::ForOp>(loc, c0, sqDim, cBr);
      OpBuilder::InsertionGuard gQ(rewriter);
      rewriter.setInsertionPointToStart(qBlkLoop.getBody());
      Value q0 = qBlkLoop.getInductionVar();
      Value qEnd = rewriter.create<arith::MinSIOp>(
          loc, rewriter.create<arith::AddIOp>(loc, q0, cBr), sqDim);
      Value brLen = rewriter.create<arith::SubIOp>(loc, qEnd, q0);

      // 初始化当前 Query 块的状态：mVec = -inf, lVec = 0, outBuf[q0..qEnd, :] = 0
      {
        auto initI = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
        OpBuilder::InsertionGuard gInit(rewriter);
        rewriter.setInsertionPointToStart(initI.getBody());
        Value i = initI.getInductionVar();
        rewriter.create<memref::StoreOp>(loc, negInfF, mVec, ValueRange{i});
        rewriter.create<memref::StoreOp>(loc, zeroF, lVec, ValueRange{i});
        Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);
        auto initD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
        rewriter.setInsertionPointToStart(initD.getBody());
        Value d = initD.getInductionVar();
        SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
        rewriter.create<memref::StoreOp>(loc, zeroF, outBuf, oIdx);
      }

      // 遍历 KV 块 k0 = 0 .. Sk step Bc（片上仅驻留 Br x Bc 瓦片！）
      {
        auto kBlkLoop = rewriter.create<scf::ForOp>(loc, c0, skDim, cBc);
        OpBuilder::InsertionGuard gK(rewriter);
        rewriter.setInsertionPointToStart(kBlkLoop.getBody());
        Value k0 = kBlkLoop.getInductionVar();
        Value kEnd = rewriter.create<arith::MinSIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, k0, cBc), skDim);
        Value bcLen = rewriter.create<arith::SubIOp>(loc, kEnd, k0);

        // Phase 1: 计算瓦片得分 sTile[i, j] = scale * sum_d Q[q0+i, d] * Kt[d, k0+j] + mask
        {
          auto iLoop = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
          OpBuilder::InsertionGuard gS(rewriter);
          rewriter.setInsertionPointToStart(iLoop.getBody());
          Value i = iLoop.getInductionVar();
          Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);

          auto jLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1);
          rewriter.setInsertionPointToStart(jLoop.getBody());
          Value j = jLoop.getInductionVar();
          Value kCol = rewriter.create<arith::AddIOp>(loc, k0, j);

          auto dLoop = rewriter.create<scf::ForOp>(loc, c0, dDim, c1, ValueRange{zeroF});
          {
            OpBuilder::InsertionGuard gD(rewriter);
            rewriter.setInsertionPointToStart(dLoop.getBody());
            Value d = dLoop.getInductionVar();
            Value acc = dLoop.getRegionIterArg(0);
            SmallVector<Value> qIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            SmallVector<Value> ktIdx = hasHead ? SmallVector<Value>{hIdx, d, kCol} : SmallVector<Value>{d, kCol};
            Value qv = rewriter.create<tensor::ExtractOp>(loc, qVal, qIdx);
            Value kv = rewriter.create<tensor::ExtractOp>(loc, ktVal, ktIdx);
            Value nextAcc = rewriter.create<arith::AddFOp>(loc, acc, rewriter.create<arith::MulFOp>(loc, qv, kv));
            rewriter.create<scf::YieldOp>(loc, nextAcc);
          }
          Value sc = rewriter.create<arith::MulFOp>(loc, dLoop.getResult(0), scaleC);
          if (maskVal) {
            SmallVector<Value> mIdx;
            if (maskTy.getRank() == 3) {
              Value mh = (maskTy.getDimSize(0) == 1) ? c0 : hIdx;
              mIdx = {mh, qRow, kCol};
            } else {
              mIdx = {qRow, kCol};
            }
            Value mv = rewriter.create<tensor::ExtractOp>(loc, maskVal, mIdx);
            sc = rewriter.create<arith::AddFOp>(loc, sc, mv);
          }
          rewriter.create<memref::StoreOp>(loc, sc, sTile, ValueRange{i, j});
        }

        // Phase 2: Online-Softmax 递推更新 + 瓦片 P·V 累加（d 维步长 1 连续向量化）
        {
          auto iLoop = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
          OpBuilder::InsertionGuard gU(rewriter);
          rewriter.setInsertionPointToStart(iLoop.getBody());
          Value i = iLoop.getInductionVar();
          Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);

          // 2a. 求当前块行最大值 rowMax
          auto maxLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1, ValueRange{negInfF});
          {
            OpBuilder::InsertionGuard gM(rewriter);
            rewriter.setInsertionPointToStart(maxLoop.getBody());
            Value j = maxLoop.getInductionVar();
            Value curMax = maxLoop.getRegionIterArg(0);
            Value sv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});
            Value nxt = rewriter.create<arith::MaximumFOp>(loc, curMax, sv);
            rewriter.create<scf::YieldOp>(loc, nxt);
          }
          Value mPrev = rewriter.create<memref::LoadOp>(loc, mVec, ValueRange{i});
          Value mNew = rewriter.create<arith::MaximumFOp>(loc, mPrev, maxLoop.getResult(0));
          Value alpha = rewriter.create<math::ExpOp>(loc, rewriter.create<arith::SubFOp>(loc, mPrev, mNew));

          // 2b. 计算 p_ij = exp(s_ij - mNew) 并累加 pSum
          auto expLoop = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1, ValueRange{zeroF});
          {
            OpBuilder::InsertionGuard gE(rewriter);
            rewriter.setInsertionPointToStart(expLoop.getBody());
            Value j = expLoop.getInductionVar();
            Value curSum = expLoop.getRegionIterArg(0);
            Value sv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});
            Value pv = rewriter.create<math::ExpOp>(loc, rewriter.create<arith::SubFOp>(loc, sv, mNew));
            rewriter.create<memref::StoreOp>(loc, pv, sTile, ValueRange{i, j});
            Value nextSum = rewriter.create<arith::AddFOp>(loc, curSum, pv);
            rewriter.create<scf::YieldOp>(loc, ValueRange{nextSum});
          }
          Value pSum = expLoop.getResult(0);

          // 2c. 缩放历史输出累加器 outBuf[qRow, d] *= alpha
          {
            auto rsLoop = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
            OpBuilder::InsertionGuard gRs(rewriter);
            rewriter.setInsertionPointToStart(rsLoop.getBody());
            Value d = rsLoop.getInductionVar();
            SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
            rewriter.create<memref::StoreOp>(loc, rewriter.create<arith::MulFOp>(loc, oldO, alpha), outBuf, oIdx);
          }

          // 2d. 累加当前块 P·V（外层 j、内层 d 步长 1 广播 FMA，利于 RVV/AVX2 向量化）
          {
            auto pvJ = rewriter.create<scf::ForOp>(loc, c0, bcLen, c1);
            OpBuilder::InsertionGuard gPv(rewriter);
            rewriter.setInsertionPointToStart(pvJ.getBody());
            Value j = pvJ.getInductionVar();
            Value kRow = rewriter.create<arith::AddIOp>(loc, k0, j);
            Value pv = rewriter.create<memref::LoadOp>(loc, sTile, ValueRange{i, j});

            auto pvD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
            rewriter.setInsertionPointToStart(pvD.getBody());
            Value d = pvD.getInductionVar();
            SmallVector<Value> vIdx = hasHead ? SmallVector<Value>{hIdx, kRow, d} : SmallVector<Value>{kRow, d};
            SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
            Value vv = rewriter.create<tensor::ExtractOp>(loc, vVal, vIdx);
            Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
            Value newO = rewriter.create<arith::AddFOp>(loc, oldO, rewriter.create<arith::MulFOp>(loc, pv, vv));
            rewriter.create<memref::StoreOp>(loc, newO, outBuf, oIdx);
          }

          // 2e. 更新 running lVec 和 mVec
          Value lPrev = rewriter.create<memref::LoadOp>(loc, lVec, ValueRange{i});
          Value lNew = rewriter.create<arith::AddFOp>(
              loc, rewriter.create<arith::MulFOp>(loc, lPrev, alpha), pSum);
          rewriter.create<memref::StoreOp>(loc, lNew, lVec, ValueRange{i});
          rewriter.create<memref::StoreOp>(loc, mNew, mVec, ValueRange{i});
        }
      }

      // Phase 3: 最终归一化 outBuf[q0+i, d] /= lVec[i]
      {
        auto normI = rewriter.create<scf::ForOp>(loc, c0, brLen, c1);
        OpBuilder::InsertionGuard gN(rewriter);
        rewriter.setInsertionPointToStart(normI.getBody());
        Value i = normI.getInductionVar();
        Value qRow = rewriter.create<arith::AddIOp>(loc, q0, i);
        Value invL = rewriter.create<arith::DivFOp>(
            loc, rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(1.0f)),
            rewriter.create<memref::LoadOp>(loc, lVec, ValueRange{i}));
        auto normD = rewriter.create<scf::ForOp>(loc, c0, dvDim, c1);
        rewriter.setInsertionPointToStart(normD.getBody());
        Value d = normD.getInductionVar();
        SmallVector<Value> oIdx = hasHead ? SmallVector<Value>{hIdx, qRow, d} : SmallVector<Value>{qRow, d};
        Value ov = rewriter.create<memref::LoadOp>(loc, outBuf, oIdx);
        rewriter.create<memref::StoreOp>(loc, rewriter.create<arith::MulFOp>(loc, ov, invL), outBuf, oIdx);
      }
    };

    if (hasHead) {
      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, hDim, c1);
      hLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("flash_attention"));
      hLoop->setAttr("aether.flash_scale", rewriter.getF32FloatAttr(scaleFactor));
      hLoop->setAttr("aether.flash_has_head", rewriter.getBoolAttr(true));
      hLoop->setAttr("aether.flash_has_mask", rewriter.getBoolAttr(static_cast<bool>(maskVal)));
      OpBuilder::InsertionGuard gH(rewriter);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      emitHeadBody(hLoop.getInductionVar());
    } else {
      auto qBlk = rewriter.create<scf::ForOp>(loc, c0, c1, c1);
      qBlk->setAttr("aether.semantic_op", rewriter.getStringAttr("flash_attention"));
      qBlk->setAttr("aether.flash_scale", rewriter.getF32FloatAttr(scaleFactor));
      qBlk->setAttr("aether.flash_has_head", rewriter.getBoolAttr(false));
      qBlk->setAttr("aether.flash_has_mask", rewriter.getBoolAttr(static_cast<bool>(maskVal)));
      OpBuilder::InsertionGuard gQ0(rewriter);
      rewriter.setInsertionPointToStart(qBlk.getBody());
      emitHeadBody(Value());
    }

    if (telemetry) {
      Operation *parentFunc = op->getParentOfType<func::FuncOp>();
      if (!parentFunc) parentFunc = op->getParentOfType<aether::GraphOp>();
      if (parentFunc) {
        telemetry->opCounts[parentFunc] += 1;
        int64_t hStatic = hasHead ? (qTy.isDynamicDim(0) ? 1 : qTy.getDimSize(0)) : 1;
        int64_t sqStatic = qTy.isDynamicDim(hasHead ? 1 : 0) ? 0 : qTy.getDimSize(hasHead ? 1 : 0);
        int64_t skStatic = ktTy.isDynamicDim(hasHead ? 2 : 1) ? 0 : ktTy.getDimSize(hasHead ? 2 : 1);
        if (sqStatic > 0 && skStatic > 0) {
          // Naive Attention 至少物化 scores + probs 两张 [H, Sq, Sk] FP32 缓冲（8B/elem）
          telemetry->savedScoreBytes[parentFunc] += hStatic * sqStatic * skStatic * 8;
        }
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

struct LowerMatmulOp : public OpConversionPattern<aether::MatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    if (rank != 2 && rank != 3)
      return rewriter.notifyMatchFailure(op, "reference lowering handles 2D and 3D batched matmul");

    SmallVector<Value> dynDims;
    if (rank == 2) {
      if (outTy.isDynamicDim(0))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0));
      if (outTy.isDynamicDim(1))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getRhs(), 1));
    } else {
      if (outTy.isDynamicDim(0))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 0));
      if (outTy.isDynamicDim(1))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getLhs(), 1));
      if (outTy.isDynamicDim(2))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, adaptor.getRhs(), 2));
    }

    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);
    if (rank == 2) {
      auto mm = rewriter.create<linalg::MatmulOp>(
          loc, TypeRange{outTy}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
          ValueRange{filled});
      rewriter.replaceOp(op, mm.getResults());
    } else {
      auto bmm = rewriter.create<linalg::BatchMatmulOp>(
          loc, TypeRange{outTy}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
          ValueRange{filled});
      rewriter.replaceOp(op, bmm.getResults());
    }
    return success();
  }
};

struct LowerGroupedMatmulOp : public OpConversionPattern<aether::GroupedMatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::GroupedMatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto offsets = adaptor.getExpertOffsets();

    auto lhsTy = cast<RankedTensorType>(lhs.getType());
    auto rhsTy = cast<RankedTensorType>(rhs.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));

    SmallVector<Value> outDynDims;
    if (outTy.isDynamicDim(0))
      outDynDims.push_back(rewriter.create<tensor::DimOp>(loc, lhs, 0));
    if (outTy.isDynamicDim(1))
      outDynDims.push_back(rewriter.create<tensor::DimOp>(loc, rhs, 2));

    Value empty = rewriter.create<tensor::EmptyOp>(loc, outTy, outDynDims);
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    Value filled = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numExperts = rewriter.create<tensor::DimOp>(loc, rhs, 0);
    Value kDimVal = rewriter.create<tensor::DimOp>(loc, lhs, 1);
    Value nDimVal = rewriter.create<tensor::DimOp>(loc, rhs, 2);

    int64_t kStatic = lhsTy.getDimSize(1);
    int64_t nStatic = rhsTy.getDimSize(2);
    auto xSliceTy = RankedTensorType::get({ShapedType::kDynamic, kStatic}, lhsTy.getElementType());
    auto wSliceTy = RankedTensorType::get({kStatic, nStatic}, rhsTy.getElementType());
    auto ySliceTy = RankedTensorType::get({ShapedType::kDynamic, nStatic}, outTy.getElementType());

    auto loop = rewriter.create<scf::ForOp>(
        loc, c0, numExperts, c1, ValueRange{filled},
        [&](OpBuilder &lb, Location lloc, Value e, ValueRange iterArgs) {
          Value acc = iterArgs[0];
          Value ePlus1 = lb.create<arith::AddIOp>(lloc, e, c1);
          Value sInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{e});
          Value tInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{ePlus1});
          Value sIdx = lb.create<arith::IndexCastOp>(lloc, lb.getIndexType(), sInt);
          Value tIdx = lb.create<arith::IndexCastOp>(lloc, lb.getIndexType(), tInt);
          Value len = lb.create<arith::SubIOp>(lloc, tIdx, sIdx);
          Value hasToks = lb.create<arith::CmpIOp>(lloc, arith::CmpIPredicate::sgt, len, c0);

          auto ifOp = lb.create<scf::IfOp>(
              lloc, hasToks,
              [&](OpBuilder &tb, Location tloc) {
                OpFoldResult kSize = ShapedType::isDynamic(kStatic)
                                         ? OpFoldResult(kDimVal)
                                         : OpFoldResult(tb.getIndexAttr(kStatic));
                OpFoldResult nSize = ShapedType::isDynamic(nStatic)
                                         ? OpFoldResult(nDimVal)
                                         : OpFoldResult(tb.getIndexAttr(nStatic));

                Value xSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, xSliceTy, lhs,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, kSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                Value wSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, wSliceTy, rhs,
                    ArrayRef<OpFoldResult>{e, tb.getIndexAttr(0), tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), kSize, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1), tb.getIndexAttr(1)});
                // 原地提取目标切片作为 linalg.matmul 的 outs，配合 one-shot-bufferize 达成零循环内堆分配！
                Value dstSlice = tb.create<tensor::ExtractSliceOp>(
                    tloc, ySliceTy, acc,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                Value yMm = tb.create<linalg::MatmulOp>(
                    tloc, TypeRange{ySliceTy}, ValueRange{xSlice, wSlice}, ValueRange{dstSlice}).getResult(0);
                Value updated = tb.create<tensor::InsertSliceOp>(
                    tloc, yMm, acc,
                    ArrayRef<OpFoldResult>{sIdx, tb.getIndexAttr(0)},
                    ArrayRef<OpFoldResult>{len, nSize},
                    ArrayRef<OpFoldResult>{tb.getIndexAttr(1), tb.getIndexAttr(1)});
                tb.create<scf::YieldOp>(tloc, updated);
              },
              [&](OpBuilder &eb, Location eloc) {
                eb.create<scf::YieldOp>(eloc, acc);
              });
          lb.create<scf::YieldOp>(lloc, ifOp.getResults());
        });

    rewriter.replaceOp(op, loop.getResults());
    return success();
  }
};

struct LowerQuantDequantizeOp : public OpConversionPattern<aether::QuantDequantizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::QuantDequantizeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    StringRef scheme = op.getScheme();
    if ((scheme != "fp8_block" && scheme != "fp8_ue8m0") || op.getZeros())
      return rewriter.notifyMatchFailure(
          op, "reference linalg lowering handles 2D fp8_block / fp8_ue8m0 without zeros");

    auto gs = op.getGroupShape();
    auto qw = adaptor.getQweight();
    auto sc = adaptor.getScales();
    auto qwTy = cast<RankedTensorType>(qw.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (qwTy.getRank() != 2 || gs.size() != 2)
      return rewriter.notifyMatchFailure(op, "expected rank-2 qweight and 2D group_shape");

    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, qw);
    Value cBh = rewriter.create<arith::ConstantIndexOp>(loc, gs[0]);
    Value cBw = rewriter.create<arith::ConstantIndexOp>(loc, gs[1]);
    Type f32Ty = rewriter.getF32Type();
    Type dstElem = outTy.getElementType();
    bool isUE8M0 = (scheme == "fp8_ue8m0");
    bool isFP8Weight =
        llvm::isa<Float8E4M3FNType>(cast<aether::TensorType>(op.getQweight().getType()).getElementType());

    auto idMap = rewriter.getMultiDimIdentityMap(2);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);

    auto generic = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{qw}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value i = nb.create<linalg::IndexOp>(nloc, 0);
          Value j = nb.create<linalg::IndexOp>(nloc, 1);
          Value si = nb.create<arith::DivUIOp>(nloc, i, cBh);
          Value sj = nb.create<arith::DivUIOp>(nloc, j, cBw);
          Value sRaw = nb.create<tensor::ExtractOp>(nloc, sc, ValueRange{si, sj});

          Value sF32 = sRaw;
          if (isUE8M0 && sRaw.getType().isInteger(8)) {
            // IEEE-754 单指令精确解码 2^(e - 127): bitcast<f32>(zext(e) << 23)
            Value e32 = nb.create<arith::ExtUIOp>(nloc, nb.getI32Type(), sRaw);
            Value c23 = nb.create<arith::ConstantIntOp>(nloc, 23, 32);
            Value bits = nb.create<arith::ShLIOp>(nloc, e32, c23);
            sF32 = nb.create<arith::BitcastOp>(nloc, f32Ty, bits);
          } else if (isa<FloatType>(sRaw.getType()) && sRaw.getType() != f32Ty) {
            sF32 = nb.create<arith::ExtFOp>(nloc, f32Ty, sRaw);
          }

          Value qVal = args[0];
          Value qF32 = qVal;
          if (isFP8Weight) {
            qF32 = decodeFP8E4M3FNToF32(nb, nloc, qVal);
          } else if (isa<FloatType>(qVal.getType()) && qVal.getType() != f32Ty) {
            qF32 = nb.create<arith::ExtFOp>(nloc, f32Ty, qVal);
          } else if (isa<IntegerType>(qVal.getType())) {
            qF32 = nb.create<arith::SIToFPOp>(nloc, f32Ty, qVal);
          }

          Value prod = nb.create<arith::MulFOp>(nloc, qF32, sF32);
          if (dstElem != f32Ty)
            prod = nb.create<arith::TruncFOp>(nloc, dstElem, prod);
          nb.create<linalg::YieldOp>(nloc, prod);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};


struct LowerUnaryMathOp : public ConversionPattern {
  LowerUnaryMathOp(TypeConverter &tc, MLIRContext *ctx, StringRef opName)
      : ConversionPattern(tc, opName, /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op->getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Value init = createEmptyLike(rewriter, op->getLoc(), outTy, operands[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    StringRef name = op->getName().getStringRef();

    auto generic = rewriter.create<linalg::GenericOp>(
        op->getLoc(), outTy, ValueRange{operands[0]}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value x = args[0];
          Type et = x.getType();
          Value res = x;
          if (name == "aether.neg") {
            res = nb.create<arith::NegFOp>(loc, x);
          } else if (name == "aether.exp") {
            res = nb.create<math::ExpOp>(loc, x);
          } else if (name == "aether.sqrt") {
            res = nb.create<math::SqrtOp>(loc, x);
          } else if (name == "aether.tanh") {
            // 溢出安全的纯 exp 实现：tanh(x) = select(x < 0, -t, t), t = (1 - exp(-2|x|)) / (1 + exp(-2|x|))
            Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value negTwo = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, -2.0));
            Value ax = nb.create<math::AbsFOp>(loc, x);
            Value e = nb.create<math::ExpOp>(loc, nb.create<arith::MulFOp>(loc, negTwo, ax));
            Value t = nb.create<arith::DivFOp>(
                loc, nb.create<arith::SubFOp>(loc, one, e), nb.create<arith::AddFOp>(loc, one, e));
            Value isNeg = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, zero);
            res = nb.create<arith::SelectOp>(loc, isNeg, nb.create<arith::NegFOp>(loc, t), t);
          } else if (name == "aether.sigmoid") {
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value neg = nb.create<arith::NegFOp>(loc, x);
            Value ex = nb.create<math::ExpOp>(loc, neg);
            res = nb.create<arith::DivFOp>(loc, one, nb.create<arith::AddFOp>(loc, one, ex));
          } else if (name == "aether.gelu") {
            // Fast tanh GELU (freestanding overflow-free exp form, zero libm tanhf dependency)
            Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
            Value half = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.5));
            Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
            Value negTwo = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, -2.0));
            Value c0 = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.7978845608));
            Value c1 = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.044715));
            Value x2 = nb.create<arith::MulFOp>(loc, x, x);
            Value x3 = nb.create<arith::MulFOp>(loc, x2, x);
            Value inner = nb.create<arith::MulFOp>(loc, c0, nb.create<arith::AddFOp>(loc, x, nb.create<arith::MulFOp>(loc, c1, x3)));
            Value aIn = nb.create<math::AbsFOp>(loc, inner);
            Value e = nb.create<math::ExpOp>(loc, nb.create<arith::MulFOp>(loc, negTwo, aIn));
            Value t = nb.create<arith::DivFOp>(
                loc, nb.create<arith::SubFOp>(loc, one, e), nb.create<arith::AddFOp>(loc, one, e));
            Value isNeg = nb.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, inner, zero);
            Value th = nb.create<arith::SelectOp>(loc, isNeg, nb.create<arith::NegFOp>(loc, t), t);
            res = nb.create<arith::MulFOp>(loc, nb.create<arith::MulFOp>(loc, half, x), nb.create<arith::AddFOp>(loc, one, th));
          }
          nb.create<linalg::YieldOp>(loc, res);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerAllReduceOp : public OpConversionPattern<aether::AllReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllReduceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, inputs[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(inputs.size() + 1, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    StringRef redOp = op.getReduceOp();
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, inputs, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value acc = args[0];
          for (size_t i = 1; i < inputs.size(); ++i) {
            if (redOp == "max")
              acc = nb.create<arith::MaximumFOp>(nloc, acc, args[i]);
            else
              acc = nb.create<arith::AddFOp>(nloc, acc, args[i]);
          }
          nb.create<linalg::YieldOp>(nloc, acc);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_reduce"));
    gen->setAttr("aether.collective_reduce_op", rewriter.getStringAttr(redOp));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(static_cast<int64_t>(inputs.size())));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};

struct LowerAllGatherOp : public OpConversionPattern<aether::AllGatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllGatherOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    auto in0Ty = cast<RankedTensorType>(inputs[0].getType());
    int64_t rank = outTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;
    Location loc = op.getLoc();

    SmallVector<Value> dynDims;
    for (int64_t d = 0; d < rank; ++d) {
      if (outTy.isDynamicDim(d))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, inputs[0], d));
    }
    Value init = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value chunkSize = in0Ty.isDynamicDim(axis)
                          ? Value(rewriter.create<tensor::DimOp>(loc, inputs[0], axis))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, in0Ty.getDimSize(axis)));
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps{idMap};
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          SmallVector<Value> idxs;
          for (int64_t d = 0; d < rank; ++d)
            idxs.push_back(nb.create<linalg::IndexOp>(nloc, d));
          Value lane = nb.create<arith::DivUIOp>(nloc, idxs[axis], chunkSize);
          Value localAx = nb.create<arith::RemUIOp>(nloc, idxs[axis], chunkSize);
          idxs[axis] = localAx;
          Value val = nb.create<tensor::ExtractOp>(nloc, inputs[0], idxs);
          for (size_t l = 1; l < inputs.size(); ++l) {
            Value cL = nb.create<arith::ConstantIndexOp>(nloc, static_cast<int64_t>(l));
            Value isL = nb.create<arith::CmpIOp>(nloc, arith::CmpIPredicate::eq, lane, cL);
            Value vL = nb.create<tensor::ExtractOp>(nloc, inputs[l], idxs);
            val = nb.create<arith::SelectOp>(nloc, isL, vL, val);
          }
          nb.create<linalg::YieldOp>(nloc, val);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_gather"));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(static_cast<int64_t>(inputs.size())));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};

struct LowerAllToAllOp : public OpConversionPattern<aether::AllToAllOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::AllToAllOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto inputs = adaptor.getOperands();
    if (inputs.empty()) return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Location loc = op.getLoc();
    Value init = createEmptyLike(rewriter, loc, outTy, inputs[0]);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(inputs.size() + 1, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    int64_t numLanes = static_cast<int64_t>(inputs.size());
    int64_t dim0 = outTy.isDynamicDim(0) ? numLanes : std::max<int64_t>(numLanes, outTy.getDimSize(0));
    int64_t chunk = std::max<int64_t>(1, dim0 / numLanes);
    Value cChunk = rewriter.create<arith::ConstantIndexOp>(loc, chunk);
    // True multi-lane chunk routing across all N lanes (never folded away by canonicalize!)
    auto gen = rewriter.create<linalg::GenericOp>(
        loc, outTy, inputs, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value i0 = nb.create<linalg::IndexOp>(nloc, 0);
          Value srcLane = nb.create<arith::DivUIOp>(nloc, i0, cChunk);
          Value val = args[0];
          for (size_t l = 1; l < inputs.size(); ++l) {
            Value cL = nb.create<arith::ConstantIndexOp>(nloc, static_cast<int64_t>(l));
            Value isL = nb.create<arith::CmpIOp>(nloc, arith::CmpIPredicate::eq, srcLane, cL);
            val = nb.create<arith::SelectOp>(nloc, isL, args[l], val);
          }
          nb.create<linalg::YieldOp>(nloc, val);
        });
    int64_t numel = 1;
    for (int64_t d : outTy.getShape()) numel *= (d == ShapedType::kDynamic ? 16 : std::max<int64_t>(1, d));
    int64_t eb = std::max<int64_t>(1, (outTy.getElementType().getIntOrFloatBitWidth() + 7) / 8);
    gen->setAttr("aether.collective_kind", rewriter.getStringAttr("all_to_all"));
    gen->setAttr("aether.collective_lanes", rewriter.getI64IntegerAttr(numLanes));
    gen->setAttr("aether.collective_bytes", rewriter.getI64IntegerAttr(numel * eb));
    SmallVector<Value> repl(op.getNumResults(), gen.getResult(0));
    rewriter.replaceOp(op, repl);
    return success();
  }
};

struct LowerSoftplusCustomOp : public OpConversionPattern<aether::CustomOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getSymbol() != "softplus" || adaptor.getOperands().size() != 1 || op.getNumResults() != 1)
      return failure();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult(0).getType()));
    int64_t rank = outTy.getRank();
    Value inp = adaptor.getOperands()[0];
    Value init = createEmptyLike(rewriter, op.getLoc(), outTy, inp);
    auto idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap> maps(2, idMap);
    SmallVector<utils::IteratorType> iters(rank, utils::IteratorType::parallel);
    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{inp}, ValueRange{init}, maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          // 数值稳定无溢出 softplus(x) = max(x, 0) + log(1 + exp(-|x|))
          Value x = args[0];
          Type et = x.getType();
          Value zero = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 0.0));
          Value one = nb.create<arith::ConstantOp>(loc, nb.getFloatAttr(et, 1.0));
          Value maxX0 = nb.create<arith::MaximumFOp>(loc, x, zero);
          Value negAbs = nb.create<arith::NegFOp>(loc, nb.create<math::AbsFOp>(loc, x));
          Value ex = nb.create<math::ExpOp>(loc, negAbs);
          Value lg = nb.create<math::LogOp>(loc, nb.create<arith::AddFOp>(loc, one, ex));
          Value sp = nb.create<arith::AddFOp>(loc, maxX0, lg);
          nb.create<linalg::YieldOp>(loc, sp);
        });
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct LowerEmbeddingOp : public OpConversionPattern<aether::EmbeddingOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::EmbeddingOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value indices = adaptor.getIndices();
    Value table = adaptor.getTable();
    auto idxTy = cast<RankedTensorType>(indices.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t idxRank = idxTy.getRank();
    int64_t outRank = outTy.getRank();

    SmallVector<Value> dynDims;
    for (int64_t i = 0; i < idxRank; ++i) {
      if (outTy.isDynamicDim(i))
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, indices, i));
    }
    if (outTy.isDynamicDim(outRank - 1))
      dynDims.push_back(rewriter.create<tensor::DimOp>(loc, table, 1));
    Value init = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);

    auto outMap = rewriter.getMultiDimIdentityMap(outRank);
    SmallVector<utils::IteratorType> iters(outRank, utils::IteratorType::parallel);
    auto generic = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{}, ValueRange{init}, ArrayRef<AffineMap>{outMap}, iters,
        [&](OpBuilder &nb, Location nloc, ValueRange) {
          SmallVector<Value> pos;
          for (int64_t i = 0; i < idxRank; ++i)
            pos.push_back(nb.create<linalg::IndexOp>(nloc, i));
          Value tokInt = nb.create<tensor::ExtractOp>(nloc, indices, pos);
          Value tokIdx = nb.create<arith::IndexCastOp>(nloc, nb.getIndexType(), tokInt);
          Value dIdx = nb.create<linalg::IndexOp>(nloc, outRank - 1);
          Value elem = nb.create<tensor::ExtractOp>(nloc, table, ValueRange{tokIdx, dIdx});
          nb.create<linalg::YieldOp>(nloc, elem);
        });
    generic->setAttr("aether.semantic_op", rewriter.getStringAttr("embedding"));
    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

/// Lower `aether.custom "aether.ragged_neox_rope"(x[T, H, D], positions[T]) {rope_theta = ...}`
/// into standard hardware-agnostic `scf.for` + `math.powf`/`math.cos`/`math.sin` (works on x86, RVV, CUDA!).
struct LowerRaggedNeoXRoPECustomOp : public OpConversionPattern<aether::CustomOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CustomOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getSymbol() != "aether.ragged_neox_rope" ||
        adaptor.getOperands().size() != 2 || op.getNumResults() != 1)
      return failure();
    Location loc = op.getLoc();
    Value xVal = adaptor.getOperands()[0];
    Value posVal = adaptor.getOperands()[1];
    auto xTy = dyn_cast<RankedTensorType>(xVal.getType());
    auto posTy = dyn_cast<RankedTensorType>(posVal.getType());
    if (!xTy || xTy.getRank() != 3 || !posTy || posTy.getRank() != 1)
      return failure();
    Type elemTy = xTy.getElementType();
    if (!elemTy.isF32())
      return failure();

    float ropeTheta = 10000.0f;
    if (auto params = op.getParameters()) {
      if (auto ta = dyn_cast_or_null<FloatAttr>(params.get("rope_theta")))
        ropeTheta = static_cast<float>(ta.getValueAsDouble());
    }

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value c2 = rewriter.create<arith::ConstantIndexOp>(loc, 2);
    Value numTokens = xTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(0)));
    Value nHeads = xTy.isDynamicDim(1)
                       ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 1))
                       : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(1)));
    Value headDim = xTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, xVal, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, xTy.getDimSize(2)));
    Value halfDim = rewriter.create<arith::DivSIOp>(loc, headDim, c2);

    auto outMemTy = MemRefType::get(xTy.getShape(), elemTy);
    SmallVector<Value> dynDims;
    if (xTy.isDynamicDim(0)) dynDims.push_back(numTokens);
    if (xTy.isDynamicDim(1)) dynDims.push_back(nHeads);
    if (xTy.isDynamicDim(2)) dynDims.push_back(headDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemTy, dynDims);

    Value thetaF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(ropeTheta));
    Value negTwoF = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-2.0f));
    Value hdI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), headDim);
    Value hdF = rewriter.create<arith::SIToFPOp>(loc, elemTy, hdI64);

    bool singleTok = !xTy.isDynamicDim(0) && xTy.getDimSize(0) == 1;
    bool singleHead = !xTy.isDynamicDim(1) && xTy.getDimSize(1) == 1;

    auto tLoop = rewriter.create<scf::ForOp>(loc, c0, numTokens, c1);
    if (!singleTok) {
      tLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
      tLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
    }
    {
      OpBuilder::InsertionGuard gT(rewriter);
      rewriter.setInsertionPointToStart(tLoop.getBody());
      Value t = tLoop.getInductionVar();
      Value posRaw = rewriter.create<tensor::ExtractOp>(loc, posVal, ValueRange{t});
      Value posF = rewriter.create<arith::SIToFPOp>(loc, elemTy, posRaw);

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nHeads, c1);
      if (singleTok && !singleHead) {
        hLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
        hLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
      }
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value h = hLoop.getInductionVar();

      auto dLoop = rewriter.create<scf::ForOp>(loc, c0, halfDim, c1);
      if (singleTok && singleHead) {
        dLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("ragged_neox_rope"));
        dLoop->setAttr("aether.rope_theta", rewriter.getF32FloatAttr(ropeTheta));
      }
      rewriter.setInsertionPointToStart(dLoop.getBody());
      Value i = dLoop.getInductionVar();
      Value iPlusHalf = rewriter.create<arith::AddIOp>(loc, i, halfDim);
      Value iI64 = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), i);
      Value iF = rewriter.create<arith::SIToFPOp>(loc, elemTy, iI64);
      Value exponent = rewriter.create<arith::DivFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, negTwoF, iF), hdF);
      Value invFreq = rewriter.create<math::PowFOp>(loc, thetaF, exponent);
      Value angle = rewriter.create<arith::MulFOp>(loc, posF, invFreq);
      Value cosV = rewriter.create<math::CosOp>(loc, angle);
      Value sinV = rewriter.create<math::SinOp>(loc, angle);
      Value x0 = rewriter.create<tensor::ExtractOp>(loc, xVal, ValueRange{t, h, i});
      Value x1 = rewriter.create<tensor::ExtractOp>(loc, xVal, ValueRange{t, h, iPlusHalf});
      Value y0 = rewriter.create<arith::SubFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, x0, cosV),
          rewriter.create<arith::MulFOp>(loc, x1, sinV));
      Value y1 = rewriter.create<arith::AddFOp>(
          loc, rewriter.create<arith::MulFOp>(loc, x1, cosV),
          rewriter.create<arith::MulFOp>(loc, x0, sinV));
      rewriter.create<memref::StoreOp>(loc, y0, outBuf, ValueRange{t, h, i});
      rewriter.create<memref::StoreOp>(loc, y1, outBuf, ValueRange{t, h, iPlusHalf});
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, /*restrict=*/true, /*writable=*/true);
    rewriter.replaceOp(op, outTensor);
    return success();
  }
};

struct LowerSoftmaxOp : public OpConversionPattern<aether::SoftmaxOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::SoftmaxOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;
    Type f32Ty = rewriter.getF32Type();
    Type elemTy = outTy.getElementType();

    SmallVector<int64_t> redShape;
    SmallVector<Value> redDynDims;
    SmallVector<AffineExpr> redExprs;
    SmallVector<utils::IteratorType> redIters;
    for (int64_t i = 0; i < rank; ++i) {
      if (i == axis) {
        redIters.push_back(utils::IteratorType::reduction);
      } else {
        redShape.push_back(inTy.getDimSize(i));
        if (inTy.isDynamicDim(i))
          redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, input, i));
        redExprs.push_back(rewriter.getAffineDimExpr(i));
        redIters.push_back(utils::IteratorType::parallel);
      }
    }
    auto redTy = RankedTensorType::get(redShape, f32Ty);
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());

    // 1. Max reduction
    Value negInf = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(-3.4028235e+38f));
    Value maxInit = rewriter.create<linalg::FillOp>(
        loc, negInf, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value maxVals = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input}, ValueRange{maxInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::MaximumFOp>(nloc, x, args[1])));
        }).getResult(0);

    // 2. Sum(exp(x - max))
    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    Value sumInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumVals = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input, maxVals}, ValueRange{sumInit},
        ArrayRef<AffineMap>{inMap, redMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value ex = nb.create<math::ExpOp>(nloc, nb.create<arith::SubFOp>(nloc, x, args[1]));
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[2], ex)));
        }).getResult(0);

    // 3. Normalize exp(x - max) / sum
    Value outEmpty = createEmptyLike(rewriter, loc, outTy, input);
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);
    auto out = rewriter.create<linalg::GenericOp>(
        loc, outTy, ValueRange{input, maxVals, sumVals}, ValueRange{outEmpty},
        ArrayRef<AffineMap>{inMap, redMap, redMap, inMap}, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value ex = nb.create<math::ExpOp>(nloc, nb.create<arith::SubFOp>(nloc, x, args[1]));
          Value prob = nb.create<arith::DivFOp>(nloc, ex, args[2]);
          if (elemTy != f32Ty) prob = nb.create<arith::TruncFOp>(nloc, elemTy, prob);
          nb.create<linalg::YieldOp>(nloc, prob);
        });
    out->setAttr("aether.semantic_op", rewriter.getStringAttr("softmax"));
    out->setAttr("aether.softmax_axis", rewriter.getI64IntegerAttr(axis));
    rewriter.replaceOp(op, out.getResults());
    return success();
  }
};

struct LowerLayerNormOp : public OpConversionPattern<aether::LayerNormOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::LayerNormOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = inTy.getRank();
    if (rank < 2)
      return rewriter.notifyMatchFailure(op, "layer_norm lowering expects rank >= 2");

    Type f32Ty = rewriter.getF32Type();
    Type elemTy = outTy.getElementType();
    SmallVector<int64_t> redShape(inTy.getShape().drop_back());
    auto redTy = RankedTensorType::get(redShape, f32Ty);
    SmallVector<Value> redDynDims;
    for (int64_t i = 0; i < rank - 1; ++i)
      if (inTy.isDynamicDim(i))
        redDynDims.push_back(rewriter.create<tensor::DimOp>(loc, input, i));

    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f));
    SmallVector<AffineExpr> redExprs;
    for (int64_t i = 0; i < rank - 1; ++i) redExprs.push_back(rewriter.getAffineDimExpr(i));
    auto inMap = rewriter.getMultiDimIdentityMap(rank);
    auto redMap = AffineMap::get(rank, 0, redExprs, rewriter.getContext());
    auto wMap = AffineMap::get(rank, 0, {rewriter.getAffineDimExpr(rank - 1)}, rewriter.getContext());
    SmallVector<utils::IteratorType> redIters(rank - 1, utils::IteratorType::parallel);
    redIters.push_back(utils::IteratorType::reduction);

    Value dIdx = rewriter.create<tensor::DimOp>(loc, input, rank - 1);
    Value dF32 = rewriter.create<arith::SIToFPOp>(
        loc, f32Ty, rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), dIdx));

    // 1. Mean
    Value sumInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumX = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input}, ValueRange{sumInit},
        ArrayRef<AffineMap>{inMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[1], x)));
        }).getResult(0);

    // 2. Variance sum((x - mean)^2)
    Value varInit = rewriter.create<linalg::FillOp>(
        loc, zero, rewriter.create<tensor::EmptyOp>(loc, redTy, redDynDims).getResult()).getResult(0);
    Value sumVar = rewriter.create<linalg::GenericOp>(
        loc, redTy, ValueRange{input, sumX}, ValueRange{varInit},
        ArrayRef<AffineMap>{inMap, redMap, redMap}, redIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          Value mean = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value diff = nb.create<arith::SubFOp>(nloc, x, mean);
          nb.create<linalg::YieldOp>(nloc, Value(nb.create<arith::AddFOp>(nloc, args[2], nb.create<arith::MulFOp>(nloc, diff, diff))));
        }).getResult(0);

    // 3. Normalize * weight (+ bias)
    Value epsF32 = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(op.getEps().convertToFloat()));
    Value outEmpty = createEmptyLike(rewriter, loc, outTy, input);
    SmallVector<utils::IteratorType> parIters(rank, utils::IteratorType::parallel);
    SmallVector<Value> ins = {input, sumX, sumVar, adaptor.getWeight()};
    SmallVector<AffineMap> maps = {inMap, redMap, redMap, wMap};
    bool hasBias = static_cast<bool>(adaptor.getBias());
    if (hasBias) {
      ins.push_back(adaptor.getBias());
      maps.push_back(wMap);
    }
    maps.push_back(inMap);

    auto out = rewriter.create<linalg::GenericOp>(
        loc, outTy, ins, ValueRange{outEmpty}, maps, parIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value x = args[0];
          Value w = args[3];
          if (x.getType() != f32Ty) x = nb.create<arith::ExtFOp>(nloc, f32Ty, x);
          if (w.getType() != f32Ty) w = nb.create<arith::ExtFOp>(nloc, f32Ty, w);
          Value mean = nb.create<arith::DivFOp>(nloc, args[1], dF32);
          Value var = nb.create<arith::DivFOp>(nloc, args[2], dF32);
          Value invStd = nb.create<math::RsqrtOp>(nloc, nb.create<arith::AddFOp>(nloc, var, epsF32));
          Value res = nb.create<arith::MulFOp>(nloc, nb.create<arith::MulFOp>(nloc, nb.create<arith::SubFOp>(nloc, x, mean), invStd), w);
          if (hasBias) {
            Value b = args[4];
            if (b.getType() != f32Ty) b = nb.create<arith::ExtFOp>(nloc, f32Ty, b);
            res = nb.create<arith::AddFOp>(nloc, res, b);
          }
          if (elemTy != f32Ty) res = nb.create<arith::TruncFOp>(nloc, elemTy, res);
          nb.create<linalg::YieldOp>(nloc, res);
        });
    rewriter.replaceOp(op, out.getResults());
    return success();
  }
};

struct LowerReshapeOp : public OpConversionPattern<aether::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ReshapeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    auto inTy = cast<RankedTensorType>(input.getType());
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (inTy == outTy) {
      rewriter.replaceOp(op, input);
      return success();
    }

    // Build shape tensor for tensor.reshape (supports at most 1 dynamic dim inferred from total numel)
    Value totalElems = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    for (int64_t i = 0; i < inTy.getRank(); ++i) {
      Value d = inTy.isDynamicDim(i)
                    ? Value(rewriter.create<tensor::DimOp>(loc, input, i))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, inTy.getDimSize(i)));
      totalElems = rewriter.create<arith::MulIOp>(loc, totalElems, d);
    }
    int64_t dynIdx = -1;
    Value knownProd = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    SmallVector<Value> shapeVals(outTy.getRank());
    for (int64_t i = 0; i < outTy.getRank(); ++i) {
      if (outTy.isDynamicDim(i)) {
        if (dynIdx != -1)
          return rewriter.notifyMatchFailure(op, "reshape lowering supports at most one dynamic dim");
        dynIdx = i;
      } else {
        Value c = rewriter.create<arith::ConstantIndexOp>(loc, outTy.getDimSize(i));
        shapeVals[i] = c;
        knownProd = rewriter.create<arith::MulIOp>(loc, knownProd, c);
      }
    }
    if (dynIdx != -1)
      shapeVals[dynIdx] = rewriter.create<arith::DivUIOp>(loc, totalElems, knownProd);

    SmallVector<Value> shapeI64;
    for (Value v : shapeVals)
      shapeI64.push_back(rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), v));
    Value shapeTensor = rewriter.create<tensor::FromElementsOp>(loc, shapeI64);
    auto reshaped = rewriter.create<tensor::ReshapeOp>(loc, outTy, input, shapeTensor);
    rewriter.replaceOp(op, reshaped.getResult());
    return success();
  }
};

struct LowerConcatOp : public OpConversionPattern<aether::ConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ConcatOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto ins = adaptor.getInputs();
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    int64_t rank = outTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;

    SmallVector<Value> dynDims;
    for (int64_t i = 0; i < rank; ++i) {
      if (!outTy.isDynamicDim(i)) continue;
      if (i == axis) {
        Value sumD = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        for (Value v : ins)
          sumD = rewriter.create<arith::AddIOp>(loc, sumD, rewriter.create<tensor::DimOp>(loc, v, axis));
        dynDims.push_back(sumD);
      } else {
        dynDims.push_back(rewriter.create<tensor::DimOp>(loc, ins.front(), i));
      }
    }
    Value acc = rewriter.create<tensor::EmptyOp>(loc, outTy, dynDims);
    Value curOff = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    for (Value v : ins) {
      auto vTy = cast<RankedTensorType>(v.getType());
      SmallVector<OpFoldResult> offsets, sizes, strides;
      Value stepSz = vTy.isDynamicDim(axis)
                         ? Value(rewriter.create<tensor::DimOp>(loc, v, axis))
                         : Value(rewriter.create<arith::ConstantIndexOp>(loc, vTy.getDimSize(axis)));
      for (int64_t i = 0; i < rank; ++i) {
        strides.push_back(rewriter.getIndexAttr(1));
        if (i == axis) {
          offsets.push_back(curOff);
          sizes.push_back(vTy.isDynamicDim(i) ? OpFoldResult(stepSz) : OpFoldResult(rewriter.getIndexAttr(vTy.getDimSize(i))));
        } else {
          offsets.push_back(rewriter.getIndexAttr(0));
          sizes.push_back(vTy.isDynamicDim(i)
                              ? OpFoldResult(rewriter.create<tensor::DimOp>(loc, v, i).getResult())
                              : OpFoldResult(rewriter.getIndexAttr(vTy.getDimSize(i))));
        }
      }
      acc = rewriter.create<tensor::InsertSliceOp>(loc, v, acc, offsets, sizes, strides);
      curOff = rewriter.create<arith::AddIOp>(loc, curOff, stepSz);
    }
    rewriter.replaceOp(op, acc);
    return success();
  }
};

struct LowerTransposeOp : public OpConversionPattern<aether::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::TransposeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    auto perm = op.getPerm();
    Value empty = createEmptyLike(rewriter, op.getLoc(), outTy, adaptor.getInput(), perm);
    auto tr = rewriter.create<linalg::TransposeOp>(
        op.getLoc(), adaptor.getInput(), empty, perm);
    rewriter.replaceOp(op, tr.getResult());
    return success();
  }
};


static Value extractScalarI1Predicate(OpBuilder &b, Location loc, Value predTensor) {
  auto predTy = cast<RankedTensorType>(predTensor.getType());
  SmallVector<Value> indices;
  for (int64_t i = 0; i < predTy.getRank(); ++i)
    indices.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
  Value elem = b.create<tensor::ExtractOp>(loc, predTensor, indices);
  Type elemTy = predTy.getElementType();
  if (elemTy.isInteger(1))
    return elem;
  if (isa<FloatType>(elemTy)) {
    Value zero = b.create<arith::ConstantOp>(loc, b.getFloatAttr(elemTy, 0.0));
    return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, elem, zero);
  }
  Value zero = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(elemTy, 0));
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, elem, zero);
}

struct LowerCondOp : public OpConversionPattern<aether::CondOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::CondOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> resTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTypes)))
      return failure();

    Value condI1 = extractScalarI1Predicate(rewriter, loc, adaptor.getPred());
    auto ifOp = rewriter.create<scf::IfOp>(loc, resTypes, condI1, /*withElseRegion=*/true);

    // Replace default empty blocks created by scf::IfOp::build with Aether regions
    rewriter.eraseBlock(&ifOp.getThenRegion().front());
    rewriter.eraseBlock(&ifOp.getElseRegion().front());
    rewriter.inlineRegionBefore(op.getThenRegion(), ifOp.getThenRegion(), ifOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), ifOp.getElseRegion(), ifOp.getElseRegion().end());

    if (failed(rewriter.convertRegionTypes(&ifOp.getThenRegion(), *getTypeConverter())) ||
        failed(rewriter.convertRegionTypes(&ifOp.getElseRegion(), *getTypeConverter())))
      return failure();

    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }
};

struct LowerWhileOp : public OpConversionPattern<aether::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::WhileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> resTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTypes)))
      return failure();

    auto whileOp = rewriter.create<scf::WhileOp>(loc, resTypes, adaptor.getInits());
    rewriter.inlineRegionBefore(op.getCondRegion(), whileOp.getBefore(), whileOp.getBefore().end());
    rewriter.inlineRegionBefore(op.getBodyRegion(), whileOp.getAfter(), whileOp.getAfter().end());

    TypeConverter::SignatureConversion beforeConv(op.getInits().size());
    TypeConverter::SignatureConversion afterConv(op.getInits().size());
    for (size_t i = 0; i < resTypes.size(); ++i) {
      beforeConv.addInputs(i, resTypes[i]);
      afterConv.addInputs(i, resTypes[i]);
    }
    if (failed(rewriter.convertRegionTypes(&whileOp.getBefore(), *getTypeConverter(), &beforeConv)) ||
        failed(rewriter.convertRegionTypes(&whileOp.getAfter(), *getTypeConverter(), &afterConv)))
      return failure();

    rewriter.replaceOp(op, whileOp.getResults());
    return success();
  }
};

struct LowerYieldOp : public OpConversionPattern<aether::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::YieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Operation *parent = op->getParentOp();
    if (isa<scf::IfOp>(parent)) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
      return success();
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
      if (op->getParentRegion() == &whileOp.getBefore()) {
        if (adaptor.getOperands().empty())
          return failure();
        Value condI1 = extractScalarI1Predicate(rewriter, op.getLoc(), adaptor.getOperands()[0]);
        rewriter.replaceOpWithNewOp<scf::ConditionOp>(op, condI1, op->getBlock()->getArguments());
        return success();
      }
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
      return success();
    }
    return failure();
  }
};


struct LowerChainCreateOp : public OpConversionPattern<aether::ChainCreateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::ChainCreateOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value tok = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 0, 1);
    rewriter.replaceOp(op, tok);
    return success();
  }
};

/// 原地降级 `aether.buffer.slice_store` -> 递归 `scf.for` + `memref.store`
struct LowerBufferSliceStoreOp : public OpConversionPattern<aether::BufferSliceStoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::BufferSliceStoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value buf = adaptor.getBuffer();
    Value val = adaptor.getValue();
    auto valTy = cast<RankedTensorType>(val.getType());
    int64_t rank = valTy.getRank();
    int64_t axis = op.getAxis();
    if (axis < 0) axis += rank;

    // 读取 0-D 起始位置标量 -> index
    Value startScalar = rewriter.create<tensor::ExtractOp>(loc, adaptor.getStartPos(), ValueRange{});
    Value startIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), startScalar);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    SmallVector<Value> ubs;
    for (int64_t i = 0; i < rank; ++i) {
      if (valTy.isDynamicDim(i))
        ubs.push_back(rewriter.create<tensor::DimOp>(loc, val, i));
      else
        ubs.push_back(rewriter.create<arith::ConstantIndexOp>(loc, valTy.getDimSize(i)));
    }

    SmallVector<Value> ivs;
    std::function<void(int64_t)> emitLoops = [&](int64_t dim) {
      if (dim == rank) {
        Value elem = rewriter.create<tensor::ExtractOp>(loc, val, ivs);
        SmallVector<Value> dstIdx = ivs;
        dstIdx[axis] = rewriter.create<arith::AddIOp>(loc, ivs[axis], startIdx);
        rewriter.create<memref::StoreOp>(loc, elem, buf, dstIdx);
        return;
      }
      auto loop = rewriter.create<scf::ForOp>(loc, c0, ubs[dim], c1);
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(loop.getBody());
      ivs.push_back(loop.getInductionVar());
      emitLoops(dim + 1);
      ivs.pop_back();
    };
    emitLoops(0);

    rewriter.replaceOp(op, adaptor.getInChain());
    return success();
  }
};

/// 原地降级 `aether.paged_kv_write` -> `scf.for + scf.if(slot >= 0) + memref.store`
/// 零临时分配，直接将 ragged `[num_tokens, n_kv, hd]` 分散写入物理分页 KV 池 `[num_blocks, block_size, n_kv, hd]`。
struct LowerPagedKVWriteOp : public OpConversionPattern<aether::PagedKVWriteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::PagedKVWriteOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value key = adaptor.getKey();
    Value val = adaptor.getValue();
    Value kCache = adaptor.getKCache();
    Value vCache = adaptor.getVCache();
    Value slotMapping = adaptor.getSlotMapping();

    auto keyTy = cast<RankedTensorType>(key.getType());
    auto cacheTy = cast<MemRefType>(kCache.getType());

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numTokens = keyTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, key, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(0)));
    Value nKv = keyTy.isDynamicDim(1)
                    ? Value(rewriter.create<tensor::DimOp>(loc, key, 1))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(1)));
    Value headDim = keyTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, key, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, keyTy.getDimSize(2)));
    Value blockSize = cacheTy.isDynamicDim(1)
                          ? Value(rewriter.create<memref::DimOp>(loc, kCache, 1))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(1)));

    auto tokLoop = rewriter.create<scf::ForOp>(loc, c0, numTokens, c1);
    bool singleTok = !keyTy.isDynamicDim(0) && keyTy.getDimSize(0) == 1;
    if (!singleTok)
      tokLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));
    {
      OpBuilder::InsertionGuard g1(rewriter);
      rewriter.setInsertionPointToStart(tokLoop.getBody());
      Value t = tokLoop.getInductionVar();
      Value slotRaw = rewriter.create<tensor::ExtractOp>(loc, slotMapping, ValueRange{t});
      Value slot = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), slotRaw);
      Value valid = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, slot, c0);
      auto ifValid = rewriter.create<scf::IfOp>(loc, valid, /*withElseRegion=*/false);
      if (singleTok)
        ifValid->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_kv_write"));
      rewriter.setInsertionPointToStart(&ifValid.getThenRegion().front());
      Value blkId = rewriter.create<arith::DivSIOp>(loc, slot, blockSize);
      Value blkOff = rewriter.create<arith::RemSIOp>(loc, slot, blockSize);

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nKv, c1);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value h = hLoop.getInductionVar();

      auto dLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
      rewriter.setInsertionPointToStart(dLoop.getBody());
      Value d = dLoop.getInductionVar();

      Value kElem = rewriter.create<tensor::ExtractOp>(loc, key, ValueRange{t, h, d});
      Value vElem = rewriter.create<tensor::ExtractOp>(loc, val, ValueRange{t, h, d});
      rewriter.create<memref::StoreOp>(loc, kElem, kCache, ValueRange{blkId, blkOff, h, d});
      rewriter.create<memref::StoreOp>(loc, vElem, vCache, ValueRange{blkId, blkOff, h, d});
    }

    rewriter.replaceOp(op, adaptor.getInChain());
    return success();
  }
};

/// 降级 `aether.paged_attention` -> 零 scores 临时分配的两趟数值稳定 Softmax + GQA PagedAttention！
/// 最内层 `d = 0..head_dim` 连续步长 1 访存，LLVM-19 自动向量化为 RVV 1.0 `vfmacc.vf` / `vle32.v` / `vse32.v`！
struct LowerPagedAttentionOp : public OpConversionPattern<aether::PagedAttentionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::PagedAttentionOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value query = adaptor.getQuery();
    Value kCache = adaptor.getKCache();
    Value vCache = adaptor.getVCache();
    Value blockTables = adaptor.getBlockTables();
    Value contextLens = adaptor.getContextLens();
    Value cuSeqlensQ = adaptor.getCuSeqlensQ();

    auto qTy = cast<RankedTensorType>(query.getType());
    auto cacheTy = cast<MemRefType>(kCache.getType());
    auto ctxTy = cast<RankedTensorType>(contextLens.getType());
    Type elemTy = qTy.getElementType();
    auto outMemRefTy = MemRefType::get(qTy.getShape(), elemTy);

    Value c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value numTokens = qTy.isDynamicDim(0)
                          ? Value(rewriter.create<tensor::DimOp>(loc, query, 0))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(0)));
    Value nHeads = qTy.isDynamicDim(1)
                       ? Value(rewriter.create<tensor::DimOp>(loc, query, 1))
                       : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(1)));
    Value headDim = qTy.isDynamicDim(2)
                        ? Value(rewriter.create<tensor::DimOp>(loc, query, 2))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, qTy.getDimSize(2)));
    Value blockSize = cacheTy.isDynamicDim(1)
                          ? Value(rewriter.create<memref::DimOp>(loc, kCache, 1))
                          : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(1)));
    Value nKv = cacheTy.isDynamicDim(2)
                    ? Value(rewriter.create<memref::DimOp>(loc, kCache, 2))
                    : Value(rewriter.create<arith::ConstantIndexOp>(loc, cacheTy.getDimSize(2)));
    Value numSeqs = ctxTy.isDynamicDim(0)
                        ? Value(rewriter.create<tensor::DimOp>(loc, contextLens, 0))
                        : Value(rewriter.create<arith::ConstantIndexOp>(loc, ctxTy.getDimSize(0)));
    Value gqaGroup = rewriter.create<arith::DivSIOp>(loc, nHeads, nKv);

    SmallVector<Value> outDynDims;
    if (qTy.isDynamicDim(0)) outDynDims.push_back(numTokens);
    if (qTy.isDynamicDim(1)) outDynDims.push_back(nHeads);
    if (qTy.isDynamicDim(2)) outDynDims.push_back(headDim);
    Value outBuf = rewriter.create<memref::AllocOp>(loc, outMemRefTy, outDynDims);

    Value scaleVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, op.getScale().convertToDouble()));
    Value zeroF = rewriter.create<arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, 0.0));
    Value oneF = rewriter.create<arith::ConstantOp>(loc, rewriter.getFloatAttr(elemTy, 1.0));
    Value negInfF = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, -1.0e30));
    bool isCausal = op.getCausal();

    auto seqLoop = rewriter.create<scf::ForOp>(loc, c0, numSeqs, c1);
    bool singleSeq = !ctxTy.isDynamicDim(0) && ctxTy.getDimSize(0) == 1;
    if (!singleSeq) {
      seqLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_attention"));
      seqLoop->setAttr("aether.paged_scale",
                       rewriter.getF32FloatAttr(static_cast<float>(op.getScale().convertToDouble())));
      seqLoop->setAttr("aether.paged_causal", rewriter.getBoolAttr(isCausal));
    }
    {
      OpBuilder::InsertionGuard gSeq(rewriter);
      rewriter.setInsertionPointToStart(seqLoop.getBody());
      Value sIdx = seqLoop.getInductionVar();
      Value sNext = rewriter.create<arith::AddIOp>(loc, sIdx, c1);

      Value qStartRaw = rewriter.create<tensor::ExtractOp>(loc, cuSeqlensQ, ValueRange{sIdx});
      Value qEndRaw = rewriter.create<tensor::ExtractOp>(loc, cuSeqlensQ, ValueRange{sNext});
      Value qStart = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), qStartRaw);
      Value qEnd = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), qEndRaw);
      Value qLen = rewriter.create<arith::SubIOp>(loc, qEnd, qStart);

      Value ctxLenRaw = rewriter.create<tensor::ExtractOp>(loc, contextLens, ValueRange{sIdx});
      Value ctxLen = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), ctxLenRaw);

      auto qiLoop = rewriter.create<scf::ForOp>(loc, c0, qLen, c1);
      if (singleSeq) {
        qiLoop->setAttr("aether.semantic_op", rewriter.getStringAttr("paged_attention"));
        qiLoop->setAttr("aether.paged_scale",
                        rewriter.getF32FloatAttr(static_cast<float>(op.getScale().convertToDouble())));
        qiLoop->setAttr("aether.paged_causal", rewriter.getBoolAttr(isCausal));
      }
      rewriter.setInsertionPointToStart(qiLoop.getBody());
      Value qi = qiLoop.getInductionVar();
      Value tokPos = rewriter.create<arith::AddIOp>(loc, qStart, qi);

      Value maxK = ctxLen;
      if (isCausal) {
        Value baseCtx = rewriter.create<arith::SubIOp>(loc, ctxLen, qLen);
        Value causalBound = rewriter.create<arith::AddIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, baseCtx, qi), c1);
        maxK = causalBound;
      }

      auto hLoop = rewriter.create<scf::ForOp>(loc, c0, nHeads, c1);
      rewriter.setInsertionPointToStart(hLoop.getBody());
      Value hIdx = hLoop.getInductionVar();
      Value kvH = rewriter.create<arith::DivSIOp>(loc, hIdx, gqaGroup);

      // 初始化输出槽 outBuf[tokPos, hIdx, 0..headDim] = 0.0
      {
        auto zLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
        OpBuilder::InsertionGuard gZ(rewriter);
        rewriter.setInsertionPointToStart(zLoop.getBody());
        rewriter.create<memref::StoreOp>(loc, zeroF, outBuf, ValueRange{tokPos, hIdx, zLoop.getInductionVar()});
      }

      // Pass 1: 标量扫描计算 maxScore（零 scratch buffer 分配！）
      auto maxLoop = rewriter.create<scf::ForOp>(loc, c0, maxK, c1, ValueRange{negInfF});
      {
        OpBuilder::InsertionGuard gM(rewriter);
        rewriter.setInsertionPointToStart(maxLoop.getBody());
        Value ki = maxLoop.getInductionVar();
        Value curMax = maxLoop.getRegionIterArg(0);

        Value logicalBlk = rewriter.create<arith::DivSIOp>(loc, ki, blockSize);
        Value blkOff = rewriter.create<arith::RemSIOp>(loc, ki, blockSize);
        Value physBlkRaw = rewriter.create<tensor::ExtractOp>(loc, blockTables, ValueRange{sIdx, logicalBlk});
        Value physBlk = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), physBlkRaw);

        auto dotLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1, ValueRange{zeroF});
        {
          OpBuilder::InsertionGuard gD(rewriter);
          rewriter.setInsertionPointToStart(dotLoop.getBody());
          Value d = dotLoop.getInductionVar();
          Value qv = rewriter.create<tensor::ExtractOp>(loc, query, ValueRange{tokPos, hIdx, d});
          Value kv = rewriter.create<memref::LoadOp>(loc, kCache, ValueRange{physBlk, blkOff, kvH, d});
          Value prod = rewriter.create<arith::MulFOp>(loc, qv, kv);
          Value acc = rewriter.create<arith::AddFOp>(loc, dotLoop.getRegionIterArg(0), prod);
          rewriter.create<scf::YieldOp>(loc, acc);
        }
        Value score = rewriter.create<arith::MulFOp>(loc, dotLoop.getResult(0), scaleVal);
        Value nextMax = rewriter.create<arith::MaximumFOp>(loc, curMax, score);
        rewriter.create<scf::YieldOp>(loc, nextMax);
      }
      Value maxScore = maxLoop.getResult(0);

      // Pass 2: 融合 exp(score - max) 累加分母 sumExp 与加权 V 向量 FMA
      auto accLoop = rewriter.create<scf::ForOp>(loc, c0, maxK, c1, ValueRange{zeroF});
      {
        OpBuilder::InsertionGuard gA(rewriter);
        rewriter.setInsertionPointToStart(accLoop.getBody());
        Value ki = accLoop.getInductionVar();
        Value curSum = accLoop.getRegionIterArg(0);

        Value logicalBlk = rewriter.create<arith::DivSIOp>(loc, ki, blockSize);
        Value blkOff = rewriter.create<arith::RemSIOp>(loc, ki, blockSize);
        Value physBlkRaw = rewriter.create<tensor::ExtractOp>(loc, blockTables, ValueRange{sIdx, logicalBlk});
        Value physBlk = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), physBlkRaw);

        auto dotLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1, ValueRange{zeroF});
        {
          OpBuilder::InsertionGuard gD(rewriter);
          rewriter.setInsertionPointToStart(dotLoop.getBody());
          Value d = dotLoop.getInductionVar();
          Value qv = rewriter.create<tensor::ExtractOp>(loc, query, ValueRange{tokPos, hIdx, d});
          Value kv = rewriter.create<memref::LoadOp>(loc, kCache, ValueRange{physBlk, blkOff, kvH, d});
          Value prod = rewriter.create<arith::MulFOp>(loc, qv, kv);
          Value acc = rewriter.create<arith::AddFOp>(loc, dotLoop.getRegionIterArg(0), prod);
          rewriter.create<scf::YieldOp>(loc, acc);
        }
        Value score = rewriter.create<arith::MulFOp>(loc, dotLoop.getResult(0), scaleVal);
        Value shifted = rewriter.create<arith::SubFOp>(loc, score, maxScore);
        Value weight = rewriter.create<math::ExpOp>(loc, shifted);
        Value nextSum = rewriter.create<arith::AddFOp>(loc, curSum, weight);

        auto vLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
        {
          OpBuilder::InsertionGuard gV(rewriter);
          rewriter.setInsertionPointToStart(vLoop.getBody());
          Value d = vLoop.getInductionVar();
          Value vv = rewriter.create<memref::LoadOp>(loc, vCache, ValueRange{physBlk, blkOff, kvH, d});
          Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{tokPos, hIdx, d});
          Value updO = rewriter.create<arith::AddFOp>(loc, oldO, rewriter.create<arith::MulFOp>(loc, weight, vv));
          rewriter.create<memref::StoreOp>(loc, updO, outBuf, ValueRange{tokPos, hIdx, d});
        }
        rewriter.create<scf::YieldOp>(loc, nextSum);
      }

      // 归一化：outBuf[tokPos, hIdx, d] *= (1.0 / sumExp)
      Value invSum = rewriter.create<arith::DivFOp>(loc, oneF, accLoop.getResult(0));
      auto normLoop = rewriter.create<scf::ForOp>(loc, c0, headDim, c1);
      {
        OpBuilder::InsertionGuard gN(rewriter);
        rewriter.setInsertionPointToStart(normLoop.getBody());
        Value d = normLoop.getInductionVar();
        Value oldO = rewriter.create<memref::LoadOp>(loc, outBuf, ValueRange{tokPos, hIdx, d});
        Value finO = rewriter.create<arith::MulFOp>(loc, oldO, invSum);
        rewriter.create<memref::StoreOp>(loc, finO, outBuf, ValueRange{tokPos, hIdx, d});
      }
    }

    Value outTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, outBuf, rewriter.getUnitAttr(), rewriter.getUnitAttr());
    rewriter.replaceOp(op, ValueRange{outTensor, adaptor.getInChain()});
    return success();
  }
};

struct ConvertAetherToLinalgPass
    : public aether::midend::impl::ConvertAetherToLinalgBase<ConvertAetherToLinalgPass> {
  using Base::Base;
  void runOnOperation() override {
    hoistExternalWeightsToGraphArgs(getOperation());

    MLIRContext *ctx = &getContext();
    TypeConverter converter;
    converter.addConversion([](Type t) { return t; });
    converter.addConversion([](aether::TensorType t) -> Type {
      return convertAetherTensorType(t);
    });
    converter.addConversion([](aether::BufferType t) -> Type {
      return convertAetherBufferType(t);
    });
    converter.addConversion([](aether::ChainType t) -> Type {
      return IntegerType::get(t.getContext(), 1);
    });

    ConversionTarget target(*ctx);
    target.addLegalDialect<arith::ArithDialect, bufferization::BufferizationDialect,
                           func::FuncDialect, linalg::LinalgDialect,
                           math::MathDialect, memref::MemRefDialect,
                           scf::SCFDialect, tensor::TensorDialect>();
    target.addIllegalDialect<aether::AetherDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<LowerGraphOp, LowerOutputOp, LowerAssumeOp,
                 LowerChainCreateOp, LowerBufferSliceStoreOp,
                 LowerPagedKVWriteOp, LowerPagedAttentionOp,
                 LowerCondOp, LowerWhileOp, LowerYieldOp,
                 LowerBinaryElemOp<aether::AddOp, arith::AddFOp, arith::AddIOp>,
                 LowerBinaryElemOp<aether::SubOp, arith::SubFOp, arith::SubIOp>,
                 LowerBinaryElemOp<aether::MulOp, arith::MulFOp, arith::MulIOp>,
                 LowerBinaryElemOp<aether::DivOp, arith::DivFOp, arith::DivSIOp>,
                 LowerScaleOp, LowerReluOp, LowerSiluOp, LowerCastOp,
                 LowerBroadcastToOp, LowerSliceOp, LowerRMSNormOp,
                 LowerMatmulOp, LowerGroupedMatmulOp,
                 LowerQuantDequantizeOp, LowerTransposeOp,
                 LowerAllReduceOp, LowerAllGatherOp, LowerAllToAllOp, LowerSoftplusCustomOp, LowerRaggedNeoXRoPECustomOp, LowerEmbeddingOp, LowerSoftmaxOp, LowerLayerNormOp,
                 LowerReshapeOp, LowerConcatOp>(converter, ctx);
    for (StringRef uOp : {"aether.neg", "aether.exp", "aether.sqrt", "aether.tanh", "aether.sigmoid", "aether.gelu"})
      patterns.add<LowerUnaryMathOp>(converter, ctx, uOp);

    if (fuseDequantMatmul)
      patterns.add<LowerFusedDequantMatmulOp>(converter, ctx);

    FlashAttentionTelemetry flashTel;
    if (flashAttention)
      patterns.add<LowerFlashAttentionOp>(converter, ctx, flashBr, flashBc, &flashTel);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // 清理融合后变为 dead 的独立反量化 / Naive Attention Score 链（零中间巨型缓冲物化！）
    if (fuseDequantMatmul || flashAttention) {
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<Operation *> deadOps;
        getOperation().walk([&](Operation *op) {
          if (op->use_empty() &&
              isa<linalg::GenericOp, linalg::FillOp, linalg::MatmulOp, linalg::BatchMatmulOp,
                  tensor::EmptyOp>(op))
            deadOps.push_back(op);
        });
        for (Operation *d : deadOps) {
          d->erase();
          changed = true;
        }
      }
    }

    if (flashAttention) {
      Builder b(ctx);
      getOperation().walk([&](func::FuncOp fn) {
        int64_t cnt = flashTel.opCounts.lookup(fn.getOperation());
        int64_t saved = flashTel.savedScoreBytes.lookup(fn.getOperation());
        // LowerGraphOp 替换原 aether.graph 为 func.func；若按原 GraphOp 统计则回退聚合模块总和
        if (cnt == 0 && !flashTel.opCounts.empty()) {
          for (auto &kv : flashTel.opCounts) cnt += kv.second;
          for (auto &kv : flashTel.savedScoreBytes) saved += kv.second;
        }
        if (cnt > 0) {
          fn->setAttr("aether.flash_attention_ops", b.getI64IntegerAttr(cnt));
          fn->setAttr("aether.flash_attention_tile_br", b.getI64IntegerAttr(flashBr));
          fn->setAttr("aether.flash_attention_tile_bc", b.getI64IntegerAttr(flashBc));
          fn->setAttr("aether.flash_attention_saved_score_bytes", b.getI64IntegerAttr(saved));
        }
      });
    }
  }
};

} // namespace

namespace aether {
namespace midend {

void registerMidendPasses() {
  registerAetherMidendPasses();
}

} // namespace midend
} // namespace aether
