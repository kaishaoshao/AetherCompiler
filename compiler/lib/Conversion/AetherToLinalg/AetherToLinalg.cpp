//===----------------------------------------------------------------------===//
// Reference Midend Lowering Template: Layer 1 `aether` -> MLIR `func + linalg`
//
// 文件隔离原则（Strict Layer Isolation）：
//   - 本目录只消费 Layer 1 `aether` 稳定契约，严禁被 L0-L3 前端库反向依赖；
//   - 未来 NPU 中后端团队可直接复制本目录为 `Conversion/AetherToMyNPU/` 快速对接。
//===----------------------------------------------------------------------===//

#include "aether/Conversion/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace aether {
namespace conversion {
#define GEN_PASS_DEF_CONVERTAETHERTOLINALG
#define GEN_PASS_REGISTRATION
#include "aether/Conversion/Passes.h.inc"
} // namespace conversion
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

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
  return RankedTensorType::get(shape, ty.getElementType());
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

template <typename AetherOp, typename ArithOp>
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

    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), outTy, ValueRange{adaptor.getLhs(), adaptor.getRhs()}, ValueRange{init},
        maps, iters,
        [&](OpBuilder &nb, Location loc, ValueRange args) {
          Value res = nb.create<ArithOp>(loc, args[0], args[1]);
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

struct LowerMatmul2DOp : public OpConversionPattern<aether::MatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(aether::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto outTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (outTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "reference lowering handles 2D matmul");

    SmallVector<Value> dynDims;
    if (outTy.isDynamicDim(0))
      dynDims.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getLhs(), 0));
    if (outTy.isDynamicDim(1))
      dynDims.push_back(rewriter.create<tensor::DimOp>(op.getLoc(), adaptor.getRhs(), 1));

    Value empty = rewriter.create<tensor::EmptyOp>(op.getLoc(), outTy, dynDims);
    Value zero = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getFloatAttr(outTy.getElementType(), 0.0));
    Value filled = rewriter.create<linalg::FillOp>(op.getLoc(), zero, empty).getResult(0);
    auto mm = rewriter.create<linalg::MatmulOp>(
        op.getLoc(), TypeRange{outTy}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{filled});
    rewriter.replaceOp(op, mm.getResults());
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

struct ConvertAetherToLinalgPass
    : public aether::conversion::impl::ConvertAetherToLinalgBase<ConvertAetherToLinalgPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    TypeConverter converter;
    converter.addConversion([](Type t) { return t; });
    converter.addConversion([](aether::TensorType t) -> Type {
      return convertAetherTensorType(t);
    });

    ConversionTarget target(*ctx);
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect,
                           linalg::LinalgDialect, math::MathDialect,
                           tensor::TensorDialect>();
    target.addIllegalDialect<aether::AetherDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<LowerGraphOp, LowerOutputOp,
                 LowerBinaryElemOp<aether::AddOp, arith::AddFOp>,
                 LowerBinaryElemOp<aether::SubOp, arith::SubFOp>,
                 LowerBinaryElemOp<aether::MulOp, arith::MulFOp>,
                 LowerBinaryElemOp<aether::DivOp, arith::DivFOp>,
                 LowerScaleOp, LowerReluOp, LowerSiluOp,
                 LowerMatmul2DOp, LowerTransposeOp>(converter, ctx);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace aether {
namespace conversion {

void registerConversionPasses() {
  registerAetherConversionPasses();
}

} // namespace conversion
} // namespace aether
