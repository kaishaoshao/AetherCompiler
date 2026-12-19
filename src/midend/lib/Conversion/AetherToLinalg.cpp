//===----------------------------------------------------------------------===//
// Reference Midend Lowering Driver: Layer 1 `aether` -> MLIR `func + linalg + scf`
//
// Modularized across 5 domain compilation units:
//   - AetherToLinalg.cpp               (Pass driver, weight hoisting, graph/output)
//   - AetherToLinalgElementwise.cpp    (Elementwise, activations, cast, layout)
//   - AetherToLinalgMatmulQuant.cpp    (Matmul, Grouped-MoE, FP8/MXFP8/FP4 quant)
//   - AetherToLinalgAttentionNorm.cpp  (FlashAttention, PagedKV, Norms, Embed, RoPE)
//   - AetherToLinalgControlFlow.cpp    (cond/while/yield, collectives, buffer state)
//===----------------------------------------------------------------------===//

#include "AetherToLinalgInternal.h"
#include "aether/Midend/Passes.h"

namespace aether {
namespace midend {
#define GEN_PASS_DEF_CONVERTAETHERTOLINALG
#define GEN_PASS_REGISTRATION
#include "aether/Midend/Passes.h.inc"
} // namespace midend
} // namespace aether

using namespace mlir;
using namespace aether;
using namespace aether::midend::detail;

namespace aether {
namespace midend {
namespace detail {

/// 将 Aether 标量元素类型映射为标准 MLIR / LLVM 兼容的无符号标量类型。
Type convertElementType(Type elemTy) {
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
RankedTensorType convertAetherTensorType(aether::TensorType ty) {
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
MemRefType convertAetherBufferType(aether::BufferType ty) {
  SmallVector<int64_t> shape;
  for (Attribute d : ty.getShape().getDims()) {
    if (auto c = llvm::dyn_cast<aether::sh::ConstDimAttr>(d))
      shape.push_back(c.getValue());
    else
      shape.push_back(ShapedType::kDynamic);
  }
  return MemRefType::get(shape, convertElementType(ty.getElementType()));
}

Value createEmptyLike(OpBuilder &b, Location loc, RankedTensorType outTy,
                             Value shapeSource, ArrayRef<int64_t> srcDimOrder) {
  SmallVector<Value> dynDims;
  for (int64_t i = 0; i < outTy.getRank(); ++i) {
    if (outTy.isDynamicDim(i)) {
      int64_t srcDim = srcDimOrder.empty() ? i : srcDimOrder[i];
      dynDims.push_back(b.create<tensor::DimOp>(loc, shapeSource, srcDim));
    }
  }
  return b.create<tensor::EmptyOp>(loc, outTy, dynDims);
}

} // namespace detail
} // namespace midend
} // namespace aether

namespace {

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
    patterns.add<LowerGraphOp, LowerOutputOp, LowerAssumeOp>(converter, ctx);
    populateAetherElementwisePatterns(converter, patterns);
    populateAetherMatmulQuantPatterns(converter, patterns, fuseDequantMatmul);
    FlashAttentionTelemetry flashTel;
    populateAetherAttentionNormPatterns(converter, patterns, flashAttention,
                                        flashBr, flashBc, &flashTel);
    populateAetherControlFlowPatterns(converter, patterns);
    populateAetherConvReducePatterns(converter, patterns);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // 清理融合后变为 dead 的独立反量化 / Naive Attention Score 链（零中间巨型缓冲物化！）
    {
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<Operation *> deadOps;
        getOperation().walk([&](Operation *op) {
          if (!op->use_empty()) return;
          if (fuseDequantMatmul || flashAttention) {
            if (isa<linalg::GenericOp, linalg::FillOp, linalg::MatmulOp, linalg::BatchMatmulOp,
                    tensor::EmptyOp>(op))
              deadOps.push_back(op);
          } else if (auto g = dyn_cast<linalg::GenericOp>(op)) {
            if (auto s = g->getAttrOfType<StringAttr>("aether.semantic_op");
                s && s.getValue() == "broadcast_to")
              deadOps.push_back(op);
          } else if (isa<tensor::EmptyOp>(op)) {
            deadOps.push_back(op);
          }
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
