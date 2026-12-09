#include <nanobind/nanobind.h>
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

#include <stdexcept>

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

/// 将字符串 dtype 映射为标准 MLIR Element Type。
static Type parseElementType(MLIRContext *ctx, const std::string &dtype) {
  Builder b(ctx);
  if (dtype == "f32") return b.getF32Type();
  if (dtype == "f16") return b.getF16Type();
  if (dtype == "bf16") return b.getBF16Type();
  if (dtype == "i64") return b.getI64Type();
  if (dtype == "i32") return b.getI32Type();
  if (dtype == "i8") return b.getI8Type();
  if (dtype == "bool") return b.getI1Type();
  throw std::invalid_argument("Unsupported dtype: " + dtype);
}

/// 将字符串维度列表（如 ["batch", "256"]）构造为 #aether_sh.shape 属性。
static aether::sh::ShapeAttr buildShapeAttr(MLIRContext *ctx,
                                            const std::vector<std::string> &dims) {
  SmallVector<Attribute> attrs;
  attrs.reserve(dims.size());
  for (const std::string &d : dims) {
    char *endPtr = nullptr;
    long long val = std::strtoll(d.c_str(), &endPtr, 10);
    if (endPtr && *endPtr == '\0' && !d.empty()) {
      attrs.push_back(aether::sh::ConstDimAttr::get(ctx, static_cast<int64_t>(val)));
    } else {
      attrs.push_back(aether::sh::SymDimAttr::get(ctx, d));
    }
  }
  return aether::sh::ShapeAttr::get(ctx, attrs);
}

/// 面向 Python 构图层的轻量 MLIR Builder，直接构造 aether_r / aether IR。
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

  /// 将 Python 文件路径与行号透传为 MLIR FileLineColLoc，便于精准报错。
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

  size_t addInputTensor(const std::vector<std::string> &dims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto ty = makeTensorType(dims, dtype, devKind, devId);
    Value arg = graphOp.getBody().front().addArgument(ty, makeLoc(file, line));
    values.push_back(arg);
    return values.size() - 1;
  }

  size_t emitConstantExternal(const std::string &weightName,
                              const std::vector<std::string> &dims,
                              const std::string &dtype,
                              const std::string &devKind, int devId,
                              const std::string &file, int line) {
    auto ty = makeTensorType(dims, dtype, devKind, devId);
    auto op = builder.create<aether::ConstantExternalOp>(
        makeLoc(file, line), ty, builder.getStringAttr(weightName));
    values.push_back(op.getResult());
    return values.size() - 1;
  }

  size_t emitRelaxedAdd(size_t lhsId, size_t rhsId,
                        const std::vector<std::string> &outDims,
                        const std::string &dtype, const std::string &devKind,
                        int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    auto op = builder.create<aether::r::AddOp>(
        makeLoc(file, line), outTy, values.at(lhsId), values.at(rhsId));
    values.push_back(op.getResult());
    return values.size() - 1;
  }

  size_t emitRelaxedMatmul(size_t lhsId, size_t rhsId,
                           const std::vector<std::string> &outDims,
                           const std::string &dtype, const std::string &devKind,
                           int devId, const std::string &file, int line) {
    auto outTy = makeTensorType(outDims, dtype, devKind, devId);
    auto op = builder.create<aether::r::MatmulOp>(
        makeLoc(file, line), outTy, values.at(lhsId), values.at(rhsId));
    values.push_back(op.getResult());
    return values.size() - 1;
  }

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

  void runFrontendPipeline() {
    PassManager pm(&pyCtx->ctx);
    aether::buildFrontendPipeline(pm);
    if (failed(pm.run(*module)))
      throw std::runtime_error("Aether frontend pipeline failed");
    if (failed(verify(*module)))
      throw std::runtime_error("Aether IR verification failed after pipeline");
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
  m.doc() = "Aether Frontend C++ MLIR Core (nanobind)";

  nb::class_<AetherPyContext>(m, "Context").def(nb::init<>());

  nb::class_<PyGraphBuilder>(m, "GraphBuilder")
      .def(nb::init<AetherPyContext *, const std::string &, const std::vector<std::string> &>(),
           nb::keep_alive<1, 2>())
      .def("add_input_tensor", &PyGraphBuilder::addInputTensor)
      .def("emit_constant_external", &PyGraphBuilder::emitConstantExternal)
      .def("emit_relaxed_add", &PyGraphBuilder::emitRelaxedAdd)
      .def("emit_relaxed_matmul", &PyGraphBuilder::emitRelaxedMatmul)
      .def("finalize_outputs", &PyGraphBuilder::finalizeOutputs)
      .def("run_frontend_pipeline", &PyGraphBuilder::runFrontendPipeline)
      .def("dump_ir", &PyGraphBuilder::dumpIR)
      .def("to_bytecode", &PyGraphBuilder::toBytecode)
      .def("content_digest", &PyGraphBuilder::contentDigest);

  m.def("verify_bytecode", &verifyBytecode);
}
