//===----------------------------------------------------------------------===//
// C++ Contract Verification Tool:
//   1) LegalizeRelaxedOps + FrontendPipeline idempotency
//   2) .aetherbc MLIR Bytecode lossless round-trip (write -> read -> verify)
//   3) Deterministic SHA-256 ContentDigest stability
//===----------------------------------------------------------------------===//

#include "aether/Contract/Bytecode.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherR/AetherRDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"
#include "aether/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

#include <iostream>
#include <string>

using namespace mlir;

static std::string printModule(ModuleOp mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  os.flush();
  return out;
}

static OwningOpRef<ModuleOp> buildSampleModule(MLIRContext *ctx) {
  OpBuilder b(ctx);
  Location loc = b.getUnknownLoc();
  auto mod = ModuleOp::create(loc);
  b.setInsertionPointToEnd(mod.getBody());

  auto dev = aether::DeviceRefAttr::get(ctx, "npu", 0);
  auto symBatch = aether::sh::SymDimAttr::get(ctx, "batch");
  auto c16 = aether::sh::ConstDimAttr::get(ctx, 16);
  auto xTy = aether::TensorType::get(ctx, aether::sh::ShapeAttr::get(ctx, {symBatch, c16}),
                                     b.getF32Type(), dev);
  auto biasTy = aether::TensorType::get(ctx, aether::sh::ShapeAttr::get(ctx, {c16}),
                                        b.getF32Type(), dev);

  auto fnTy = b.getFunctionType({xTy, biasTy}, {xTy});
  auto symParams = b.getArrayAttr({b.getStringAttr("batch")});
  auto graphOp = b.create<aether::GraphOp>(
      loc, b.getStringAttr("contract_roundtrip"), TypeAttr::get(fnTy), symParams);

  Block *entry = new Block();
  graphOp.getBody().push_back(entry);
  Value argX = entry->addArgument(xTy, loc);
  Value argBias = entry->addArgument(biasTy, loc);

  b.setInsertionPointToEnd(entry);
  auto addOp = b.create<aether::r::AddOp>(loc, xTy, argX, argBias);
  b.create<aether::OutputOp>(loc, ValueRange{addOp.getResult()});
  return mod;
}

int main() {
  MLIRContext ctx;
  ctx.getOrLoadDialect<aether::sh::AetherSHDialect>();
  ctx.getOrLoadDialect<aether::AetherDialect>();
  ctx.getOrLoadDialect<aether::r::AetherRDialect>();

  // 1. 构图并运行一次前端流水线
  auto mod = buildSampleModule(&ctx);
  PassManager pm(&ctx);
  aether::buildFrontendPipeline(pm);
  if (failed(pm.run(*mod)) || failed(verify(*mod))) {
    std::cerr << "[FAIL] First frontend pipeline run failed\n";
    return 1;
  }
  std::string irOnce = printModule(*mod);
  auto digestOnce = aether::contract::computeContentDigest(*mod);
  if (failed(digestOnce)) {
    std::cerr << "[FAIL] computeContentDigest failed\n";
    return 1;
  }

  // 2. 幂等性验证：再跑一次前端流水线，IR 与摘要必须完全一致
  if (failed(pm.run(*mod)) || failed(verify(*mod))) {
    std::cerr << "[FAIL] Second frontend pipeline run failed\n";
    return 1;
  }
  std::string irTwice = printModule(*mod);
  auto digestTwice = aether::contract::computeContentDigest(*mod);
  if (irOnce != irTwice || failed(digestTwice) || *digestOnce != *digestTwice) {
    std::cerr << "[FAIL] Frontend pipeline is not idempotent\n";
    return 1;
  }

  // 3. .aetherbc Bytecode 无损往返测试 (write -> read -> verify -> digest)
  std::string bcBytes;
  llvm::raw_string_ostream bcOs(bcBytes);
  if (failed(aether::contract::writeAetherBytecode(*mod, bcOs))) {
    std::cerr << "[FAIL] writeAetherBytecode failed\n";
    return 1;
  }
  bcOs.flush();

  auto reloaded = aether::contract::readAetherBytecode(&ctx, bcBytes);
  if (!reloaded || failed(verify(*reloaded))) {
    std::cerr << "[FAIL] readAetherBytecode failed or invalid IR\n";
    return 1;
  }
  std::string irReloaded = printModule(*reloaded);
  auto digestReloaded = aether::contract::computeContentDigest(*reloaded);
  if (irOnce != irReloaded || failed(digestReloaded) || *digestOnce != *digestReloaded) {
    std::cerr << "[FAIL] Bytecode round-trip mismatch\n";
    return 1;
  }

  std::cout << "[PASS] Aether C++ Contract Test (idempotency + .aetherbc round-trip + digest="
            << digestOnce->substr(0, 16) << "...)\n";
  return 0;
}
