#include "aether/Contract/Bytecode.h"

#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;

namespace aether::contract {

LogicalResult writeAetherBytecode(ModuleOp module, llvm::raw_ostream &os) {
  BytecodeWriterConfig config(kAetherBytecodeProducer);
  return writeBytecodeToFile(module, os, config);
}

OwningOpRef<ModuleOp> readAetherBytecode(MLIRContext *ctx,
                                         llvm::StringRef bytes) {
  ParserConfig parseConfig(ctx);
  return parseSourceString<ModuleOp>(bytes, parseConfig);
}

FailureOr<std::string> computeContentDigest(ModuleOp module) {
  std::string buffer;
  llvm::raw_string_ostream os(buffer);
  if (failed(writeAetherBytecode(module, os)))
    return failure();
  os.flush();

  llvm::SHA256 hasher;
  hasher.update(buffer);
  auto hash = hasher.final();
  return llvm::toHex(hash, /*LowerCase=*/true);
}

} // namespace aether::contract
