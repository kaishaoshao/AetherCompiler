#ifndef AETHER_CONTRACT_BYTECODE_H
#define AETHER_CONTRACT_BYTECODE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace aether::contract {

constexpr llvm::StringLiteral kAetherBytecodeProducer = "aether-frontend-v0.1";

/// 将已通过前端契约校验的 ModuleOp 序列化为带版本号的 .aetherbc MLIR Bytecode。
mlir::LogicalResult writeAetherBytecode(mlir::ModuleOp module,
                                        llvm::raw_ostream &os);

/// 从 .aetherbc 二进制流反序列化为 ModuleOp（供下游未知 NPU 中后端或解释器消费）。
mlir::OwningOpRef<mlir::ModuleOp> readAetherBytecode(mlir::MLIRContext *ctx,
                                                     llvm::StringRef bytes);

/// 计算模块确定性 SHA-256 指纹（用于商业部署的编译产物缓存键）。
mlir::FailureOr<std::string> computeContentDigest(mlir::ModuleOp module);

} // namespace aether::contract

#endif // AETHER_CONTRACT_BYTECODE_H
