//===----------------------------------------------------------------------===//
// AetherToLinalg Internal Shared Helpers & Domain Pattern Populators
//===----------------------------------------------------------------------===//
#pragma once

#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"

namespace aether {
namespace midend {
namespace detail {

mlir::Type convertElementType(mlir::Type elemTy);
mlir::RankedTensorType convertAetherTensorType(aether::TensorType ty);
mlir::MemRefType convertAetherBufferType(aether::BufferType ty);
mlir::Value createEmptyLike(mlir::OpBuilder &b, mlir::Location loc, mlir::RankedTensorType outTy,
                             mlir::Value shapeSource, llvm::ArrayRef<int64_t> srcDimOrder = {});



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
  llvm::DenseMap<mlir::Operation *, int64_t> opCounts;
  llvm::DenseMap<mlir::Operation *, int64_t> savedScoreBytes;
};


void populateAetherElementwisePatterns(mlir::TypeConverter &converter,
                                       mlir::RewritePatternSet &patterns);
void populateAetherMatmulQuantPatterns(mlir::TypeConverter &converter,
                                       mlir::RewritePatternSet &patterns,
                                       bool fuseDequantMatmul);
void populateAetherAttentionNormPatterns(mlir::TypeConverter &converter,
                                         mlir::RewritePatternSet &patterns,
                                         bool flashAttention, int64_t flashBr,
                                         int64_t flashBc,
                                         FlashAttentionTelemetry *flashTel);
void populateAetherControlFlowPatterns(mlir::TypeConverter &converter,
                                       mlir::RewritePatternSet &patterns);
void populateAetherConvReducePatterns(mlir::TypeConverter &converter,
                                      mlir::RewritePatternSet &patterns);

} // namespace detail
} // namespace midend
} // namespace aether
