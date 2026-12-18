//===----------------------------------------------------------------------===//
// AetherBackendCUDA Internal Shared Types, Pattern Matchers & Horizontal Fusion
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"
#include <functional>
#include <optional>

namespace aether {
namespace backends {
namespace cuda {
namespace detail {

using namespace mlir;


enum class EwiseKind { None, Silu, SwiGLU01, SwiGLU10, Add, Mul };


struct FusedFP8CUDAMatch {
  scf::ForOp k0Loop;
  Value lhs, qw, sc, outBuf;
  memref::AllocaOp deadWRow;
  scf::ForOp zeroInitLoop;
};


struct FlashAttnCUDAMatch {
  scf::ForOp outerLoop;
  Value qVal, ktVal, vVal, maskVal, outBuf;
  float scale;
  bool hasMask;
  SmallVector<memref::AllocaOp> deadAllocas;
};



struct PagedKVWriteCUDAMatch {
  Operation *tokLoop;
  Value keyVal, valVal, kCache, vCache, slotMapping;
};


struct PagedAttnCUDAMatch {
  scf::ForOp seqLoop;
  Value qVal, kCache, vCache, blockTables, contextLens, cuSeqlensQ, outBuf;
  float scale;
  bool causal;
};


struct EmbedCUDAMatch {
  linalg::GenericOp op;
  Value indices, table, outBuf;
  bool isI64;
};


struct ArgmaxCUDAMatch {
  scf::ForOp loop;
  Value xBuf;
  Value outBuf;
  Operation *trailingStore = nullptr;
};

struct GroupedMatmulCUDAMatch {
  scf::ForOp loop;
  Value lhs, rhs, offsets, outBuf;
  bool isI64Offsets = false;
};

struct NeoXRoPECUDAMatch {
  scf::ForOp rootLoop;
  Value xVal, posVal, outBuf;
  float ropeTheta;
  bool isI64;
};


inline Value castIf(IRRewriter &rw, Location loc, Value v, MemRefType targetTy) {
  if (v.getType() == targetTy) return v;
  return rw.create<memref::CastOp>(loc, targetTy, v);
}

bool isRowMajorRankN(MemRefType mt, int64_t rank, bool wantI8);
bool isRowMajorRank2(MemRefType mt, bool wantI8);
bool is2DContractionGeneric(linalg::GenericOp gen);
bool isAllParallel2DF32Generic(linalg::GenericOp gen);
bool isSiluExpr(Value v, Value arg0);
bool hasAllIdentityIndexingMaps(linalg::GenericOp gen);
EwiseKind classifySiluOrSwiGLU(linalg::GenericOp gen);
bool isZeroFillOf(Operation *op, Value targetBuf);
Operation *findDominantZeroInitBefore(Operation *gemmOp, Value targetBuf);
std::optional<FusedFP8CUDAMatch> matchFusedFP8Loop(scf::ForOp k0Loop);
std::optional<FlashAttnCUDAMatch> matchFlashAttnLoop(scf::ForOp loop);
std::optional<PagedKVWriteCUDAMatch> matchPagedKVWriteOp(Operation *rootOp);
std::optional<PagedAttnCUDAMatch> matchPagedAttnLoop(scf::ForOp loop);
std::optional<EmbedCUDAMatch> matchEmbeddingOp(linalg::GenericOp gen);
std::optional<NeoXRoPECUDAMatch> matchNeoXRoPELoop(scf::ForOp loop);
std::optional<ArgmaxCUDAMatch> matchArgmaxLoop(scf::ForOp loop);
std::optional<GroupedMatmulCUDAMatch> matchGroupedMatmulLoop(scf::ForOp loop);
void eraseDeadWritersOf(Block *blk, Value buf, Operation *stopBefore, IRRewriter &rw);

struct CUDAFusionCounts {
  int64_t &n32;
  int64_t &n8;
  int64_t &nRms;
  int64_t &nSwi;
  int64_t nFusedGateUp = 0;
  int64_t nFusedAddRms = 0;
  int64_t nFusedFp8GateUp = 0;
  int64_t nFusedFp8Qkv = 0;
};

void runCUDAHorizontalFusions(
    func::FuncOp funcOp,
    IRRewriter &rewriter,
    bool fuseHorizontalMlp,
    bool fuseHorizontalQkv,
    bool fuseAddRmsNorm,
    StringRef s32z,
    StringRef s8z,
    MemRefType dynF32_1D,
    MemRefType dynF32_2D,
    MemRefType dynI8_2D,
    Float32Type f32Ty,
    const std::function<void(StringRef, ArrayRef<Type>)> &ensureDecl,
    CUDAFusionCounts &counts);

} // namespace detail
} // namespace cuda
} // namespace backends
} // namespace aether
