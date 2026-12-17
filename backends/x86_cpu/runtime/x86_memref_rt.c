/* Self-contained MLIR C Runner Utils `memrefCopy` for portable x86_64 `.so` deployment */
#include <stdint.h>
#include <string.h>

typedef struct {
  int64_t rank;
  void *descriptor;
} AetherX86UnrankedMemRef;

static void aether_x86_copy_rec(int64_t dim, int64_t rank, int64_t elemSize,
                                const int64_t *sizes, const int64_t *srcStrides,
                                const int64_t *dstStrides, const uint8_t *src,
                                uint8_t *dst) {
  if (dim == rank) {
    memcpy(dst, src, (size_t)elemSize);
    return;
  }
  int64_t n = sizes[dim];
  int64_t ss = srcStrides[dim] * elemSize;
  int64_t ds = dstStrides[dim] * elemSize;
  for (int64_t i = 0; i < n; ++i) {
    aether_x86_copy_rec(dim + 1, rank, elemSize, sizes, srcStrides, dstStrides,
                        src + i * ss, dst + i * ds);
  }
}

void memrefCopy(int64_t elemSize, AetherX86UnrankedMemRef *src, AetherX86UnrankedMemRef *dst) {
  int64_t rank = src->rank;
  int64_t *sDesc = (int64_t *)src->descriptor;
  int64_t *dDesc = (int64_t *)dst->descriptor;
  const uint8_t *sBase = (const uint8_t *)(uintptr_t)sDesc[1] + sDesc[2] * elemSize;
  uint8_t *dBase = (uint8_t *)(uintptr_t)dDesc[1] + dDesc[2] * elemSize;
  if (rank == 0) {
    memcpy(dBase, sBase, (size_t)elemSize);
    return;
  }
  const int64_t *sizes = &sDesc[3];
  const int64_t *sStrides = &sDesc[3 + rank];
  const int64_t *dStrides = &dDesc[3 + rank];
  aether_x86_copy_rec(0, rank, elemSize, sizes, sStrides, dStrides, sBase, dBase);
}
