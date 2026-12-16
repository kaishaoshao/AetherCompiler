#include <stdint.h>

typedef struct {
  float *allocated;
  float *aligned;
  int64_t offset;
  int64_t sizes[2];
  int64_t strides[2];
} MR2DF32;

typedef struct {
  int8_t *allocated;
  int8_t *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
} MR1DI8;

/* Standard MLIR C-ABI symbol: C[M, N] = A[M, K] * W[K, N], writing touch byte to static workspace */
void _mlir_ciface_mock_linear(const MR2DF32 *A, const MR2DF32 *W, MR2DF32 *C, MR1DI8 *WS) {
  int64_t M = A->sizes[0], K = A->sizes[1], N = W->sizes[1];
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        acc += A->aligned[m * A->strides[0] + k] * W->aligned[k * W->strides[0] + n];
      }
      C->aligned[m * C->strides[0] + n] = acc;
    }
  }
  if (WS && WS->sizes[0] > 0) WS->aligned[0] = 42;
}
