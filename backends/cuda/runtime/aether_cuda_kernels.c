//===----------------------------------------------------------------------===//
// AetherCompiler NVIDIA GPU Device Kernels (LLVM-19 NVPTX64 -> PTX 8.5)
//
// 编译命令（无需本机安装 CUDA Toolkit / nvcc！）：
//   clang-19 --target=nvptx64-nvidia-cuda -march=sm_89 -O3 -S -x c aether_cuda_kernels.c -o aether_cuda_kernels.ptx
//
// 产出的标准 PTX 8.5 可直接由 NVIDIA Driver (`libcuda.so.1` `cuModuleLoadData`)
// 在 Ada (sm_89) / Hopper (sm_90) / Blackwell RTX 5060 Ti & RTX PRO 6000 (sm_120)
// 上实时 JIT 为原生 SASS 机器码执行！
//===----------------------------------------------------------------------===//

typedef long long i64;
typedef unsigned int u32;
typedef unsigned char u8;

// Bank-conflict-free padded 32x33 Shared Memory tiles (address_space(3) = .shared)
__attribute__((address_space(3))) static float g_smA[32][33];
__attribute__((address_space(3))) static float g_smB[32][33];

/// Kernel 1: Shared-Memory 32x32 Tiled Accumulating FP32 GEMM (`C += A * B`)
/// Grid: (ceil(N/32), ceil(M/32), 1), Block: (32, 32, 1)
__attribute__((nvptx_kernel))
void aether_ptx_gemm_f32(const float *A, i64 lda,
                         const float *B, i64 ldb,
                         float *C, i64 ldc,
                         i64 M, i64 N, i64 K) {
  int tx = __nvvm_read_ptx_sreg_tid_x();
  int ty = __nvvm_read_ptx_sreg_tid_y();
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 32 + ty;
  i64 col = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32 + tx;

  float acc = (row < M && col < N) ? C[row * ldc + col] : 0.0f;

  for (i64 k0 = 0; k0 < K; k0 += 32) {
    i64 ak = k0 + tx;
    i64 bk = k0 + ty;
    g_smA[ty][tx] = (row < M && ak < K) ? A[row * lda + ak] : 0.0f;
    g_smB[ty][tx] = (bk < K && col < N) ? B[bk * ldb + col] : 0.0f;
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      acc += g_smA[ty][k] * g_smB[k][tx];
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  if (row < M && col < N) {
    C[row * ldc + col] = acc;
  }
}

/// Bit-exact branchless FP8 E4M3FN (1s, 4e bias=7, 3m) -> FP32 in GPU registers
static inline float ptx_decode_fp8_e4m3(u8 raw) {
  u32 u = (u32)raw;
  u32 sign = (u & 0x80u) << 24;
  u32 exp4 = (u >> 3) & 0x0Fu;
  u32 man3 = u & 0x07u;
  union { u32 u; float f; } out;
  if (exp4 == 0u) {
    out.f = (float)man3 * 0.001953125f;
    out.u |= sign;
  } else {
    out.u = sign | ((exp4 + 120u) << 23) | (man3 << 20);
  }
  return out.f;
}

/// Kernel 2: Zero-Materialization FP8 E4M3FN Block-128x128 Shared-Memory Tiled GEMM
/// `C += A * dequant(QW, Sc)` — decodes FP8 weights on the fly into g_smB (ZERO [K,N] FP32 HBM!)
/// Grid: (ceil(N/32), ceil(M/32), 1), Block: (32, 32, 1)
__attribute__((nvptx_kernel))
void aether_ptx_fp8_e4m3_gemm_b128(const float *A, i64 lda,
                                   const u8 *QW, i64 ldq,
                                   const float *Sc, i64 ldsc,
                                   float *C, i64 ldc,
                                   i64 M, i64 N, i64 K) {
  int tx = __nvvm_read_ptx_sreg_tid_x();
  int ty = __nvvm_read_ptx_sreg_tid_y();
  i64 row = (i64)__nvvm_read_ptx_sreg_ctaid_y() * 32 + ty;
  i64 col = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32 + tx;

  float acc = (row < M && col < N) ? C[row * ldc + col] : 0.0f;

  for (i64 k0 = 0; k0 < K; k0 += 32) {
    i64 ak = k0 + tx;
    i64 bk = k0 + ty;
    g_smA[ty][tx] = (row < M && ak < K) ? A[row * lda + ak] : 0.0f;
    if (bk < K && col < N) {
      float sc = Sc[(bk >> 7) * ldsc + (col >> 7)];
      g_smB[ty][tx] = ptx_decode_fp8_e4m3(QW[bk * ldq + col]) * sc;
    } else {
      g_smB[ty][tx] = 0.0f;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
      acc += g_smA[ty][k] * g_smB[k][tx];
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  if (row < M && col < N) {
    C[row * ldc + col] = acc;
  }
}
