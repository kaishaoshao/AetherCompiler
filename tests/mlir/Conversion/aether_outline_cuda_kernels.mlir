// RUN: aether-opt %s --aether-outline-cuda-kernels | FileCheck %s

// CHECK-LABEL: func.func private @aether_cuda_gemm_f32(memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>) attributes {llvm.emit_c_interface}

// CHECK-LABEL: func.func @cuda_gemm_test
// CHECK-SAME: aether.outlined_cuda_calls = 1 : i64
// CHECK-SAME: aether.outlined_cuda_fp32_calls = 1 : i64
// CHECK: call @aether_cuda_gemm_f32(
// CHECK-NOT: linalg.matmul
module {
  func.func @cuda_gemm_test(%A: memref<32x64xf32>, %B: memref<64x128xf32>, %C: memref<32x128xf32>) {
    linalg.matmul ins(%A, %B : memref<32x64xf32>, memref<64x128xf32>) outs(%C : memref<32x128xf32>)
    return
  }
}
