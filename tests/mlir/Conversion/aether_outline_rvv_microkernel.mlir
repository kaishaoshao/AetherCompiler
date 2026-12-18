// RUN: aether-opt %s --aether-outline-rvv-microkernel | FileCheck %s

// CHECK: func.func private @aether_ukernel_gemm_f32(memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>) attributes {llvm.emit_c_interface}

// CHECK-LABEL: func.func @outline_untiled_and_tiled_mkn
// CHECK-SAME: aether.outlined_ukernel_calls = 2 : i64
// CHECK-SAME: aether.outlined_ukernel_symbol = "aether_ukernel_gemm_f32"
// CHECK-NOT: linalg.matmul
// CHECK-NOT: linalg.generic
// CHECK: memref.cast
// CHECK: call @aether_ukernel_gemm_f32
// CHECK: scf.for
// CHECK: memref.subview
// CHECK: memref.cast
// CHECK: call @aether_ukernel_gemm_f32

#mapA = affine_map<(d0, d1, d2) -> (d0, d1)>
#mapB = affine_map<(d0, d1, d2) -> (d1, d2)>
#mapC = affine_map<(d0, d1, d2) -> (d0, d2)>

module {
  func.func @outline_untiled_and_tiled_mkn(
      %a: memref<32x64xf32>,
      %b: memref<64x64xf32>,
      %c: memref<32x64xf32>
  ) {
    // 1) Untiled identity-layout linalg.matmul
    linalg.matmul ins(%a, %b : memref<32x64xf32>, memref<64x64xf32>) outs(%c : memref<32x64xf32>)

    // 2) Tiled strided subview (M, K, N) Broadcast-FMA contraction linalg.generic
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    scf.for %k = %c0 to %c64 step %c32 {
      %at = memref.subview %a[0, %k] [32, 32] [1, 1] : memref<32x64xf32> to memref<32x32xf32, strided<[64, 1], offset: ?>>
      %bt = memref.subview %b[%k, 0] [32, 32] [1, 1] : memref<64x64xf32> to memref<32x32xf32, strided<[64, 1], offset: ?>>
      %ct = memref.subview %c[0, 0] [32, 32] [1, 1] : memref<32x64xf32> to memref<32x32xf32, strided<[64, 1]>>
      linalg.generic {
        indexing_maps = [#mapA, #mapB, #mapC],
        iterator_types = ["parallel", "reduction", "parallel"]
      } ins(%at, %bt : memref<32x32xf32, strided<[64, 1], offset: ?>>, memref<32x32xf32, strided<[64, 1], offset: ?>>) outs(%ct : memref<32x32xf32, strided<[64, 1]>>) {
      ^bb0(%inA: f32, %inB: f32, %outC: f32):
        %p = arith.mulf %inA, %inB : f32
        %s = arith.addf %outC, %p : f32
        linalg.yield %s : f32
      }
    }
    return
  }
}
