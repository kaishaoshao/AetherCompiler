// RUN: aether-opt %s --aether-gpu-auto-codegen | FileCheck %s

#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map_bcast = affine_map<(d0, d1) -> (0, d1)>

module {
  // CHECK-LABEL: func.func @custom_gelu_tanh_bcast
  // CHECK-SAME: aether.auto_codegen_gpu_kernels = 1 : i64
  // CHECK-SAME: aether.cuda_full_graph = true
  // CHECK-SAME: aether.cuda_remaining_cpu_ops = 0 : i64
  // CHECK-NOT: linalg.generic
  // CHECK: call @aether_cuda_launch_auto_kernel
  func.func @custom_gelu_tanh_bcast(
      %x: memref<?x128xf32>,
      %bias: memref<1x128xf32>,
      %out: memref<?x128xf32>) {
    %c05 = arith.constant 0.5 : f32
    %c1 = arith.constant 1.0 : f32
    linalg.generic {
      indexing_maps = [#map2d, #map_bcast, #map2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%x, %bias : memref<?x128xf32>, memref<1x128xf32>)
      outs(%out : memref<?x128xf32>) {
    ^bb0(%in0: f32, %in1: f32, %o: f32):
      %diff = arith.subf %in0, %in1 : f32
      %th = math.tanh %diff : f32
      %ex = math.exp %diff : f32
      %sum = arith.addf %th, %ex : f32
      %scaled = arith.mulf %sum, %c05 : f32
      %res = arith.addf %scaled, %c1 : f32
      linalg.yield %res : f32
    }
    return
  }
}

// CHECK: gpu.module @aether_auto_gpu_kernels
// CHECK: gpu.func @aether_auto_kernel_0
// CHECK-SAME: kernel
// CHECK: llvm.inline_asm
// CHECK: llvm.inline_asm{{.*}}ex2.approx.f32
// CHECK-NOT: math.tanh
// CHECK-NOT: math.exp
// CHECK: gpu.return
