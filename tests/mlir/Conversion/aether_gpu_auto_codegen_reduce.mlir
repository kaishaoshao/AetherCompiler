// RUN: aether-opt %s --aether-gpu-auto-codegen | FileCheck %s

#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map_red = affine_map<(d0, d1) -> (d0)>

module {
  // CHECK-LABEL: func.func @row_reduce_sum_ssq_and_max_bf16
  // CHECK-SAME: aether.auto_codegen_gpu_kernels = 4 : i64
  // CHECK-SAME: aether.auto_codegen_gpu_reductions = 2 : i64
  // CHECK-SAME: aether.cuda_full_graph = true
  // CHECK-SAME: aether.cuda_remaining_cpu_ops = 0 : i64
  // CHECK-NOT: linalg.generic
  // CHECK-COUNT-4: call @aether_cuda_launch_auto_kernel
  func.func @row_reduce_sum_ssq_and_max_bf16(
      %x: memref<?x128xf32>,
      %ssq: memref<?xf32>,
      %mx: memref<?xf32>,
      %xb: memref<?x128xbf16>,
      %yb: memref<?x128xbf16>,
      %xi: memref<?x128xi64>,
      %yi: memref<?x128xi64>) {
    // 1. Fused RMSNorm sum-of-squares reduction (f32)
    linalg.generic {
      indexing_maps = [#map2d, #map_red],
      iterator_types = ["parallel", "reduction"]
    } ins(%x : memref<?x128xf32>) outs(%ssq : memref<?xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %sq = arith.mulf %in, %in : f32
      %s = arith.addf %acc, %sq : f32
      linalg.yield %s : f32
    }
    // 2. Row-wise max reduction (f32)
    linalg.generic {
      indexing_maps = [#map2d, #map_red],
      iterator_types = ["parallel", "reduction"]
    } ins(%x : memref<?x128xf32>) outs(%mx : memref<?xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %m = arith.maximumf %acc, %in : f32
      linalg.yield %m : f32
    }
    // 3. bf16 elementwise with math.tanh (auto-promoted to f32 PTX SFU)
    linalg.generic {
      indexing_maps = [#map2d, #map2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%xb : memref<?x128xbf16>) outs(%yb : memref<?x128xbf16>) {
    ^bb0(%in: bf16, %o: bf16):
      %t = math.tanh %in : bf16
      linalg.yield %t : bf16
    }
    // 4. i64 elementwise add
    linalg.generic {
      indexing_maps = [#map2d, #map2d],
      iterator_types = ["parallel", "parallel"]
    } ins(%xi : memref<?x128xi64>) outs(%yi : memref<?x128xi64>) {
    ^bb0(%in: i64, %o: i64):
      %c = arith.constant 7 : i64
      %r = arith.addi %in, %c : i64
      linalg.yield %r : i64
    }
    return
  }
}

// CHECK: gpu.module @aether_auto_gpu_kernels
// CHECK: gpu.func @aether_auto_kernel_0
// CHECK-SAME: kernel
// CHECK: gpu.shuffle  xor
// CHECK: gpu.return
// CHECK: gpu.func @aether_auto_kernel_1
// CHECK-SAME: kernel
// CHECK: gpu.shuffle  xor
// CHECK: gpu.return
// CHECK: gpu.func @aether_auto_kernel_2
// CHECK-SAME: kernel
// CHECK: arith.extf{{.*}}bf16 to f32
// CHECK: llvm.inline_asm
// CHECK: arith.truncf{{.*}}f32 to bf16
// CHECK: gpu.return
// CHECK: gpu.func @aether_auto_kernel_3
// CHECK-SAME: kernel
// CHECK: arith.addi{{.*}}i64
// CHECK: gpu.return
