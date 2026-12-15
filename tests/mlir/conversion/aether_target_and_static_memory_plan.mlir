// RUN: aether-opt %s --aether-static-memory-plan="target=generic-npu-sram256k" | FileCheck %s

// 3 sequential buffers of 4096 bytes each (unplanned = 12288 bytes).
// Buffer %b0 dies at op #2, %b2 is born AFTER %b0 dies -> %b2 reuses offset 0!
// Planned workspace = 8192 bytes (33.3% reuse!), 128B NPU DMA alignment, fits 256KB SRAM!

// CHECK-LABEL: func.func @npu_sram_static_plan
// CHECK-SAME: %arg2: memref<8192xi8>
// CHECK-SAME: aether.sram_capacity_bytes = 262144 : i64
// CHECK-SAME: aether.target_profile = "generic-npu-sram256k"
// CHECK-SAME: aether.workspace_alignment = 128 : i64
// CHECK-SAME: aether.workspace_arg_index = 2 : i64
// CHECK-SAME: aether.workspace_bytes = 8192 : i64
// CHECK-SAME: aether.workspace_fits_sram = true
// CHECK-SAME: aether.workspace_num_buffers = 3 : i64
// CHECK-SAME: aether.workspace_plan =
// CHECK-SAME: aether.workspace_unplanned_bytes = 12288 : i64
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: memref.view %arg2[
// CHECK: memref.view %arg2[
// CHECK: memref.view %arg2[
// CHECK: return
module {
  func.func @npu_sram_static_plan(%in: memref<32x32xf32>, %out: memref<32x32xf32>) {
    %b0 = memref.alloc() : memref<32x32xf32>
    memref.copy %in, %b0 : memref<32x32xf32> to memref<32x32xf32>
    %b1 = memref.alloc() : memref<32x32xf32>
    memref.copy %b0, %b1 : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b0 : memref<32x32xf32>
    %b2 = memref.alloc() : memref<32x32xf32>
    memref.copy %b1, %b2 : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b1 : memref<32x32xf32>
    memref.copy %b2, %out : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b2 : memref<32x32xf32>
    return
  }
}
