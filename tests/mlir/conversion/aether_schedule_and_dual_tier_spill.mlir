// RUN: aether-opt %s --aether-static-memory-plan="sram-capacity=8192 alignment=128 enable-tier-spill=true" | FileCheck %s

// 3 simultaneously live 4096-byte buffers (= 12288 bytes) exceed 8192-byte SRAM budget.
// With enable-tier-spill=true: 2 hot buffers stay in %sram_workspace (8192B),
// 1 long-lived buffer spills to %ddr_workspace (4096B), fits_sram = true, 0 memref.alloc!

// CHECK-LABEL: func.func @dual_tier_sram_ddr_spill
// CHECK-SAME: %arg2: memref<8192xi8>
// CHECK-SAME: %arg3: memref<4096xi8>
// CHECK-SAME: aether.ddr_workspace_arg_index = 3 : i64
// CHECK-SAME: aether.ddr_workspace_bytes = 4096 : i64
// CHECK-SAME: aether.spilled_buffer_count = 1 : i64
// CHECK-SAME: aether.sram_capacity_bytes = 8192 : i64
// CHECK-SAME: aether.sram_workspace_bytes = 8192 : i64
// CHECK-SAME: aether.workspace_alignment = 128 : i64
// CHECK-SAME: aether.workspace_fits_sram = true
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
// CHECK: memref.view %arg3[
// CHECK: memref.view %arg2[
// CHECK: memref.view %arg2[
// CHECK: return
module {
  func.func @dual_tier_sram_ddr_spill(%in: memref<32x32xf32>, %out: memref<32x32xf32>) {
    %b0 = memref.alloc() : memref<32x32xf32>
    memref.copy %in, %b0 : memref<32x32xf32> to memref<32x32xf32>
    %b1 = memref.alloc() : memref<32x32xf32>
    memref.copy %in, %b1 : memref<32x32xf32> to memref<32x32xf32>
    %b2 = memref.alloc() : memref<32x32xf32>
    memref.copy %b1, %b2 : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b1 : memref<32x32xf32>
    memref.copy %b2, %out : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b2 : memref<32x32xf32>
    memref.copy %b0, %out : memref<32x32xf32> to memref<32x32xf32>
    memref.dealloc %b0 : memref<32x32xf32>
    return
  }
}
