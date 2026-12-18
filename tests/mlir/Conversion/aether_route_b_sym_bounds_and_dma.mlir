// RUN: aether-opt %s --aether-to-linalg --aether-dma-staging="target=generic-npu-sram256k materialize-copies=true" --aether-static-memory-plan="target=generic-npu-sram256k" | FileCheck %s

// 1) L0 aether.assume ("le") propagates symbolic upper bounds + arg_sym_dims onto func.func
// CHECK-LABEL: func.func @propagate_assume_bounds
// CHECK-SAME: aether.arg_sym_dims = ["0:0=seq_len"]
// CHECK-SAME: aether.sym_upper_bounds = {seq_len = 32 : i64}

// 2) Dynamic memref.alloc(%seq) + tiled strided matmul ->
//    a) DMA staging materializes local contiguous tile copies + Ping-Pong hiding metadata
//    b) Static memory plan packs BOTH dynamic buffer (upper bound seq_len<=32) and staged tiles into 0-malloc workspace!
// CHECK-LABEL: func.func @sym_zero_malloc_and_dma
// CHECK-SAME: aether.dma_bottleneck =
// CHECK-SAME: aether.dma_pingpong_hiding_pct =
// CHECK-SAME: aether.dma_staged_ops = 1 : i64
// CHECK-SAME: aether.workspace_symbolic_buffers = 1 : i64
// CHECK-NOT: memref.alloc
// CHECK: memref.view
// CHECK: memref.copy
// CHECK: linalg.matmul

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %w: !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>):
    aether.assume "seq_len" "le" 32
    %y = aether.matmul %x, %w :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "propagate_assume_bounds",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = ["seq_len"]
  } : () -> ()

  func.func @sym_zero_malloc_and_dma(
      %x: memref<?x64xf32>,
      %w: memref<64x64xf32>,
      %out: memref<?x64xf32>
  ) attributes {
    aether.arg_sym_dims = ["0:0=seq_len"],
    aether.sym_upper_bounds = {seq_len = 32 : i64}
  } {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %seq = memref.dim %x, %c0 : memref<?x64xf32>
    %tmp = memref.alloc(%seq) : memref<?x64xf32>
    %cst = arith.constant 0.0 : f32
    linalg.fill ins(%cst : f32) outs(%tmp : memref<?x64xf32>)

    %a_full = memref.alloc() : memref<32x64xf32>
    %c_full = memref.alloc() : memref<32x64xf32>
    scf.for %k = %c0 to %c64 step %c16 {
      %a_tile = memref.subview %a_full[0, %k] [16, 16] [1, 1] : memref<32x64xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
      %b_tile = memref.subview %w[%k, 0] [16, 16] [1, 1] : memref<64x64xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
      %c_tile = memref.subview %c_full[0, 0] [16, 16] [1, 1] : memref<32x64xf32> to memref<16x16xf32, strided<[64, 1]>>
      linalg.matmul ins(%a_tile, %b_tile : memref<16x16xf32, strided<[64, 1], offset: ?>>, memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%c_tile : memref<16x16xf32, strided<[64, 1]>>)
    }
    memref.copy %tmp, %out : memref<?x64xf32> to memref<?x64xf32>
    memref.dealloc %c_full : memref<32x64xf32>
    memref.dealloc %a_full : memref<32x64xf32>
    memref.dealloc %tmp : memref<?x64xf32>
    return
  }
}
