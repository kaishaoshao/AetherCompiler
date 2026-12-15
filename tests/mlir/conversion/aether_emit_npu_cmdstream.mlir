// RUN: aether-opt %s --aether-static-memory-plan="target=generic-npu-sram256k enable-tier-spill=true" --aether-emit-npu-cmdstream="target=generic-npu-sram256k enable-pingpong=true" | FileCheck %s

// CHECK-LABEL: func.func @npu_tiled_matmul_and_vpu
// CHECK-SAME: aether.npu_barrier_cmds = 2 : i64
// CHECK-SAME: aether.npu_cmd_count = 23 : i64
// CHECK-SAME: aether.npu_cube_cmds = 8 : i64
// CHECK-SAME: aether.npu_dma_cmds = 12 : i64
// CHECK-SAME: aether.npu_pingpong_enabled = true
// CHECK-SAME: aether.npu_target_id = "generic-npu-sram256k"
// CHECK-SAME: aether.npu_total_cube_flops = 65536 : i64
// CHECK-SAME: aether.npu_vpu_cmds = 1 : i64
func.func @npu_tiled_matmul_and_vpu(
    %a: memref<32x32xf32>,
    %b: memref<32x32xf32>,
    %out: memref<32x32xf32>
) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.0 : f32
  %tmp = memref.alloc() : memref<32x32xf32>
  linalg.fill ins(%cst : f32) outs(%tmp : memref<32x32xf32>)

  // Tiled 2x2x2 = 8 GEMM tiles -> 8 DMA_LOAD_2D + 8 GEMM_TILE + 4 DMA_STORE_2D
  scf.for %m = %c0 to %c32 step %c16 {
    scf.for %n = %c0 to %c32 step %c16 {
      scf.for %k = %c0 to %c32 step %c16 {
        %at = memref.subview %a[%m, %k] [16, 16] [1, 1] : memref<32x32xf32> to memref<16x16xf32, strided<[32, 1], offset: ?>>
        %bt = memref.subview %b[%k, %n] [16, 16] [1, 1] : memref<32x32xf32> to memref<16x16xf32, strided<[32, 1], offset: ?>>
        %ct = memref.subview %tmp[%m, %n] [16, 16] [1, 1] : memref<32x32xf32> to memref<16x16xf32, strided<[32, 1], offset: ?>>
        linalg.matmul ins(%at, %bt : memref<16x16xf32, strided<[32, 1], offset: ?>>, memref<16x16xf32, strided<[32, 1], offset: ?>>) outs(%ct : memref<16x16xf32, strided<[32, 1], offset: ?>>)
      }
    }
  }

  // Downstream VPU activation -> 1 VPU_OP
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%tmp : memref<32x32xf32>) outs(%out : memref<32x32xf32>) {
  ^bb0(%in: f32, %o: f32):
    %neg = arith.negf %in : f32
    %e = math.exp %neg : f32
    %one = arith.constant 1.0 : f32
    %den = arith.addf %one, %e : f32
    %res = arith.divf %in, %den : f32
    linalg.yield %res : f32
  }
  memref.dealloc %tmp : memref<32x32xf32>
  return
}
