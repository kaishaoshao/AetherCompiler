// RUN: aether-opt %s --aether-to-linalg=fuse-dequant-matmul=true --aether-linalg-tile="target=rv64gcv-v256 enable-microkernel=true" | FileCheck %s

// 1) Fused Zero-Materialization FP8 E4M3FN Block-Quantized Dequant-Matmul:
//    Eliminates intermediate [128, 128] FP32 weight tensor allocation, using a 512B stack row buffer.
// CHECK-LABEL: func.func @fused_fp8_e4m3_block
// CHECK-NOT: linalg.matmul
// CHECK: memref.alloca() : memref<128xf32>
// CHECK: scf.for
// CHECK: arith.bitcast {{.*}} : i32 to f32
// CHECK: memref.store {{.*}} : memref<128xf32>
// CHECK: arith.mulf
// CHECK: arith.addf

// 2) (M, K, N) Broadcast-FMA Microkernel loop interchange inside L1-tiled Matmul:
// CHECK-LABEL: func.func @mkn_broadcast_fma
// CHECK-SAME: aether.microkernel_order = "mkn_broadcast_fma"
// CHECK: scf.for
// CHECK: linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "reduction", "parallel"]
// CHECK: arith.mulf
// CHECK: arith.addf

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
       %qw: !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<128>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
       %sc: !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>]>, f32, #aether.device<"cpu", 0>>):
    %w = "aether.quant.dequantize"(%qw, %sc) {
      bits = 8 : i64,
      group_shape = array<i64: 128, 128>,
      scheme = "fp8_block"
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<128>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>]>, f32, #aether.device<"cpu", 0>>)
      -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    %y = aether.matmul %x, %w :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "fused_fp8_e4m3_block",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<128>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()

  "aether.graph"() ({
  ^bb0(%a: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %b: !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>):
    %c = aether.matmul %a, %b :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    aether.output %c : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "mkn_broadcast_fma",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()
}
