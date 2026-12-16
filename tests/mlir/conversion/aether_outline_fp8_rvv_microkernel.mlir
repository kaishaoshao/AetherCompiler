// RUN: aether-opt %s --aether-to-linalg=fuse-dequant-matmul=true | mlir-opt --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' | aether-opt --aether-outline-rvv-microkernel | FileCheck %s

// CHECK-LABEL: func.func private @aether_ukernel_fp8_e4m3_gemm_b128(memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xi8, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>, memref<?x?xf32, strided<[?, 1], offset: ?>>) attributes {llvm.emit_c_interface}

// CHECK-LABEL: func.func @fp8_block128_proj
// CHECK-SAME: aether.outlined_fp8_ukernel_calls = 1 : i64
// CHECK-SAME: aether.outlined_ukernel_calls = 1 : i64
// CHECK: call @aether_ukernel_fp8_e4m3_gemm_b128(
// CHECK-NOT: aether.fused_dequant_gemm
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
       %qw: !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
       %sc: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"cpu", 0>>):
    %w = "aether.quant.dequantize"(%qw, %sc) {
      bits = 8 : i64,
      group_shape = array<i64: 128, 128>,
      scheme = "fp8_block"
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"cpu", 0>>)
      -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f32, #aether.device<"cpu", 0>>
    %y = aether.matmul %x, %w :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<512>]>, f32, #aether.device<"cpu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<512>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "fp8_block128_proj",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f8E4M3FN, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<512>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()
}
