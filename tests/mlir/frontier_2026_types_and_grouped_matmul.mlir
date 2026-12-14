// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK: !aether.fp4_e2m1fn
// CHECK: !aether.fp8_e8m0fnu
// CHECK: aether.quant.dequantize
// CHECK: aether.grouped_matmul
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %offs: !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>):
    %qw_fp4 = aether.constant.external "mxfp4.weight" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, !aether.fp4_e2m1fn, #aether.device<"npu", 0>>
    %sc_e8m0 = aether.constant.external "mxfp4.scale" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<2>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>
    %w_deq = "aether.quant.dequantize"(%qw_fp4, %sc_e8m0) {
      bits = 4 : i64,
      group_shape = array<i64: 1, 32>,
      scheme = "mxfp4"
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, !aether.fp4_e2m1fn, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<2>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>)
      -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>
    %h = aether.matmul %x, %w_deq :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>
    %experts = aether.constant.external "moe.experts.w" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>
    %y = aether.grouped_matmul %h, %experts, %offs :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>
  }) {
    sym_name = "frontier_2026_primitives",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
    sym_params = ["M"]
  } : () -> ()
}
