// RUN: aether-opt %s --aether-opt-pipeline | FileCheck %s

// CHECK: aether.weight_plan
// CHECK-SAME: "layers.0.attn.wq_a.weight#transpose_1_0"
// CHECK-SAME: "layers.0.attn.wq_a.scale#transpose_1_0"
// CHECK-NOT: aether.transpose
// CHECK: aether.constant.external "layers.0.attn.wq_a.weight#transpose_1_0"
// CHECK-SAME: #aether_sh.const<512>, #aether_sh.const<256>
// CHECK-SAME: f8E4M3FN
// CHECK: aether.constant.external "layers.0.attn.wq_a.scale#transpose_1_0"
// CHECK-SAME: #aether_sh.const<8>, #aether_sh.const<2>
// CHECK-SAME: !aether.fp8_e8m0fnu
// CHECK: aether.quant.dequantize
// CHECK-SAME: group_shape = array<i64: 64, 128>
// CHECK-SAME: scheme = "fp8_ue8m0"
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<512>]>, bf16, #aether.device<"npu", 0>>):
    %qw = aether.constant.external "layers.0.attn.wq_a.weight" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f8E4M3FN, #aether.device<"npu", 0>>
    %sc = aether.constant.external "layers.0.attn.wq_a.scale" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>
    %deq = "aether.quant.dequantize"(%qw, %sc) {
      bits = 8 : i64,
      group_shape = array<i64: 128, 64>,
      scheme = "fp8_ue8m0"
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, f8E4M3FN, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>)
      -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, bf16, #aether.device<"npu", 0>>
    %wt = aether.transpose %deq {perm = array<i64: 1, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<512>]>, bf16, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<512>, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    %y = aether.matmul %x, %wt :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<512>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<512>, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
  }) {
    sym_name = "fold_fp8_ue8m0_transpose",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<512>]>, bf16, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"B">, #aether_sh.sym<"S">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
    sym_params = ["B", "S"]
  } : () -> ()
}
