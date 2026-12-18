// RUN: aether-opt %s --aether-opt-pipeline | FileCheck %s

// CHECK: aether.weight_plan = [{dst = "fc.weight#transpose_1_0", op = "transpose", perm = array<i64: 1, 0>, sources = ["fc.weight"]}]
// CHECK-NOT: aether.transpose
// CHECK: aether.constant.external "fc.weight#transpose_1_0"
// CHECK-SAME: #aether_sh.const<16>, #aether_sh.const<32>
// CHECK: aether.matmul
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %w = aether.constant.external "fc.weight" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %wt = aether.transpose %w {perm = array<i64: 1, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %y = aether.matmul %x, %wt :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "fold_weight_transpose",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
