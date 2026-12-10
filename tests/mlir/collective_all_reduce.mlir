// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK: "aether.collective.all_reduce"
// CHECK-SAME: reduce_op = "sum"
// CHECK: aether.output
module {
  "aether.graph"() ({
  ^bb0(
    %x0: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    %x1: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>
  ):
    %r0, %r1 = "aether.collective.all_reduce"(%x0, %x1) <{reduce_op = "sum"}> :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>) ->
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>)
    aether.output %r0, %r1 :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>
  }) {
    sym_name = "two_npu_all_reduce",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>
    ),
    sym_params = ["batch"]
  } : () -> ()
}
