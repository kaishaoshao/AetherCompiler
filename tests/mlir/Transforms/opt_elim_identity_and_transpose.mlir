// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK-NOT: aether.broadcast_to
// CHECK-NOT: aether.scale
// CHECK-NOT: aether.transpose
// CHECK: aether.output %arg0
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether.broadcast_to %x :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %1 = aether.scale %0 {factor = 1.000000e+00 : f32} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %2 = aether.transpose %1 {perm = array<i64: 1, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.sym<"batch">]>, f32, #aether.device<"npu", 0>>
    %3 = aether.transpose %2 {perm = array<i64: 1, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.sym<"batch">]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    aether.output %3 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "elim_identity_and_double_transpose",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
