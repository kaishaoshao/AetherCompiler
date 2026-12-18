// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK-NOT: aether_r.reshape
// CHECK-NOT: aether_r.transpose
// CHECK: aether.reshape
// CHECK-SAME: #aether_sh.const<4>
// CHECK: aether.transpose
// CHECK-SAME: perm = array<i64: 0, 2, 1>
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether_r.reshape %x :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<-1>, #aether_sh.const<2>]>, f32, #aether.device<"npu", 0>>
    %1 = aether_r.transpose %0 {perm = array<i64: 0, -1, 1>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<-1>, #aether_sh.const<2>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
    aether.output %1 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "reshape_and_transpose",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
