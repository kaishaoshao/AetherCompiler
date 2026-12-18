// RUN: not aether-opt %s 2>&1 | FileCheck %s
// CHECK: aether.reshape forbids negative/inferred (-1) dims

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether.reshape %x :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<-1>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<-1>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "invalid_reshape_neg1",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<-1>, #aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
