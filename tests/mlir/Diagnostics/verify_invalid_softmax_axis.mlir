// RUN: not aether-opt %s 2>&1 | FileCheck %s
// CHECK: aether.softmax axis must be normalized in [0, rank)

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether.softmax %x {axis = -1 : i64} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "invalid_softmax_axis",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
