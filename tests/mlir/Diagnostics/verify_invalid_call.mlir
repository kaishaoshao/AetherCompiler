// CHECK: aether.call references unknown aether.graph @missing_block
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    %y = aether.call @missing_block(%x) : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "bad_call",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
