// CHECK: aether.cond else-branch yield 0 type mismatch
module {
  "aether.graph"() ({
  ^bb0(%pred: !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>,
       %x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
       %y: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %r = "aether.cond"(%pred) ({
      aether.yield %x : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    }, {
      aether.yield %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    }) : (!aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    aether.output %r : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "bad_cond",
    function_type = (
      !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
