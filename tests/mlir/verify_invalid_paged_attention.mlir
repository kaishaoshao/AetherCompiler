// CHECK: aether.paged_attention num_heads must be divisible by num_kv_heads
module {
  "aether.graph"() ({
  ^bb0(%q: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %kc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %vc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %bt: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>,
       %ctx: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>]>, i32, #aether.device<"npu", 0>>,
       %cu: !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>]>, i32, #aether.device<"npu", 0>>,
       %ch0: !aether.chain):
    %out, %ch1 = "aether.paged_attention"(%q, %kc, %vc, %bt, %ctx, %cu, %ch0) {
      causal = true,
      scale = 2.500000e-01 : f32
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
         !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
         !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>]>, i32, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>]>, i32, #aether.device<"npu", 0>>,
         !aether.chain) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain)
    aether.output %out, %ch1 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
  }) {
    sym_name = "bad_paged_attn",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>]>, i32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>]>, i32, #aether.device<"npu", 0>>,
      !aether.chain
    ) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<7>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain),
    sym_params = []
  } : () -> ()
}
