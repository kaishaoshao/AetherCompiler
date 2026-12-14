// CHECK: aether.grouped_matmul expert_offsets length must equal E + 1 (5), got 4
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<16>]>, bf16, #aether.device<"npu", 0>>,
       %w: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
       %offs: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>):
    %y = aether.grouped_matmul %x, %w, %offs :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<16>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>
  }) {
    sym_name = "bad_grouped_matmul",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<16>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, i32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<32>]>, bf16, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
