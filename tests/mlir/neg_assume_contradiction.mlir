// CHECK: contradictory aether.assume bounds for symbol 'batch'
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    aether.assume "batch" "ge" 32
    aether.assume "batch" "le" 16
    aether.output %x : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "bad_assume",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
