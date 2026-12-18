// RUN: not aether-opt %s 2>&1 | FileCheck %s
// CHECK: aether.transpose requires a valid non-negative permutation

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether.transpose %x {perm = array<i64: 0, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "invalid_transpose_perm",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
