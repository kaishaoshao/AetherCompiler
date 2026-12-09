// RUN: not aether-opt %s 2>&1 | FileCheck %s
// CHECK: aether.matmul contraction dimension mismatch

module {
  "aether.graph"() ({
  ^bb0(%a: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
       %b: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether.matmul %a, %b : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "invalid_matmul_k",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<8>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
