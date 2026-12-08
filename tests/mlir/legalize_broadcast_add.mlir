// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK-LABEL: "aether.graph"() <{function_type =
// CHECK-NOT: aether_r.add
// CHECK: aether.broadcast_to
// CHECK: aether.add
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
       %bias: !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>):
    %0 = aether_r.add %x, %bias : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
  }) {
    sym_name = "broadcast_bias_add",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
    sym_params = ["batch", "seq"]
  } : () -> ()
}
