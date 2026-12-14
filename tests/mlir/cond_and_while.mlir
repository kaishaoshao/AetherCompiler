// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK: "aether.cond"
// CHECK: aether.silu
// CHECK: aether.relu
// CHECK: aether.yield
// CHECK: "aether.while"
// CHECK: aether.add
// CHECK: aether.output
module {
  "aether.graph"() ({
  ^bb0(%pred: !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>,
       %x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %ch: !aether.chain):
    %r:2 = "aether.cond"(%pred) ({
      %a = aether.silu %x : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
      aether.yield %a, %ch : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
    }, {
      %b = aether.relu %x : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
      aether.yield %b, %ch : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
    }) : (!aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain)

    %w:2 = "aether.while"(%r#0, %r#1) ({
    ^cond(%s: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, %c: !aether.chain):
      aether.yield %pred : !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>
    }, {
    ^body(%s: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, %c: !aether.chain):
      %nxt = aether.add %s, %x : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
      aether.yield %nxt, %c : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
    }) : (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain)

    aether.output %w#0, %w#1 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
  }) {
    sym_name = "cf_demo",
    function_type = (
      !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.chain
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.chain
    ),
    sym_params = ["batch"]
  } : () -> ()
}
