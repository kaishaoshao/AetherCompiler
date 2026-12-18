// RUN: aether-opt %s --aether-simplify-constraints | FileCheck %s

// CHECK: aether.assume "seq_len" "divisible_by" 16
// CHECK: aether.assume "batch" "ge" 1
// CHECK-NOT: ceildiv
// CHECK-NOT: max
// CHECK: aether.silu
// CHECK-SAME: #aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.expr<"max", #aether_sh.sym<"batch">, #aether_sh.const<1>>, #aether_sh.expr<"mul", #aether_sh.expr<"ceildiv", #aether_sh.sym<"seq_len">, #aether_sh.const<16>>, #aether_sh.const<16>>]>, f32, #aether.device<"npu", 0>>):
    aether.assume "seq_len" "divisible_by" 16
    aether.assume "batch" "ge" 1
    %y = aether.silu %x : !aether.tensor<#aether_sh.shape<[#aether_sh.expr<"max", #aether_sh.sym<"batch">, #aether_sh.const<1>>, #aether_sh.expr<"mul", #aether_sh.expr<"ceildiv", #aether_sh.sym<"seq_len">, #aether_sh.const<16>>, #aether_sh.const<16>>]>, f32, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.expr<"max", #aether_sh.sym<"batch">, #aether_sh.const<1>>, #aether_sh.expr<"mul", #aether_sh.expr<"ceildiv", #aether_sh.sym<"seq_len">, #aether_sh.const<16>>, #aether_sh.const<16>>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "divisible_align",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.expr<"max", #aether_sh.sym<"batch">, #aether_sh.const<1>>, #aether_sh.expr<"mul", #aether_sh.expr<"ceildiv", #aether_sh.sym<"seq_len">, #aether_sh.const<16>>, #aether_sh.const<16>>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.expr<"max", #aether_sh.sym<"batch">, #aether_sh.const<1>>, #aether_sh.expr<"mul", #aether_sh.expr<"ceildiv", #aether_sh.sym<"seq_len">, #aether_sh.const<16>>, #aether_sh.const<16>>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch", "seq_len"]
  } : () -> ()
}
