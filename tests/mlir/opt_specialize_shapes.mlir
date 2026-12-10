// RUN: aether-opt %s --aether-specialize-shapes="bindings=batch=1,seq_len=1" | FileCheck %s

// CHECK-NOT: #aether_sh.sym<"batch">
// CHECK-NOT: #aether_sh.sym<"seq_len">
// CHECK-NOT: aether.broadcast_to
// CHECK: sym_params = []
// CHECK: aether.add %arg0, %arg1 : <<[#aether_sh.const<1>, #aether_sh.const<1>, #aether_sh.const<64>]>, f32, <"npu", 0>>
module {
  "aether.graph"() ({
  ^bb0(
    %x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>,
    %b: !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>
  ):
    %0 = aether.broadcast_to %b :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>
    %1 = aether.add %x, %0 :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>
    aether.output %1 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "decode_specialize",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<1>, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<64>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch", "seq_len"]
  } : () -> ()
}
