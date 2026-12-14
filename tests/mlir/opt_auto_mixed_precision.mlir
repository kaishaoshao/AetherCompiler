// RUN: aether-opt %s --aether-auto-mixed-precision='dtype=bf16' --aether-elim-identity | FileCheck %s

// CHECK: aether.rms_norm
// CHECK-SAME: f32
// CHECK: aether.cast
// CHECK-SAME: bf16
// CHECK: aether.matmul
// CHECK-SAME: bf16
// CHECK: aether.cast
// CHECK-SAME: -> <<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %wn = aether.constant.external "norm.w" : !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %w = aether.constant.external "fc.w" : !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %n = aether.rms_norm %x, %wn {eps = 1.000000e-06 : f32} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %y = aether.matmul %n, %w :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "amp_bf16",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
