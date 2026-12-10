// RUN: aether-opt %s --aether-opt-pipeline | FileCheck %s

// CHECK: aether.weight_plan = [{axis = 1 : i64, dst = "fused::mlp.gate.weight|mlp.up.weight", op = "concat", sources = ["mlp.gate.weight", "mlp.up.weight"]}]
// CHECK: aether.constant.external "fused::mlp.gate.weight|mlp.up.weight"
// CHECK-SAME: #aether_sh.const<16>, #aether_sh.const<64>
// CHECK: aether.matmul
// CHECK-NOT: aether.matmul
// CHECK: aether.slice
// CHECK-SAME: end = 32 : i64, start = 0 : i64
// CHECK: aether.slice
// CHECK-SAME: end = 64 : i64, start = 32 : i64
// CHECK: aether.silu
// CHECK: aether.mul
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %wg = aether.constant.external "mlp.gate.weight" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %wu = aether.constant.external "mlp.up.weight" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %g = aether.matmul %x, %wg :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %u = aether.matmul %x, %wu :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %gs = aether.silu %g :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %y = aether.mul %gs, %u :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "fuse_swiglu_gate_up",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
