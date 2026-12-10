// RUN: aether-opt %s --aether-frontend-pipeline --aether-to-linalg | FileCheck %s

// CHECK-NOT: aether.
// CHECK: func.func @mlp_block(%arg0: tensor<?x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<?x32xf32>) -> tensor<?x32xf32>
// CHECK: linalg.fill
// CHECK: linalg.matmul
// CHECK: linalg.generic
// CHECK: arith.addf
// CHECK: linalg.generic
// CHECK: math.exp
// CHECK: return
module {
  "aether.graph"() ({
  ^bb0(
    %x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
    %w: !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    %b: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
  ):
    %mm = aether.matmul %x, %w :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %add = aether.add %mm, %b :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %act = aether.silu %add :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    aether.output %act : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "mlp_block",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
