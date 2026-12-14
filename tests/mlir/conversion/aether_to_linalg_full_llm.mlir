// RUN: aether-opt %s --aether-to-linalg | FileCheck %s

// CHECK-LABEL: func.func @full_llm_ops
// CHECK-SAME: aether.num_user_inputs = 1 : i64
// CHECK-NOT: !aether.
// CHECK-NOT: aether.embedding
// CHECK-NOT: aether.layer_norm
// CHECK-NOT: aether.softmax
// CHECK-NOT: aether.gelu
// CHECK: tensor.extract
// CHECK: math.rsqrt
// CHECK: math.tanh
// CHECK: math.exp
// CHECK: return
module {
  "aether.graph"() ({
  ^bb0(%ids: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">]>, i64, #aether.device<"npu", 0>>,
       %ch: !aether.chain):
    %tbl = aether.constant.external "emb.w" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %x = aether.embedding %ids, %tbl :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">]>, i64, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %lnw = aether.constant.external "ln.w" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %lnb = aether.constant.external "ln.b" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %xn = "aether.layer_norm"(%x, %lnw, %lnb) {eps = 1.000000e-05 : f32} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %g = aether.gelu %xn {approximate = "tanh"} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %sm = aether.softmax %g {axis = 1 : i64} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    aether.output %sm, %ch :
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>, !aether.chain
  }) {
    sym_name = "full_llm_ops",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">]>, i64, #aether.device<"npu", 0>>,
      !aether.chain
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"S">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.chain
    ),
    sym_params = ["S"]
  } : () -> ()
}
