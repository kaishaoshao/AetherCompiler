// RUN: aether-opt %s --aether-opt-pipeline --aether-to-linalg | FileCheck %s

// CHECK-LABEL: func.func @frontier_handoff
// CHECK-SAME: aether.num_user_inputs = 2 : i64
// CHECK-SAME: aether.weight_args = ["norm.w", "proj.qw#transpose_1_0", "proj.sc#transpose_1_0", "moe.experts#transpose_0_2_1"]
// CHECK-NOT: !aether.
// CHECK-NOT: aether.rms_norm
// CHECK-NOT: aether.quant
// CHECK-NOT: aether.grouped_matmul
// CHECK: math.rsqrt
// CHECK: arith.shli
// CHECK: arith.bitcast
// CHECK: linalg.matmul
// CHECK: scf.for
// CHECK: scf.if
// CHECK: tensor.extract_slice
// CHECK: tensor.insert_slice
// CHECK: return
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       %offs: !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>,
       %ch: !aether.chain):
    aether.assume "M" "ge" 1
    %nw = aether.constant.external "norm.w" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %xn = aether.rms_norm %x, %nw {eps = 1.000000e-06 : f32} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>

    %qw = aether.constant.external "proj.qw" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, i8, #aether.device<"npu", 0>>
    %sc = aether.constant.external "proj.sc" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>
    %wd = "aether.quant.dequantize"(%qw, %sc) {
      bits = 8 : i64,
      group_shape = array<i64: 8, 16>,
      scheme = "fp8_ue8m0"
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, i8, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>]>, !aether.fp8_e8m0fnu, #aether.device<"npu", 0>>)
      -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>
    %wt = aether.transpose %wd {perm = array<i64: 1, 0>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %h = aether.matmul %xn, %wt :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>

    %ew = aether.constant.external "moe.experts" :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<24>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    %ewt = aether.transpose %ew {perm = array<i64: 0, 2, 1>} :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<24>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>> ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>, #aether_sh.const<24>]>, f32, #aether.device<"npu", 0>>
    %y = aether.grouped_matmul %h, %ewt, %offs :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>, #aether_sh.const<24>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<24>]>, f32, #aether.device<"npu", 0>>
    aether.output %y, %ch : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<24>]>, f32, #aether.device<"npu", 0>>, !aether.chain
  }) {
    sym_name = "frontier_handoff",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<5>]>, i32, #aether.device<"npu", 0>>,
      !aether.chain
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"M">, #aether_sh.const<24>]>, f32, #aether.device<"npu", 0>>,
      !aether.chain
    ),
    sym_params = ["M"]
  } : () -> ()
}
