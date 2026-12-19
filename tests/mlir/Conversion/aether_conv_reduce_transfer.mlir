// RUN: aether-opt %s --aether-to-linalg | FileCheck %s

// CHECK-NOT: aether.reduce_sum
// CHECK-NOT: aether.reduce_mean
// CHECK-NOT: aether.conv1d
// CHECK-NOT: aether.conv2d
// CHECK-NOT: aether.transfer
// CHECK-NOT: !aether.

#dev = #aether.device<"cpu", 0>
!t_3x16 = !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>, #aether_sh.const<16>]>, f32, #dev>
!t_3x1 = !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>, #aether_sh.const<1>]>, f32, #dev>
!t_3 = !aether.tensor<#aether_sh.shape<[#aether_sh.const<3>]>, f32, #dev>
!t_c1_in = !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<8>, #aether_sh.const<10>]>, f32, #dev>
!t_c1_w = !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<1>, #aether_sh.const<3>]>, f32, #dev>
!t_c1_b = !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>]>, f32, #dev>
!t_c2_in = !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<3>, #aether_sh.const<5>, #aether_sh.const<5>]>, f32, #dev>
!t_c2_w = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<3>, #aether_sh.const<3>, #aether_sh.const<3>]>, f32, #dev>
!t_c2_b = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #dev>
!t_c2_out = !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>, #aether_sh.const<4>, #aether_sh.const<3>, #aether_sh.const<3>]>, f32, #dev>
!t_2x7 = !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<7>]>, f32, #dev>

module {
  // CHECK-LABEL: func.func @fn_reduce_sum
  // CHECK: linalg.fill
  // CHECK: linalg.generic
  // CHECK: arith.addf
  "aether.graph"() ({
  ^bb0(%x: !t_3x16):
    %s = aether.reduce_sum %x {axis = 1 : i64, keepdims = true} : !t_3x16 -> !t_3x1
    aether.output %s : !t_3x1
  }) {
    sym_name = "fn_reduce_sum",
    function_type = (!t_3x16) -> (!t_3x1),
    sym_params = [],
    aether.num_user_inputs = 1 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @fn_reduce_mean
  // CHECK: linalg.fill
  // CHECK: linalg.generic
  // CHECK: arith.addf
  // CHECK: arith.divf
  "aether.graph"() ({
  ^bb0(%x: !t_3x16):
    %m = aether.reduce_mean %x {axis = 1 : i64, keepdims = false} : !t_3x16 -> !t_3
    aether.output %m : !t_3
  }) {
    sym_name = "fn_reduce_mean",
    function_type = (!t_3x16) -> (!t_3),
    sym_params = [],
    aether.num_user_inputs = 1 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @fn_conv1d_dw
  // CHECK: linalg.generic
  // CHECK-SAME: aether.semantic_op = "conv1d"
  // CHECK: scf.for
  // CHECK: arith.mulf
  // CHECK: arith.addf
  "aether.graph"() ({
  ^bb0(%x: !t_c1_in, %w: !t_c1_w, %b: !t_c1_b):
    %y = "aether.conv1d"(%x, %w, %b) <{stride = 1 : i64, padding = 1 : i64, dilation = 1 : i64, groups = 8 : i64}> : (!t_c1_in, !t_c1_w, !t_c1_b) -> !t_c1_in
    aether.output %y : !t_c1_in
  }) {
    sym_name = "fn_conv1d_dw",
    function_type = (!t_c1_in, !t_c1_w, !t_c1_b) -> (!t_c1_in),
    sym_params = [],
    aether.num_user_inputs = 3 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @fn_conv2d
  // CHECK: linalg.generic
  // CHECK-SAME: aether.semantic_op = "conv2d"
  // CHECK: scf.for
  // CHECK: arith.mulf
  // CHECK: arith.addf
  "aether.graph"() ({
  ^bb0(%x: !t_c2_in, %w: !t_c2_w, %b: !t_c2_b):
    %y = "aether.conv2d"(%x, %w, %b) <{stride = array<i64: 2, 2>, padding = array<i64: 1, 1>, dilation = array<i64: 1, 1>, groups = 1 : i64}> : (!t_c2_in, !t_c2_w, !t_c2_b) -> !t_c2_out
    aether.output %y : !t_c2_out
  }) {
    sym_name = "fn_conv2d",
    function_type = (!t_c2_in, !t_c2_w, !t_c2_b) -> (!t_c2_out),
    sym_params = [],
    aether.num_user_inputs = 3 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @fn_transfer
  // CHECK: linalg.generic
  // CHECK-SAME: aether.semantic_op = "transfer"
  "aether.graph"() ({
  ^bb0(%x: !t_2x7):
    %y = aether.transfer %x : !t_2x7 -> !t_2x7
    aether.output %y : !t_2x7
  }) {
    sym_name = "fn_transfer",
    function_type = (!t_2x7) -> (!t_2x7),
    sym_params = [],
    aether.num_user_inputs = 1 : i64
  } : () -> ()
}
