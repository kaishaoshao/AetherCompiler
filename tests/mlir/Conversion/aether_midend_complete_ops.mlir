// RUN: aether-opt %s --aether-to-linalg | FileCheck %s

// CHECK-NOT: aether.rebind
// CHECK-NOT: aether.call
// CHECK-NOT: aether.custom
// CHECK-NOT: aether.broadcast_to
// CHECK-NOT: aether.quant.dequantize
// CHECK-NOT: !aether.

#dev = #aether.device<"cpu", 0>
#symB = #aether_sh.sym<"B">
#symM = #aether_sh.sym<"M">
!t_2d = !aether.tensor<#aether_sh.shape<[#symM, #aether_sh.const<8>]>, f32, #dev>
!t_3d_a = !aether.tensor<#aether_sh.shape<[#symB, #symM, #aether_sh.const<8>]>, f32, #dev>
!t_w_kn = !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<4>]>, f32, #dev>
!t_w_bkn = !aether.tensor<#aether_sh.shape<[#symB, #aether_sh.const<8>, #aether_sh.const<4>]>, f32, #dev>
!t_3d_out = !aether.tensor<#aether_sh.shape<[#symB, #symM, #aether_sh.const<4>]>, f32, #dev>
!t_mx_q = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, ui8, #dev>
!t_mx_s = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<1>]>, ui8, #dev>
!t_mx_out = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>]>, f32, #dev>
!t_awq_q = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<2>]>, i32, #dev>
!t_awq_z = !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<2>]>, i32, #dev>
!t_awq_s = !aether.tensor<#aether_sh.shape<[#aether_sh.const<2>, #aether_sh.const<16>]>, f32, #dev>
!t_awq_out = !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #dev>

module {
  // CHECK: func.func private @aether_custom_vendor_my_op(memref<?x8xf32>, memref<?x8xf32>)
  // CHECK-SAME: aether.custom_params = {scale = 2 : i64}
  // CHECK-SAME: aether.custom_symbol = "vendor.my_op"
  // CHECK-SAME: llvm.emit_c_interface

  // CHECK-LABEL: func.func @callee_id
  "aether.graph"() ({
  ^bb0(%x: !t_2d):
    aether.output %x : !t_2d
  }) {
    sym_name = "callee_id",
    function_type = (!t_2d) -> (!t_2d),
    sym_params = ["M"],
    aether.num_user_inputs = 1 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @test_rebind_call_custom
  // CHECK: call @callee_id
  // CHECK: memref.alloc
  // CHECK: call @aether_custom_vendor_my_op
  // CHECK-SAME: aether.custom_symbol = "vendor.my_op"
  // CHECK: bufferization.to_tensor
  "aether.graph"() ({
  ^bb0(%x: !t_2d):
    %r = aether.rebind %x : !t_2d -> !t_2d
    %c = aether.call @callee_id(%r) : (!t_2d) -> !t_2d
    %u = "aether.custom"(%c) <{symbol = "vendor.my_op", parameters = {scale = 2 : i64}}> : (!t_2d) -> !t_2d
    aether.output %u : !t_2d
  }) {
    sym_name = "test_rebind_call_custom",
    function_type = (!t_2d) -> (!t_2d),
    sym_params = ["M"],
    aether.num_user_inputs = 1 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @test_folded_bcast_matmul
  // CHECK: linalg.generic
  // CHECK-SAME: aether.folded_broadcast_rhs = true
  "aether.graph"() ({
  ^bb0(%a: !t_3d_a, %w: !t_w_kn):
    %wb = aether.broadcast_to %w : !t_w_kn -> !t_w_bkn
    %y = aether.matmul %a, %wb : (!t_3d_a, !t_w_bkn) -> !t_3d_out
    aether.output %y : !t_3d_out
  }) {
    sym_name = "test_folded_bcast_matmul",
    function_type = (!t_3d_a, !t_w_kn) -> (!t_3d_out),
    sym_params = ["B", "M"],
    aether.num_user_inputs = 2 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @test_mxfp4_dequant
  // CHECK: linalg.generic
  // CHECK: arith.bitcast
  // CHECK: arith.shrui
  // CHECK: arith.mulf
  "aether.graph"() ({
  ^bb0(%q: !t_mx_q, %s: !t_mx_s):
    %w = "aether.quant.dequantize"(%q, %s) <{bits = 4 : i64, group_shape = array<i64: 1, 32>, scheme = "mxfp4"}>
        : (!t_mx_q, !t_mx_s) -> !t_mx_out
    aether.output %w : !t_mx_out
  }) {
    sym_name = "test_mxfp4_dequant",
    function_type = (!t_mx_q, !t_mx_s) -> (!t_mx_out),
    sym_params = [],
    aether.num_user_inputs = 2 : i64
  } : () -> ()

  // CHECK-LABEL: func.func @test_awq_int4_dequant
  // CHECK: linalg.generic
  // CHECK: arith.shrui
  // CHECK: arith.subf
  // CHECK: arith.mulf
  "aether.graph"() ({
  ^bb0(%q: !t_awq_q, %s: !t_awq_s, %z: !t_awq_z):
    %w = "aether.quant.dequantize"(%q, %s, %z) <{bits = 4 : i64, group_shape = array<i64: 2>, scheme = "awq_int4"}>
        : (!t_awq_q, !t_awq_s, !t_awq_z) -> !t_awq_out
    aether.output %w : !t_awq_out
  }) {
    sym_name = "test_awq_int4_dequant",
    function_type = (!t_awq_q, !t_awq_s, !t_awq_z) -> (!t_awq_out),
    sym_params = [],
    aether.num_user_inputs = 3 : i64
  } : () -> ()
}
