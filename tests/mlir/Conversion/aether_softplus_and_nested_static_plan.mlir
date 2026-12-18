// RUN: aether-opt %s --aether-to-linalg --aether-static-memory-plan="target=generic-npu-sram256k" | FileCheck %s

// 1) aether.custom "softplus" lowers to overflow-free max(x,0) + log(1 + exp(-|x|))
// CHECK-LABEL: func.func @softplus_lowering
// CHECK-NOT: aether.custom
// CHECK: linalg.generic
// CHECK: arith.maximumf
// CHECK: math.absf
// CHECK: math.exp
// CHECK: math.log

// 2) Non-escaping static memref.alloc inside scf.while is packed into static .bss workspace
// CHECK-LABEL: func.func @nested_while_static_plan
// CHECK-SAME: aether.workspace_num_buffers = 1 : i64
// CHECK-NOT: memref.alloc
// CHECK: scf.while
// CHECK: memref.view

module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>):
    %y = "aether.custom"(%x) {parameters = {}, symbol = "softplus"} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>
    aether.output %y : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "softplus_lowering",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()

  func.func @nested_while_static_plan(%out: memref<16xf32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant 1.0 : f32
    %res = scf.while (%i = %n) : (i32) -> i32 {
      %cond = arith.cmpi sgt, %i, %c0 : i32
      scf.condition(%cond) %i : i32
    } do {
    ^bb0(%cur: i32):
      %scratch = memref.alloc() : memref<16xf32>
      linalg.fill ins(%cst : f32) outs(%scratch : memref<16xf32>)
      memref.copy %scratch, %out : memref<16xf32> to memref<16xf32>
      memref.dealloc %scratch : memref<16xf32>
      %next = arith.subi %cur, %c1 : i32
      scf.yield %next : i32
    }
    return
  }
}
