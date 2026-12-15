// RUN: aether-opt %s --aether-to-linalg --aether-linalg-tile=tile-sizes=16,16,16 | FileCheck %s

// CHECK-LABEL: func.func @cf_and_tiled_matmul
// CHECK-NOT: aether.cond
// CHECK-NOT: aether.while
// CHECK-NOT: aether.matmul
// CHECK: scf.if
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice
// CHECK: linalg.matmul
// CHECK: tensor.insert_slice
// CHECK: scf.while
// CHECK: scf.condition
// CHECK: return
module {
  "aether.graph"() ({
  ^bb0(%pred: !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"cpu", 0>>,
       %x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
       %w: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
       %ch: !aether.chain):
    %r:2 = "aether.cond"(%pred) ({
      %mm = aether.matmul %x, %w : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
      aether.yield %mm, %ch : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain
    }, {
      %act = aether.relu %x : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
      aether.yield %act, %ch : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain
    }) : (!aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"cpu", 0>>) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain)

    %wres:2 = "aether.while"(%r#0, %r#1) ({
    ^cond(%s: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, %c: !aether.chain):
      aether.yield %pred : !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"cpu", 0>>
    }, {
    ^body(%s: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, %c: !aether.chain):
      %nxt = aether.add %s, %x : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
      aether.yield %nxt, %c : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain
    }) : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain)

    aether.output %wres#0, %wres#1 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>, !aether.chain
  }) {
    sym_name = "cf_and_tiled_matmul",
    function_type = (
      !aether.tensor<#aether_sh.shape<[]>, i1, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
      !aether.chain
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
      !aether.chain
    ),
    sym_params = []
  } : () -> ()
}
