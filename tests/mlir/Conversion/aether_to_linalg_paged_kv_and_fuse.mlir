// RUN: aether-opt %s --aether-to-linalg --aether-linalg-fuse --canonicalize --cse | FileCheck %s

// CHECK-LABEL: func.func @paged_kv_and_fused_swiglu
// CHECK-SAME: memref<16x4x2x8xf32>
// CHECK-SAME: memref<16x4x2x8xf32>
// CHECK-NOT: aether.paged_kv_write
// CHECK-NOT: aether.paged_attention
// CHECK-NOT: aether.chain
// CHECK: memref.store
// CHECK: memref.alloc
// CHECK: math.exp
// CHECK: bufferization.to_tensor
// CHECK: linalg.generic
// CHECK: math.exp
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: return
module {
  "aether.graph"() ({
  ^bb0(%q: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %k: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %v: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %kc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %vc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %slot: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"cpu", 0>>,
       %bt: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<4>]>, i32, #aether.device<"cpu", 0>>,
       %ctx: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"cpu", 0>>,
       %cu: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"cpu", 0>>,
       %up: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %res: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
       %ch0: !aether.chain):
    %ch1 = "aether.paged_kv_write"(%k, %v, %kc, %vc, %slot, %ch0) : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"cpu", 0>>,
      !aether.chain
    ) -> !aether.chain
    %attn, %ch2 = "aether.paged_attention"(%q, %kc, %vc, %bt, %ctx, %cu, %ch1) {scale = 0.35355339 : f32, causal = true} : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<4>]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"cpu", 0>>,
      !aether.chain
    ) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>, !aether.chain)
    // 3 chained elementwise ops -> fused into 1 linalg.generic by --aether-linalg-fuse!
    %act = aether.silu %attn : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>
    %gated = aether.mul %act, %up : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>
    %out = aether.add %gated, %res : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>
    aether.output %out, %ch2 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>, !aether.chain
  }) {
    sym_name = "paged_kv_and_fused_swiglu",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<16>, #aether_sh.const<4>, #aether_sh.const<2>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<4>]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.chain
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<4>, #aether_sh.const<8>]>, f32, #aether.device<"cpu", 0>>,
      !aether.chain
    ),
    sym_params = ["num_tokens", "num_seqs", "num_seqs_p1"]
  } : () -> ()
}
