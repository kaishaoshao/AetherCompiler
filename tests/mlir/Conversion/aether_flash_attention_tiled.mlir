// RUN: aether-opt %s --aether-to-linalg='flash-attention=true flash-br=32 flash-bc=32' | FileCheck %s

// Verify Online-Softmax Tiled FlashAttention eliminates [8, 256, 256] O(S^2) score/prob/broadcast-mask
// tensors and emits ONLY tiny 32x32 (4 KB) stack/SRAM tile buffers!
// CHECK-LABEL: func.func @mha_flash_256
// CHECK-SAME: aether.flash_attention_ops = 1 : i64
// CHECK-SAME: aether.flash_attention_saved_score_bytes = 4194304 : i64
// CHECK-SAME: aether.flash_attention_tile_bc = 32 : i64
// CHECK-SAME: aether.flash_attention_tile_br = 32 : i64
// CHECK-NOT: tensor<8x256x256xf32>
// CHECK-NOT: memref<8x256x256xf32>
// CHECK: memref.alloc() : memref<8x256x64xf32>
// CHECK: memref.alloca() : memref<32x32xf32>
// CHECK: memref.alloca() : memref<32xf32>
// CHECK: memref.alloca() : memref<32xf32>
// CHECK: math.exp
module {
  "aether.graph"() ({
  ^bb0(%q: !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %kt: !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<64>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
       %v: !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %mask: !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>):
    %s0 = aether.matmul %q, %kt :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<64>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    %s1 = "aether.scale"(%s0) {factor = 0.125 : f32} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    %mb = "aether.broadcast_to"(%mask) :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    %s2 = "aether.add"(%s1, %mb) :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    %p = "aether.softmax"(%s2) {axis = 2 : i64} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    %out = aether.matmul %p, %v :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    aether.output %out : !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "mha_flash_256",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<64>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<256>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<8>, #aether_sh.const<256>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()
}
