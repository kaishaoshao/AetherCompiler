// RUN: aether-opt %s --aether-to-linalg='flash-attention=true flash-br=32 flash-bc=32' --aether-linalg-fuse --canonicalize | mlir-opt --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' | aether-opt --aether-outline-cuda-kernels | FileCheck %s

// CHECK-DAG: func.func private @aether_cuda_gemm_f32_zero(
// CHECK-DAG: func.func private @aether_cuda_rmsnorm_f32(
// CHECK-DAG: func.func private @aether_cuda_swiglu_f32(
// CHECK-DAG: func.func private @aether_cuda_softmax_f32(
// CHECK-DAG: func.func private @aether_cuda_flash_attention_f32(

// CHECK-LABEL: func.func @cuda_full_ops_block
// CHECK-SAME: aether.outlined_cuda_flash_attn_calls = 1 : i64
// CHECK-SAME: aether.outlined_cuda_fp32_calls = 3 : i64
// CHECK-SAME: aether.outlined_cuda_rmsnorm_calls = 1 : i64
// CHECK-SAME: aether.outlined_cuda_softmax_calls = 1 : i64
// CHECK-SAME: aether.outlined_cuda_swiglu_calls = 1 : i64
// CHECK: call @aether_cuda_rmsnorm_f32(
// CHECK: call @aether_cuda_gemm_f32_zero(
// CHECK: call @aether_cuda_swiglu_f32(
// CHECK: call @aether_cuda_softmax_f32(
// CHECK: call @aether_cuda_flash_attention_f32(
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %wn: !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %wg: !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
       %wu: !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
       %wd: !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %q: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
       %kt: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       %v: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>):
    %xn = aether.rms_norm %x, %wn {eps = 1.000000e-06 : f32} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %g = aether.matmul %xn, %wg :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    %u = aether.matmul %xn, %wu :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    %gs = "aether.silu"(%g) : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    %gu = "aether.mul"(%gs, %u) : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>, !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>
    %mlp = aether.matmul %gu, %wd :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %probs = "aether.softmax"(%mlp) {axis = 1 : i64} : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %qk = aether.matmul %q, %kt :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %qks = "aether.scale"(%qk) {factor = 0.176776692 : f32} : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %attn_p = "aether.softmax"(%qks) {axis = 2 : i64} : (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>
    %attn = aether.matmul %attn_p, %v :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>) ->
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
    aether.output %probs, %attn :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
  }) {
    sym_name = "cuda_full_ops_block",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<128>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<128>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<32>, #aether_sh.const<64>]>, f32, #aether.device<"cpu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<64>, #aether_sh.const<32>]>, f32, #aether.device<"cpu", 0>>
    ),
    sym_params = []
  } : () -> ()
}
