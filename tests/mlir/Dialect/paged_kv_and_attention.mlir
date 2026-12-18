// RUN: aether-opt %s --aether-frontend-pipeline | FileCheck %s

// CHECK: aether.paged_kv_write
// CHECK: aether.paged_attention
// CHECK-SAME: causal = true
module {
  "aether.graph"() ({
  ^bb0(%q: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %k: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %v: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %kc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %vc: !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       %slots: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"npu", 0>>,
       %bt: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<8>]>, i32, #aether.device<"npu", 0>>,
       %ctx: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"npu", 0>>,
       %cu: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"npu", 0>>,
       %ch0: !aether.chain):
    %ch1 = "aether.paged_kv_write"(%k, %v, %kc, %vc, %slots, %ch0) :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"npu", 0>>,
       !aether.chain) -> !aether.chain
    %out, %ch2 = "aether.paged_attention"(%q, %kc, %vc, %bt, %ctx, %cu, %ch1) {
      causal = true,
      scale = 1.250000e-01 : f32
    } : (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
         !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
         !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<8>]>, i32, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"npu", 0>>,
         !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"npu", 0>>,
         !aether.chain) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>, !aether.chain)
    aether.output %out, %ch2 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>, !aether.chain
  }) {
    sym_name = "paged_gqa_step",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.buffer<#aether_sh.shape<[#aether_sh.const<64>, #aether_sh.const<16>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">]>, i32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">, #aether_sh.const<8>]>, i32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs">]>, i32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_seqs_p1">]>, i32, #aether.device<"npu", 0>>,
      !aether.chain
    ) -> (!aether.tensor<#aether_sh.shape<[#aether_sh.sym<"num_tokens">, #aether_sh.const<8>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>, !aether.chain),
    sym_params = ["num_tokens", "num_seqs", "num_seqs_p1"]
  } : () -> ()
}
