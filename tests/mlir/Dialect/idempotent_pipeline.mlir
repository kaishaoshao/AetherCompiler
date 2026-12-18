// RUN: aether-opt %s --aether-frontend-pipeline --aether-frontend-pipeline | FileCheck %s
// 验证连续运行两次 --aether-frontend-pipeline 保持干净幂等输出。

// CHECK-NOT: aether_r.
// CHECK: aether.broadcast_to
// CHECK: aether.add
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %b: !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>):
    %0 = aether_r.add %x, %b : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "idempotent_add",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
    sym_params = ["batch"]
  } : () -> ()
}
