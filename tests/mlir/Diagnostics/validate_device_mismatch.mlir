// RUN: not aether-opt %s --aether-validate-devices 2>&1 | FileCheck %s

// CHECK: cross-device operand detected
module {
  "aether.graph"() ({
  ^bb0(%x: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
       %y: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 1>>):
    %0 = aether_r.add %x, %y : (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 1>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
    aether.output %0 : !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "bad_cross_device",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 1>>
    ) -> !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>]>, f32, #aether.device<"npu", 0>>,
    sym_params = []
  } : () -> ()
}
