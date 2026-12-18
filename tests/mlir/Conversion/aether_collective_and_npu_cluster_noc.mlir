// RUN: aether-opt %s --aether-to-linalg --aether-emit-npu-cmdstream="target=generic-npu-sram256k num-cores=4 noc-bw-gbs=256 noc-topology=ring" | FileCheck %s

// 1) Multi-card collective lowering preserves canonical collective_kind/lanes/bytes attrs
// CHECK-LABEL: func.func @collective_lower_all3
// CHECK: aether.collective_bytes = 256 : i64
// CHECK-SAME: aether.collective_kind = "all_reduce"
// CHECK-SAME: aether.collective_lanes = 2 : i64
// CHECK: aether.collective_bytes = 512 : i64
// CHECK-SAME: aether.collective_kind = "all_gather"
// CHECK-SAME: aether.collective_lanes = 2 : i64
// CHECK: aether.collective_bytes = 256 : i64
// CHECK-SAME: aether.collective_kind = "all_to_all"
// CHECK-SAME: aether.collective_lanes = 2 : i64

// 2) Post-bufferize collective + tiled GEMM emits NOC commands and 4-core cluster metadata
// CHECK-LABEL: func.func @npu_cluster_4c_noc
// CHECK-SAME: aether.npu_cluster_cores = 4 : i64
// CHECK-SAME: aether.npu_noc_cmds = 1 : i64
// CHECK-SAME: aether.npu_total_noc_bytes = 65536 : i64

module {
  "aether.graph"() ({
  ^bb0(%a0: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       %a1: !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>):
    %r0, %r1 = "aether.collective.all_reduce"(%a0, %a1) {reduce_op = "sum"} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>) ->
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>)
    %g0, %g1 = "aether.collective.all_gather"(%r0, %r1) {axis = 1 : i64} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>) ->
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 1>>)
    %e0, %e1 = "aether.collective.all_to_all"(%r0, %r1) {concat_axis = 0 : i64, split_axis = 0 : i64} :
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>) ->
      (!aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
       !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>)
    aether.output %g0, %e0 :
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
  }) {
    sym_name = "collective_lower_all3",
    function_type = (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 1>>
    ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<32>]>, f32, #aether.device<"npu", 0>>,
      !aether.tensor<#aether_sh.shape<[#aether_sh.const<4>, #aether_sh.const<16>]>, f32, #aether.device<"npu", 0>>
    ),
    sym_params = []
  } : () -> ()

  func.func @npu_cluster_4c_noc(%a: memref<64x256xf32>, %b: memref<64x256xf32>, %out: memref<64x256xf32>) {
    linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%a, %b : memref<64x256xf32>, memref<64x256xf32>) outs(%out : memref<64x256xf32>) attrs = {
      aether.collective_bytes = 65536 : i64,
      aether.collective_kind = "all_reduce",
      aether.collective_lanes = 4 : i64
    } {
    ^bb0(%in0: f32, %in1: f32, %o: f32):
      %s = arith.addf %in0, %in1 : f32
      linalg.yield %s : f32
    }
    return
  }
}
