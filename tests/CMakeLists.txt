add_subdirectory(runtime)

# ==============================================================================
# CTest 集成：C++ Contract 往返 + C99 Runtime + MLIR FileCheck（LLVM 分层目录）
#   tests/mlir/Dialect/      - 正向方言校验、Legalize、控制流、Paged KV
#   tests/mlir/Transforms/   - 前端优化 Pass（水平融合、量化折叠、特化、AMP）
#   tests/mlir/Conversion/   - 中端 AetherToLinalg / 内存规划 / DMA + 可插拔后端
#   tests/mlir/Diagnostics/  - 负向校验与约束矛盾诊断测试
# ==============================================================================
add_test(
  NAME aether_cpp_contract_roundtrip
  COMMAND $<TARGET_FILE:aether-contract-test>
)

add_test(
  NAME aether_c_runtime_api
  COMMAND $<TARGET_FILE:aether-runtime-test> $<TARGET_FILE:aether_mock_kernel>
)
add_test(
  NAME aether_c_serving_engine
  COMMAND $<TARGET_FILE:aether-serving-test> $<TARGET_FILE:aether_mock_kernel>
)

find_program(FILECHECK_BIN NAMES FileCheck-19 FileCheck HINTS "/usr/lib/llvm-19/bin")
find_program(MLIR_OPT_BIN NAMES mlir-opt-19 mlir-opt HINTS "/usr/lib/llvm-19/bin")
if(FILECHECK_BIN)
  # --- 1. Dialect & Frontend Pipeline Tests ---
  set(_dialect_mlir_tests
    legalize_broadcast_add
    legalize_reshape_transpose
    idempotent_pipeline
    collective_all_reduce
    cond_and_while
    frontier_2026_types_and_grouped_matmul
    paged_kv_and_attention
  )
  foreach(_t ${_dialect_mlir_tests})
    add_test(
      NAME mlir_pos_${_t}
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Dialect/${_t}.mlir --aether-frontend-pipeline | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Dialect/${_t}.mlir"
    )
  endforeach()

  add_test(
    NAME mlir_pos_call_and_inline
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Dialect/call_and_inline.mlir --aether-frontend-pipeline --aether-inline-calls | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Dialect/call_and_inline.mlir"
  )

  # --- 2. Frontend Transform Pass Tests ---
  add_test(
    NAME mlir_pos_opt_elim_identity_and_transpose
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_elim_identity_and_transpose.mlir --aether-frontend-pipeline | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_elim_identity_and_transpose.mlir"
  )

  set(_opt_pipeline_tests
    opt_fold_weight_transpose
    opt_fuse_horizontal_matmul
    opt_fold_quant_transpose
  )
  foreach(_t ${_opt_pipeline_tests})
    add_test(
      NAME mlir_opt_${_t}
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/${_t}.mlir --aether-opt-pipeline | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/${_t}.mlir"
    )
  endforeach()

  add_test(
    NAME mlir_opt_specialize_shapes
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_specialize_shapes.mlir --aether-specialize-shapes='bindings=batch=1,seq_len=1' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_specialize_shapes.mlir"
  )

  add_test(
    NAME mlir_opt_simplify_constraints
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_simplify_constraints.mlir --aether-simplify-constraints | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_simplify_constraints.mlir"
  )

  add_test(
    NAME mlir_opt_auto_mixed_precision
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_auto_mixed_precision.mlir --aether-auto-mixed-precision='dtype=bf16' --aether-elim-identity | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Transforms/opt_auto_mixed_precision.mlir"
  )

  # --- 3. Midend & Pluggable Backend Conversion Tests ---
  add_test(
    NAME mlir_conv_aether_to_linalg
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg.mlir --aether-frontend-pipeline --aether-to-linalg | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg.mlir"
  )

  add_test(
    NAME mlir_conv_aether_to_linalg_frontier_2026
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_frontier_2026.mlir --aether-opt-pipeline --aether-to-linalg | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_frontier_2026.mlir"
  )

  add_test(
    NAME mlir_conv_aether_to_linalg_cf_and_tile
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_cf_and_tile.mlir --aether-to-linalg --aether-linalg-tile=tile-sizes=16,16,16 | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_cf_and_tile.mlir"
  )

  add_test(
    NAME mlir_conv_aether_to_linalg_paged_kv_and_fuse
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_paged_kv_and_fuse.mlir --aether-to-linalg --aether-linalg-fuse --canonicalize --cse | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_paged_kv_and_fuse.mlir"
  )

  add_test(
    NAME mlir_conv_aether_target_and_static_memory_plan
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_target_and_static_memory_plan.mlir --aether-static-memory-plan=target=generic-npu-sram256k | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_target_and_static_memory_plan.mlir"
  )

  add_test(
    NAME mlir_conv_aether_schedule_and_dual_tier_spill
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_schedule_and_dual_tier_spill.mlir --aether-static-memory-plan='sram-capacity=8192 alignment=128 enable-tier-spill=true' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_schedule_and_dual_tier_spill.mlir"
  )

  add_test(
    NAME mlir_conv_aether_route_a_fused_deq_and_mkn
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_route_a_fused_deq_and_mkn.mlir --aether-to-linalg=fuse-dequant-matmul=true --aether-linalg-tile='target=rv64gcv-v256 enable-microkernel=true' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_route_a_fused_deq_and_mkn.mlir"
  )

  add_test(
    NAME mlir_conv_aether_route_b_sym_bounds_and_dma
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_route_b_sym_bounds_and_dma.mlir --aether-to-linalg --aether-dma-staging='target=generic-npu-sram256k materialize-copies=true' --aether-static-memory-plan='target=generic-npu-sram256k' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_route_b_sym_bounds_and_dma.mlir"
  )

  add_test(
    NAME mlir_conv_aether_softplus_and_nested_static_plan
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_softplus_and_nested_static_plan.mlir --aether-to-linalg --aether-static-memory-plan='target=generic-npu-sram256k' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_softplus_and_nested_static_plan.mlir"
  )

  if(AETHER_ENABLE_BACKEND_NPU)
    add_test(
      NAME mlir_conv_aether_emit_npu_cmdstream
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_emit_npu_cmdstream.mlir --aether-static-memory-plan='target=generic-npu-sram256k enable-tier-spill=true' --aether-emit-npu-cmdstream='target=generic-npu-sram256k enable-pingpong=true' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_emit_npu_cmdstream.mlir"
    )

    add_test(
      NAME mlir_conv_aether_collective_and_npu_cluster_noc
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_collective_and_npu_cluster_noc.mlir --aether-to-linalg --aether-emit-npu-cmdstream='target=generic-npu-sram256k num-cores=4 noc-bw-gbs=256 noc-topology=ring' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_collective_and_npu_cluster_noc.mlir"
    )
  endif()

  if(AETHER_ENABLE_BACKEND_RISCV)
    add_test(
      NAME mlir_conv_aether_outline_rvv_microkernel
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_rvv_microkernel.mlir --aether-outline-rvv-microkernel | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_rvv_microkernel.mlir"
    )
    if(MLIR_OPT_BIN)
      add_test(
        NAME mlir_conv_aether_outline_fp8_rvv_microkernel
        COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_fp8_rvv_microkernel.mlir --aether-to-linalg=fuse-dequant-matmul=true | ${MLIR_OPT_BIN} --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' | $<TARGET_FILE:aether-opt> --aether-outline-rvv-microkernel | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_fp8_rvv_microkernel.mlir"
      )
    endif()
  endif()

  if(AETHER_ENABLE_BACKEND_CUDA)
    add_test(
      NAME mlir_conv_aether_outline_cuda_kernels
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_cuda_kernels.mlir --aether-outline-cuda-kernels | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_cuda_kernels.mlir"
    )
    add_test(
      NAME mlir_conv_aether_outline_cuda_full_ops
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_cuda_full_ops.mlir --aether-to-linalg='flash-attention=true flash-br=32 flash-bc=32' --aether-linalg-fuse --canonicalize | ${MLIR_OPT_BIN} --one-shot-bufferize='bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' | $<TARGET_FILE:aether-opt> --aether-outline-cuda-kernels | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_outline_cuda_full_ops.mlir"
    )
    add_test(
      NAME mlir_conv_aether_gpu_auto_codegen
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_gpu_auto_codegen.mlir --aether-gpu-auto-codegen | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_gpu_auto_codegen.mlir"
    )
    add_test(
      NAME mlir_conv_aether_gpu_auto_codegen_reduce
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_gpu_auto_codegen_reduce.mlir --aether-gpu-auto-codegen | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_gpu_auto_codegen_reduce.mlir"
    )
  endif()

  add_test(
    NAME mlir_conv_aether_flash_attention_tiled
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_flash_attention_tiled.mlir --aether-to-linalg='flash-attention=true flash-br=32 flash-bc=32' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_flash_attention_tiled.mlir"
  )

  add_test(
    NAME mlir_conv_aether_to_linalg_full_llm
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_full_llm.mlir --aether-to-linalg | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_to_linalg_full_llm.mlir"
  )

  add_test(
    NAME mlir_conv_aether_conv_reduce_transfer
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_conv_reduce_transfer.mlir --aether-to-linalg | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_conv_reduce_transfer.mlir"
  )

  add_test(
    NAME mlir_conv_aether_midend_complete_ops
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_midend_complete_ops.mlir --aether-to-linalg | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Conversion/aether_midend_complete_ops.mlir"
  )

  # --- 4. Negative Diagnostic & Verifier Tests ---
  set(_negative_mlir_tests
    validate_device_mismatch
    verify_invalid_matmul_k
    verify_invalid_reshape_neg1
    verify_invalid_softmax_axis
    verify_invalid_transpose_perm
    verify_invalid_call
    verify_invalid_cond
    neg_assume_contradiction
    verify_invalid_grouped_matmul
    verify_invalid_paged_attention
  )
  foreach(_t ${_negative_mlir_tests})
    if(_t STREQUAL "validate_device_mismatch")
      set(_flag "--aether-validate-devices")
    elseif(_t STREQUAL "neg_assume_contradiction")
      set(_flag "--aether-simplify-constraints")
    else()
      set(_flag "")
    endif()
    add_test(
      NAME mlir_neg_${_t}
      COMMAND bash -c "set +e; out=\$($<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Diagnostics/${_t}.mlir ${_flag} 2>&1); rc=\$?; if [ \$rc -eq 0 ]; then echo 'Expected non-zero exit code'; exit 1; fi; printf '%s\n' \"\$out\" | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/Diagnostics/${_t}.mlir"
    )
  endforeach()
endif()
