# ==============================================================================
# CTest 集成：C++ Contract 往返测试 + MLIR FileCheck 正/负向/优化测试
# ==============================================================================
add_test(
  NAME aether_cpp_contract_roundtrip
  COMMAND $<TARGET_FILE:aether-contract-test>
)

find_program(FILECHECK_BIN NAMES FileCheck-19 FileCheck HINTS "/usr/lib/llvm-19/bin")
if(FILECHECK_BIN)
  set(_positive_mlir_tests
    legalize_broadcast_add
    legalize_reshape_transpose
    idempotent_pipeline
    opt_elim_identity_and_transpose
  )
  foreach(_t ${_positive_mlir_tests})
    add_test(
      NAME mlir_pos_${_t}
      COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir --aether-frontend-pipeline | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir"
    )
  endforeach()

  add_test(
    NAME mlir_opt_specialize_shapes
    COMMAND bash -c "$<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/opt_specialize_shapes.mlir --aether-specialize-shapes='bindings=batch=1,seq_len=1' | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/opt_specialize_shapes.mlir"
  )

  set(_negative_mlir_tests
    validate_device_mismatch
    verify_invalid_matmul_k
    verify_invalid_reshape_neg1
    verify_invalid_softmax_axis
    verify_invalid_transpose_perm
  )
  foreach(_t ${_negative_mlir_tests})
    if(_t STREQUAL "validate_device_mismatch")
      set(_flag "--aether-validate-devices")
    else()
      set(_flag "")
    endif()
    add_test(
      NAME mlir_neg_${_t}
      COMMAND bash -c "set +e; out=\$($<TARGET_FILE:aether-opt> ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir ${_flag} 2>&1); rc=\$?; if [ \$rc -eq 0 ]; then echo 'Expected non-zero exit code'; exit 1; fi; printf '%s\n' \"\$out\" | ${FILECHECK_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/mlir/${_t}.mlir"
    )
  endforeach()
endif()
