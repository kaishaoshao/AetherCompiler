# AetherNPU-64 v1.0 固定字长 ISA 后端 (`backends/npu_isa/`)

面向自研 NPU 硬件流片与软硬件协同验证的**指令集级后端**：直接消费契约 #2（`.mid.mlir` + 静态双层内存规划），将 `linalg`/`memref` 算子编译为固定 64-bit 宽度指令流二进制 `.anpu`，由纯 C99 比特级指令集仿真器 `build/runtime/aether-npu-iss`（实现位于 `runtime/lib/NPU/aether_npu_iss.c`）执行。

## 指令集覆盖 (`runtime/include/aether/npu_isa.h`)
- **张量/矩阵计算**：`MATMUL` / `MATMUL_FP8_BLOCK`（块级 128×128 E4M3 零物化融合反量化 GEMM）、`MATMUL_T`
- **归一化与激活**：`RMSNORM`、`SILU`、`GELU`、`SOFTMAX`、`ROPE_NEOX`、`ARGMAX`
- **逐元素算术**：`ADD`、`SUB`、`MUL`、`SCALE`、`CAST`
- **存储与同步**：`DMA_LOAD`、`DMA_STORE`、`BARRIER`、`HALT`

## 验证结果
- 与 `x86_cpu` `.so` 实测对拍：`CosSim > 0.999999`；
- FP8 块量化 + Argmax 链路与 NumPy 参考实现**比特级完全一致**。
