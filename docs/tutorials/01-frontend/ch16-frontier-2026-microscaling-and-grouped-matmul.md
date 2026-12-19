# Chapter 16：2026 前沿模型硬件原语（`FP8_E8M0` / `MXFP4` / 量化转置穿透折叠 / `aether.grouped_matmul`）

> 本章对应 AetherCompiler Frontend 面向 2026 旗舰架构（**DeepSeek-V4 / V4.1-Flash、Qwen4-35B-A3B、Kimi-K3.1-Pro**）的商业级前端升级。所有代码均经过本地 **C++ MLIR-19 (25/25 CTest + Clang-19 ASan/UBSan)** 与真实权重 **RTX PRO 6000 Blackwell 96 GB GPU** 端到端数值对拍验证。

---

## 1. 问题背景：为什么传统编译器前端在 2026 旗舰模型上会“撞墙”？

当我们把 Aether 前端直接对接真实前沿模型仓库（`/mnt/llm_models`）时，实测暴露了 3 个典型的新一代硬件/权重契约挑战：

1. **OCP Microscaling 微缩格式普及**：
   - DeepSeek-V4-Flash（`128×128`）与 DeepSeek-V4.1-Flash（`32×32`）的权重缩放因子已不再是 `f32`，而是 SafeTensors 原生 **`F8_E8M0`**（PyTorch `torch.float8_e8m0fnu`，纯 8-bit 指数 $2^{e - 127}$）。
   - Kimi-K3.1-Pro 与 DeepSeek-V4 的 MoE 专家采用 **`MXFP4`**（4-bit `E2M1FN` 每 2 个元素打包进 1 个 `u8` 字节 + 每 32 个元素共享 1 个 `UE8M0` 缩放因子）。
   - **难点**：系统锁定的 `libmlir-19-dev` 尚未内置 LLVM 20 的 `Float8E8M0FNU` / `Float4E2M1FN` 标量类型！
2. **量化权重的运行时转置陷阱**：
   - HuggingFace / SafeTensors 线性层权重布局为 `[out, in]`，执行 `x @ w^T` 时 IR 形态为：
     `aether.transpose(aether.quant.dequantize(qw, sc), [1, 0])`。
   - 之前的 `FoldExternalWeightTransposePass` 只匹配 `transpose(constant.external)`，无法穿透 `quant.dequantize`，导致 DeepSeek-V4 43 层全部保留了运行时 `transpose`，且无法离线预打包！
3. **256~896 专家 MoE 的 3D 融合张量布局**：
   - Qwen4-35B-A3B 将 256 个专家直接存储为单个 3D 张量 `gate_up_proj: [256, 1024, 2048]`、`down_proj: [256, 2048, 512]`。如果前端拆成 256 个独立 `matmul`，不仅 IR 膨胀 256×，也丢失了未来 NPU 中后端生成单条 Grouped GEMM 指令的机会。

---

## 2. 第一步：在 MLIR-19 方言中扩展 `!aether.fp8_e8m0fnu` 与 `!aether.fp4_e2m1fn`

### 2.1 TableGen 类型定义（`src/frontend/include/aether/Dialect/Aether/AetherTypes.td`）

因为 `Aether_TensorType` 的元素类型参数是开放的 `"mlir::Type":$elementType`，我们无需魔改 LLVM 源码，直接在 `aether` 方言中定义两个零参数一等标量类型即可，自动继承 MLIR 文本印刷/解析与 ABI v1.0 `.aetherbc` 二进制往返能力：

```tablegen
// OCP Microscaling / Blackwell 8-bit 无符号纯指数缩放因子 2^(e - 127)
def Aether_Float8E8M0FNUType : TypeDef<Aether_Dialect, "Float8E8M0FNU"> {
  let mnemonic = "fp8_e8m0fnu";
  let summary = "OCP MX 8-bit unsigned pure-exponent scale type (UE8M0, 2^(e-127))";
}

// OCP MXFP4 / NVFP4 4-bit 浮点元素类型（±{0, 0.5, 1, 1.5, 2, 3, 4, 6}）
def Aether_Float4E2M1FNType : TypeDef<Aether_Dialect, "Float4E2M1FN"> {
  let mnemonic = "fp4_e2m1fn";
  let summary = "OCP MXFP4/NVFP4 4-bit floating-point element type (E2M1FN)";
}
```

### 2.2 绑定映射与亚字节显存统计（`aether_core.cpp` / `dtype.py` / `analyzer.py`）

- **`bindings/src/aether_core.cpp`**：在 `parseElementType` 与 `elemTypeToString` 中成对映射 `aether::Float8E8M0FNUType` ↔ `"fp8_e8m0fnu"` 和 `aether::Float4E2M1FNType` ↔ `"fp4_e2m1fn"`（同时补齐 `f8e5m2` 与 `i4`）。
- **注意事项（亚字节精度陷阱）**：`src/frontend/python/aether/analysis/analyzer.py` 中的 `_DTYPE_BYTES` 必须使用 `float`（`"fp4_e2m1fn": 0.5`, `"i4": 0.5`），否则 4-bit 权重的 HBM 容量会被错误放大 2× 甚至 8×！

---

## 3. 第二步：新增 3D 融合专家原语 `aether.grouped_matmul`

### 3.1 为什么采用 CSR 前缀和 `expert_offsets[E + 1]`？

对比两种常见的 MoE 分组接口：
- 传入每个专家的 token 数 `counts[E]`：NPU/GPU 线程块在并行调度专家 `e` 时必须先对 `0..e-1` 做前缀和扫描。
- **Aether 选型（对齐 Modular MAX / CUTLASS / FlashInfer）**：显式传入单调非减的 CSR 偏移数组 `expert_offsets[E + 1]`（满足 `offsets[0] == 0, offsets[E] == M`），任意专家 `e` 的输入切片为 `lhs[offsets[e] : offsets[e+1], :]`，实现 **$O(1)$ 随机定位**，并天然兼容“空专家（`offsets[e] == offsets[e+1]`）”场景。

### 3.2 TableGen 与 C++ 强校验器（`AetherOps.td` & `AetherDialect.cpp`）

```tablegen
def Aether_GroupedMatmulOp : Aether_Op<"grouped_matmul", [Pure]> {
  let summary = "3D fused-expert MoE Grouped GEMM: lhs[M, K] x rhs[E, K, N] indexed by CSR expert_offsets[E+1]";
  let arguments = (ins
    Aether_TensorType:$lhs,
    Aether_TensorType:$rhs,
    Aether_TensorType:$expert_offsets
  );
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs `,` $expert_offsets attr-dict `:` `(` type($lhs) `,` type($rhs) `,` type($expert_offsets) `)` `->` type($result)";
  let hasVerifier = 1;
}
```

`GroupedMatmulOp::verify()` 在构图期与 `.aetherbc` 加载期强制检查 5 条不变量：
1. 三输入与输出必须在同一逻辑设备（`#aether.device<...>`）；
2. Rank 严格为 `lhs:[M, K]`、`rhs:[E, K, N]`、`expert_offsets:[E+1]`、`result:[M, N]`；
3. `lhs / rhs / result` 元素类型一致，`expert_offsets` 只能为 `i32` 或 `i64`；
4. 符号维度精确对齐：`lhs[1] == rhs[1]`（$K$）、`result[0] == lhs[0]`（$M$）、`result[1] == rhs[2]`（$N$）；
5. 若 `E` 与 `expert_offsets[0]` 均为静态维度，强制校验 `len(expert_offsets) == E + 1`（负向测试见 `tests/mlir/verify_invalid_grouped_matmul.mlir`）。

### 3.3 Co-Design 活跃算力建模（`analyzer.py`）

在 `aether-analyze` 中，`aether.grouped_matmul` 的真实计算量仅与总路由 token-expert 对数 `M` 成正比，与总专家数 `E` 无关：

$$\text{FLOPs}_{\text{MoE}} = 2 \cdot M \cdot K \cdot N$$

而权重显存则如实计入全部 `E` 个专家（$E \cdot K \cdot N \cdot \text{sizeof(dtype)}$），精准反映 MoE 模型“**高权重访存、低激活计算**”的真实硬件瓶颈特征。

---

## 4. 第三步：让 `FoldExternalWeightTransposePass` 穿透 `aether.quant.dequantize`

### 4.1 数学等价性证明

对于 2D 块量化 FP8（`fp8_block` 与 `fp8_ue8m0`），设原始量化权重为 $Q \in \mathbb{F}_{8}^{O \times I}$，块缩放因子为 $S \in \mathbb{F}_{\text{E8M0}}^{\lceil O/b_h \rceil \times \lceil I/b_w \rceil}$，则：

$$\big(\text{dequant}(Q, S, [b_h, b_w])^T\big)_{j, i} = Q_{i, j} \cdot S_{\lfloor i / b_h \rfloor, \lfloor j / b_w \rfloor} = (Q^T)_{j, i} \cdot (S^T)_{\lfloor j / b_w \rfloor, \lfloor i / b_h \rfloor} = \text{dequant}(Q^T, S^T, [b_w, b_h])_{j, i}$$

### 4.2 C++ 重写模式核心逻辑（`src/frontend/lib/Transforms/FrontendOptPasses.cpp`）

```cpp
// FoldQuantDequantizeTransposePattern 核心变换：
//   Before: transpose(quant.dequantize(ext(qw), ext(sc), group=[bh, bw]), [1, 0])
//   After : quant.dequantize(ext("qw#transpose_1_0"), ext("sc#transpose_1_0"), group=[bw, bh])
// 同时向 ModuleOp 的 aether.weight_plan 追加两条离线打包记录：
//   1. {dst: "qw#transpose_1_0", op: "transpose", perm: [1, 0], sources: ["qw"]}
//   2. {dst: "sc#transpose_1_0", op: "transpose", perm: [1, 0], sources: ["sc"]}
```

**注意事项**：
- 必须**同步交换 `group_shape` 的两维**（`[bh, bw] -> [bw, bh]`），对于非对称块（如 `[128, 64]`）尤为关键，单元测试 `tests/mlir/opt_fold_quant_transpose.mlir` 与 `test_fp8_ue8m0_quant_transpose_folding_and_packer_native` 专门验证了这一点！
- 该变换与 `src/frontend/python/aether/weights/packer.py` 的 `apply_weight_plan()` 无缝协同：打包器会对原始 `F8_E4M3` 权重与 `F8_E8M0` scale 同步执行 `.permute(1, 0).contiguous()`，运行时零转置开销。

---

## 5. 第四步：Python SDK 模块与双解释器参考语义

`src/frontend/python/aether/nn/quant.py` 提供 3 个即插即用的 2026 前沿模块：

1. **`FP8BlockLinear(..., scale_dtype=DType.fp8_e8m0fnu)`**：自动选择 `scheme="fp8_ue8m0"`，直接承接 SafeTensors 原生 `torch.float8_e8m0fnu` 张量（PyTorch 2.14+ `.float()` 直接精确解码 $2^{e-127}$；旧环境传 `uint8` 自动按 `2^(e - 127)` 解码）。
2. **`MXFP4Linear(in_features, out_features, ..., group_size=32, packed_u8=True)`**：内置标准 OCP E2M1FN 4-bit 查找表 `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`，低 4 位为偶元素、高 4 位为奇元素，同时支持纯 Python `AetherInterpreter` 与 PyTorch `AetherTorchInterpreter`。
3. **`GroupedExpertSwiGLU(num_experts, hidden_size, intermediate_size, ...)`**：直接绑定 3D 融合专家权重 `[E, 2*inter, H]` 与 `[E, H, inter]`，256 个专家整层仅产生 **8 个严格 Layer-1 算子与 2 个外部权重声明**，并经 `FoldExternalWeightTransposePass` 自动折叠 3D `#transpose_0_2_1` 至 `aether.weight_plan`。

---

## 6. 第五步：验证命令与实测指标

### 本地回归（C++ MLIR-19 + Clang-19 ASan/UBSan + Python）

```bash
# 1. 原生 C++ 构建与 25/25 CTest（含 3 个新增 Ch16 FileCheck 测试）
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Clang-19 ASan + UBSan 内存与未定义行为验证（25/25 全部通过）
ASAN_OPTIONS="allow_user_poisoning=0:detect_leaks=0:halt_on_error=1" \
  ctest --test-dir /tmp/aether-build-asan --output-on-failure

# 3. Python 单元测试（含 test_frontier_2026_primitives.py 与 100% Op 绑定完备性门禁）
.venv/bin/python -B -m pytest tests/python/test_frontier_2026_primitives.py -v
```

### 真实 2026 旗舰模型权重 GPU 对拍结果（RTX PRO 6000 Blackwell 96 GB）

| 验证场景（真实 SafeTensors 权重） | 模块 / 原语 | 对拍指标（Aether IR vs Golden） |
|---|---|---|
| **DeepSeek-V4-Flash** `wq_a` (`F8_E4M3 [1024,4096]` + `F8_E8M0 [8,32]`, `128×128`) | `FP8BlockLinear(fp8_e8m0fnu)` + 离线折叠 Plan | 原图 `CosSim=1.000000 (1.43e-06)`；折叠后 **`MaxAbsDiff=0.00e+00`** |
| **DeepSeek-V4.1-Flash** `wq_a` (`F8_E4M3 [1280,5120]` + `F8_E8M0 [40,160]`, `32×32`) | `FP8BlockLinear(fp8_e8m0fnu)` + 离线折叠 Plan | 原图 `CosSim=1.000000 (1.43e-06)`；折叠后 **`MaxAbsDiff=0.00e+00`** |
| **Qwen4-35B-A3B** Layer-0 完整 256 专家 MoE (`[256,1024,2048]` + `[256,2048,512]` BF16) | `GroupedExpertSwiGLU` (`aether.grouped_matmul`, 仅 8 ops / 2 extW, 编译 `0.30 ms`) | 稀疏路由 (`12/256` 活跃，244 空专家)：vs `F.linear` `CosSim=0.999989`；同 kernel **`0.00e+00`** |
| **Kimi-K3.1-Pro** Layer-11 Expert-0 (`U8 [3072,1792]` + `U8 [3072,112]`, `group=32`) | `MXFP4Linear` (`fp4_e2m1fn` + `fp8_e8m0fnu`) | **`CosSim=1.000000, MaxAbsDiff=1.38e-05`** |
