# 01. 三层核心方言详细规范（`aether_sh` / `aether` / `aether_r`）

> **定位**：本文档与仓库 `src/frontend/include/aether/Dialect/*/*.td`、`AetherDialect.cpp` 及 `AetherSHDialect.cpp` 保持 100% 同步（ABI **v1.0**），是 C++ TableGen、Python 绑定、解释器与未来中后端对接的**唯一权威规范**。

---

## 1. Layer 0：符号形状方言 `aether_sh`（ABI v1.0）

`aether_sh` 零内部依赖，实现 `AetherSHBytecodeInterface`（写入/读取主次版本号 `1.0`，拒绝超前主版本），提供编译期符号维度属性与自动规范化代数引擎。

### 1.1 符号维度属性（`DimExprAttr` 族）

| 属性 | MLIR 语法 | 语义说明 |
| :--- | :--- | :--- |
| `ConstDimAttr` | `#aether_sh.const<4096>` | 64 位静态常量维度（`aether` 中必须 `>= 0`；仅 `aether_r.reshape` 允许 `-1` 占位） |
| `SymDimAttr` | `#aether_sh.sym<"batch">` | 命名符号维度，由 `aether.graph` 的 `sym_params` 声明作用域 |
| `ExprDimAttr` | `#aether_sh.expr<"mul", #aether_sh.sym<"batch">, #aether_sh.const<2>>` | 支持 `add/sub/mul/floordiv/ceildiv/mod/min/max` 递归符号代数表达式 |
| `ShapeAttr` | `#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<4096>]>` | 自定义解析/打印格式，原生支持 Rank-0 标量 `#aether_sh.shape<[]>` 无损字节码往返 |

### 1.2 构造期规范化规则（`ExprDimAttr::getCanonical`）
- 常量折叠（两端皆为静态整数时直接求值）；
- 交换律规范序（符号在前、常量在后；双符号按字典序排列）；
- 单位元/零元消除（`+0`, `-0`, `*1`, `*0`, `//1`）；
- 结合律常量合并（`mul(mul(x, c1), c2) → mul(x, c1*c2)`，`add(add(x, c1), c2) → add(x, c1+c2)`）；
- 符号公因子消元（`floordiv(mul(batch, 144), batch) → 144`），使等价符号表达式拥有唯一 MLIR 指针。

---

## 2. Layer 1：核心强类型图 IR `aether`（前后端唯一契约，ABI v1.0）

`AetherDialect` 注册了 `AetherBytecodeInterface`（ABI `1.0`），确保 `.aetherbc` 具备长期向后演进能力。

### 2.1 一等类型与核心属性

| 类型 / 属性 | MLIR 语法 | 契约语义 |
| :--- | :--- | :--- |
| `DeviceRefAttr` | `#aether.device<"npu", 0>` | 逻辑设备标识（支持 `cpu` / `npu` / `gpu` 多卡编号） |
| `TensorType` | `!aether.tensor<#aether_sh.shape<...>, f32, #aether.device<"npu", 0>>` | 不可变值语义张量；支持 `f32/f16/bf16/f8e4m3fn/i64/i32/i8/u8/i1` |
| `BufferType` | `!aether.buffer<#aether_sh.shape<...>, f32, #aether.device<"npu", 0>>` | 可原地修改持久化缓冲区（KV Cache、Mamba O(1) `conv_state`/`ssm_state`） |
| `ChainType` | `!aether.chain` | 线性副作用令牌，强制串行化所有状态读写与控制流副作用 |
| `OpaqueType` | `!aether.opaque<"name", #aether.device<...>>` | 硬件无关扩展句柄 |
| `aether.weight_plan` | `module attributes {aether.weight_plan = [...]}` | 机器可读的 L3 权重派生清单（`transpose` / `concat` 拓扑链），随 `.aetherbc` 往返 |

### 2.2 已实装的 Layer 1 完整算子分类（36+ 强校验 Op，100% 绑定至 `aether._core`）

| 分类 | 算子列表 | 核心 Verifier 强契约 |
| :--- | :--- | :--- |
| **容器与模块化** | `aether.graph`, `aether.output`, `aether.call` | `call` 强制校验目标 `@callee` 存在且参数/返回值类型 1:1 匹配 |
| **结构化控制流** | `aether.cond`, `aether.while`, `aether.yield` | 标量 `i1` 谓词校验；分支/循环体 `yield` 类型与外层结果严格一致；`!aether.chain` 全程贯通 |
| **L0 符号约束与元数据** | `aether.assume`, `aether.rebind`, `aether.constant.external` | `assume` 支持 `ge/le/gt/lt/eq/divisible_by` 并校验正除数 |
| **严格逐元素与数学** | `add`, `sub`, `mul`, `div`, `scale`, `silu`, `relu`, `gelu`, `sigmoid`, `tanh`, `exp`, `sqrt`, `neg`, `cast` | `SameOperandsAndResultType`（禁止隐式广播与隐式跨设备） |
| **规约与归一化** | `reduce_mean`, `reduce_sum`, `rms_norm`, `layer_norm`, `softmax` | 校验归一化 `axis ∈ [0, rank)` 与 `keepdims` 输出符号形状严格一致 |
| **矩阵、卷积与查表** | `matmul`, `conv1d`, `conv2d`, `embedding` | `matmul` 校验 Rank ≥ 2、Batch 前缀一致、K 维严格相等 |
| **形状变换** | `broadcast_to`, `reshape`, `transpose`, `concat`, `slice` | `reshape` 禁止 `-1`；`transpose` 校验完整置换；`slice` 校验 `0 <= start < end` |
| **低比特量化** | `quant.dequantize` | 硬件无关反量化契约（支持 `fp8_block` / `fp8_ue8m0` / `mxfp4` / `awq_int4` / `symmetric_int8` / `affine_int4`，配套一等类型 `!aether.fp8_e8m0fnu` 与 `!aether.fp4_e2m1fn`） |
| **3D 融合 MoE** | `grouped_matmul` | `lhs[M,K] x rhs[E,K,N]` 配合 CSR `expert_offsets[E+1]`（支持空专家与活跃 FLOPs 精确统计） |
| **显式状态与通信** | `chain.create`, `buffer.slice_store`, `transfer`, `collective.all_reduce`, `collective.all_gather`, `collective.all_to_all` | 集合通信校验 ≥ 2 个不重复设备 Lane 且轴/形状合法 |
| **高阶融合扩展钩子** | `aether.custom` | 透传 `symbol` 与类型化 `DictionaryAttr` 参数（GQA/RoPE/MoE/Mamba SSM 等） |

---

## 3. Layer 2：宽松前端方言 `aether_r`

为 Python SDK 及 `torch.export` / `ONNX` 导入器提供人机友好入口，包含 `aether_r.add`、`aether_r.mul`、`aether_r.matmul`、`aether_r.reshape`（支持 `-1`）、`aether_r.transpose`（支持负轴）。

所有 `aether_r.*` 算子均在 `LegalizeRelaxedOpsPass` 中**100% 消除**：
1. 隐式广播（含 3D×2D `matmul`）显式插入 `aether.broadcast_to`；
2. `reshape(-1)` 用 L0 `ShapeAttr::getNumElementsExpr()` + `floordiv` 公因子消元自动推导出静态/符号维度；
3. 负轴规范化为 `[0, rank)`；
4. 流水线结束时执行全图 Walk，若存在任何残留 `aether_r.*` 立即报错中止。
