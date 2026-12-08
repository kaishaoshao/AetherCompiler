# 01. 三层核心方言详细规范（`aether_sh` / `aether` / `aether_r`）

> **定位**：本文档定义 Aether Frontend 的全部 IR 类型、属性、接口与算子契约，是 C++ TableGen 实现、Python 绑定生成、解释器与未来中后端对接的**唯一权威规范**。

---

## 1. Layer 0：符号形状方言 `aether_sh`

`aether_sh` 不依赖任何其他 Aether 方言，提供编译期符号维度属性与运行期形状计算原语。

### 1.1 符号维度属性（`DimExprAttr` 族）

| 属性 | MLIR 语法 | 语义说明 |
| :--- | :--- | :--- |
| `ConstDimAttr` | `#aether_sh.const<4096>` | 64 位静态常量维度（`aether` 中必须 `>= 0`；仅 `aether_r.reshape` 允许 `-1` 推导占位） |
| `SymDimAttr` | `#aether_sh.sym<"batch">` | 命名符号维度，作用域为所在 `aether.graph`，同名符号严格等价 |
| `ExprDimAttr` | `#aether_sh.expr<"add", #aether_sh.sym<"past">, #aether_sh.sym<"seq">>` | 符号代数表达式，支持：`add`, `sub`, `mul`, `floordiv`, `ceildiv`, `mod`, `min`, `max` |
| `ShapeAttr` | `#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<4096>]>` | 静态 Rank 的张量形状列表 |

### 1.2 属性构造期规范化（Canonicalization-on-Construction）

所有 `ExprDimAttr` 在构建时通过 `getCanonical()` 立即化简：
- 常量折叠：`add(const<2>, const<3>) → const<5>`
- 单位元/零元消除：`add(x, 0) → x`、`mul(x, 1) → x`、`mul(x, 0) → 0`、`floordiv(x, 1) → x`
- 交换律排序：对 `add` / `mul` / `min` / `max` 按确定序排列操作数（符号在前、常量在后，符号按字典序）
- 结合律合并：`add(add(x, 2), 3) → add(x, 5)`

依托 MLIR Attribute Uniquing，语义等价的两个 `ShapeAttr` 在内存中有**唯一地址**，形状相等校验为 **$O(1)$ 指针比较**。

### 1.3 运行期 Shape Ops

- `aether_sh.shape_of %tensor` → `!aether_sh.shape`
- `aether_sh.get_dim %shape, %axis` → `index`
- `aether_sh.new_shape %d0, %d1, ...` → `!aether_sh.shape`
- `aether_sh.broadcast_shape %s0, %s1` → `!aether_sh.shape`
- `aether_sh.num_elements %shape` → `index`
- `aether_sh.assert_dim_eq %d0, %d1, %in_chain {msg = "..."}` → `!aether.chain`
- `aether_sh.assert_broadcastable %s0, %s1, %in_chain` → `!aether.chain`

---

## 2. Layer 1：核心强类型图 IR `aether`（前后端契约层）

### 2.1 核心属性与六大一等类型

- **`DTypeAttr`**：`f32`, `f16`, `bf16`, `fp8_e4m3fn`, `fp8_e5m2`, `i8`, `u8`, `i4`, `i32`, `i64`, `bool`
- **`DeviceRefAttr`**：`#aether.device<"cpu", 0>`、`#aether.device<"npu", 0>`（仅逻辑设备标识）

```mlir
// 1. 不可变值语义张量（核心类型）
!aether.tensor<#aether_sh.shape<[batch, seq_len, 4096]>, bf16, #aether.device<"npu", 0>>
!aether.tensor<#aether_sh.shape<[batch, 4096]>, bf16, #aether.device<"npu", 0>, {custom_tag = "..."}>

// 2. 可变内存缓冲区（用于 KV Cache 原地更新与预分配输出）
!aether.buffer<#aether_sh.shape<[batch, 8192, 8, 128]>, bf16, #aether.device<"npu", 0>>

// 3. 显式副作用序令牌（Effect Token）
!aether.chain

// 4. 不透明运行时状态（如 PagedAttention BlockTable / RNG State）
!aether.opaque<"kv_block_table", #aether.device<"npu", 0>>

// 5. 标量与变长容器
!aether.scalar<i64>
!aether.list<!aether.tensor<...>>
```

### 2.2 OpInterfaces（驱动通用 Pass 与解释器解耦）

| Interface | 核心契约方法 | 消费者 |
| :--- | :--- | :--- |
| `TensorOpInterface` | `getInputTensors()`, `getOutputTensors()` | 通用遍历、精度调试器 |
| `MutableOpInterface` | `getInChains()`, `getOutChains()` | `CanonicalizeChains`、CSE/DCE 副作用保护 |
| `HasDeviceInterface` | `getDevice()`, `getOperandDevices()` | `ValidateDevicesPass` |
| `ShapeInferenceInterface` | `inferReturnShapes(ShapeContext&)` | Verifier、符号优化 |
| `StaticizationInterface` | `staticize(SymbolMap&)` | 静态特化 Pass（可选） |
| `ElementWiseUnary` / `ElementWiseBinary` | `getLhs()`, `getRhs()`, `getResult()` | 常量折叠、代数化简 |
| `MatmulLike` / `Reduction` | 获取缩并轴、归约轴、累加精度 | 虚拟芯片 Roofline 分析与未来后端 |

### 2.3 算子设计原则与完整分类（约 115 个核心 Op）

> **设计决策**：`aether` 以**严格正交原子算子**为主干（严禁隐式广播），同时纳入少量**行业标准、数值敏感的通用复合算子**（`rms_norm`、`layer_norm`、`group_norm`、`softmax`、`log_softmax`、`top_k`），而把架构演进快、后端高度定制的大算子（如 `FlashAttention`、`PagedAttention`、`RoPE+KVUpdate`、`MoE Dispatch`）统一通过 **`aether.custom` + 标准命名约定** 表达，既保持核心方言极其稳定，又保留最高扩展性。

| 编号 | 分类 | 核心算子清单 | 严格不变量（Verifier 强制检查） |
| :---: | :--- | :--- | :--- |
| 1 | **图与控制结构** | `graph`, `output`, `call`, `yield`, `rebind` | `graph` 显式声明 `sym_params`；`rebind` 不改变元素类型与设备 |
| 2 | **常量与外部权重** | `constant`, `constant.scalar`, `constant.external` | 大权重必须走 `constant.external`，携带唯一 `weight_name` |
| 3 | **逐元素一元** | `abs`, `neg`, `exp`, `log`, `log1p`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `erf`, `floor`, `ceil`, `round`, `trunc`, `relu`, `silu`, `gelu`, `gelu_tanh`, `sigmoid`, `not`, `is_nan`, `is_inf`, `cast` | 输入输出 `ShapeAttr` 与 `DeviceRef` 严格相等；`cast` 显式转换 `DType` |
| 4 | **逐元素二元/三元** | `add`, `sub`, `mul`, `div`, `mod`, `pow`, `max`, `min`, `equal`, `not_equal`, `greater`, `greater_equal`, `less`, `less_equal`, `and`, `or`, `xor`, `where` | **严禁隐式广播**！`lhs`、`rhs`、`result` 的 `ShapeAttr` 必须指针级相等 |
| 5 | **线性代数与卷积** | `matmul`, `batch_matmul`, `conv`, `conv_transpose`, `avg_pool`, `max_pool` | `matmul` 严格校验缩并维 `K` 相等；显式 `out_dtype` 支持低精度输入高精度累加 |
| 6 | **归约与标准复合** | `reduce_sum`, `reduce_mean`, `reduce_max`, `reduce_min`, `reduce_prod`, `argmax`, `argmin`, `cumsum`, `softmax`, `log_softmax`, `layer_norm`, `rms_norm`, `group_norm`, `top_k`, `argsort` | 归约轴必须规范化为 `[0, rank)` 非负常量 |
| 7 | **视图、索引与生成** | `reshape`, `transpose`, `permute`, `broadcast_to`, `slice`, `concat`, `split`, `chunk`, `pad`, `tile`, `gather`, `gather_nd`, `scatter`, `scatter_nd`, `embedding`, `nonzero`, `arange`, `iota` | `reshape` 禁止 `-1`；`broadcast_to` 显式标明目标 `ShapeAttr` |
| 8 | **内存与副作用** | `chain.create`, `buffer.alloc`, `buffer.load`, `buffer.store`, `buffer.slice_store`, `transfer`, `buffer.transfer` | 所有 `buffer.*` 读写均携带 `in_chain → out_chain`；仅 `transfer` 允许跨设备 |
| 9 | **结构化控制流** | `cond`, `while`, `while.condition` | 携带封闭 Region，分支返回类型完全一致 |
| 10 | **逻辑分布式与扩展** | `distributed.allreduce.sum`, `distributed.allgather`, `distributed.reduce_scatter`, `distributed.all_to_all`, `custom` | 集合通信携带 `chain` 与逻辑设备组；`custom` 携带 `symbol`、`parameters` 字典及可选 `chain` |

### 2.4 完整 `aether` IR 样例（Transformer Decoder Block）

```mlir
module @mini_llama {
  aether.graph @forward<batch, seq_len>(
      %x: !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
      %k_cache: !aether.buffer<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<128>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      %v_cache: !aether.buffer<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.const<128>, #aether_sh.const<2>, #aether_sh.const<64>]>, bf16, #aether.device<"npu", 0>>,
      %start_pos: !aether.tensor<#aether_sh.shape<[#aether_sh.const<1>]>, i64, #aether.device<"npu", 0>>,
      %ch0: !aether.chain
  ) -> (
      !aether.tensor<#aether_sh.shape<[#aether_sh.sym<"batch">, #aether_sh.sym<"seq_len">, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>,
      !aether.chain
  ) {
    %w_norm = aether.constant.external "layers.0.input_norm.weight"
        : !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>
    %w_q = aether.constant.external "layers.0.attn.q_proj.weight"
        : !aether.tensor<#aether_sh.shape<[#aether_sh.const<256>, #aether_sh.const<256>]>, bf16, #aether.device<"npu", 0>>

    %h = aether.rms_norm(%x, %w_norm) {eps = 1.0e-6 : f32}
        : (!aether.tensor<...>, !aether.tensor<...>) -> !aether.tensor<...>
    %q = aether.matmul(%h, %w_q) {out_dtype = #aether.dtype<bf16>}
        : (!aether.tensor<...>, !aether.tensor<...>) -> !aether.tensor<...>

    // 带副作用的自定义算子（原地更新 KV Cache，通过 %ch0 -> %ch1 保序）
    %attn, %ch1 = aether.custom "aether.rope_and_gqa_attention"(%q, %k, %v, %k_cache, %v_cache, %start_pos, %ch0)
        {parameters = {num_heads = 4 : i64, num_kv_heads = 2 : i64, head_dim = 64 : i64}}
        : (...) -> (!aether.tensor<...>, !aether.chain)

    %out = aether.add(%x, %attn) : !aether.tensor<...>
    aether.output %out, %ch1 : !aether.tensor<...>, !aether.chain
  }
}
```

---

## 3. Layer 2：宽松前端方言 `aether_r`

`aether_r` 是**非优化接收层**，专门屏蔽不同模型前端（手写 Graph、PyTorch `torch.export`、ONNX）的动态语义差异。

### 3.1 `aether_r` 算子集（~28 个 Op）

- **隐式广播二元 Op（15 个）**：`aether_r.add`, `sub`, `mul`, `div`, `mod`, `pow`, `min`, `max`, `equal`, `not_equal`, `greater`, `greater_equal`, `and`, `or`, `xor`
- **多态与动态形状 Op（13 个）**：`aether_r.matmul`, `reshape`（允许 `-1`）, `broadcast_to`, `broadcast_like`, `concat`, `slice`, `pad`, `transpose`（允许负轴）, `conv`, `conv_transpose`, `avg_pool`, `max_pool`, `rebind_shape`

### 3.2 `LegalizeRelaxedOps`（`aether_r → aether`）四步降级算法

1. **负轴归一化**：利用静态 Rank 将所有负轴 `axis < 0` 转换为 `axis + rank`。
2. **符号广播推导**：调用 `aether_sh::ShapeAttr::broadcastShapes(lhs, rhs)`：
   - 静态可证兼容 → 仅在不等侧插入 `aether.broadcast_to`，零运行时检查；
   - 两个不同命名符号广播 → 插入 `aether_sh.assert_broadcastable` + 推导 `max(M, N)` 代数维 + `aether.broadcast_to` + `aether.rebind`。
3. **Reshape `-1` 消除**：用 `floordiv(prod(in_dims), prod(known_out_dims))` 精确构造代数维度，转为严格 `aether.reshape`。
4. **Matmul 规范化**：1D 补维、高维批量广播展开后降级为严格 `aether.matmul` / `aether.batch_matmul`，再恢复输出 Rank。
