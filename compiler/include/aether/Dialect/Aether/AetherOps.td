//===----------------------------------------------------------------------===//
// Layer 1: Aether Core Strict Graph Operations
// (LLM + MoE + Audio + Vision + Quant + Multi-Device Collectives)
//===----------------------------------------------------------------------===//

#ifndef AETHER_DIALECT_AETHER_AETHEROPS_TD
#define AETHER_DIALECT_AETHER_AETHEROPS_TD

include "aether/Dialect/Aether/AetherTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class Aether_Op<string mnemonic, list<Trait> traits = []>
    : Op<Aether_Dialect, mnemonic, traits>;

// 1. 顶层计算图与输出终结符
def Aether_GraphOp : Aether_Op<"graph", [
    IsolatedFromAbove,
    Symbol,
    SingleBlockImplicitTerminator<"OutputOp">
]> {
  let summary = "Top-level Aether computation graph with symbolic shape parameters";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    StrArrayAttr:$sym_params
  );
  let regions = (region SizedRegion<1>:$body);
}

def Aether_OutputOp : Aether_Op<"output", [Terminator, HasParent<"GraphOp">]> {
  let summary = "Terminates an aether.graph body with output values";
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def Aether_RebindOp : Aether_Op<"rebind", [Pure]> {
  let summary = "Rebinds symbolic shape metadata without data copy";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

// 2. 外部大权重引用与标量常量
def Aether_ConstantExternalOp : Aether_Op<"constant.external", [Pure]> {
  let summary = "External weight reference decoupled from IR payload (e.g. SafeTensors)";
  let arguments = (ins StrAttr:$weight_name);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$weight_name attr-dict `:` type($result)";
}

// 3. 严格同形状逐元素算子（严禁隐式广播）
def Aether_AddOp : Aether_Op<"add", [Pure, SameOperandsAndResultType]> {
  let summary = "Strict elementwise addition (no implicit broadcasting)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def Aether_SubOp : Aether_Op<"sub", [Pure, SameOperandsAndResultType]> {
  let summary = "Strict elementwise subtraction (no implicit broadcasting)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def Aether_MulOp : Aether_Op<"mul", [Pure, SameOperandsAndResultType]> {
  let summary = "Strict elementwise multiplication (no implicit broadcasting)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def Aether_DivOp : Aether_Op<"div", [Pure, SameOperandsAndResultType]> {
  let summary = "Strict elementwise division (no implicit broadcasting)";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def Aether_ScaleOp : Aether_Op<"scale", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise constant scalar scaling: x * factor";
  let arguments = (ins Aether_TensorType:$input, F32Attr:$factor);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_SiluOp : Aether_Op<"silu", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise SiLU activation: x * sigmoid(x)";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_ReluOp : Aether_Op<"relu", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise ReLU activation: max(x, 0)";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_GeluOp : Aether_Op<"gelu", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise GELU activation (exact or tanh approximation)";
  let arguments = (ins
    Aether_TensorType:$input,
    DefaultValuedStrAttr<StrAttr, "none">:$approximate
  );
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_SigmoidOp : Aether_Op<"sigmoid", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise logistic sigmoid activation";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_TanhOp : Aether_Op<"tanh", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise hyperbolic tangent activation";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_ExpOp : Aether_Op<"exp", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise natural exponential";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_SqrtOp : Aether_Op<"sqrt", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise square root";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_NegOp : Aether_Op<"neg", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise arithmetic negation";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def Aether_ReduceMeanOp : Aether_Op<"reduce_mean", [Pure]> {
  let summary = "Reduce mean along a normalized axis";
  let arguments = (ins
    Aether_TensorType:$input,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "true">:$keepdims
  );
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def Aether_ReduceSumOp : Aether_Op<"reduce_sum", [Pure]> {
  let summary = "Reduce sum along a normalized axis";
  let arguments = (ins
    Aether_TensorType:$input,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "true">:$keepdims
  );
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def Aether_CastOp : Aether_Op<"cast", [Pure]> {
  let summary = "Explicit element dtype cast";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// 4. 核心矩阵、归一化、跨模态卷积与量化反量化契约算子
def Aether_MatmulOp : Aether_Op<"matmul", [Pure]> {
  let summary = "Strict matrix multiplication (lhs[..., M, K] x rhs[..., K, N])";
  let arguments = (ins Aether_TensorType:$lhs, Aether_TensorType:$rhs);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
  let hasVerifier = 1;
}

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

def Aether_RMSNormOp : Aether_Op<"rms_norm", [Pure]> {
  let summary = "Numerically stable RMS normalization over the last axis";
  let arguments = (ins Aether_TensorType:$input, Aether_TensorType:$weight, F32Attr:$eps);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input `,` $weight attr-dict `:` `(` type($input) `,` type($weight) `)` `->` type($result)";
  let hasVerifier = 1;
}

def Aether_LayerNormOp : Aether_Op<"layer_norm", [Pure]> {
  let summary = "Standard LayerNorm over the last axis with explicit weight & optional bias";
  let arguments = (ins
    Aether_TensorType:$input,
    Aether_TensorType:$weight,
    Optional<Aether_TensorType>:$bias,
    F32Attr:$eps
  );
  let results = (outs Aether_TensorType:$result);
  let hasVerifier = 1;
}

def Aether_Conv1dOp : Aether_Op<"conv1d", [Pure]> {
  let summary = "1D convolution in NCL layout: [B, C_in, L] * [C_out, C_in/G, K]";
  let arguments = (ins
    Aether_TensorType:$input,
    Aether_TensorType:$weight,
    Optional<Aether_TensorType>:$bias,
    DefaultValuedAttr<I64Attr, "1">:$stride,
    DefaultValuedAttr<I64Attr, "0">:$padding,
    DefaultValuedAttr<I64Attr, "1">:$dilation,
    DefaultValuedAttr<I64Attr, "1">:$groups
  );
  let results = (outs Aether_TensorType:$result);
  let hasVerifier = 1;
}

def Aether_Conv2dOp : Aether_Op<"conv2d", [Pure]> {
  let summary = "2D convolution in NCHW layout: [B, C_in, H, W] * [C_out, C_in/G, KH, KW]";
  let arguments = (ins
    Aether_TensorType:$input,
    Aether_TensorType:$weight,
    Optional<Aether_TensorType>:$bias,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$padding,
    DenseI64ArrayAttr:$dilation,
    DefaultValuedAttr<I64Attr, "1">:$groups
  );
  let results = (outs Aether_TensorType:$result);
  let hasVerifier = 1;
}

def Aether_QuantDequantizeOp : Aether_Op<"quant.dequantize", [Pure]> {
  let summary = "Hardware-agnostic low-bit dequantization contract (FP8 block / AWQ INT4 / W8)";
  let arguments = (ins
    Aether_TensorType:$qweight,
    Aether_TensorType:$scales,
    Optional<Aether_TensorType>:$zeros,
    StrAttr:$scheme,
    I64Attr:$bits,
    DenseI64ArrayAttr:$group_shape
  );
  let results = (outs Aether_TensorType:$result);
  let hasVerifier = 1;
}

def Aether_SoftmaxOp : Aether_Op<"softmax", [Pure, SameOperandsAndResultType]> {
  let summary = "Softmax along a normalized non-negative axis";
  let arguments = (ins Aether_TensorType:$input, I64Attr:$axis);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Aether_EmbeddingOp : Aether_Op<"embedding", [Pure]> {
  let summary = "Token embedding lookup";
  let arguments = (ins Aether_TensorType:$indices, Aether_TensorType:$table);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$indices `,` $table attr-dict `:` `(` type($indices) `,` type($table) `)` `->` type($result)";
}

// 5. 视图、切片、拼接与显式广播
def Aether_BroadcastToOp : Aether_Op<"broadcast_to", [Pure]> {
  let summary = "Explicit shape broadcast to a target symbolic shape";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def Aether_ReshapeOp : Aether_Op<"reshape", [Pure]> {
  let summary = "Strict reshape (no -1 dimension allowed)";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def Aether_TransposeOp : Aether_Op<"transpose", [Pure]> {
  let summary = "Tensor transpose with explicit non-negative permutation";
  let arguments = (ins Aether_TensorType:$input, DenseI64ArrayAttr:$perm);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

def Aether_ConcatOp : Aether_Op<"concat", [Pure]> {
  let summary = "Concatenates tensors along a normalized non-negative axis";
  let arguments = (ins Variadic<Aether_TensorType>:$inputs, I64Attr:$axis);
  let results = (outs Aether_TensorType:$result);
  let hasVerifier = 1;
}

def Aether_SliceOp : Aether_Op<"slice", [Pure]> {
  let summary = "Slices a tensor along a single normalized axis [start, end)";
  let arguments = (ins
    Aether_TensorType:$input,
    I64Attr:$axis,
    I64Attr:$start,
    I64Attr:$end
  );
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// 6. 副作用 Chain、可变 Buffer、跨设备传输、分布式多卡集合通信与 Custom Op
def Aether_ChainCreateOp : Aether_Op<"chain.create", [Pure]> {
  let summary = "Creates a new chain depending on input chains/values";
  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs Aether_ChainType:$result);
  let assemblyFormat = "(`(` $inputs^ `:` type($inputs) `)`)? attr-dict";
}

def Aether_BufferSliceStoreOp : Aether_Op<"buffer.slice_store"> {
  let summary = "In-place slice update into a mutable device buffer (KV Cache / SSM State)";
  let arguments = (ins
    Aether_BufferType:$buffer,
    Aether_TensorType:$value,
    Aether_TensorType:$start_pos,
    I64Attr:$axis,
    Aether_ChainType:$in_chain
  );
  let results = (outs Aether_ChainType:$out_chain);
}

def Aether_PagedKVWriteOp : Aether_Op<"paged_kv_write"> {
  let summary = "Scatter ragged K/V tokens [num_tokens, n_kv, hd] into paged KV block pool via slot_mapping";
  let arguments = (ins
    Aether_TensorType:$key,
    Aether_TensorType:$value,
    Aether_BufferType:$k_cache,
    Aether_BufferType:$v_cache,
    Aether_TensorType:$slot_mapping,
    Aether_ChainType:$in_chain
  );
  let results = (outs Aether_ChainType:$out_chain);
  let hasVerifier = 1;
}

def Aether_PagedAttentionOp : Aether_Op<"paged_attention"> {
  let summary = "Continuous-batching ragged Prefill+Decode Paged Attention over mutable KV block pool";
  let arguments = (ins
    Aether_TensorType:$query,
    Aether_BufferType:$k_cache,
    Aether_BufferType:$v_cache,
    Aether_TensorType:$block_tables,
    Aether_TensorType:$context_lens,
    Aether_TensorType:$cu_seqlens_q,
    Aether_ChainType:$in_chain,
    F32Attr:$scale,
    BoolAttr:$causal
  );
  let results = (outs Aether_TensorType:$result, Aether_ChainType:$out_chain);
  let hasVerifier = 1;
}

def Aether_TransferOp : Aether_Op<"transfer", [Pure]> {
  let summary = "Explicit cross-device tensor transfer";
  let arguments = (ins Aether_TensorType:$input);
  let results = (outs Aether_TensorType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def Aether_AllReduceOp : Aether_Op<"collective.all_reduce", [Pure]> {
  let summary = "Hardware-agnostic multi-device AllReduce (Modular MAX explicit-lane style)";
  let arguments = (ins
    Variadic<Aether_TensorType>:$inputs,
    DefaultValuedStrAttr<StrAttr, "sum">:$reduce_op
  );
  let results = (outs Variadic<Aether_TensorType>:$results);
  let hasVerifier = 1;
}

def Aether_AllGatherOp : Aether_Op<"collective.all_gather", [Pure]> {
  let summary = "Hardware-agnostic multi-device AllGather along a normalized axis";
  let arguments = (ins
    Variadic<Aether_TensorType>:$inputs,
    I64Attr:$axis
  );
  let results = (outs Variadic<Aether_TensorType>:$results);
  let hasVerifier = 1;
}

def Aether_AllToAllOp : Aether_Op<"collective.all_to_all", [Pure]> {
  let summary = "Hardware-agnostic multi-device AllToAll (for Expert Parallel MoE dispatch/combine)";
  let arguments = (ins
    Variadic<Aether_TensorType>:$inputs,
    I64Attr:$split_axis,
    I64Attr:$concat_axis
  );
  let results = (outs Variadic<Aether_TensorType>:$results);
  let hasVerifier = 1;
}

def Aether_YieldOp : Aether_Op<"yield", [Terminator, Pure]> {
  let summary = "Terminates an aether.cond or aether.while region with yielded SSA values";
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
  let hasVerifier = 1;
}

def Aether_CondOp : Aether_Op<"cond"> {
  let summary = "Structured conditional branch with explicit !aether.chain side-effect threading";
  let arguments = (ins Aether_TensorType:$pred);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$thenRegion, SizedRegion<1>:$elseRegion);
  let hasVerifier = 1;
}

def Aether_WhileOp : Aether_Op<"while"> {
  let summary = "Structured loop carrying tensor/buffer/chain state across iterations";
  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$condRegion, SizedRegion<1>:$bodyRegion);
  let hasVerifier = 1;
}

def Aether_AssumeOp : Aether_Op<"assume"> {
  let summary = "Declarative L0 symbolic dimension bound or divisibility constraint (e.g. seq_len >= 1, hidden % 128 == 0)";
  let arguments = (ins
    StrAttr:$symbol,
    StrAttr:$predicate,
    I64Attr:$rhs
  );
  let assemblyFormat = "$symbol $predicate $rhs attr-dict";
  let hasVerifier = 1;
}

def Aether_CallOp : Aether_Op<"call"> {
  let summary = "Modular subgraph invocation referencing another aether.graph in the same module";
  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$operands
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$callee `(` $operands `)` attr-dict `:` functional-type($operands, $results)";
  let hasVerifier = 1;
}

def Aether_CustomOp : Aether_Op<"custom"> {
  let summary = "First-class custom operation hook (FlashAttention / RoPE / MoE / Mamba SSM / NPU kernels)";
  let arguments = (ins
    StrAttr:$symbol,
    Variadic<AnyType>:$operands,
    DefaultValuedAttr<DictionaryAttr, "{}">:$parameters
  );
  let results = (outs Variadic<AnyType>:$results);
}

#endif // AETHER_DIALECT_AETHER_AETHEROPS_TD
