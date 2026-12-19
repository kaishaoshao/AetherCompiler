# 第 8 章 · 小节 01：原生 C++ MLIR-19 全算子合流与低比特量化实战（`Qwen3-0.6B-FP8` & `Qwen2.5-0.5B-AWQ`）

> **状态标记**：`[已验证]`（已实测通过 Clang 19.1.7 + `libmlir-19-dev` + 真实 **Qwen3-0.6B-FP8** 与 **Qwen2.5-0.5B-Instruct-AWQ** 端到端吐字、原生 `.aetherbc` 往返与 Golden 对拍：`Cosine Sim = 1.000000, Max Abs Diff = 0.00e+00`）
> **前置要求**：完成 [第 7 章 · 小节 01](../ch07-real-moe/01-granite-32-expert-moe-end-to-end.md)
> **本节源码文件**：
> - `bindings/src/aether_core.cpp`（全 30+ 算子 + `BufferType` / `ChainType` / `f8E4M3FN` / `CustomOp` / `specialize_shapes`）
> - `src/frontend/python/aether/graph/native_bridge.py`（Single-Source-of-Truth：任意 Python `GraphModuleIR` → 原生 C++ MLIR-19 `.aetherbc`）
> - `src/frontend/python/aether/nn/quant.py`（`FP8BlockLinear` & `AWQInt4Linear`）
> - `src/frontend/python/aether/models/qwen2_awq/{config,model,weight_adapter}.py`
> - `benchmarks/examples/frontend/run_quantized_llms_and_native_bc.py`

---

## 本节学习目标

1. **消除 Python / C++ 双轨 IR（P0 Single Source of Truth）**：
   - 将 Python SDK 构出的任意全量模型（Qwen3、Granite-3.1 32 专家 MoE、Whisper、ViT、ONNX、`torch.export`）经由 `src/frontend/python/aether/graph/native_bridge.py` 全部下沉到真实 C++ MLIR-19 模块，执行 `aether::buildFrontendPipeline`、`mlir::verify`，并导出通过 `verify_bytecode` 无损往返校验的真实 **`.aetherbc`** 二进制契约！
2. **定义硬件无关的低比特量化契约（`aether.quant.dequantize`）**：
   - 不绑死任何一家 NPU 的私有打包格式，用单一标准算子统一表达 **FP8 2D-Block (`[128, 128]`)**、**AWQ INT4 (`group_size=128`)**、**W8 对称量化** 等商业主流方案；
   - 未来支持原生 FP8 / W4A16 TensorCore 的中后端只需把 `aether.quant.dequantize + matmul` 融合为一条硬件指令！
3. **两套真实商用量化权重端到端吐字验证**：
   - **官方 FP8 块量化**：`Qwen/Qwen3-0.6B-FP8`（保留原生 `torch.float8_e4m3fn` + `weight_scale_inv`，`.aetherbc = 41.5 KB`）
   - **官方 W4A16 INT4 AWQ**：`Qwen/Qwen2.5-0.5B-Instruct-AWQ`（保留原生 `int32` 打包 `qweight` / `qzeros` + `scales`，`.aetherbc = 44.3 KB`）

---

## 商业级踩坑实录（写代码前必看）

1. **大坑一：MLIR-19 Rank-0 标量形状 `<[]>` 导致 `.aetherbc` 往返解析失败！**
   - LLM 的 `start_pos` 输入是标量张量 `TensorType(DType.i64, [])`。
   - 如果 `AetherSH_ShapeAttr` 使用默认 TableGen `assemblyFormat = "\`<` \`[` $dims \`]` \`>`"`，它在打印 `<[]>` 后，反序列化时 `ArrayRefParameter` 解析器会报 `expected attribute value`！
   - **解法**：在 `AetherSHAttrs.td` 中开启 `let hasCustomAssemblyFormat = 1;`，并在 `AetherSHDialect.cpp` 用 `parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, ...)` 实现自定义 `ShapeAttr::parse/print`，完美支持空维度 `[]` 与任意符号维度列表！
2. **大坑二：`WeightRegistry` 加载 FP8 SafeTensors 时切勿提前转成 `float32`！**
   - 在 PyTorch 中 `torch.float8_e4m3fn.is_floating_point()` 返回 **`True`**！
   - 因此 `WeightRegistry.from_safetensors_dir(..., preserve_fp8=True)` 必须显式跳过 `float8_e4m3fn / float8_e5m2`，让真实 FP8 权重零拷贝流进 `aether.quant.dequantize`。
3. **大坑三：AutoAWQ GEMM 的 8×INT4 交织位序！**
   - AutoAWQ 并非顺序 `[0,1,2,3,4,5,6,7]` 打包，而是按 `[0, 2, 4, 6, 1, 3, 5, 7]` 交织塞进一个 `int32`。
   - 因此解包回逻辑列顺序 `[0..7]` 对应的右移位数是 **`[0, 16, 4, 20, 8, 24, 12, 28]`**！错一位，24 层前向后会吐出完全乱码。

---

## Step 1：硬件无关量化模块 `FP8BlockLinear` 与 `AWQInt4Linear`（`src/frontend/python/aether/nn/quant.py`）

```python
"""Hardware-agnostic Quantized NN Modules (FP8 2D-Block & AWQ INT4 W4A16)."""

from __future__ import annotations

import math

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.nn.module import Module


class FP8BlockLinear(Module):
    """官方 Qwen3-FP8 / DeepSeek-V3 2D 块量化 FP8 Linear（保留原生 f8E4M3FN 权重契约）。

    IR 表示：
      `w_deq = aether.quant.dequantize(qweight [out, in] f8E4M3FN, scale_inv [out//bh, in//bw], scheme="fp8_block")`
      `y = aether.matmul(x, aether.transpose(w_deq, [1, 0]))`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_name: str,
        scale_inv_name: str,
        bias_name: str | None = None,
        *,
        block_size: tuple[int, int] = (128, 128),
        act_dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.act_dtype = act_dtype

        bh, bw = block_size
        sh = math.ceil(out_features / bh)
        sw = math.ceil(in_features / bw)

        self.qweight = Weight(weight_name, DType.fp8_e4m3fn, (out_features, in_features), device=dev)
        self.scale_inv = Weight(scale_inv_name, act_dtype, (sh, sw), device=dev)
        self.bias = Weight(bias_name, act_dtype, (out_features,), device=dev) if bias_name else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scale_inv)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            None,
            scheme="fp8_block",
            bits=8,
            group_shape=list(self.block_size),
            out_shape=(self.out_features, self.in_features),
            out_dtype=self.act_dtype,
        )
        w_t = ops.transpose(w_deq, [1, 0])
        y = ops.matmul(x, w_t)
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y


class AWQInt4Linear(Module):
    """官方 AutoAWQ / Qwen2.5-AWQ W4A16 INT4 分组量化 Linear。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prefix: str,
        *,
        has_bias: bool = False,
        group_size: int = 128,
        act_dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        dev = device or DeviceRef.NPU(0)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.act_dtype = act_dtype

        pack = out_features // 8
        ng = math.ceil(in_features / group_size)
        self.qweight = Weight(f"{prefix}.qweight", DType.i32, (in_features, pack), device=dev)
        self.qzeros = Weight(f"{prefix}.qzeros", DType.i32, (ng, pack), device=dev)
        self.scales = Weight(f"{prefix}.scales", act_dtype, (ng, out_features), device=dev)
        self.bias = Weight(f"{prefix}.bias", act_dtype, (out_features,), device=dev) if has_bias else None

    def forward(self, x: TensorValue) -> TensorValue:
        qw = ops.constant_external(self.qweight)
        sc = ops.constant_external(self.scales)
        qz = ops.constant_external(self.qzeros)
        w_deq = ops.quant_dequantize(
            qw,
            sc,
            qz,
            scheme="awq_int4",
            bits=4,
            group_shape=[self.group_size],
            out_shape=(self.in_features, self.out_features),
            out_dtype=self.act_dtype,
        )
        y = ops.matmul(x, w_deq)
        if self.bias is not None:
            y = ops.add(y, ops.constant_external(self.bias))
        return y
```

---

## Step 2：FP8 2D-Block 与 AWQ INT4 精确参考反量化（`src/frontend/python/aether/interpreter/torch_backend.py`）

```python
def dequantize_reference(
    qweight: Any,
    scales: Any,
    zeros: Any | None,
    *,
    scheme: str,
    bits: int,
    group_shape: list[int],
    out_dtype: Any = None,
) -> Any:
    import torch

    target_dt = out_dtype or torch.float32

    if scheme == "fp8_block":
        # qweight: [out, in] float8_e4m3fn; scales: [ceil(out/bh), ceil(in/bw)]
        bh, bw = int(group_shape[0]), int(group_shape[1])
        out_f, in_f = qweight.shape
        sc = scales.float().repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
        sc = sc[:out_f, :in_f]
        return (qweight.float() * sc).to(target_dt)

    if scheme == "awq_int4":
        # AutoAWQ GEMM 交织位序：[0, 2, 4, 6, 1, 3, 5, 7] -> 逻辑列移位 [0, 16, 4, 20, 8, 24, 12, 28]
        assert zeros is not None, "awq_int4 requires qzeros"
        g = int(group_shape[0])
        shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=qweight.device, dtype=torch.int32)
        qw_unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(qweight.shape[0], -1)
        qz_unpacked = ((zeros.unsqueeze(-1) >> shifts) & 0xF).reshape(zeros.shape[0], -1)
        qz_full = qz_unpacked.repeat_interleave(g, dim=0)[: qweight.shape[0]]
        sc_full = scales.float().repeat_interleave(g, dim=0)[: qweight.shape[0]]
        return ((qw_unpacked.float() - qz_full.float()) * sc_full).to(target_dt)
```

---

## Step 3：运行真实 FP8 & AWQ INT4 大模型并导出原生 C++ MLIR-19 `.aetherbc`

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
.venv/bin/python3 -B benchmarks/examples/frontend/ch08-native-mlir-and-quantization/run_quantized_llms_and_native_bc.py
```

实测输出：
```text
[FP8 Native MLIR-19] Qwen3-0.6B-FP8: 1491 ops, .aetherbc=41.5 KB, digest=d6eacc3b5115036d... (501.4 ms)
[FP8 Parity] Prefill Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[FP8 Generate] 'The capital of France is' -> ' Paris. The capital of'

[AWQ-INT4 Native MLIR-19] Qwen2.5-0.5B-AWQ: 1447 ops, .aetherbc=44.3 KB, digest=0af99cb06508ff01... (430.8 ms)
[AWQ-INT4 Parity] Prefill Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[AWQ-INT4 Generate] 'The capital of France is' -> ' Paris. The capital of'
```

下一章进入视觉模型、可复用积木库、L3 硬件无关优化 Pass 与商业 `aether-compile` CLI！→ [第 9 章 · 小节 01：视觉模型 `ViT-tiny`、积木库、L3 优化与 CLI](../ch09-vision-and-frontend-opt/01-vit-reusable-blocks-opt-passes-and-cli.md)
