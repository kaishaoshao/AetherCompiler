# 第 9 章 · 小节 01：视觉模型 `ViT-tiny`、可复用积木库、L3 图优化 Pass 与商业 `aether-compile` CLI

> **状态标记**：`[已验证]`（已通过 Clang 19.1.7 + `libmlir-19-dev` 编译、`ctest 11/11` 以及真实 `WinKawaks/vit-tiny-patch16-224` 端到端对拍：`573 ops`, `.aetherbc = 17.7 KB`, `Batch=1 Cosine Sim = 1.000000 / Max Abs Diff = 0.00e+00`, `Batch=2 Cosine Sim = 1.000000`）
> **前置要求**：完成 [第 8 章 · 小节 01](../ch08-native-mlir-and-quantization/01-native-mlir-bridge-and-fp8-awq.md)
> **本节源码文件**：
> - `src/frontend/lib/Transforms/FrontendOptPasses.cpp`（L3 恒等消除、连续转置融合与符号形状特化 Pass）
> - `src/frontend/python/aether/nn/blocks.py`（可复用积木：`PatchEmbedding2d`、`BidirectionalMHA`、`SwiGLUMLP`）
> - `src/frontend/python/aether/models/vit/{config,model,weight_adapter}.py`（真实 ImageNet-1k Vision Transformer）
> - `src/frontend/python/aether/cli.py`（商业 `aether-compile` CLI 打包工具）
> - `benchmarks/examples/frontend/run_vit_tiny_and_cli.py`

---

## 本节学习目标

在商业 AI 编译器前端中，**接入新模型的边际成本**与**硬件无关前端优化能力**直接决定了团队能否支撑客户源源不断的新架构。本节展示四项核心工程能力：

1. **L3 硬件无关图优化 Pass（`src/frontend/lib/Transforms/FrontendOptPasses.cpp`）**：
   - `EliminateIdentityOpsPass`（`--aether-elim-identity`）：自动消除冗余 `broadcast_to` / `reshape` / `cast` / `scale(1.0)` / 恒等 `transpose`，并将连续两次转置 `transpose(transpose(x, p1), p2)` 融合为单次 `transpose(x, p1[p2])`（若抵消则直接替换为 `x`）！
   - `SpecializeShapesPass`（`--aether-specialize-shapes="bindings=batch=1,seq_len=1"`）：将通用符号图一键特化为静态 Decode / Batch=1 专版图，同步折叠代数表达式 `#aether_sh.expr` 并清理退化出来的恒等广播，为未来 NPU 静态内存规划省下大量运行时开销。
2. **可复用公共积木库（`src/frontend/python/aether/nn/blocks.py`）**：
   - 沉淀 `PatchEmbedding2d`、`BidirectionalMHA`、`SwiGLUMLP` 三大跨模型积木，让新接入一个完整的 12 层 Vision Transformer（`ViTForImageClassification`）仅需不到 **90 行**代码！
3. **真实视觉模型 `WinKawaks/vit-tiny-patch16-224` 全栈闭环**：
   - 验证 `aether.conv2d`（Patch Embedding）+ `aether.broadcast_to` + `aether.concat`（拼接 CLS Token）+ 12 层 `BidirectionalMHA` + `aether.slice`（提取 CLS Token）经原生 C++ MLIR-19 编译产出 `17.7 KB` `.aetherbc`。
4. **商业 `aether-compile` CLI（`src/frontend/python/aether/cli.py`）**：
   - 一条命令产出交付给中后端的标准三件套：`<name>.aetherbc` + `<name>.mlir` + `<name>.manifest.json`（含 SHA-256 指纹、算子直方图与权重精度分布）。

---

## Step 1：编写 L3 硬件无关图优化 Pass（`src/frontend/lib/Transforms/FrontendOptPasses.cpp`）

```cpp
#include "aether/Transforms/Passes.h"
#include "aether/Dialect/Aether/AetherDialect.h"
#include "aether/Dialect/AetherSH/AetherSHDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"

#include <cmath>
#include <cstdlib>

namespace aether {
#define GEN_PASS_DEF_ELIMINATEIDENTITYOPS
#define GEN_PASS_DEF_SPECIALIZESHAPES
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

//===----------------------------------------------------------------------===//
// Pass 1: EliminateIdentityOpsPass (硬件无关恒等算子消除 & 连续转置融合)
//===----------------------------------------------------------------------===//

struct ElimIdentityBroadcast : public OpRewritePattern<BroadcastToOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(BroadcastToOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityReshape : public OpRewritePattern<ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityCast : public OpRewritePattern<CastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getResult().getType())
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct ElimIdentityScale : public OpRewritePattern<ScaleOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ScaleOp op,
                                PatternRewriter &rewriter) const override {
    if (std::fabs(op.getFactor().convertToFloat() - 1.0f) > 1e-7f)
      return failure();
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

struct SimplifyTranspose : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto perm = op.getPerm();
    bool isIdentity = true;
    for (size_t i = 0; i < perm.size(); ++i) {
      if (perm[i] != static_cast<int64_t>(i)) {
        isIdentity = false;
        break;
      }
    }
    if (isIdentity && op.getInput().getType() == op.getResult().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }

    // 融合连续两次转置：transpose(transpose(x, p1), p2) -> transpose(x, p1[p2])
    if (auto prev = op.getInput().getDefiningOp<TransposeOp>()) {
      auto p1 = prev.getPerm();
      SmallVector<int64_t> composed;
      composed.reserve(perm.size());
      for (int64_t idx : perm)
        composed.push_back(p1[idx]);
      rewriter.replaceOpWithNewOp<TransposeOp>(
          op, op.getResult().getType(), prev.getInput(),
          rewriter.getDenseI64ArrayAttr(composed));
      return success();
    }
    return failure();
  }
};

struct EliminateIdentityOpsPass
    : public aether::impl::EliminateIdentityOpsBase<EliminateIdentityOpsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ElimIdentityBroadcast, ElimIdentityReshape, ElimIdentityCast,
                 ElimIdentityScale, SimplifyTranspose>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Pass 2: SpecializeShapesPass (通用符号图 -> NPU 静态特化图)
//===----------------------------------------------------------------------===//

static Attribute substituteDim(MLIRContext *ctx, Attribute dim,
                               const llvm::StringMap<int64_t> &env) {
  if (auto s = llvm::dyn_cast<sh::SymDimAttr>(dim)) {
    auto it = env.find(s.getName());
    if (it != env.end())
      return sh::ConstDimAttr::get(ctx, it->second);
    return dim;
  }
  if (auto e = llvm::dyn_cast<sh::ExprDimAttr>(dim)) {
    Attribute lhs = substituteDim(ctx, e.getLhs(), env);
    Attribute rhs = substituteDim(ctx, e.getRhs(), env);
    return sh::ExprDimAttr::getCanonical(ctx, e.getKind(), lhs, rhs);
  }
  return dim;
}

static Type specializeType(MLIRContext *ctx, Type ty,
                           const llvm::StringMap<int64_t> &env) {
  if (auto t = llvm::dyn_cast<aether::TensorType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : t.getShape().getDims())
      dims.push_back(substituteDim(ctx, d, env));
    return aether::TensorType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   t.getElementType(), t.getDevice(),
                                   t.getMetadata());
  }
  if (auto b = llvm::dyn_cast<aether::BufferType>(ty)) {
    SmallVector<Attribute> dims;
    for (Attribute d : b.getShape().getDims())
      dims.push_back(substituteDim(ctx, d, env));
    return aether::BufferType::get(ctx, sh::ShapeAttr::get(ctx, dims),
                                   b.getElementType(), b.getDevice(),
                                   b.getMetadata());
  }
  return ty;
}

struct SpecializeShapesPass
    : public aether::impl::SpecializeShapesBase<SpecializeShapesPass> {
  using SpecializeShapesBase::SpecializeShapesBase;

  void runOnOperation() override {
    llvm::StringMap<int64_t> env;
    StringRef spec(bindings);
    while (!spec.empty()) {
      auto [item, rest] = spec.split(',');
      spec = rest;
      item = item.trim();
      if (item.empty())
        continue;
      auto [k, v] = item.split('=');
      k = k.trim();
      v = v.trim();
      int64_t parsed = 0;
      if (k.empty() || v.getAsInteger(10, parsed)) {
        getOperation().emitError("invalid shape binding in aether-specialize-shapes: ")
            << item;
        signalPassFailure();
        return;
      }
      env[k] = parsed;
    }
    if (env.empty())
      return;

    MLIRContext *ctx = &getContext();
    Builder b(ctx);

    getOperation().walk([&](aether::GraphOp graphOp) {
      if (graphOp.getBody().empty())
        return;
      Block &entry = graphOp.getBody().front();
      for (BlockArgument arg : entry.getArguments())
        arg.setType(specializeType(ctx, arg.getType(), env));
      for (Operation &op : entry) {
        for (OpResult res : op.getResults())
          res.setType(specializeType(ctx, res.getType(), env));
      }

      SmallVector<Attribute> remainingSyms;
      for (Attribute a : graphOp.getSymParams()) {
        auto s = llvm::cast<StringAttr>(a);
        if (!env.count(s.getValue()))
          remainingSyms.push_back(s);
      }
      graphOp.setSymParamsAttr(b.getArrayAttr(remainingSyms));

      if (auto outOp = dyn_cast_or_null<aether::OutputOp>(entry.getTerminator())) {
        SmallVector<Type> inTypes(entry.getArgumentTypes().begin(),
                                  entry.getArgumentTypes().end());
        SmallVector<Type> outTypes(outOp.getOperandTypes().begin(),
                                   outOp.getOperandTypes().end());
        graphOp.setFunctionTypeAttr(
            TypeAttr::get(b.getFunctionType(inTypes, outTypes)));
      }
    });

    // 特化后立即清理因静态化退化为恒等的 broadcast_to / reshape
    RewritePatternSet patterns(ctx);
    patterns.add<ElimIdentityBroadcast, ElimIdentityReshape, ElimIdentityCast,
                 ElimIdentityScale, SimplifyTranspose>(ctx);
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
```

---

## Step 2：沉淀公共模型积木（`src/frontend/python/aether/nn/blocks.py`）

```python
"""P2 Reusable High-Level Building Blocks (drastically lowering the cost of onboarding new models)."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, ops
from aether.nn.module import Conv2d, Linear, Module


class PatchEmbedding2d(Module):
    """通用视觉 Patch Embedding 积木（供 ViT / CLIP / SigLIP / VLM 复用）。

    [B, C, H, W] -> Conv2d(k=P, s=P) -> [B, D, H/P, W/P] -> Reshape [B, D, N] -> Transpose [B, N, D]
    """

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: int,
        num_patches: int,
        weight_name: str,
        bias_name: str | None = None,
        *,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.proj = Conv2d(
            in_channels,
            hidden_size,
            patch_size,
            weight_name,
            bias_name,
            stride=patch_size,
            padding=0,
            dtype=dtype,
            device=device,
        )

    def forward(self, pixel_values: TensorValue) -> TensorValue:
        h = self.proj(pixel_values)
        batch_dim = h.type.shape[0]
        h = ops.reshape(h, [batch_dim, self.hidden_size, self.num_patches])
        return ops.transpose(h, [0, 2, 1])


class BidirectionalMHA(Module):
    """通用双向/因果多头注意力积木（复用 `aether.whisper_mha` 标准 SDPA 契约）。"""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        q_weight: str,
        k_weight: str,
        v_weight: str,
        o_weight: str,
        *,
        q_bias: str | None = None,
        k_bias: str | None = None,
        v_bias: str | None = None,
        o_bias: str | None = None,
        is_causal: bool = False,
        dtype: DType = DType.f32,
        device: DeviceRef | None = None,
    ):
        import aether.models.whisper.custom_ops  # noqa: F401

        dev = device or DeviceRef.NPU(0)
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.is_causal = is_causal
        self.q_proj = Linear(hidden_size, hidden_size, q_weight, q_bias, dtype=dtype, device=dev)
        self.k_proj = Linear(hidden_size, hidden_size, k_weight, k_bias, dtype=dtype, device=dev)
        self.v_proj = Linear(hidden_size, hidden_size, v_weight, v_bias, dtype=dtype, device=dev)
        self.o_proj = Linear(hidden_size, hidden_size, o_weight, o_bias, dtype=dtype, device=dev)

    def forward(self, x: TensorValue) -> TensorValue:
        attn = ops.custom(
            "aether.whisper_mha",
            values=[self.q_proj(x), self.k_proj(x), self.v_proj(x)],
            out_types=[x.type],
            parameters={
                "num_heads": self.num_heads,
                "head_dim": self.head_dim,
                "is_causal": self.is_causal,
            },
        )[0]
        return self.o_proj(attn)


class SwiGLUMLP(Module):
    """通用 SwiGLU FFN 积木（支持无缝注入 Linear / FP8BlockLinear / AWQInt4Linear 任意线性层）。"""

    def __init__(self, gate_proj: Module, up_proj: Module, down_proj: Module):
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: TensorValue) -> TensorValue:
        return self.down_proj(ops.silu(self.gate_proj(x)) * self.up_proj(x))
```

---

## Step 3：用积木 90 行搭建真实 Vision Transformer（`src/frontend/python/aether/models/vit/model.py`）

```python
"""Vision Transformer (ViTForImageClassification) built concisely on Aether Reusable Blocks."""

from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.models.vit.config import ViTConfig
from aether.nn import BidirectionalMHA, LayerNorm, Linear, Module, PatchEmbedding2d


class ViTLayer(Module):
    def __init__(self, cfg: ViTConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"vit.encoder.layer.{idx}"
        self.ln_before = LayerNorm(
            cfg.hidden_size, f"{p}.layernorm_before.weight", f"{p}.layernorm_before.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.attn = BidirectionalMHA(
            cfg.hidden_size,
            cfg.num_attention_heads,
            q_weight=f"{p}.attention.attention.query.weight",
            k_weight=f"{p}.attention.attention.key.weight",
            v_weight=f"{p}.attention.attention.value.weight",
            o_weight=f"{p}.attention.output.dense.weight",
            q_bias=f"{p}.attention.attention.query.bias",
            k_bias=f"{p}.attention.attention.key.bias",
            v_bias=f"{p}.attention.attention.value.bias",
            o_bias=f"{p}.attention.output.dense.bias",
            is_causal=False,
            dtype=dtype,
            device=dev,
        )
        self.ln_after = LayerNorm(
            cfg.hidden_size, f"{p}.layernorm_after.weight", f"{p}.layernorm_after.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.fc1 = Linear(
            cfg.hidden_size, cfg.intermediate_size,
            f"{p}.intermediate.dense.weight", f"{p}.intermediate.dense.bias",
            dtype=dtype, device=dev,
        )
        self.fc2 = Linear(
            cfg.intermediate_size, cfg.hidden_size,
            f"{p}.output.dense.weight", f"{p}.output.dense.bias",
            dtype=dtype, device=dev,
        )

    def forward(self, x: TensorValue) -> TensorValue:
        x = x + self.attn(self.ln_before(x))
        return x + self.fc2(ops.gelu(self.fc1(self.ln_after(x))))


class ViTForImageClassification(Module):
    """完整对齐 HuggingFace ViTForImageClassification（Patch Conv2d + CLS Concat + 12 层 ViT + Slice）。"""

    def __init__(self, cfg: ViTConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.patch_embed = PatchEmbedding2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            cfg.num_patches,
            "vit.embeddings.patch_embeddings.projection.weight",
            "vit.embeddings.patch_embeddings.projection.bias",
            dtype=dtype,
            device=dev,
        )
        self.cls_token = Weight("vit.embeddings.cls_token", dtype, (1, 1, cfg.hidden_size), device=dev)
        self.pos_embed = Weight(
            "vit.embeddings.position_embeddings", dtype, (1, cfg.num_patches + 1, cfg.hidden_size), device=dev
        )
        self.layers = [ViTLayer(cfg, i, dtype=dtype, device=dev) for i in range(cfg.num_hidden_layers)]
        self.layernorm = LayerNorm(
            cfg.hidden_size, "vit.layernorm.weight", "vit.layernorm.bias",
            eps=cfg.layer_norm_eps, dtype=dtype, device=dev,
        )
        self.classifier = Linear(
            cfg.hidden_size, cfg.num_labels, "classifier.weight", "classifier.bias", dtype=dtype, device=dev
        )

    def forward(self, pixel_values: TensorValue) -> TensorValue:
        # 1. Conv2d Patch Embedding: [batch, 3, 224, 224] -> [batch, 196, 192]
        patches = self.patch_embed(pixel_values)
        batch_dim = patches.type.shape[0]
        # 2. 显式广播 CLS Token [1, 1, D] -> [batch, 1, D] 并拼接 -> [batch, 197, D]
        cls = ops.broadcast_to(ops.constant_external(self.cls_token), [batch_dim, 1, self.cfg.hidden_size])
        x = ops.concat([cls, patches], axis=1)
        x = x + ops.constant_external(self.pos_embed)
        # 3. 12 层 Bidirectional ViT Encoder
        for layer in self.layers:
            x = layer(x)
        x = self.layernorm(x)
        # 4. 提取 CLS Token [batch, 0:1, D] -> [batch, D] -> 1000 类 ImageNet Logits
        cls_out = ops.reshape(ops.slice_axis(x, axis=1, start=0, end=1), [batch_dim, self.cfg.hidden_size])
        return self.classifier(cls_out)
```

---

## Step 4：用商业 `aether-compile` CLI 一键打包交付物

```bash
# 编译 ViT-tiny 并生成 batch=1 静态特化 `.aetherbc` + `.mlir` + `.manifest.json`
PYTHONPATH=python python3 -m aether.cli \
  --model vit \
  --model-dir /home/kaikai/learn/models/vit-tiny-patch16-224 \
  --out-dir /tmp/aether_out \
  --specialize batch=1

# 实测运行 ViT-tiny 端到端动态多 Batch 对拍
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  .venv/bin/python3 -B benchmarks/examples/frontend/ch09-vision-and-frontend-opt/run_vit_tiny_and_cli.py
```

实测输出：
```text
[ViT Native MLIR-19] vit-tiny-patch16-224: 573 ops, .aetherbc=17.7 KB, digest=8ea10f8604c221cc... (146.1 ms)
[ViT Parity] Batch=1: Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[ViT Parity] Batch=2: Cosine Sim=1.000000, Max Abs Diff=8.11e-06
```
