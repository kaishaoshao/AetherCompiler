# 5.2 节：手把手接入 DeepSeek-V3 稀疏 MoE 与 `torch.export` 黑盒统一导入（零省略完整代码）

## 1. 这节课做什么

按 **Step 1 → Step 4** 亲手验证 Aether Frontend 面对商业生态的两大终极考验——**在不改动任何 Layer 0/1 核心方言代码的前提下**：
- **Step 1**：实现 DeepSeek-V3 / Qwen3-MoE 风格的 **Shared Expert + Top-K Routed SwiGLU Experts**；
- **Step 2**：实现黑盒 PyTorch `torch.export`（Core ATen FX）→ `aether_r` → `aether` 统一导入器（完整保留 `torch.export.Dim` 动态符号维）；
- **Step 3**：写出完整自动化回归测试 `tests/python/test_real_models_and_importers.py`；
- **Step 4**：一键跑通全部 **21 项全量门禁**。

```text
白盒模型 (Qwen3 / DeepSeek-MoE) ──┐
                                  ├──▶ aether_r ──▶ FrontendPipeline ──▶ Layer 1 aether IR
黑盒模型 (torch.export Core ATen) ┘                                           │
                                                                              ▼
                                                            AetherTorchInterpreter / 未来 NPU 后端
```

---

## Step 1：实现 DeepSeek-V3 风格稀疏 MoE（`src/frontend/python/aether/models/deepseek_moe/model.py`）

新建 `src/frontend/python/aether/models/deepseek_moe/model.py`，完整写入以下代码：

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aether.dtype import DType, DeviceRef
from aether.graph import TensorValue, Weight, ops
from aether.interpreter.torch_backend import register_torch_custom_ref
from aether.nn import Linear, Module, RMSNorm


@dataclass(frozen=True)
class DeepSeekMoEConfig:
    hidden_size: int = 64
    moe_intermediate_size: int = 32
    shared_intermediate_size: int = 64
    num_routed_experts: int = 8
    num_experts_per_tok: int = 2
    rms_norm_eps: float = 1e-6


@register_torch_custom_ref("aether.moe_topk_swiglu")
def _moe_topk_swiglu_torch_handler(
    x: Any, router_logits: Any, gate_weights: Any, up_weights: Any, down_weights: Any, *, top_k: int,
) -> list[Any]:
    """PyTorch 参考内核：Top-K Softmax 路由 + 稀疏 SwiGLU 专家加权聚合。"""
    import torch
    import torch.nn.functional as F

    # 1. 对路由 Logits 在 float32 下做 Softmax 并取 Top-K 归一化权重
    probs = F.softmax(router_logits.float(), dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)  # [B, S, K]
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    bsz, seq_len, hidden = x.shape
    flat_x = x.reshape(-1, hidden)                 # [N, H]
    flat_idx = topk_idx.reshape(-1, top_k)         # [N, K]
    flat_w = topk_w.reshape(-1, top_k)             # [N, K]
    out = torch.zeros_like(flat_x)

    # 2. 按专家号分组收集被路由到的 token，执行 SwiGLU 后按门控权重 index_add_ 累加回原位
    for e in range(gate_weights.shape[0]):
        token_mask, k_slot = torch.where(flat_idx == e)
        if token_mask.numel() == 0:
            continue
        xe = flat_x[token_mask]
        h = F.silu(xe @ gate_weights[e]) * (xe @ up_weights[e])
        ye = h @ down_weights[e]
        out.index_add_(0, token_mask, ye * flat_w[token_mask, k_slot].unsqueeze(-1))

    return [out.reshape(bsz, seq_len, hidden)]


class DeepSeekMoEBlock(Module):
    """DeepSeek-V3 MoE 层 = 稠密 Shared Expert + 稀疏 Top-K Routed Experts。"""

    def __init__(self, cfg: DeepSeekMoEConfig, layer_idx: int = 0, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"layers.{layer_idx}"
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, f"{p}.norm.weight", cfg.rms_norm_eps, device=dev)

        # Shared Expert：所有 token 均经过，直接使用标准 aether 算子
        self.shared_gate = Linear(cfg.hidden_size, cfg.shared_intermediate_size, f"{p}.shared.gate.weight", device=dev)
        self.shared_up = Linear(cfg.hidden_size, cfg.shared_intermediate_size, f"{p}.shared.up.weight", device=dev)
        self.shared_down = Linear(cfg.shared_intermediate_size, cfg.hidden_size, f"{p}.shared.down.weight", device=dev)

        # Router + 堆叠路由专家权重 [E, H, I] / [E, I, H]
        self.router = Linear(cfg.hidden_size, cfg.num_routed_experts, f"{p}.moe.router.weight", device=dev)
        self.experts_gate = Weight(f"{p}.moe.experts.gate.weight", DType.f32, (cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size), device=dev)
        self.experts_up = Weight(f"{p}.moe.experts.up.weight", DType.f32, (cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size), device=dev)
        self.experts_down = Weight(f"{p}.moe.experts.down.weight", DType.f32, (cfg.num_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size), device=dev)

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.norm(x)
        shared_out = self.shared_down(ops.silu(self.shared_gate(h)) * self.shared_up(h))

        # 【关键设计】用 aether.custom 保留稀疏路由宏观语义（has_side_effect=False 允许纯计算调度），
        # 绝不在前端把动态 Token Dispatch 炸碎成低效 scatter/gather 循环，留给未来 NPU 直接下沉 Grouped GEMM！
        logits = self.router(h)
        routed_out = ops.custom(
            "aether.moe_topk_swiglu",
            values=[
                h, logits,
                ops.constant_external(self.experts_gate),
                ops.constant_external(self.experts_up),
                ops.constant_external(self.experts_down),
            ],
            out_types=[h.type],
            parameters={"top_k": self.cfg.num_experts_per_tok},
            has_side_effect=False,
        )[0]
        return x + shared_out + routed_out
```

---

## Step 2：实现 `torch.export` → `aether_r` → `aether` 统一导入器（`src/frontend/python/aether/importers/torch_export.py`）

新建 `src/frontend/python/aether/importers/torch_export.py`，完整写入以下代码：

```python
from __future__ import annotations

from typing import Any, Sequence

from aether.dtype import DType, DeviceRef
from aether.graph import Graph, TensorType, Weight, ops
from aether.nn import CompiledModel


def _torch_dtype_to_aether(tdtype: Any) -> DType:
    import torch
    mapping = {
        torch.float32: DType.f32,
        torch.float16: DType.f16,
        torch.bfloat16: DType.bf16,
        torch.int64: DType.i64,
        torch.int32: DType.i32,
        torch.int8: DType.i8,
        torch.bool: DType.bool,
    }
    if tdtype not in mapping:
        raise TypeError(f"Unsupported torch dtype for Aether import: {tdtype}")
    return mapping[tdtype]


def _fx_shape_to_dims(shape: Sequence[Any]) -> list[int | str]:
    # PyTorch SymInt（由 torch.export.Dim 创建）转字符串即自动成为 Aether 的 SymbolicDim！
    return [s if isinstance(s, int) else str(s) for s in shape]


def from_torch_export(
    module: Any,
    example_args: tuple[Any, ...],
    *,
    dynamic_shapes: Any = None,
    name: str | None = None,
    device: DeviceRef | None = None,
) -> tuple[CompiledModel, dict[str, Any]]:
    """将任意 PyTorch nn.Module 通过 torch.export 统一下降到 Layer 1 `aether` IR。"""
    import torch

    dev = device or DeviceRef.NPU(0)
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    graph_sig = ep.graph_signature
    state_dict = ep.state_dict

    # 【关键细节 1】通过 graph_signature 把被 torch.export 平铺成 placeholder 的模型参数/Buffer
    # 剥离出来转成 aether.constant.external，保持“图权分离”不污染用户图签名！
    param_and_buf_inputs: dict[str, str] = {}
    param_and_buf_inputs.update(graph_sig.inputs_to_parameters)
    param_and_buf_inputs.update(graph_sig.inputs_to_buffers)

    input_types: list[TensorType] = []
    for node in ep.graph.nodes:
        if node.op == "placeholder" and node.name not in param_and_buf_inputs:
            val_meta = node.meta["val"]
            input_types.append(
                TensorType(_torch_dtype_to_aether(val_meta.dtype), _fx_shape_to_dims(val_meta.shape), device=dev)
            )

    weights: dict[str, Any] = {}
    graph_name = name or module.__class__.__name__.lower()

    with Graph(graph_name, input_types) as g:
        env: dict[Any, Any] = {}
        user_in_iter = iter(g.inputs)

        for node in ep.graph.nodes:
            if node.op == "placeholder":
                if node.name in param_and_buf_inputs:
                    wname = param_and_buf_inputs[node.name]
                    wt = state_dict[wname].detach()
                    weights[wname] = wt
                    env[node] = ops.constant_external(
                        Weight(wname, _torch_dtype_to_aether(wt.dtype), tuple(wt.shape), device=dev)
                    )
                else:
                    env[node] = next(user_in_iter)
                continue

            if node.op == "output":
                outs = node.args[0]
                if not isinstance(outs, (tuple, list)):
                    outs = (outs,)
                g.output(*(env[o] for o in outs))
                continue

            if node.op != "call_function":
                raise NotImplementedError(f"Unsupported FX node op: {node.op}")

            target_name, a = str(node.target), node.args
            if target_name == "aten.linear.default":
                # aten.linear(x, weight[out, in], bias=None) -> matmul(x, weight^T) + bias
                y = ops.matmul(env[a[0]], ops.transpose(env[a[1]], [1, 0]))
                if len(a) > 2 and a[2] is not None:
                    y = ops.add(y, env[a[2]])  # 发射 aether_r.add，复用统一广播合法化！
                env[node] = y
            elif target_name in ("aten.mm.default", "aten.bmm.default", "aten.matmul.default"):
                env[node] = ops.matmul(env[a[0]], env[a[1]])
            elif target_name == "aten.add.Tensor":
                env[node] = ops.add(env[a[0]], env[a[1]])
            elif target_name == "aten.mul.Tensor":
                env[node] = ops.mul(env[a[0]], env[a[1]])
            elif target_name == "aten.silu.default":
                env[node] = ops.silu(env[a[0]])
            elif target_name in ("aten.reshape.default", "aten.view.default"):
                dims = [int(d) if isinstance(d, int) else str(d) for d in a[1]]
                env[node] = ops.reshape(env[a[0]], dims)
            elif target_name == "aten.permute.default":
                env[node] = ops.transpose(env[a[0]], list(a[1]))
            elif target_name == "aten.transpose.int":
                x = env[a[0]]
                rank = x.type.rank
                d0 = a[1] + rank if a[1] < 0 else a[1]
                d1 = a[2] + rank if a[2] < 0 else a[2]
                perm = list(range(rank))
                perm[d0], perm[d1] = perm[d1], perm[d0]
                env[node] = ops.transpose(x, perm)
            elif target_name in ("aten._softmax.default", "aten.softmax.int"):
                env[node] = ops.softmax(env[a[0]], axis=int(a[1]))
            elif target_name == "aten.embedding.default":
                # 【关键细节 2】aten.embedding(weight, indices) 与 Aether ops.embedding(indices, table) 顺序相反！
                env[node] = ops.embedding(env[a[1]], env[a[0]])
            else:
                raise NotImplementedError(f"ATen op '{target_name}' is not yet lowered")

    return CompiledModel(g.build_ir(run_pipeline=True)), weights
```

---

## Step 3：编写自动化回归测试（`tests/python/test_real_models_and_importers.py`）

新建 `tests/python/test_real_models_and_importers.py`（已同步落盘），包含 4 项关键验证：
1. `test_torch_export_importer_dynamic_mlp_parity`：用 `torch.export.Dim("batch", min=1, max=32)` 导出黑盒 SwiGLU MLP，验证只编一次并在 `batch=1` 与 `batch=5` 下与原生 PyTorch `CosSim > 0.999999`、`MaxDiff < 1e-5`；
2. `test_deepseek_moe_block_symbolic_compile_and_parity`：验证稀疏 MoE 块无 `aether_r` 残留且在 `(1,3)`、`(2,5)` 动态形状下输出全部有限；
3. `test_qwen3_tiny_qk_norm_prefill_and_decode_parity`：不依赖外部下载权重，秒级验证 2 层 Qwen3 QK-Norm + NeoX RoPE + KV Cache 闭环；
4. `test_real_qwen3_0_6b_if_downloaded`：检测到 `/home/kaikai/learn/models/Qwen3-0.6B/model.safetensors` 时自动执行真实 28 层权重端到端对拍（删除模型目录后优雅 `skip`，CI 永不挂）。

---

## Step 4：运行全量 21 项验证门禁（本机已全部通过）

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/
# 实测结果：21 passed in 34.89s
```
