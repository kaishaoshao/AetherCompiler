# 5.2 节：DeepSeek-V3 稀疏 MoE 扩展与 `torch.export` 黑盒统一导入（完整代码 + 难点拆解）

## 1. 这节课做什么

同时验证 Aether Frontend 面对商业落地的两大核心扩展场景——**不改一行 Layer 0/1 核心方言代码**：
1. **最新稀疏 MoE 架构（DeepSeek-V3 / Qwen3-MoE）**：`Shared Expert (稠密 SwiGLU)` + `Top-K Routed Experts (aether.custom "aether.moe_topk_swiglu")`；
2. **黑盒 PyTorch 模型统一降阶（`torch.export → aether_r → aether`）**：把未经修改的 `torch.nn.Module` 与动态 `torch.export.Dim("batch")` 直接导入到同一份 Layer 1 `aether` 契约层，并用 `AetherTorchInterpreter` 完成动态多 Batch 精度对拍。

```text
白盒模型 (Qwen3 / DeepSeek-MoE) ──┐
                                  ├──▶ aether_r ──▶ FrontendPipeline ──▶ Layer 1 aether IR
黑盒模型 (torch.export Core ATen) ┘                                           │
                                                                              ▼
                                                            AetherTorchInterpreter / 未来 NPU 后端
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `python/aether/models/deepseek_moe/model.py` | `DeepSeekMoEBlock` 与 `@register_torch_custom_ref("aether.moe_topk_swiglu")`。 |
| `python/aether/importers/torch_export.py` | `from_torch_export()`：提取 Core ATen FX Graph + SymInt 符号维 + 外部权重解耦。 |
| `tests/python/test_real_models_and_importers.py` | 自动验证 `torch.export` 动态导入、`DeepSeekMoE` 与 `Qwen3` 端到端对拍。 |

### A. DeepSeek-V3 风格稀疏 MoE（`python/aether/models/deepseek_moe/model.py`）

```python
class DeepSeekMoEBlock(Module):
    """Shared Expert (稠密分支走标准 aether 算子) + Top-K Routed Experts (走 aether.custom)。"""

    def forward(self, x: TensorValue) -> TensorValue:
        h = self.norm(x)
        # 1. Shared Expert：全部 token 必经，复用标准 matmul + silu + mul
        shared_out = self.shared_down(ops.silu(self.shared_gate(h)) * self.shared_up(h))

        # 2. Router + Stacked Routed Experts：
        #    【设计亮点】不把动态稀疏 Token Dispatch 过早炸碎成低效 scatter/gather 循环，
        #    而是通过 aether.custom 保留宏观语义，未来 NPU 后端可直接映射为 Grouped GEMM！
        logits = self.router(h)
        routed_out = ops.custom(
            "aether.moe_topk_swiglu",
            values=[
                h, logits,
                ops.constant_external(self.experts_gate),  # [E, H, I] 零内联外部权重
                ops.constant_external(self.experts_up),    # [E, H, I]
                ops.constant_external(self.experts_down),  # [E, I, H]
            ],
            out_types=[h.type],
            parameters={"top_k": self.cfg.num_experts_per_tok},
            has_side_effect=False,  # 纯计算无状态，允许参与 CSE/重排
        )[0]
        return x + shared_out + routed_out
```

### B. `torch.export` → `aether_r` → `aether` 导入器核心（`python/aether/importers/torch_export.py`）

```python
def from_torch_export(module, example_args, *, dynamic_shapes=None, name=None, device=None):
    dev = device or DeviceRef.NPU(0)
    # 1. 调用 PyTorch 2.x 官方 torch.export 提取 Core ATen ExportedProgram
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    graph_sig = ep.graph_signature
    state_dict = ep.state_dict

    # 2. 区分“参数/Buffer”与“真实用户输入”：
    #    torch.export 会把所有 nn.Parameter 提升为 FX Placeholder，必须通过 graph_signature
    #    把它们剥离出来转成 aether.constant.external，而不是暴露成图输入参数！
    param_and_buf_inputs = {**graph_sig.inputs_to_parameters, **graph_sig.inputs_to_buffers}

    input_types = []
    for node in ep.graph.nodes:
        if node.op == "placeholder" and node.name not in param_and_buf_inputs:
            val_meta = node.meta["val"]
            # 【关键】PyTorch SymInt (来自 torch.export.Dim("batch")) 转为字符串符号名，
            # 自动映射成 Aether 的 #aether_sh.sym<"s0"> / #aether_sh.sym<"batch">！
            dims = [s if isinstance(s, int) else str(s) for s in val_meta.shape]
            input_types.append(TensorType(_torch_dtype_to_aether(val_meta.dtype), dims, device=dev))

    weights = {}
    with Graph(name or module.__class__.__name__.lower(), input_types) as g:
        env, user_in_iter = {}, iter(g.inputs)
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
            elif node.op == "call_function":
                target_name, a = str(node.target), node.args
                if target_name == "aten.linear.default":
                    # 所有 ATen 算子统一发射到 aether_r（例如 ops.matmul / ops.add），
                    # 复用唯一的 LegalizeRelaxedOps 流水线展开广播，绝不重写第二套广播逻辑！
                    y = ops.matmul(env[a[0]], ops.transpose(env[a[1]], [1, 0]))
                    if len(a) > 2 and a[2] is not None:
                        y = ops.add(y, env[a[2]])
                    env[node] = y
                # ... 其余 aten.add / mul / silu / reshape / permute / softmax / embedding ...
            elif node.op == "output":
                outs = node.args[0] if isinstance(node.args[0], (tuple, list)) else (node.args[0],)
                g.output(*(env[o] for o in outs))

    # 3. 统一经过 FrontendPipeline 降级与校验，产出与白盒模型完全同构的 Layer 1 CompiledModel！
    return CompiledModel(g.build_ir(run_pipeline=True)), weights
```

---

## 3. 难点与工程注意事项

1. **为什么 `torch.export` 导入器必须通过 `ep.graph_signature` 剥离参数？**
   - `torch.export` 为了函数纯化，会把 `self.weight` 和 `self.bias` 全部平铺成 FX 图的前置 `placeholder`。如果不借助 `inputs_to_parameters` 把它们转回 `aether.constant.external`，编译出的图签名会出现上百个输入参数，彻底破坏“图权分离”原则。
2. **注意 `aten.embedding` 与 `aether.embedding` 的操作数顺序相反！**
   - PyTorch `aten.embedding(weight, indices)` 是权重在前、索引在后；而 Aether `ops.embedding(indices, table)` 是索引在前、权重在后。导入器映射时务必交换 `(env[a[1]], env[a[0]])`。
3. **为什么白盒与黑盒都在 `aether_r` 汇合？**
   - PyTorch 模型里到处都是 `linear + bias`（2D + 1D 隐式广播）和 `reshape(-1)`。因为 `from_torch_export` 直接调用 `aether.graph.ops`，所有动态广播和负轴全部自动交由 `LegalizeRelaxedOps` 统一处理，大幅降低了维护多框架导入器的代码量。

---

## 4. 验证步骤

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python3 -m pytest -v tests/python/test_real_models_and_importers.py
```
