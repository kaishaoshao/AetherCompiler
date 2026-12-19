# 第 11 章 · 小节 01：前沿异构架构实战——`Mamba-130M`（O(1) 循环状态 SSM）与 `SmolVLM-256M`（图文多模态 VLM）

> **状态标记**：`[已验证]`（已基于真实下载的 `state-spaces/mamba-130m-hf` 与 `HuggingFaceTB/SmolVLM-256M-Instruct` 实测通过：`Mamba-130M` `.aetherbc=15.0 KB`, `CosSim=1.000000`, 续写 `' in the city of Paris'`；`SmolVLM-256M` Vision `.aetherbc=19.8 KB` + Decoder `.aetherbc=26.5 KB`, 双方 `CosSim=1.000000, MaxDiff=0.00e+00`）
> **本节源码文件**：
> - `src/frontend/python/aether/models/mamba/{config,custom_ops,model,weight_adapter}.py`
> - `src/frontend/python/aether/models/smolvlm/{config,model,weight_adapter}.py`
> - `benchmarks/examples/frontend/run_mamba_and_smolvlm.py`

---

## 本节学习目标

为什么前端架构必须用 **Mamba SSM** 和 **SmolVLM** 来收尾验收？因为它们分别代表了超越纯 Transformer LLM 的两种核心异构范式：

| 架构范式 | 代表真实模型 | 对编译器前端 IR 的新考验 |
| :--- | :--- | :--- |
| **选择性状态空间模型（SSM）** | `state-spaces/mamba-130m-hf`（24 层，493 MB） | **O(1) 恒定显存循环 State Buffer**（`conv_state [B, 1536, 4]` + `ssm_state [B, 1536, 16]`），彻底区别于随序列长度线性增长的 Transformer KV Cache，却同样无缝复用 `!aether.buffer` + `!aether.chain` 契约！ |
| **图文多模态 VLM** | `HuggingFaceTB/SmolVLM-256M-Instruct`（490 MB） | **SigLIP 12L 视觉编码器** + **纯 Layer 1 IR 表达的 4×4 Pixel-Shuffle 空间压缩连接器**（`[B, 1024, 768] -> [B, 64, 576]`）+ **跨模态 `aether.concat` 图文嵌入拼接** + **30 层 Llama3 解码器**！ |

---

## Step 1：Mamba-130M O(1) 循环状态模型核心代码（`src/frontend/python/aether/models/mamba/model.py`）

```python
from __future__ import annotations

from aether.dtype import DType, DeviceRef
from aether.graph import BufferValue, TensorValue, Weight, ops
from aether.models.mamba.config import MambaConfig
import aether.models.mamba.custom_ops  # noqa: F401
from aether.nn import Embedding, Linear, Module, RMSNorm


class MambaBlock(Module):
    """Mamba SSM 残差块：RMSNorm -> Selective Scan (原地更新 O(1) conv_state & ssm_state) -> 残差相加。"""

    def __init__(self, cfg: MambaConfig, idx: int, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        p = f"backbone.layers.{idx}"
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, f"{p}.norm.weight", cfg.layer_norm_epsilon, dtype=dtype, device=dev)
        self.in_proj_w = Weight(f"{p}.mixer.in_proj.weight", dtype, (2 * cfg.intermediate_size, cfg.hidden_size), device=dev)
        self.conv_w = Weight(f"{p}.mixer.conv1d.weight", dtype, (cfg.intermediate_size, 1, cfg.conv_kernel), device=dev)
        self.conv_b = Weight(f"{p}.mixer.conv1d.bias", dtype, (cfg.intermediate_size,), device=dev)
        self.x_proj_w = Weight(f"{p}.mixer.x_proj.weight", dtype, (cfg.time_step_rank + 2 * cfg.state_size, cfg.intermediate_size), device=dev)
        self.dt_proj_w = Weight(f"{p}.mixer.dt_proj.weight", dtype, (cfg.intermediate_size, cfg.time_step_rank), device=dev)
        self.dt_proj_b = Weight(f"{p}.mixer.dt_proj.bias", dtype, (cfg.intermediate_size,), device=dev)
        self.a_log = Weight(f"{p}.mixer.A_log", dtype, (cfg.intermediate_size, cfg.state_size), device=dev)
        self.d_param = Weight(f"{p}.mixer.D", dtype, (cfg.intermediate_size,), device=dev)
        self.out_proj_w = Weight(f"{p}.mixer.out_proj.weight", dtype, (cfg.hidden_size, cfg.intermediate_size), device=dev)

    def forward(self, x: TensorValue, conv_state: BufferValue, ssm_state: BufferValue) -> TensorValue:
        h = self.norm(x)
        y = ops.custom(
            "aether.mamba_selective_scan",
            values=[
                h,
                ops.constant_external(self.in_proj_w),
                ops.constant_external(self.conv_w),
                ops.constant_external(self.conv_b),
                ops.constant_external(self.x_proj_w),
                ops.constant_external(self.dt_proj_w),
                ops.constant_external(self.dt_proj_b),
                ops.constant_external(self.a_log),
                ops.constant_external(self.d_param),
                ops.constant_external(self.out_proj_w),
                conv_state,
                ssm_state,
            ],
            out_types=[x.type],
            parameters={
                "d_inner": self.cfg.intermediate_size,
                "d_state": self.cfg.state_size,
                "dt_rank": self.cfg.time_step_rank,
                "d_conv": self.cfg.conv_kernel,
            },
            has_side_effect=True,
        )[0]
        return x + y


class MambaForCausalLM(Module):
    def __init__(self, cfg: MambaConfig, dtype: DType = DType.f32, device: DeviceRef | None = None):
        dev = device or DeviceRef.NPU(0)
        self.cfg = cfg
        self.embeddings = Embedding(cfg.vocab_size, cfg.hidden_size, "backbone.embeddings.weight", dtype=dtype, device=dev)
        self.layers = [MambaBlock(cfg, i, dtype=dtype, device=dev) for i in range(cfg.num_hidden_layers)]
        self.norm_f = RMSNorm(cfg.hidden_size, "backbone.norm_f.weight", cfg.layer_norm_epsilon, dtype=dtype, device=dev)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, "lm_head.weight", dtype=dtype, device=dev)

    def forward(self, input_ids: TensorValue, *state_buffers: BufferValue) -> TensorValue:
        x = self.embeddings(input_ids)
        for idx, layer in enumerate(self.layers):
            x = layer(x, state_buffers[2 * idx], state_buffers[2 * idx + 1])
        return self.lm_head(self.norm_f(x))
```

---

## Step 2：SmolVLM-256M 纯 Layer 1 IR 4×4 Pixel-Shuffle 与跨模态拼接（`src/frontend/python/aether/models/smolvlm/model.py`）

```python
# 1. SigLIP 编码输出 [B, 1024, 768] 经纯 Layer 1 reshape + transpose 压缩为 64 个视觉 Token：
b = x.type.shape[0]
g, sf, d = self.cfg.vision_grid, self.cfg.scale_factor, self.cfg.vision_hidden_size  # 32, 4, 768
x = ops.reshape(x, [b, g, g, d])                                   # [B, 32, 32, 768]
x = ops.reshape(x, [b, g, g // sf, d * sf])                        # [B, 32, 8, 3072]
x = ops.transpose(x, [0, 2, 1, 3])                                 # [B, 8, 32, 3072]
x = ops.reshape(x, [b, g // sf, g // sf, d * sf * sf])             # [B, 8, 8, 12288]
x = ops.transpose(x, [0, 2, 1, 3])                                 # [B, 8, 8, 12288]
x = ops.reshape(x, [b, self.cfg.num_image_tokens, self.cfg.connector_in_dim])  # [B, 64, 12288]
image_embeds = self.proj(x)                                        # [B, 64, 576]

# 2. 在 30 层 Llama3 多模态解码器中直接用 aether.concat 拼接文本前缀 + 64 个视觉 Token + 文本后缀：
x = ops.concat(
    [self.embed_tokens(prefix_ids), image_embeds, self.embed_tokens(suffix_ids)],
    axis=1,
)
```

---

## Step 3：端到端实测验证

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:/home/kaikai/learn/models/.pydeps \
  .venv/bin/python3 -B benchmarks/examples/frontend/ch11-mamba-ssm-and-smolvlm/run_mamba_and_smolvlm.py
```

实测输出：
```text
[Mamba-130M Native MLIR-19] 24L SSM: 319 ops, .aetherbc=15.0 KB, digest=e0755cb365897c97... (121.1 ms)
[Mamba-130M Prefill] Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Mamba-130M Decode 0] Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[Mamba-130M Generate] 'The capital of France is' -> ' in the city of Paris'

[SmolVLM-256M Native MLIR-19] Vision(.aetherbc=19.8 KB, 572 ops) + Decoder(.aetherbc=26.5 KB, 910 ops) in 429.2 ms
[SmolVLM Vision+PixelShuffle] shape=(1, 64, 576) | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
[SmolVLM 30L Multimodal Decoder] shape=(1, 71, 49280) | Cosine Sim=1.000000, Max Abs Diff=0.00e+00
```
