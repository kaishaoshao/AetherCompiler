# 第 31 章：从 InferGen 到 AetherCompiler——自动增量综合、异构状态契约与「能否超越 vLLM」深度反思

> **本章核心成果（路线 E 端到端闭环）**：
> 1. **前端自动增量综合与显式状态契约推导（`src/frontend/python/aether/incremental/`）**：
>    - 输入**零缓存代码的纯训练态前向图** `Y = F(x_{1:T})`，经保守前缀稳定性证明、反向读需求分析、**生产者键合并（Producer-Keyed Retention）**、**可分离线性注意力代数分解（$O(t) \to O(1)$）** 与 **联合前缀可恢复性交集 $\mathcal{R}(S) = \bigcap_i R_i(S_i)$**，自动导出 `aether.state_contract.v1`（`state_contract.json`）与 Token-Local `.aetherbc`。
>    - 完整复现 InferGen Figure 2 / Figure 4（`Window Attn + Full Attn + Cumsum` 共享单一物理 KV 池、删除 Full 分支后自动收紧至 $O(w)$、混合模型 COW 快照 + 短尾重放）、线性注意力 $O(1)$ 代数分解、LFM2 短卷积 $O(w)$ 窗口与非因果图保守 `ReplayFallback`（零静默算错）。
> 2. **纯 C99 异构混合状态推理引擎升级（`src/runtime/include/aether/serving.h` & `src/runtime/lib/Serving/aether_serving.c`）**：
>    - 纯 C99 零依赖直接消费 `state_contract.json`：支持 **`O(w)` 过期窗口物理块自动驱逐**、**O(1) 零拷贝 COW 快照（`aether_engine_snapshot` / `aether_engine_release_snapshot`）**、**多输出步进图（`Q, K, V`）** 与 **$\mathcal{R}(S)$ 联合回滚安全守卫（非法截断返回 `AETHER_ERR_UNSAFE_ROLLBACK`）**。
>    - 在 `S=4096` 混合窗口 + Carry 模型上实现 **`722.82×` 状态显存压缩**（`6,291,456 B → 8,704 B`），并在 **`x86_cpu` + 4 核 `riscv_gcv` RVV 1.0 + NVIDIA RTX 5060 Ti Blackwell (`sm_120`)** 三大真实后端跑出 **6 位小数比特一致校验和 `checksum = -0.225326`、`unsafe_rb_blocked = 1`、`evicted_win = 1`、`kv_leaked = 0`**！
> 3. **后端活边界保护加固（InferGen §7.1）**：在 [`AetherOutlineCUDAKernels.cpp`](../../src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp) 的 `eraseDeadWritersOf()` 加入外部活跃读者检查，杜绝任何破坏活边界的激进死代码删除。

---

## 1. 核心架构：如何将 InferGen 的精华无损融入 Aether 三层隔离体系？

```text
  [未修改的纯训练态模型 Y = F(x_{1:T})]  (零 KV Cache / 零 Buffer / 零 Prefill-Decode 分支)
                    │
                    ▼  src/frontend/python/aether/incremental/synthesizer.py
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. 保守前缀稳定性传播 (non-causal / prefix_mean_norm -> ReplayFallback) │
  │ 2. 反向读需求 + 线性注意力代数分解 (O(t) 历史 -> O(1) 矩阵 M_t)       │
  │ 3. Producer-Keyed 状态合并 (共享 KV 页 + 读需求并集)                 │
  │ 4. 联合可恢复性交集 R(S) = ∩ R_i(S_i) (KV 任意截断 vs Carry 仅快照)  │
  └───────────────────┬────────────────────────────┬────────────────────┘
                      ▼                            ▼
     Contract #1: `<step>.aetherbc`       `state_contract.json`
     (Token-Local 投影/Norm/MLP 图)       (`aether.state_contract.v1`)
                      │                            │
                      ▼  Midend Contract #2        │
              `.mid.mlir` (后端无关)                │
                      │                            │
         ┌────────────┼────────────┐               │
         ▼            ▼            ▼               ▼
      x86_cpu    riscv_gcv(4T)   cuda(sm_120) ◄────┴── 纯 C99 `aether_serving.c`
                                                        • O(w) 窗口物理块自动驱逐
                                                        • O(1) 零拷贝 COW 快照/释放
                                                        • R(S) 非法回滚拦截 + 短尾重放
```

---

## 2. 多次深度反思：吸收 InferGen 之后，AetherCompiler 到底能不能超越 vLLM？

回答“能不能超越 vLLM”，**绝不能停留在口号，必须拆成 4 个可量化的工程战场逐一诚实解剖**：

### 2.1 第一轮反思：我们已经在哪些维度具备“结构性超越 vLLM”的能力？

| 维度 | vLLM 现状（含 InferGen-vLLM） | AetherCompiler（v0.2 + 路线 A/C/E） | 胜负判定 |
| :--- | :--- | :--- | :--- |
| **1. 新架构 Day-0 接入成本** | 手写 700–13,000+ 行引擎胶水代码（75% 非算子），冷门架构（如 Ouro）会被官方删除 | `aether.incremental` 直接从训练图导出 `.aetherbc` + `state_contract.json`，**0 行引擎模型代码** | **Aether 胜** |
| **2. 调度与状态管理控制面开销** | Python 调度循环 + 块表管理（每步约 `0.5–2 ms`），InferGen 论文 Fig. 7 实测小模型被 vLLM 调度开销反杀（原生执行反超 vLLM 最高 `78×`） | 零 Python 纯 C99 [`aether_serving.c`](../../src/runtime/lib/Serving/aether_serving.c) O(1) 块分配 + COW 快照（微秒级控制面） | **Aether 胜** |
| **3. 混合架构状态安全与内存效率** | 以 Full KV 为中心，SSM/短卷积/跨层 KV 共享靠按模型打补丁 | 编译器级 `Producer-Keyed` 页共享 + $O(w)$ 自动驱逐（实测 `722.8×` 压缩）+ $\mathcal{R}(S)$ 联合回滚铁律（零静默算错） | **Aether 胜** |
| **4. 跨硬件与自研 NPU 能力** | 深度绑定 NVIDIA/AMD GPU + Python/PyTorch，**无法跑自研 NPU / RISC-V 裸机**，且原生 FP8 受限于 PyTorch Meta Kernel | 严格三层 MLIR-19 + 原生 `fp8_e8m0fnu`/`fp4_e2m1fn` + **x86 / RISC-V RVV 1.0 / Blackwell CUDA / NPU Co-Design DSE 四端同源** | **Aether 压倒性胜** |

### 2.2 第二轮反思（关键自省！）：在 NVIDIA 数据中心大批量稠密 LLM 上，vLLM 为什么今天仍然比我们快？

如果不直面短板，任何“超越 vLLM”的说法都是自欺欺人。当前我们在 **NVIDIA GPU 峰值吞吐** 上与生产级 vLLM 存在 **三大硬差距**：

1. **硬差距 #1：中间激活尚未全程驻留 GPU 显存 + 缺少 CUDA Graphs 零 CPU 往返**：
   - 虽然我们单算子 PTX 在 RTX PRO 6000 已飙到 `9.25 TFLOPS`（Tensor Core MMA）与 `4.06 TFLOPS`（FP8 B128），但当前 [`cuda_driver_rt.c`](../../src/backends/cuda/runtime/cuda_driver_rt.c) 在每两个 GPU 算子之间仍做一次 `DtoH → HtoD` 同步。对于 28–80 层 LLM Decode，PCIe 往返延迟会彻底掩盖算子算力。
   - **vLLM 的优势**：整模型权重与激活 100% 驻留 HBM，外层套一层 **CUDA Graph**，28 层 Decode 仅需 1 次 `cuGraphLaunch`！
2. **硬差距 #2：缺少 Ragged Continuous Batching 单次 GPU Kernel 合批执行**：
   - 当前 [`aether_serving.c`](../../src/runtime/lib/Serving/aether_serving.c) 在调度层已实现同批混部 Prefill+Decode，但调用底层 `aether_session_run()` 时仍是按序列循环执行；而 vLLM 通过 `FlashInfer` / `PagedAttention` Ragged Kernel 把 64 条不同长度请求的 GEMM 与 Attention 压进 **1 次 GPU Launch**。
3. **硬差距 #3：尖峰 Tensor Core 指令代差（`m16n8k8` TF32 vs Blackwell `tcgen05.mma` FP8/BF16 + WGMMA 异步流水）**：
   - 我们的零 `nvcc` LLVM-19 PTX 8.5 已经用 `mma.sync.aligned.m16n8k8` 证明了完全摆脱 CUDA Toolkit 的可行性；但要逼近 RTX PRO 6000 / B200 的硬件天花板，还需接入 `cp.async.bulk.tensor`（TMA）+ `wgmma`/`tcgen05` FP8/BF16 异步双缓冲微核（或按需桥接 CUTLASS/FlashInfer）。

### 2.3 第三轮反思（终极结论）：AetherCompiler 超越 vLLM 的正确姿势

> **结论**：
> - **在“异构混合新架构（LFM2 / Gemma3n / Qwen4 / Kimi-K3 / Looped Transformer）+ 低延迟小中模型 + 边缘 RISC-V / 自研 NPU 全栈部署”战场上**：吸收 InferGen 后的 AetherCompiler **已经具备结构性超越 vLLM 的架构底座**（零手写模型代码 + 零 Python 微秒级 C99 调度 + 编译器级状态契约与 $O(w)$ / COW 保障 + 四后端同源）。
> - **在“NVIDIA 旗舰 GPU 超大批量稠密模型吞吐”战场上**：只要在 `src/backends/cuda/` 内补齐 **① 显存驻留激活 + CUDA Graph 录制**、**② Ragged Batched GPU PagedAttention**、**③ TMA + FP8/BF16 Tensor Core 微核**（且**完全不污染前端与中端**），AetherCompiler 就有望在 NVIDIA GPU 上实现 **“推理吞吐追平/超越 vLLM（得益于零 Python 调度 + 编译器融合）+ 新架构免适配 + 多硬件通吃”** 的真正代际领先！

---

## 3. 端到端实测数据（Route E 三端实机）

- **自动推导压缩比**：混合 `RMSNorm → Q,K,V → Window(w=8) + Cumsum`（零缓存代码）在 `S=4096` 下物理状态仅 **`8,704 B`** vs 朴素全前缀 `6,291,456 B`（**`722.82×` 压缩**）。
- **三端纯 C99 `aether-serve --state-contract` 实机对拍**：
  - `x86_cpu`：`completed=4/4 steps=7 rollbacks=1 unsafe_rb_blocked=1 evicted_win=1 kv_leaked=0 checksum=-0.225326`
  - `riscv_gcv`（4 核 RVV 1.0）：`completed=4/4 steps=7 rollbacks=1 unsafe_rb_blocked=1 evicted_win=1 kv_leaked=0 checksum=-0.225326`
  - `cuda`（NVIDIA RTX 5060 Ti `sm_120`）：`completed=4/4 steps=7 rollbacks=1 unsafe_rb_blocked=1 evicted_win=1 kv_leaked=0 checksum=-0.225326`

## 4. 复现命令

```bash
# 1. 运行 C99 异构状态契约 + O(w) 驱逐 + COW 快照 + R(S) 回滚守卫单元测试
ctest --test-dir build -R aether_c_serving_engine --output-on-failure

# 2. 运行 Route E 全量自动化测试（含 InferGen Fig.2/4、线性注意力代数分解、ReplayFallback 与跨后端 C99 对拍）
.venv/bin/python -B -m pytest tests/python/test_incremental_and_hybrid_serving.py -v
```
