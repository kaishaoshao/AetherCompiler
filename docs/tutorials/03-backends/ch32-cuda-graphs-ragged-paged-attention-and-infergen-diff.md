# 第 32 章：路线 F（GPU 显存驻留 + CUDA Graphs + 单 Launch Ragged PagedAttention）与「实现 InferGen 前后」全景对比

> **本章核心成果（路线 F 端到端闭环，严格 0 前端/中端污染）**：
> 1. **F1 显存驻留激活 + 64 槽 & 多层链式 CUDA Graphs + 合并访存 Decode GEMV**：
>    - 在 [`AetherOutlineCUDAKernels.cpp`](../../src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp) 新增 **2D 残差 `add`/`mul` 提纲**、**CSE 共享 `linalg.fill(0) + memref.copy` 跨分支零填充融合**（Gate+Up / Q+K+V 全部融合为 `@aether_cuda_gemm_f32_zero`）、**GPU DtoD `@aether_cuda_copy_f32` 提纲** 与 **`aether.cuda_full_graph` 编译期全图判定**，彻底消除任何破坏 GPU 显存驻留的隐式 CPU `llvm.memcpy`。
>    - 在 [`aether_cuda_kernels.c`](../../src/backends/cuda/runtime/aether_cuda_kernels.c) 扩展至 **12 个零 `nvcc` LLVM-19 PTX 8.5 核函数**（新增 `(32×4)` 合并访存 Decode GEMV `aether_ptx_gemv_f32`、`add`/`mul` 及单 Launch Ragged PagedAttention），经 `ptxas -arch=sm_120 --verbose` 实测 **12/12 核函数全部 `0 bytes stack frame / 0 bytes spill`**！
>    - 在 [`cuda_driver_rt.c`](../../src/backends/cuda/runtime/cuda_driver_rt.c) 升级至 **CUDA Driver Runtime v3**：1024 槽常驻权重缓存 + 512 槽显存驻留激活池 + 非阻塞 `CUstream` + 64 槽单步 CUDA Graph 缓存 + **多层链式 CUDA Graph（将 28 层 168 个 GPU 算子压进 1 次 `cuGraphLaunch`！）**，并由 [`aether_runtime.c`](../../src/runtime/lib/Core/aether_runtime.c) 通过 `dlsym` 零耦合挂载。
> 2. **F2 单 Launch Ragged Continuous Batching GPU PagedAttention**：
>    - 在 [`serving.h`](../../src/runtime/include/aether/serving.h) & [`aether_serving.c`](../../src/runtime/lib/Serving/aether_serving.c) 新增 `aether_kv_pool_ragged_paged_attention_exec()` 与 `aether_kv_pool_sync_to_device()`：同批混部变长 Prefill Chunk 与 Decode Token，支持 GQA、因果掩码、以及 **InferGen $O(w)$ 滑动窗口与 `-1` 驱逐块跳过**，CUDA 后端在常驻 HBM KV 池上以 **1 次 `cuLaunchKernel`** 扫完整个并发批次，x86/RISC-V 无缝回落同语义纯 C99 参考实现。
> 3. **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB) 实机战绩**：
>    - **F1 28 层 `B=64` 连续批 Tensor Core MMA**：`58.50 ms → 26.54 ms`（**`2.20×` 加速、`2,411.7 tok/s`**，PCIe 往返流量从 `3.73 GB` 暴降至 `10.24 MB`，**压缩 `364×`**，`168×` 更少同步，`CosSim = 1.0000000, max_err = 0.00e+00` 比特一致！）。
>    - **F2 `B=64` 混部 Ragged GPU PagedAttention（`32Q/8KV, D=128, ctx=1024`）**：`105.21 ms → 1.733 ms`（**`60.71×` 加速、`64,629 tok/s`**，`CosSim = 1.0000000, max_err = 6.98e-09`！）。
>    - **Route E（InferGen）+ Route F2 联合叠加（`B=64, ctx=2048`）**：KV 显存 `1,024 MB → 64 MB`（**`16.0×` 压缩**），GPU PagedAttention 从 `3.261 ms → 0.312 ms`（**再加速 `10.45×`，达 `358,990 tok/s`**；相对未合批全 KV 基线 `210.04 ms` 合计 **`673×` 加速**！）。

---

## 1. 路线 F 架构设计：零前端/中端污染打通 GPU 吞吐闭环

```text
  Contract #2: `.mid.mlir` (零修改，与 x86 / RISC-V / NPU 完全同源!)
        │
        ▼  src/backends/cuda: `--aether-outline-cuda-kernels`
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. CSE 跨分支零填充融合: Gate+Up / Q+K+V -> @aether_cuda_gemm_f32_zero │
  │ 2. 残差 Add/Mul + memref.copy -> @aether_cuda_{add,mul,copy}_f32     │
  │ 3. 编译期全图判定: aether.cuda_full_graph = true (0 残留 CPU 算子)    │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼  LLVM-19 NVPTX64 (12 个 0-spill PTX 8.5 核)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ CUDA Driver Runtime v3 (`dlopen("libcuda.so.1")`, 0 nvcc / 0 cudart)│
  │  • F1-A: 1024-Slot 指纹权重常驻缓存 (28-80 层 0 权重 HtoD)           │
  │  • F1-B: 512-Slot 显存驻留激活池 + 非阻塞异步 CUstream               │
  │  • F1-C: 64-Slot 单步 + 28L 链式 CUDA Graph (1 次 cuGraphLaunch!)    │
  │  • F2  : HBM 常驻 KV Slab + 单 Launch Ragged PagedAttention (O(w))  │
  └─────────────────────────────────────────────────────────────────────┘
```

### 1.1 关键踩坑实录：`llvm.memcpy` 破坏 GPU 显存驻留的编译器根治

在首次 RTX PRO 6000 实机对拍中，我们通过 `CosSim` 与 `dtoh_ops` 遥测发现一个极其隐蔽的编译器陷阱：
- MLIR 静态内存规划后，算子尾部的 `memref.copy %view_3, %arg5` 对静态连续 2D MemRef 不会调用 `memrefCopy`，而是直接被 `--finalize-memref-to-llvm` 降级为内联 CPU `llvm.memcpy`！这导致它绕过了 GPU 激活驻留表、从 CPU 侧全零工作区拷贝数据。
- **根治方案**：在 `AetherOutlineCUDAKernels.cpp` 将所有 2D 行主序 `f32` `memref.copy` 统一提纲为 `@aether_cuda_copy_f32`（运行时在驻留模式下自动执行 `cuMemcpyDtoDAsync` 并登记 `step_out_written`），同时配合 CSE `linalg.fill(0) + memref.copy` 融合消除多余清零循环。修复后所有 28 层实验全部达到 **`CosSim = 1.0000000, max_err = 0.00e+00`**！

---

## 2. NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB) 实机数据

### 2.1 全部 12 个 PTX 8.5 核函数 `ptxas -arch=sm_120 --verbose` 溢出检查

| PTX 8.5 核函数 | 寄存器数 | Shared Mem | Stack / Spill Stores / Spill Loads |
| :--- | :---: | :---: | :---: |
| `aether_ptx_gemm_tf32_mma` | 134 | 17,920 B | **0 B / 0 B / 0 B** |
| `aether_ptx_gemm_f32` / `fp8_e4m3_gemm_b128` | 96 | 8,512 B | **0 B / 0 B / 0 B** |
| `aether_ptx_gemv_f32` (**F1 新增 `M≤4` 合并访存**) | 40 | 2,048 B | **0 B / 0 B / 0 B** |
| `aether_ptx_ragged_paged_attention_f32` (**F2 新增**) | 56 | 0 B | **0 B / 0 B / 0 B** |
| `aether_ptx_flash_attention_f32` | 40 | 4,224 B | **0 B / 0 B / 0 B** |
| `aether_ptx_rmsnorm_f32` / `softmax_f32` | 28 / 32 | 32 B | **0 B / 0 B / 0 B** |
| `aether_ptx_silu_f32` / `swiglu_f32` / `add_f32` / `mul_f32` | 12–18 | 0 B | **0 B / 0 B / 0 B** |

### 2.2 F1：28 层 LLM Decode 三模式实机对拍（168 个 GPU 算子 / Token）

| 场景（28 层 = 168 GPU Ops） | 模式 | 延迟 (`ms/step`) | 吞吐 (`tok/s`) | PCIe 往返 (`HtoD+DtoH`) | 同步次数/步 | 相对基线加速 | 精度 (`CosSim / max_err`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **小模型 Host-Bound**<br>`B=1, D=512, I=1536` | Baseline-v2 (Per-Op Sync) | `5.417` (`6.221` 含旧 GEMM) | `184.6` | `1,456 KB/步` | `168` | `1.00×` | `1.0000000 / 0.00e+00` |
| | F1-B (28L Resident Async) | `3.876` | `258.0` | **`4.0 KB/步` (`-364×`)** | **`1`** | `1.40×` | **`1.0000000 / 0.00e+00`** |
| | **F1-C (28L CUDA Graph)** | **`3.556`** | **`281.2`** | **`4.0 KB/步` (`-364×`)** | **`1` (`1 GraphLaunch`)** | **`1.52×`** (`1.75×` vs 旧) | **`1.0000000 / 0.00e+00`** |
| **Qwen3-4B / Llama-3B**<br>`B=1, D=2048, I=6144` (`1.05 GB` 权重) | Baseline-v2 (Per-Op Sync) | `14.942` (`18.935` 旧 GEMM) | `66.9` | `5,824 KB/步` | `168` | `1.00×` | `1.0000000 / 0.00e+00` |
| | F1-B (28L Resident Async) | `13.014` | `76.8` | **`16.0 KB/步` (`-364×`)** | **`1`** | `1.15×` | **`1.0000000 / 0.00e+00`** |
| | **F1-C (28L CUDA Graph)** | **`12.751`** | **`78.4`** | **`16.0 KB/步` (`-364×`)** | **`1` (`1 GraphLaunch`)** | **`1.17×`** (`1.49×` vs 旧) | **`1.0000000 / 0.00e+00`** |
| **连续批 `B=64` + Tensor Core TF32 MMA**<br>`B=64, D=2048, I=6144` | Baseline-v2 MMA | `58.497` | `1,094.1` | `372.7 MB/步` | `168` | `1.00×` | `1.0000000 / 0.00e+00` |
| | F1-B MMA (Resident Async) | `26.816` | `2,386.6` | **`1.02 MB/步` (`-364×`)** | **`1`** | `2.18×` | **`1.0000000 / 0.00e+00`** |
| | **F1-C MMA (28L CUDA Graph)** | **`26.538`** | **`2,411.7`** | **`1.02 MB/步` (`-364×`)** | **`1` (`1 GraphLaunch`)** | **`2.20×`** | **`1.0000000 / 0.00e+00`** |

### 2.3 F2：单 Launch Ragged Continuous Batching GPU PagedAttention 实机扩展性

配置：`num_q_heads=32, num_kv_heads=8 (GQA 4:1), head_dim=128, block_size=16, ctx=1024`，每批混部 `25%` 4-token Prefill Chunk + `75%` 1-token Decode：

| 并发序列数 `B` | 混部总 Q Token | 逐序列 Loop (`ms`) | **F2 单 Launch Ragged (`ms`)** | **加速比** | **吞吐 (`tok/s`)** | CPU vs GPU 精度 (`CosSim / max_err`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `1` | `0.7856` | `0.7855` | `1.00×` | `1,273` | `1.0000000 / 5.24e-09` |
| `8` | `14` | `6.2928` | **`0.8094`** | **`7.77×`** | `17,296` | `1.0000000 / 5.82e-09` |
| `32` | `56` | `52.6087` | **`1.6540`** | **`31.81×`** | `33,857` | `1.0000000 / 6.17e-09` |
| **`64`** | **`112`** | `105.2096` | **`1.7330`** | **`60.71×`** | **`64,629`** | **`1.0000000 / 6.98e-09`** |

---

## 3. 核心全景对比：实现 InferGen（路线 E）前后到底有什么本质区别？

把 **AetherCompiler 实现 InferGen 之前（路线 A+C，传统静态图 + 固定 Full-KV 引擎）** 与 **实现 InferGen 之后（路线 E+F，自动增量综合 + 显式状态契约 + 异构混合状态引擎）** 放在同一张工程对照表里，区别一目了然：

| 对比维度 | 实现 InferGen 之前（路线 A+C） | 实现 InferGen 之后（路线 E+F） | 实测工程差距 |
| :--- | :--- | :--- | :--- |
| **1. 模型前端写法与 Day-0 接入成本** | 开发者必须手工把模型改写成“带显式 `past_kv` 输入/输出 + Prefill/Decode 双分支 + 窗口截断”的推理版模型代码（典型需写 `700–13,000+` 行胶水代码） | 直接喂入**零缓存代码的纯训练态前向图** `Y = F(x_{1:T})`，`aether.incremental` 自动导出 Token-Local `.aetherbc` + `state_contract.json` | 推理适配胶水代码从 **数百~上万行 → 0 行** |
| **2. 编译产物与运行时契约** | 只有计算图契约 Contract #1 (`.aetherbc`) + Contract #2 (`.mid.mlir`)；运行时盲目假设“所有模型都是标准 Full-KV Transformer” | 新增显式状态契约 **`aether.state_contract.v1`**（`state_contract.json`），编译器把每个状态的 `retention`（`full`/`window(w)`/`fixed_carry`）、`producer_key` 共享关系和 `recoverability` 直接声明给纯 C99 引擎 | 运行时与模型架构彻底解耦（同一 `aether-serve` 二进制通吃全模型族） |
| **3. 异构混合模型支持（Window / Linear Attn / SSM / ShortConv）** | 只能存完整 KV 历史，无法对线性注意力自动做 $O(t)\to O(1)$ 代数分解，多分支消费同一 K/V 易重复分配显存，遇到非因果算子容易静默算错 | 自动证明前缀稳定性（非因果自动 `ReplayFallback` 零静默算错）；线性注意力自动代数降维至 $O(1)$ 摘要矩阵 $M_t$；`Producer-Keyed` 自动共享同一物理 KV 池 | `S=4096` 混合窗口 + Carry 模型状态从 `6.29 MB → 8.70 KB`（**`722.82×` 压缩**） |
| **4. GPU 实机 KV 显存占用与最大并发 Batch（RTX PRO 6000 实测 `B=64, ctx=2048`）** | 全前缀 Full KV：`8,192` 物理块 = **`1,024.00 MB / 层`**（28 层即吃掉 `28.7 GB` 显存，极易触发 OOM/抢占） | 自动 `O(w=128)` 窗口驱逐：`512` 物理块 = **`64.00 MB / 层`**（28 层仅 `1.79 GB`！） | KV 显存 **`-16.0×`**，同等显存下可承载 **`16×` 更高并发 Batch**！ |
| **5. GPU 实机 PagedAttention 延迟与吞吐（RTX PRO 6000 实测 `B=64, ctx=2048, 32Q/8KV, D=128`）** | 即使已做 F2 单 Launch Ragged 合批，Full KV 仍需扫全量 2048 Token：**`3.2607 ms` (`34,348 tok/s`)**；若未合批则是 `210.04 ms` | `state_contract.json` 驱动 F2 Ragged 内核直接跳过已驱逐块（`-1`）仅扫活跃窗口 `w=128`：**`0.3120 ms` (`358,990 tok/s`)**，`CosSim=1.0000000` | **GPU Attention 再提速 `10.45×`**（相对未合批全 KV 合计 **`673×` 加速**！） |
| **6. Prefix Caching 与 Speculative Decoding 回滚安全性** | 对混合模型（含 Carry/SSM/Conv1d）执行直接 KV 截断会导致**静默数学错误**（Carry 状态无法原地截断回退） | 编译器推导联合可恢复性交集 $\mathcal{R}(S) = \bigcap_i R_i(S_i)$：纯 KV 允许任意截断；含 Carry 自动拦截非法截断（`AETHER_ERR_UNSAFE_ROLLBACK`）并改用 **$O(1)$ 零拷贝 COW 快照 + 短尾重放** | **0 静默精度腐化**，实机拦截 `unsafe_rb_blocked=1, kv_leaked=0` |
| **7. 与路线 F（CUDA Graphs + Ragged GPU）的乘数协同效应** | 路线 F1/F2 单独解决了“算子间 PCIe 同步 + 发射开销 + 批内并行度”——把稠密算力压榨到 `2.20×`（28L FFN）与 `60.7×`（Ragged Attn） | **InferGen（路线 E）× 路线 F 产生乘数放大**：InferGen 把内存与注意力计算量缩减 `16×–722×`，使更大并发 `B` 能塞进显存并吃满路线 F 的 Tensor Core MMA + 单 Launch Ragged GPU 内核！ | **算法级状态压缩 × 系统级 GPU 融合的双向乘数收益** |

---

## 4. 复现命令

```bash
# 1. C99 单元门禁（含 F2 Ragged PagedAttention + InferGen O(w) 窗口驱逐块跳过测试）
ctest --test-dir build -R aether_c_serving_engine --output-on-failure

# 2. Route F 编译器与 12-Kernel PTX 8.5 + CUDA Graph ABI 符号自动化门禁
.venv/bin/python -B -m pytest tests/python/test_cuda_v3_graph_and_ragged.py -v
```
