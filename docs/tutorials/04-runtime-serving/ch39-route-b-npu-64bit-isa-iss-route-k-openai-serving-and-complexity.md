# 第 39 章 · 路线 B（自研 64-bit NPU ISA & C99 ISS）+ 路线 K（纯 C99 Continuous Batching & OpenAI HTTP/SSE）+ 全仓代码复杂度深度体检

> **本章定位**：在 [第 38 章](../ch38-route-hpp-and-route-j-dynamic-shape-beating-vllm/README.md) 实现单动态 `.so` 反超 `vLLM 0.32.0` 后，本章一举补齐**未来自研芯片对接闭环（路线 B）**、**商业级服务上线形态（路线 K）**与**全仓代码复杂度定量治理（`tools/complexity_audit.py`）**。

---

## 1. 路线 B：自研 64-bit NPU ISA（`AetherNPU-64 v1.0`）与纯 C99 比特精确 ISS

### 1.1 固定 64-bit 指令字编码（`src/runtime/include/aether/npu_isa.h`）

```text
 63      56 55  52 51  48 47  44 43  40 39                                     0
+----------+------+------+------+------+----------------------------------------+
|  opcode  |  rd  |  rs0 |  rs1 |  rs2 |                 imm40                  |
|   (8b)   | (4b) | (4b) | (4b) | (4b) |    地址 / 20b:20b Shape / FP32 常量    |
+----------+------+------+------+------+----------------------------------------+
```

- **硬件抽象**：16 个 64-bit 基址/标量寄存器（`R0..R15`）、DDR + 片上 SRAM 双层存储、3 条并行异步执行流水线（**DMA 引擎** / **Cube 脉动矩阵核（含零物化 FP8 Block-128）** / **Vector SIMD 核**）+ 硬件记分牌 `SYNC_BARRIER`；
- **纯 C99 比特精确仿真器**：`src/runtime/lib/NPU/aether_npu_iss.c` + CLI `build/build/bin/aether-npu-iss`（零第三方依赖，支持 `.aethernpu` v1 固件加载、反汇编 `--disasm`、精确周期与 Cube 利用率统计）；
- **零侵入插件接入**：`src/backends/npu/isa/compile_npu_isa.py` 严格遵守路线 I 分层红线（0 前端依赖），经 `backends/registry.py` 注册为 `"npu_isa"` 目标。编译 SwiGLU FFN 残差块生成 `.aethernpu` 固件在 `aether-npu-iss` 上执行，与 `x86_cpu` `.so` 实测 **`CosSim > 0.999999`、`MaxDiff < 1e-5`**；`CUBE_GEMM_FP8` + `VEC_ARGMAX` 与 NumPy 比特完全一致。

---

## 2. 路线 K：纯 C99 Continuous Batching 引擎 + OpenAI 兼容 HTTP/SSE 服务

- **纯 C99 动态连续批处理引擎**（`src/runtime/include/aether/llm_server.h`, `src/runtime/lib/Serving/aether_llm_engine.c`）：
  - 直接驱动 Route J 唯一动态 `.so`（`T=?, B=?`）+ `.aetherw` 零拷贝 `mmap` 权重 + O(1) Paged KV 块分配器；
  - 单步 `aether_llm_step()` 将多个等待 Prefill 与活跃 Decode 请求打包为同一 Ragged 批次调用 1 次 `aether_session_run`，请求结束瞬间自动回收全部 KV 块（`kv=0/16`）；
  - 升级 `build/build/bin/aether-serve <pkg.json> --llm-dynamic [--weights file.aetherw] --requests N`，并导出共享库 `build/build/lib/libaether_rt_shared.so`。
- **零外部依赖 OpenAI 兼容 HTTP/1.1 + SSE 服务**（`tools/aether_openai_server.py`）：
  - 基于 Python 标准库 `http.server` + `ctypes` 直连纯 C99 `libaether_rt_shared.so`，对外暴露 `GET /health`、`GET /v1/models`、`POST /v1/completions` 与 `POST /v1/chat/completions`（支持标准 `stream: true` SSE 分块与 `data: [DONE]`）。

---

## 3. 全仓代码复杂度深度体检（`tools/complexity_audit.py`）

对核心目录（`compiler/`, `runtime/`, `backends/`, `midend/`, `src/frontend/python/aether/`, `tools/`）共 **174 个文件、35,484 行代码、985 个函数**执行 McCabe 圈复杂度（CC）与嵌套深度静态审计：

| 指标 | 全仓实测值 | 评估结论 |
| :--- | :---: | :--- |
| 平均圈复杂度（Mean CC） / 中位数 | **`7.57` / `3`** | 整体非常健康（行业商业编译器通常 8–12） |
| 绿区函数比例（`CC <= 15`） | **`89.0%`（877 / 985）** | 绝大多数模块职责清晰；路线 B & K 新增代码 100% 远离 Top-15 热点 |
| 黄区（`CC 16–30`） / 红区（`CC > 30`） | `64` / `44` | 仅 4.5% 函数存在分支集中，集中于以下 5 类明确热点 |
| 最大单文件规模 | **`1,169` LOC** | 路线 I 已彻底消灭全部 2,500+ 行巨石文件 |

### Top-5 遗留复杂度热点（后续精雕优先级清单）
1. `src/backends/cuda/lib/AetherOutlineCUDAKernels.cpp::runOnOperation`（`CC=173, LOC=586`）— 可拆为 `collectOps()` / `declareExternals()` / `outlineCoreOps()` / `outlineLLMOps()` 4 个子函数；
2. `src/frontend/python/aether/importers/onnx_importer.py::from_onnx`（`CC=146, depth=41`）与 `torch_export.py::from_torch_export`（`CC=135, depth=40`）— 40 层 `if/elif` 算子翻译链，改为字典派发表可将嵌套深度从 `41` 骤降至 `3`；
3. `src/frontend/python/aether/interpreter/engine.py::_dispatch`（`CC=141`）与 `torch_backend.py::_dispatch`（`CC=109`）— 同样适合改为算子派发表；
4. `src/backends/cuda/lib/CUDAHorizontalFusion.cpp::runCUDAHorizontalFusions`（`CC=125`）— 拆为 5 个具名融合辅助函数；
5. `src/midend/lib/Transforms/AetherStaticMemoryPlan.cpp::runOnOperation`（`CC=119`）与 `AetherEmitNPUCmdStream.cpp::runOnOperation`（`CC=105`）。

---

## 4. 自动化回归验证命令

```bash
# 运行路线 B (NPU 64-bit ISA + ISS) + 路线 K (C99 Continuous Batching + OpenAI HTTP/SSE) + 复杂度门禁
.venv/bin/python3 -B -m pytest tests/python/test_route_b_npu_isa_and_route_k_serving.py -v

# 手动运行全仓代码复杂度体检报告
python3 -B tools/complexity_audit.py
```
