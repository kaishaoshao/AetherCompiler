# AetherCompiler 纯 C99 商业运行时技术手册 (`Runtime`)

`runtime/` 提供**零 Python、零 MLIR、零第三方依赖**的纯 C99 生产级推理与服务运行时库（静态库 `libaether_rt.a` 与共享库 `libaether_rt_shared.so`），所有核心 C 单元测试均通过 **Clang-19 ASan + UBSan** 内存安全门禁。

---

## 1. 模块组成（LLVM 风格分层）

| 子目录 | 文件 | 核心功能 |
| :--- | :--- | :--- |
| **`include/aether/`** | `runtime.h`, `weights.h`, `serving.h`, `llm_server.h`, `npu_isa.h` | 稳定对外 C99 ABI 头文件 |
| **`lib/Core/`** | `aether_runtime.c` | 跨后端统一会话生命周期（`create` / `set_weight` / `run` / `destroy`），通过 `aether_backend_vtable_t` 统一抽象 `x86_cpu` (`dlopen`)、`riscv_gcv` (POSIX `pipe/fork/execv`) 与 `cuda` (动态 `.so`) |
| | `aether_weights.c` | **`.aetherw` 零拷贝 `mmap` 权重容器格式**（64 字节对齐张量表 + SHA/魔数头校验 + 毫秒级冷启动） |
| **`lib/Serving/`** | `aether_serving.c` | 零 `malloc` **Paged KV Cache 内存池**（O(1) 空闲块链表、Copy-on-Write 前缀共享 `refcount`、投机解码回滚）与 Iteration-Level 调度器基础原语 |
| | `aether_llm_engine.c` | **生产级纯 C99 Continuous Batching LLM 引擎**：管理动态请求队列、自动合并 Prefill + Decode 迭代步、显存高水位抢占与恢复，直接驱动 CUDA 单动态 `.so`（支持异步 Token 回调） |
| **`lib/NPU/`** | `aether_npu_iss.c` | 固定 64-bit `AetherNPU-64 v1.0` 比特级指令集仿真器内核 |
| **`tools/`** | `aether-run`, `aether-serve`, `aether-npu-iss`, `aether_weight_pack.py` | 开箱即用的单次执行 CLI、连续批处理推理服务 CLI、NPU ISS CLI 与 Safetensors → `.aetherw` 打包工具 |

---

## 2. 零依赖 OpenAI 兼容 HTTP/SSE 服务 (`tools/aether_openai_server.py`)

基于 Python 标准库 `http.server` + `ctypes` 直连 `libaether_rt_shared.so`（不依赖 FastAPI / Uvicorn / PyTorch）：
- 提供 `/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health` 标准接口；
- 原生支持 `stream: true` 逐 Token **Server-Sent Events (SSE)** 实时流式推送，底层全部由纯 C99 `aether_llm_engine` 调度执行。
