# AetherCompiler 商业 C 运行时库（`runtime/` → `libaether_rt.a`）

零 Python、零 MLIR、零第三方依赖的纯 C99 推理运行时库，提供跨后端统一生命周期接口（[`include/aether/runtime.h`](include/aether/runtime.h)）：

```c
aether_session_options_t opts = aether_session_options_default();
opts.num_threads = 4; // RISC-V RVV 1.0 多核 clone() 线程池

aether_session_t *sess = NULL;
aether_session_create("/path/to/pkg", &opts, &sess);   // 一次性预分配静态 workspace
aether_session_set_weight(sess, "w_gate", &w_desc);     // 零拷贝绑定权重 + ABI 强校验
aether_session_run(sess, inputs, n_in, outputs, n_out); // 推理热路径零 malloc！
aether_session_destroy(sess);
```

- **当前内置后端 vtable**：`x86_cpu`（`dlopen` 直调 `_mlir_ciface_*`）与 `riscv_gc` / `riscv_gcv`（纯 POSIX `pipe/fork/execv` 直调静态 ELF）。
- **未来自研 NPU 接入**：只需新增一个 `aether_backend_vtable_t` 驱动实现，上层 Serving 框架代码零改动。

## Pure-C99 Continuous Batching Serving Engine (`serving.h` + `aether-serve`)
- **Zero-Malloc Paged KV Cache Pool** (`aether_kv_pool_*`): O(1) free-list block allocator, CoW prefix sharing (`refcounts`), GQA PagedAttention, and Speculative Decoding Rollback.
- **Iteration-Level Continuous Batching Scheduler** (`aether_engine_*`): mixes Prefill + Decode in one step, handles KV watermark preemption & resume, and runs transparently on `x86_cpu`, `riscv_gcv`, and `cuda` packages.
