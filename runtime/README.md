# AetherCompiler 纯 C99 商业运行时库 (`runtime/` → `libaether_rt.a`)

零 Python、零 MLIR、零第三方依赖的纯 C99 推理与服务运行时库，采用 LLVM 风格多层级目录组织：

```text
runtime/
├── include/aether/     # 公开 C99 头文件（runtime.h, weights.h, serving.h, llm_server.h, npu_isa.h）
├── lib/
│   ├── Core/           # 跨后端统一会话 ABI（aether_runtime.c）+ 零拷贝 .aetherw 权重加载（aether_weights.c）
│   ├── Serving/        # Paged KV Pool + Continuous Batching 调度器（aether_serving.c, aether_llm_engine.c）
│   └── NPU/            # AetherNPU-64 v1.0 比特级指令集仿真器（aether_npu_iss.c）
├── tools/              # aether-run, aether-serve, aether-npu-iss, aether_weight_pack.py
└── tests/              # 纯 C99 单元测试与 mock kernel（ASan+UBSan 全绿）
```

> 完整运行时与服务化技术文档请参阅 **[docs/runtime/README.md](../docs/runtime/README.md)**。
