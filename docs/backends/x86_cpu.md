# x86_64 LLVM CPU 后端技术手册 (`src/backends/x86/`)

x86_64 CPU 后端是 AetherCompiler 的**零自定义后端 Pass 参考实现与黄金数值验证基准**，完全复用标准 LLVM-19 生态将契约 #2 编译为原生动态共享库 `lib<model>.so`。

---

## 1. 编译链路

```text
  model.mid.mlir (Contract #2: linalg + memref + scf)
       │
       ▼  mlir-opt-19:
          --convert-linalg-to-loops --lower-affine --convert-scf-to-cf
          --convert-math-to-llvm --convert-func-to-llvm --finalize-memref-to-llvm
          --reconcile-unrealized-casts
       ▼  mlir-translate-19 --mlir-to-llvmir
       ▼  llc-19 -O3 -relocation-model=pic -mattr=+avx2,+fma -filetype=obj
       ▼  clang-19 -shared  model.o  x86_memref_rt.o  -lm  -o libmodel.so
```

---

## 2. 关键工程设计

1. **`_mlir_ciface_*` 统一 C ABI**：
   - 在 MLIR Lowering 中开启 `llvm.emit_c_interface`，为入口函数生成标准的 C 结构体描述符包装器（`StridedMemRefType<T, N>`），避免手写 ABI 拆包误差；
2. **极简 C99 辅助运行库 (`src/backends/x86/runtime/x86_memref_rt.c`)**：
   - 仅提供对齐内存辅助符号与静态 Workspace 绑定，不依赖 `libmlir_c_runner_utils.so`；
3. **跨层统一调度**：
   - 既可通过 `src/backends/x86/run_so_runtime.py`（Python `ctypes`）快速完成数值黄金对拍（作为 CUDA / RISC-V / AetherNPU-64 ISS 的参考真值），也可被纯 C99 运行时 `libaether_rt.a` 通过 `dlopen/dlsym` 零 Python 加载。
