# 第 26 章：商业编译器标准三层物理隔离——前端 / 硬件参数化中端 / 可插拔后端架构重构

> **本章定位**：面向芯片架构尚未定型、未来需要同时支撑 `RISC-V / RVV`、`x86_64 CPU`、`NPU 周期精确仿真器` 与 `自研量产 NPU` 的商业 AI 编译器，本章将原先混装在 `src/midend/lib/Conversion` 与 `src/midend/` / `midend-demo/` 中的中端与后端彻底物理切分，建立 **2 道硬契约 + 3 套物理 CMake 静态库 + 可插拔后端插件目录** 的商业级三层架构。

---

## 1. 三层架构总览与两道硬契约

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ [1. Frontend 前端]  python/ + src/frontend/lib/Dialect/ + src/frontend/lib/Transforms│
│   PyTorch / ONNX / Native Graph -> AetherSH -> Aether -> L3 融合/折叠优化   │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │  ★ 契约 #1（v0.1.0 已冻结，完全硬件无关）
                                    │    model.aetherbc + weights_plan.json
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ [2. Midend 中端]    src/midend/lib/ (libAetherMidend.a)  +  midend/    │
│   TargetSpec (src/midend/profiles/*.json) + AetherToLinalg + Fuse + ScheduleMinPeak    │
│   + LinalgTile + One-Shot Bufferize + StaticMemoryPlan + DMAStaging        │
│   [零具体后端依赖；可通过 BACKEND_*=OFF 独立构建并通过 36/36 CTest]         │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │  ★ 契约 #2（本章新增：`aether.midend.v1`）
                                    │    model.mid.mlir + model.midend_manifest.json
                                    │    (零 aether.* 算子，零后端符号，零 llvm.*)
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────┐
│ src/backends/riscv/     │  │ src/backends/x86/   │  │ src/backends/npu/sim/       │
│ libAetherBackendRISCV│  │ 纯 LLVM 19          │  │ libAetherBackendNPU.a   │
│ UKernel Outlining   │  │ native .so + ctypes │  │ NPU CmdStream + Sim +   │
│ RV64GC / RV64GCV ELF│  │ (支持静态 workspace) │  │ Cluster / NoC / Perfetto│
│ QEMU 8.2.2 RVV 1.0  │  │                     │  │ (未来平行加 npu_v1/)    │
└─────────────────────┘  └─────────────────────┘  └─────────────────────────┘
```

---

## 2. C++ 与 CMake 物理拆库及后端裁剪开关

### 2.1 三套独立静态库与单向依赖规则

| 层级 | 头文件目录 | 源码目录 | CMake 目标 | 包含的 Pass | 依赖约束 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Midend 中端** | `src/midend/include/aether/Midend/` | `src/midend/lib/` | `libAetherMidend.a` | `--aether-to-linalg`、`--aether-linalg-fuse`、`--aether-schedule-min-peak`、`--aether-linalg-tile`、`--aether-static-memory-plan`、`--aether-dma-staging` | **仅依赖 `AetherDialect` + MLIR 标准方言，零后端代码** |
| **RISC-V 后端** | `src/backends/riscv/include/aether/Backends/RISCV/` | `src/backends/riscv/lib/` | `libAetherBackendRISCV.a` | `--aether-outline-rvv-microkernel` | 单向依赖 `AetherMidend`，受 `AETHER_ENABLE_BACKEND_RISCV` 控制 |
| **NPU 后端** | `src/backends/npu/include/aether/Backends/NPU/` | `src/backends/npu/lib/` | `libAetherBackendNPU.a` | `--aether-emit-npu-cmdstream` | 单向依赖 `AetherMidend`（复用 `TargetSpec.h`），受 `AETHER_ENABLE_BACKEND_NPU` 控制 |

### 2.2 商业级 CMake 后端裁剪验证

在根 [`CMakeLists.txt`](../../CMakeLists.txt) 中新增两个编译开关：

```cmake
option(AETHER_ENABLE_BACKEND_RISCV "Enable RISC-V / RVV 1.0 backend MLIR passes" ON)
option(AETHER_ENABLE_BACKEND_NPU "Enable NPU Command Stream backend MLIR passes" ON)
```

在 [`src/tools/aether-opt/aether-opt.cpp`](../../src/tools/aether-opt/aether-opt.cpp) 中按宏条件注册后端 Pass；在 [`tests/CMakeLists.txt`](../../tests/CMakeLists.txt) 中按开关条件注册后端专属 FileCheck 测试。

**纯中端剥离实测命令**：
```bash
cmake -G Ninja -S . -B /tmp/aether-build-midend-only \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 \
  -DAETHER_BUILD_PYTHON=OFF \
  -DAETHER_ENABLE_BACKEND_RISCV=OFF -DAETHER_ENABLE_BACKEND_NPU=OFF
cmake --build /tmp/aether-build-midend-only -j
ctest --test-dir /tmp/aether-build-midend-only --output-on-failure
```

实测结果：
- 仅产出 `libAetherMidend.a`，`libAetherBackendRISCV.a` 与 `libAetherBackendNPU.a` 完全未编译；
- `aether-opt --help` 包含全部前端与中端 Pass，**完全不含** `--aether-outline-rvv-microkernel` 与 `--aether-emit-npu-cmdstream`；
- **`36 / 36` 前端 + 中端 CTest 100% 通过（`0.46s`）**！

---

## 3. 分函数详解：中端契约 #2（[`midend/run_midend.py`](../../midend/run_midend.py)）

### 3.1 `compile_aetherbc_to_midend(...)`

纯 stdlib 实现（**零 `aether` 前端 SDK、零 PyTorch、零后端依赖**），将契约 #1（`.aetherbc`）固定执行三步纯中端变换：
1. **Stage M1**：`--aether-to-linalg[=fuse-dequant-matmul=true]` → 可选 `--aether-linalg-fuse --canonicalize --cse` → 可选 `--aether-schedule-min-peak` → 可选 `--aether-linalg-tile=...`；
2. **Stage M2**：`--one-shot-bufferize` + `--buffer-results-to-out-params`（转为规范 MemRef 边界）；
3. **Stage M3**：可选 `--aether-static-memory-plan`（支持单层 `.bss`、双层 SRAM/DDR spill、L0 动态符号上界）+ 可选 `--aether-dma-staging`（Ping-Pong 双缓冲与搬运分析）；
4. 落盘契约 #2 产物：
   - `<stem>.mid.mlir`
   - `<stem>.midend_manifest.json`（版本号 `midend_contract_version: "aether.midend.v1"`，记录 `abi`、`memory_plan`、`dma_staging`、`schedule`、`ir_stats`、`target_profile` / `target_json`）。

### 3.2 `validate_midend_contract(manifest_path)`

强契约守门函数，任何后端在消费契约 #2 前都会先调用它校验三条硬红线：
1. **禁止前端算子泄漏**：不允许残留任何 `aether.<op>` 计算指令（允许 `aether.workspace_bytes` 等函数元数据属性）；
2. **禁止后端符号泄漏**：不允许包含 `aether_ukernel_`、`aether.npu_cmdstream`、`llvm.func`、`llvm.call`；
3. **强制 MemRef 规范化**：要求 IR 已完成 Bufferization（包含 `memref<`）。

---

## 4. 一份中端产物直通三大后端实证

新增专属隔离测试 [`tests/python/test_midend_backend_separation.py`](../../tests/python/test_midend_backend_separation.py) 中的 `test_single_midend_artifact_feeds_all_three_backends` 实测了完整的 **"1 Midend → 3 Backends"**：

1. **前端冻结契约 #1**：构造 SwiGLU MLP 并经 L3 水平 GEMM 融合导出 `swiglu.aetherbc` + `swiglu.weights_plan.json`；
2. **中端只编译 1 次（契约 #2）**：调用 `compile_aetherbc_to_midend(..., target_json=src/midend/profiles/npu/custom_npu_256k.json, fuse=True, schedule_min_peak=True, static_plan=True, dma_staging=True)` 产出**唯一一份** `swiglu.mid.mlir` + `swiglu.midend_manifest.json`（`remaining_dynamic_allocs == 0`）；
3. **三大后端零重复编译直接消费同一份 `swiglu.midend_manifest.json`**：
   - **`src/backends/x86/compile_x86.py`**（`compile_midend_to_so`）：原生 x86_64 `.so`（支持静态 workspace）实跑，与 NumPy Golden `atol < 1e-4`；
   - **`src/backends/riscv/compile_riscv.py`**（`compile_midend_to_riscv`, `arch="rv64gcv"`, `outline_ukernel=True`）：自动外提 2 个融合 GEMM 为手写 RVV 1.0 微核，QEMU 8.2.2 `VLEN=256` LIVE 实跑，`model_alloc_count == 0`，与 NumPy & x86_64 双重一致；
   - **`src/backends/npu/sim/npu_sim.py`**（`compile_midend_to_npu_cmdstream`）：同一份 `.mid.mlir` 直接发射多引擎 NPU 命令流并完成 Ping-Pong 周期精确仿真（`cube_busy_cycles > 0`, `dma_busy_cycles > 0`）。

---

## 5. 共享芯片配置库（[`src/midend/profiles/`](../../src/midend/profiles/README.md)）与未来自研 NPU 接入 SOP

顶层 `src/midend/profiles/` 现已统一托管 6 份外部 JSON `TargetProfile`：`riscv_rv64gc.json`、`riscv_rv64gcv_256.json`、`x86_64_avx2.json`、`edge_npu_128k.json`、`custom_npu_256k.json`、`datacenter_npu_2m.json`。

未来自研芯片定型后，接入新后端只需 **3 步（零前端改动、零中端改动）**：
1. 在 `src/midend/profiles/` 新增芯片硬件参数文件 `aether_npu_v1.json`；
2. 在 `src/backends/npu/lib/` 新增 ISA/指令发射 Pass（单向链接 `AetherMidend`）并加 CMake 开关 `AETHER_ENABLE_BACKEND_NPU_V1`；
3. 在 `backends/npu_v1/` 新增驱动，直接调用 `validate_midend_contract(manifest_path)` 消费 `.mid.mlir` + `.midend_manifest.json`。

---

## 6. 五大质量门禁全绿验证记录

| 质量门禁 | 实测结果 |
| :--- | :--- |
| **门禁 1：Release 全后端 `CTest`** | **`39 / 39 PASSED (100%)`**（`0.47s`） |
| **门禁 2：纯中端裁剪编译（`RISCV=OFF, NPU=OFF`）** | **`36 / 36 PASSED (100%)`**（`0.46s`，零后端库编译） |
| **门禁 3：轻量 `.venv` 全量 `Pytest`** | **`70 passed, 24 skipped`**（`24.44s`，含新增 3 项契约 #2 与跨三后端测试） |
| **门禁 4：`venv-ta` 真实权重 LIVE RVV 1.0 + 契约 #2 `Pytest`** | **`2 passed`**（`11.46s`，含真实 60 MB `Qwen3-0.6B` LIVE RVV 1.0） |
| **门禁 5：独立目录 Clang-19 `ASan + UBSan` `CTest`** | **`39 / 39 PASSED (100%)`**（`0.88s`） |
