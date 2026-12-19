# 第 28 章：中端硬件无关分块 FlashAttention（Online-Softmax）、统一商业 CLI 与零依赖 C 运行时库（`libaether_rt.a`）

> **本章定位**：完成面向未来自研 NPU 芯片落地的两项最高复用价值基建：
> 1. **中端通用分块 FlashAttention（`--aether-to-linalg=flash-attention=true`）**：**不修改已冻结的 v0.1.0 前端 `.aetherbc` 契约**，在中端自动识别标准 `matmul(Q, K^T) → [scale] → [add(broadcast_to(mask))] → softmax(axis=-1) → matmul(P, V)` 子图并融合为 Dao et al. Online-Softmax 分块实现，把 $O(S^2)$ 巨型得分矩阵压成 **`4.25 KB` 栈/SRAM 瓦片**（`H=8, S=512, D=64` 实测静态工作区从 **`9,216 KB → 1,024 KB`（`-88.9%` / `9.0×` 压缩）**，`CosSim = 1.000000`, `MaxDiff = 5.96e-08`），无论未来自研 NPU 长什么样都能 100% 吃到 SRAM 红利；
> 2. **统一商业编译入口（`aether-compile --backend=...`）与纯 C99 运行时库（`build/lib/libaether_rt.a`）**：一套部署包标准（`aether_package.json`）+ 一套零 Python、零 MLIR、零第三方依赖的 C 运行时接口（`aether_session_create / set_weight / run / destroy`），实测同一份纯 C 推理程序零修改同时驱动 **`x86_cpu`（`dlopen` `.so`）** 与 **`riscv_gcv`（4 核 RVV 1.0 UKernel ELF）**，推理精度 `MaxDiff = 1.49e-08 / 1.86e-08`。

---

## 1. 中端 Online-Softmax Tiled FlashAttention 融合

核心实现位于 [`src/midend/lib/Conversion/AetherToLinalg.cpp`](../../src/midend/lib/Conversion/AetherToLinalg.cpp) 中的 `LowerFlashAttentionOp`（参数注册在 [`src/midend/include/aether/Midend/Passes.td`](../../src/midend/include/aether/Midend/Passes.td)）：

### 1.1 为什么放在中端、且零改动前端 `.aetherbc`？
- 所有主流模型（Qwen / Llama / ViT / Whisper / Granite / ONNX / `torch.export`）在冻结前端里都自然落成 `matmul(Q, K^T) → scale → add(broadcast_to(mask)) → softmax → matmul(P, V)`；
- `LowerFlashAttentionOp` 还支持穿透单消费者 `aether.broadcast_to`，连广播后的 `[H, S, S]` Causal Mask 都不物化，配合 `applyPartialConversion` 后的 dead-op 清理把整条 $O(S^2)$ 临时链彻底从 IR 抹除；
- 片上/栈上仅申请 3 个微型瓦片：`sTile[Br, Bc]`（`32×32×4B = 4 KB`）、`mVec[Br]`（`128 B`）、`lVec[Br]`（`128 B`），对 `x86_cpu`、`riscv_gcv`、以及未来任意自研 NPU 通用。

### 1.2 实测精度与 SRAM 压降（[`tests/python/test_flash_attention_midend.py`](../../tests/python/test_flash_attention_midend.py)）

| 实测场景 | 配置 | 静态工作区 (`.bss`/SRAM) | 省去的 $O(S^2)$ 缓冲 | 运行后端 | CosSim | MaxDiff |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Causal MHA 尾块测试** (`H=4, S=77, D=32`, `Br=Bc=32`) | FlashAttention | **`38.5 KB`**（仅输出缓冲） | `185.3 KB` | `x86_cpu` `.so` + **LIVE QEMU 8.2.2 `RV64GCV`** (`0 malloc`) | `1.000000` | `< 1e-5` |
| **长序列消融** (`H=8, S=512, D=64`) | Naive $O(S^2)$ | `9,216.0 KB` | `0` | — | — | — |
| **长序列消融** (`H=8, S=512, D=64`) | **FlashAttention (`Br=Bc=32`)** | **`1,024.0 KB`（`9.0×` / `-88.9%`）** | **`16.0 MB`**（片上瓦片仅 `4.25 KB`） | `x86_cpu` `.so` | **`1.000000`** | **`5.96e-08`** |

---

## 2. 商业级统一 CLI（`aether-compile`）与纯 C 运行时库（`libaether_rt.a`）

### 2.1 单条命令端到端输出标准部署包（`aether_package.json`）

[`src/frontend/python/aether/cli.py`](../../src/frontend/python/aether/cli.py) 现已统一支持 `--model`（从模型构图直达部署包）与 `--bytecode`（从冻结 `.aetherbc` 直达部署包）及 `--backend {x86_cpu, riscv_gc, riscv_gcv, npu_sim}`：

```bash
# 一键编译为原生 x86_64 `.so` 部署包（开启中端 FlashAttention + 零 malloc 静态规划）
aether-compile --bytecode model.aetherbc --out-dir /tmp/pkg_x86 \
  --backend x86_cpu --fuse --static-plan --flash-attention

# 一键编译为 4 核 RVV 1.0 UKernel 裸机部署包
aether-compile --bytecode model.aetherbc --out-dir /tmp/pkg_rvv \
  --backend riscv_gcv --vlen 256 --fuse --static-plan --flash-attention --outline-ukernel

# 一键编译并运行 NPU 周期精确仿真包
aether-compile --bytecode model.aetherbc --out-dir /tmp/pkg_npu \
  --backend npu_sim --target-json src/midend/profiles/npu/custom_npu_256k.json --fuse --static-plan
```

### 2.2 零 Python 依赖 C99 运行时（[`src/runtime/include/aether/runtime.h`](../../src/runtime/include/aether/runtime.h) + [`src/runtime/lib/Core/aether_runtime.c`](../../src/runtime/lib/Core/aether_runtime.c)）

编译产物：`build/build/lib/libaether_rt.a` 与纯 C 检查工具 `build/build/bin/aether-run`。

核心生命周期与可插拔 `aether_backend_vtable_t` 架构：
- **`aether_session_create(pkg_dir, &opts, &sess)`**：解析 `aether_package.json` 与 `runtime_abi.json`，为 `x86_cpu` 执行 `dlopen()` 并一次性 `posix_memalign(64)` 预分配静态 `sram/ddr` 工作区；
- **`aether_session_set_weight(sess, name, &desc)`**：零拷贝绑定权重指针并强制校验 `dtype / rank / shape`；
- **`aether_session_run(sess, inputs, n_in, outputs, n_out)`**：推理热路径零 `malloc`，`x86_cpu` 直调 `_mlir_ciface_*`，`riscv_gc/gcv` 通过纯 POSIX `pipe/fork/execv` 直调静态 ELF 并注入 `AETHER_RV_THREADS`；
- **未来自研 NPU 驱动接入**：只需新增一个 `aether_backend_vtable_t` 驱动实现，上层 C++/Rust/Serving 推理框架代码**零改动**。

实测（[`tests/python/test_unified_cli_and_c_runtime.py`](../../tests/python/test_unified_cli_and_c_runtime.py)）：
- 同一份链接 `libaether_rt.a` 的纯 C 推理程序（推理期零 Python）：
  - `Pure-C Runtime [x86_cpu] OK: ws=16384B, max_diff=1.49e-08`
  - `Pure-C Runtime [riscv_gcv] OK: ws=16384B, max_diff=1.86e-08`（4 核 RVV 1.0 UKernel）

---

## 3. 五大质量门禁全绿记录

| 质量门禁 | 实测结果 |
| :--- | :--- |
| **Gate 1 · Release 全后端 `CTest`** | **`42 / 42 PASSED (100%)`**（`0.50s`，新增 CTest #2 `aether_c_runtime_api` & CTest #31 `mlir_conv_aether_flash_attention_tiled`） |
| **Gate 2 · 纯中端裁剪构建（`RISCV=OFF, NPU=OFF`）** | **`38 / 38 PASSED (100%)`**（`0.48s`） |
| **Gate 3 · 轻量 `.venv` 全量 `Pytest`** | **`74 passed, 24 skipped`**（`27.86s`） |
| **Gate 4 · `venv-ta` FlashAttention + 统一 CLI + 纯 C 运行时** | **`3 passed`**（`5.33s`） |
| **Gate 5 · 独立目录 Clang-19 `ASan + UBSan` `CTest`** | **`42 / 42 PASSED (100%)`**（`0.90s`，含 C99 `libaether_rt.a` 零泄漏零 UB） |
