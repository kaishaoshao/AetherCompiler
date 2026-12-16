# 第 25 章：MLIR 自动外提手写 RVV 1.0 微核 Pass（`--aether-outline-rvv-microkernel`）与 QEMU 8.2.2 RVV 1.0 真指令实跑

> **本章定位**：在 [第 24 章](../ch24-rvv-microkernel-fp8-28l-and-npu-cluster-noc/README.md) 中，我们手工编写了符合 RISC-V Vector 1.0 标准的 `Mr=4 × Nr=2*VL` 微核与 FP8 块反量化微核，但此前它还只是独立 C 库，尚未由编译器自动调用；同时 WSL 默认自带的 `qemu-riscv64 6.2.0` 仅支持 RVV 0.7.1，无法真机运行 RVV 1.0 二进制。
>
> 本章完成商业编译器后端的最后一块关键拼图——**对齐 IREE UKernel / TVM Microkernel 架构**：
> 1. **免 `sudo` 升级 WSL `qemu-riscv64` 6.2.0 → 8.2.2**，打通 `VLEN=128 / 256 / 512` 真实 RVV 1.0 向量指令执行闭环；
> 2. **新增 MLIR Pass `--aether-outline-rvv-microkernel`**（`AetherOutlineMicrokernel.cpp`），在 Bufferization + 静态内存规划之后、循环展开之前，自动将全图 FP32 `linalg.matmul` 与 L1 分块 `(M, K, N)` 收缩 `linalg.generic` 原地外提为 `func.call @aether_ukernel_gemm_f32`；
> 3. **通过 `llvm.emit_c_interface` 零胶水直连手写 RVV 1.0 微核**，在 **真实 60 MB `Qwen3-0.6B` Layer-0**、**SwiGLU MLP（单 ELF 跨 `VLEN=128/256/512` VLA 移植实测）** 与 **手写 FP8 RVV 1.0 微核** 上实现 `CosSim = 1.000000` 真指令实跑。

---

## 1. 商业编译器 UKernel Outlining 全链路架构

```text
  冻结前端产物 (.aetherbc + weights_plan.json)      [零 PyTorch / 零前端依赖]
        │
        ▼  --aether-to-linalg (+ 可选 --aether-linalg-tile L1 分块)
  Tensor/Bufferized Linalg IR  (linalg.matmul / 2D contraction linalg.generic)
        │
        ▼  --one-shot-bufferize + --aether-static-memory-plan (0 malloc .bss)
  MemRef Linalg IR  (连续 memref<MxKxf32> 或 L1 subview strided<[K, 1], offset: ?>)
        │
        ▼  ★ --aether-outline-rvv-microkernel  (本章新增 Pass)
  memref.cast -> memref<?x?xf32, strided<[?, 1], offset: ?>>
  func.call @aether_ukernel_gemm_f32(%A, %B, %C)   [llvm.emit_c_interface]
        │
        ▼  --convert-linalg-to-loops (其余 RMSNorm/RoPE/Softmax/SiLU 走 LLVM 向量化)
  --finalize-memref-to-llvm -> --convert-func-to-llvm -> mlir-translate -> llc -mattr=+v
        │
        ▼  riscv64-linux-gnu-gcc -march=rv64gcv + 链接 rvv_microkernel.c
  单份裸机静态 ELF  ──▶  ~/.local/bin/qemu-riscv64 -cpu rv64,v=true,vlen=128|256|512
                         ├─ _mlir_ciface_aether_ukernel_gemm_f32()
                         │   ├─ __riscv_vector: aether_rvv_gemm_f32_mr4_strided_acc (4x vfmacc.vf)
                         │   └─ RV64GC fallback: aether_rv64gc_gemm_f32_mr4x4_strided_acc
                         └─ 全程 0 次模型 malloc，CosSim = 1.000000
```

### 为什么商业编译器（IREE / Modular MAX / TVM）都采用 UKernel Outlining？

单纯依赖 LLVM LoopVectorizer 对 3 层嵌套 `scf.for` 自动向量化存在三个天然瓶颈：
1. **寄存器外积分块（Register Tiling）脆弱**：LLVM 往往只做内层 1D 向量化（`1× vfmacc`），无法稳定生成 `Mr=4` 行并行累加（`4× vfmacc.vf` 复用同一条 `vle32.v` 权重向量），导致 L1 带宽需求高出 4 倍；
2. **动态尾块与 VLA 掩码开销**：手写 RVV 1.0 微核通过每轮 `vsetvli` 自动收缩 `vl`，无需标量收尾循环（epilogue loop）；
3. **跨架构无缝降级**：同一个 MLIR Pass 输出的 `func.call @aether_ukernel_gemm_f32`，在编译期链接 `RV64GCV` 时绑定 RVV 1.0 内联汇编/Intrinsic 微核，链接 `RV64GC` 时自动降级为 `Mr=4 × Nr=4` 标量寄存器分块微核，未来切到自研 NPU 时只需替换链接库即可。

---

## 2. 免 `sudo` 升级 WSL `qemu-riscv64` 到 8.2.2（支持 RVV 1.0）

### 2.1 背景与工程避坑

Ubuntu 22.04 WSL 默认源中的 `/usr/bin/qemu-riscv64` 为 `6.2.0`，尝试传入 `-cpu rv64,v=true,vlen=256` 会因为旧版仅实现 RVV 0.7.1 草案而触发 `SIGILL` 或属性报错。

> [!WARNING]
> **避坑记录（Ubuntu 25.04 `9.2.1` 空过渡包陷阱）**：
> 在直接抓取 Ubuntu Archive 官方包时，Ubuntu 25.04 的 `qemu-user-static_9.2.1` 已被改造成仅 **15 KB** 的 transitional metapackage，包内不含真实静态二进制；必须选用 **Ubuntu 24.04 LTS (`noble`) 的 `qemu-user-static_8.2.2+ds-0ubuntu1_amd64.deb`（约 14 MB）**，它包含完全自包含静态链接的 `usr/bin/qemu-riscv64-static`，不依赖宿主机 `glibc` 版本，**无需 `sudo`** 即可解压到 `~/.local/bin/qemu-riscv64` 直接运行。

### 2.2 安装路径与自动检测

已完成部署并持久化：
- 静态二进制：`/home/kaikai/.local/bin/qemu-riscv64`（`qemu-riscv64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1)`）及软链 `qemu-riscv64-static`；
- 环境变量：`/home/kaikai/.bashrc` 已追加 `export PATH="$HOME/.local/bin:$PATH"`；
- 执行器自动选择（[`midend-riscv/run_riscv_qemu.py`](../../midend-riscv/run_riscv_qemu.py)）：

```python
def _find_qemu_riscv64() -> str:
    local_q = Path.home() / ".local" / "bin" / "qemu-riscv64"
    if local_q.is_file():
        return str(local_q)
    found = shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")
    if found:
        return found
    raise FileNotFoundError("qemu-riscv64 not found in PATH or ~/.local/bin")
```

同时，当 `.runtime_abi.json` 中 `target_arch == "rv64gcv"` 时，`run_riscv_elf()` 会自动组装：

```python
qemu_cmd = [_find_qemu_riscv64()]
if abi.get("target_arch") == "rv64gcv":
    vlen = int(vlen_override or abi.get("vlen_bits", 256))
    qemu_cmd.extend(["-cpu", f"rv64,v=true,vlen={vlen}"])
qemu_cmd.append(str(elf_path))
```

调用方还可以通过 `vlen_override=128 / 256 / 512` 在**不重新编译 ELF** 的情况下，用同一份二进制在三种向量硬件宽度上做 VLA 跨宽度回归测试。

---

## 3. 分函数详解：`--aether-outline-rvv-microkernel` MLIR Pass

核心源码位于：
- Pass 注册表：[`compiler/include/aether/Conversion/Passes.td`](../../compiler/include/aether/Conversion/Passes.td)（`def AetherOutlineMicrokernel`）
- Pass 实现：[`compiler/lib/Conversion/AetherToLinalg/AetherOutlineMicrokernel.cpp`](../../compiler/lib/Conversion/AetherToLinalg/AetherOutlineMicrokernel.cpp)
- 构建配置：[`compiler/lib/Conversion/AetherToLinalg/CMakeLists.txt`](../../compiler/lib/Conversion/AetherToLinalg/CMakeLists.txt)

### 3.1 函数一：`isRowMajorF32Rank2(MemRefType mt)`（L35–L45）

```cpp
static bool isRowMajorF32Rank2(MemRefType mt) {
  if (!mt || mt.getRank() != 2 || !mt.getElementType().isF32())
    return false;
  if (mt.getLayout().isIdentity())
    return true;
  if (auto strided = dyn_cast<StridedLayoutAttr>(mt.getLayout())) {
    auto strides = strided.getStrides();
    return strides.size() == 2 && strides[1] == 1;
  }
  return false;
}
```

**设计要点与难点**：
- 为什么不能只接受 `isIdentity()`？因为当用户同时开启 `--aether-linalg-tile`（L1 分块）时，外层 `scf.for` 切出的块是 `memref.subview`，其类型是带外步长与动态偏移的 `memref<32x64xf32, strided<[256, 1], offset: ?>>`。
- 只要内层列步长 `strides[1] == 1`（行内连续），RVV 的单位步长向量加载 `vle32.v` 就能满带宽工作，行间只需按 `lda / ldb / ldc`（即 `strides[0]`）跳跃即可！
- 如果矩阵经过了非连续转置（`strides[1] != 1`），`isRowMajorF32Rank2` 会安全返回 `false`，交回默认 `convert-linalg-to-loops` 处理，保证语义绝对安全。

### 3.2 函数二：`is2DContractionGeneric(linalg::GenericOp gen)`（L47–L51）

```cpp
static bool is2DContractionGeneric(linalg::GenericOp gen) {
  if (gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1)
    return false;
  return gen.getNumLoops() == 3 && gen.getNumReductionLoops() == 1 && gen.getNumParallelLoops() == 2;
}
```

**设计要点**：
在 [第 21 章](../ch21-fused-dequant-microkernel-and-dma-staging/README.md) 中，`--aether-linalg-tile=enable-microkernel=true` 会将 `linalg.matmul` 重写为 `(M, K, N)` 换序后的 `linalg.generic`。通过同时匹配 `linalg::MatmulOp` 与 2D 收缩 `linalg::GenericOp`，无论是否启用 L1 分块或 `(M, K, N)` 换序，Pass 都能稳定捕获所有 GEMM 热点。

### 3.3 函数三：`AetherOutlineMicrokernelPass::runOnOperation()`（L57–L130）

核心改写分为三步：
1. **统一动态 Strided 签名**：
   构造 `dynMatTy = memref<?x?xf32, strided<[?, 1], offset: ?>>`。任何静态/动态 shape、identity 或 `subview` 行主序 2D memref 都可以通过零拷贝的 `memref.cast` 统一转换为这一 ABI 类型，使整个 ELF 只需声明**唯一一个**外部函数符号 `@aether_ukernel_gemm_f32`：
   ```cpp
   auto decl = mb.create<func::FuncOp>(mod.getLoc(), sym, fnTy);
   decl.setPrivate();
   decl->setAttr("llvm.emit_c_interface", mb.getUnitAttr());
   ```
2. **可选阈值过滤（`min-elems`）**：
   当静态 MAC 体积 `M * K * N < minElems` 时可跳过外提，避免极小矩阵的函数调用开销大于计算收益（默认 `min-elems=0` 全量外提）。
3. **原地替换与可观测性属性打标**：
   将匹配到的 `linalg` 算子原地替换为 `3 × memref.cast + func.call @aether_ukernel_gemm_f32` 并擦除原算子，同时在宿主 `func.func` 上写入：
   - `aether.outlined_ukernel_calls = <N> : i64`
   - `aether.outlined_ukernel_symbol = "aether_ukernel_gemm_f32"`
   供下游编译管线（`compile_bc_to_riscv.py`）和 Lit/Pytest 自动化断言直接读取。

---

## 4. 分函数详解：MLIR C-ABI 桥接与步长累加型 RVV 1.0 微核

核心源码位于 [`midend-riscv/runtime/rvv_microkernel.c`](../../midend-riscv/runtime/rvv_microkernel.c)（L157–L274）。

### 4.1 关键语义陷阱：`C += A * B` 而非 `C = A * B`

> [!IMPORTANT]
> MLIR `linalg.matmul ins(%A, %B) outs(%C)` 的数学定义是 **累加语义**（`C[m, n] += sum_k A[m, k] * B[k, n]`），前序的清零通常由单独的 `linalg.fill(%zero, %C)` 完成；尤其在 L1 K-tiling 场景下，同一个 `C` 分块会被多个 K-tile 连续调用。如果微核里用 `vfmv.v.f(0.0)` 覆写累加器，就会吞掉前一个 K-tile 的部分和！

因此，本章新增的 `aether_rvv_gemm_f32_mr4_strided_acc` 在每次进入 `(m..m+3, n..n+vl)` 寄存器微块时，**先用 `vle32.v` 从 `C` 加载初始累加值**，再完成 `K` 维循环，最后写回 `C`：

```c
size_t vl = __riscv_vsetvl_e32m2((size_t)(N - n));
vfloat32m2_t c0 = __riscv_vle32_v_f32m2(C + (m + 0) * ldc + n, vl);
vfloat32m2_t c1 = __riscv_vle32_v_f32m2(C + (m + 1) * ldc + n, vl);
vfloat32m2_t c2 = __riscv_vle32_v_f32m2(C + (m + 2) * ldc + n, vl);
vfloat32m2_t c3 = __riscv_vle32_v_f32m2(C + (m + 3) * ldc + n, vl);

for (int64_t k = 0; k < K; ++k) {
  vfloat32m2_t vb = __riscv_vle32_v_f32m2(bp, vl);   // 1 次向量加载
  c0 = __riscv_vfmacc_vf_f32m2(c0, a0[k], vb, vl);   // 4 次标量-向量广播 FMA
  c1 = __riscv_vfmacc_vf_f32m2(c1, a1[k], vb, vl);
  c2 = __riscv_vfmacc_vf_f32m2(c2, a2[k], vb, vl);
  c3 = __riscv_vfmacc_vf_f32m2(c3, a3[k], vb, vl);
  bp += ldb;                                         // 兼容 subview 外步长 ldb
}
```

### 4.2 MLIR C-ABI 桥接函数 `_mlir_ciface_aether_ukernel_gemm_f32`（L261–L274）

当外部函数声明带有 `llvm.emit_c_interface` 时，MLIR `--convert-func-to-llvm` 会将每个 rank-2 `memref` 描述符打包为 `AetherMemRef2DF32` 结构体指针传给 `_mlir_ciface_<symbol>`：

```c
void _mlir_ciface_aether_ukernel_gemm_f32(const AetherMemRef2DF32 *A,
                                          const AetherMemRef2DF32 *B,
                                          const AetherMemRef2DF32 *C) {
  const float *a_ptr = A->aligned + A->offset;
  const float *b_ptr = B->aligned + B->offset;
  float *c_ptr = C->aligned + C->offset;
  int64_t M = A->sizes[0], K = A->sizes[1], N = B->sizes[1];
  int64_t lda = A->strides[0], ldb = B->strides[0], ldc = C->strides[0];
#if defined(__riscv_vector)
  aether_rvv_gemm_f32_mr4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#else
  aether_rv64gc_gemm_f32_mr4x4_strided_acc(a_ptr, lda, b_ptr, ldb, c_ptr, ldc, M, N, K);
#endif
}
```

**注意事项**：
- **必须加上 `offset`**：`memref.subview` 切出来的块，其 `aligned` 仍指向父缓冲区起始地址，真实块起始地址是 `aligned + offset`。
- **双架构零切换**：同一份 C 源码在 `-march=rv64gcv` 下编译出 RVV 1.0 `vfmacc.vf` 微核，在 `-march=rv64gc` 下自动编译为 16 寄存器 `Mr=4 × Nr=4` 标量微核。

### 4.3 端到端编译管线集成（[`midend-riscv/compile_bc_to_riscv.py`](../../midend-riscv/compile_bc_to_riscv.py)）

新增 `outline_ukernel: bool = False`（CLI `--outline-ukernel`）：
1. 在静态内存规划之后自动插入 `--aether-outline-rvv-microkernel`；
2. 统计并向 `.runtime_abi.json` 写入 `outlined_ukernel_calls`；
3. 自动将 `midend-riscv/runtime/rvv_microkernel.c` 加入交叉编译与静态链接；
4. 开启 `outline_ukernel=True` 时，改为反汇编最终链接后的 `model.elf`（而非仅 `model.o`），如实审计链接进来的手写 RVV 1.0 微核指令数。

---

## 5. 实战踩坑记录：RVV 1.0 单二进制 VLA 移植与 `-riscv-v-vector-bits-min` 陷阱

在编写跨 `VLEN=128 / 256 / 512` 单二进制 VLA 回归测试时，我们实际捕获了一个极有教学价值的 LLVM RISC-V 后端陷阱：

- **现象**：若用 `-mllvm -riscv-v-vector-bits-min=256`（对应 `vlen_bits=256`）编译整个模型，手写微核因为用 `vsetvli` 编写而对任意 VLEN 安全，但 **LLVM 自动向量化的逐元素算子（`RMSNorm` / `SiLU`）会假定硬件至少拥有 256-bit 向量寄存器**；一旦把这份 ELF 放到 `-cpu rv64,v=true,vlen=128` 机器上运行，非 GEMM 算子的计算结果就会出现静默截断错误！
- **根因**：`-riscv-v-vector-bits-min=N` 是向 LLVM 编译器作出的**硬件下界承诺**（相当于 `zvlNb`），不是运行期查询。
- **商业级正确实践**：
  - 若需要**一份二进制通吃所有 RVV 1.0 芯片（VLEN=128 / 256 / 512 / 1024）**，应以 RVV 1.0 规范标准下界 `vlen_bits=128`（`zvl128b`）编译：LLVM 逐元素循环以 128-bit 为安全下界，而我们的手写 `aether_rvv_gemm_f32_mr4_strided_acc` 通过运行期 `vsetvli` 动态撑满 `VLEN=256` 乃至 `VLEN=512` 的全部向量车道！
  - 若面向已知固定宽度的特定芯片（如确定是 `VLEN=256` 服务器核），再设置 `vlen_bits=256` 获取更激进的 LLVM 逐元素展开。

---

## 6. QEMU 8.2.2 LIVE RVV 1.0 全量实测数据

一键复现脚本：[`midend-riscv/benchmark_live_rvv_ukernel.py`](../../midend-riscv/benchmark_live_rvv_ukernel.py)

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=python:build/bindings:/home/kaikai/learn/models/.pydeps \
  /home/kaikai/work/venv-ta/bin/python -B midend-riscv/benchmark_live_rvv_ukernel.py
```

### 6.1 实验一：SwiGLU MLP（`32×256 → 512 → 256`，`.bss = 224.0 KB`，`0 malloc`）四路对比

| 后端配置 | 运行环境 | 耗时 (ms) | 相对加速 | 外提 UKernel 次数 | ELF 含 RVV 指令数 | CosSim | MaxDiff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rv64gc_scalar`（默认 MKN） | QEMU 8.2.2 RV64GC | `64.5` | `1.00x` | `0` | `0` | `1.000000` | `1.43e-05` |
| `rv64gc_ukernel`（`--outline-ukernel`） | QEMU 8.2.2 RV64GC | **`52.8`** | **`1.22x` vs Scalar** | **`3`** | `0` | `1.000000` | `1.43e-05` |
| `rv64gcv_autovec`（LLVM 自动向量化） | QEMU 8.2.2 `VLEN=256` | `77.2` | `1.00x` (RVV 基线) | `0` | `13` | `1.000000` | `1.43e-05` |
| `rv64gcv_ukernel`（手写 RVV 1.0 微核） | QEMU 8.2.2 `VLEN=256` | **`68.9`** | **`1.12x` vs Auto-Vec** | **`3`** | **`93`** | `1.000000` | `1.43e-05` |

**单二进制 VLA 跨硬件宽度实测**（同一份 `zvl128b` `rv64gcv_ukernel` ELF，零重编译）：
- `-cpu rv64,v=true,vlen=128`：`CosSim = 1.000000`，`MaxDiff = 1.43e-05`
- `-cpu rv64,v=true,vlen=256`：`CosSim = 1.000000`，`MaxDiff = 1.43e-05`
- `-cpu rv64,v=true,vlen=512`：`CosSim = 1.000000`，`MaxDiff = 1.43e-05`

### 6.2 实验二：手写 RVV 1.0 FP8 E4M3 块反量化微核真指令实跑

在 QEMU 8.2.2 `-cpu rv64,v=true,vlen=256` 上真机运行 `aether_rvv_fp8_e4m3_gemv_block128`（覆盖全部正常数与次正规数 FP8 E4M3 编码，输出幅值 `~150`）：
- **数值对齐**：`CosSim = 1.000000`，`MaxDiff = 1.83e-04`（相对误差 `~1.2e-6`，与 FP32 精度一致）。

### 6.3 实验三：真实 60 MB `Qwen3-0.6B` Layer-0 四路 LIVE RVV 1.0 实跑

真实 `Qwen3-0.6B` 首层完整 Transformer Block（RMSNorm + Q/K/V/O + QK-Norm + NeoX RoPE + GQA + SwiGLU，共 7 个 GEMM，`0 malloc`）：

| 后端配置 | 运行环境 | 耗时 (ms) | 相对加速 | 外提 UKernel 次数 | ELF 含 RVV 指令数 | CosSim | MaxDiff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RV64GC Scalar (MKN)` | QEMU 8.2.2 RV64GC | `724.8` | `1.00x` | `0` | `0` | `1.000000` | `2.32e-06` |
| `RV64GC Outlined UKernel` | QEMU 8.2.2 RV64GC | **`605.6`** | **`1.20x` vs Scalar** | **`7`** | `0` | `1.000000` | `2.38e-06` |
| `RV64GCV Auto-Vec` | QEMU 8.2.2 `VLEN=256` | `785.8` | `1.00x` (RVV 基线) | `0` | `175` | `1.000000` | `2.32e-06` |
| `RV64GCV Outlined UKernel` | QEMU 8.2.2 `VLEN=256` | **`727.5`** | **`1.08x` vs Auto-Vec** | **`7`** | **`255`** | `1.000000` | `2.38e-06` |

### 6.4 为什么在 QEMU 仿真器里 `RV64GCV` 比 `RV64GC` 略慢，但在真硅上会反超数倍？

这是一个必须向芯片与编译器团队解释清楚的仿真器特性：
- **在 QEMU 8.2 TCG 动态二进制翻译器中**：标量浮点指令（`fmadd.s`）可以直接 JIT 成宿主机 x86-64 的单条 AVX/SSE 标量指令；而 RVV 1.0 向量指令（`vfmacc.vf`）目前大量通过 C 语言 software helper 循环逐元素模拟，存在较高的函数调用与边界检查开销。
- **即便在 QEMU software helper 严重不利的条件下**：我们的手写 RVV 1.0 UKernel 凭借 `4× vfmacc.vf` 复用 `1× vle32.v` 与消除标量循环控制开销，依然比 LLVM 自动向量化快 **`1.08x–1.12x`**（`Qwen3-0.6B` `727.5 ms` vs `785.8 ms`；SwiGLU `68.9 ms` vs `77.2 ms`）；同时在无向量的 RV64GC 上，外提 `Mr=4 × Nr=4` 标量微核直接带来 **`1.20x–1.22x`** 稳定加速！
- **在真实 RVV 1.0 芯片（如 `VLEN=256` 双发射 `LMUL=2` = 每周期 16 个 FP32 FMA）上**：软件 helper 开销归零，手写 `Mr=4 × Nr=2*VL` 微核将释放出相对标量多倍的真实算力红利。

---

## 7. 自动化测试与四大质量门禁全绿记录

本章新增 2 项自动化测试：
1. **MLIR Lit 测试（CTest #39）**：[`tests/mlir/conversion/aether_outline_rvv_microkernel.mlir`](../../tests/mlir/conversion/aether_outline_rvv_microkernel.mlir) — 覆盖连续 `linalg.matmul`、L1 `memref.subview` 步长切片、`(M, K, N)` 收缩 `linalg.generic` 与非连续转置安全跳过；
2. **Pytest LIVE RVV 1.0 集成测试**：[`tests/python/test_riscv64_rvv_backend.py`](../../tests/python/test_riscv64_rvv_backend.py) 中的 `test_riscv64_live_rvv10_outlined_ukernel_and_vla_qemu` — 实跑 SwiGLU 四路 + VLA `VLEN=128/256/512` + FP8 RVV 1.0 微核 + 真实 60 MB `Qwen3-0.6B` Layer-0。

四大质量门禁实测结果：
- **Release `CTest`**：`39 / 39 PASSED (100%)`（`0.50s`）
- **轻量 `.venv` 全量 `Pytest`**：`67 passed, 24 skipped`（`23.68s`）
- **`venv-ta` 真实权重 LIVE RVV 1.0 `Pytest`**：`test_riscv64_live_rvv10_outlined_ukernel_and_vla_qemu` **PASSED**（`10.18s`）
- **独立目录 Clang-19 `ASan + UBSan` `CTest`**：`39 / 39 PASSED (100%)`（`0.91s`）
