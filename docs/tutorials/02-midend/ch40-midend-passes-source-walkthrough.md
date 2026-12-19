# Ch40 — 中端源码分函数精讲：从 `Aether` Dialect 到静态规划 `.mid.mlir`

> 本章对应目录：`src/midend/`（独立 C++ Pass 库 `libAetherMidend.a` + Python 驱动 `src/midend/run_midend.py` + `src/midend/profiles/`）。
> 架构铁律：中端**零依赖任何后端**（关闭全部 `AETHER_ENABLE_BACKEND_*=OFF` 仍可独立通过 `39/39` CTest）。

---

## 1. 中端总览：Contract #1 → Contract #2 的 6 步流水线

```text
.aetherbc (Contract #1: aether.*)
  ├─ 1. --aether-to-linalg                (src/midend/lib/Conversion/)
  ├─ 2. --aether-fuse-dequant-matmul      (FP8/INT4 反量化与矩阵乘融合)
  ├─ 3. --aether-linalg-fuse              (通用逐元素 linalg.generic 融合)
  ├─ 4. --aether-schedule-min-peak        (最小峰值内存拓扑重排)
  ├─ 5. --one-shot-bufferize              (Tensor -> MemRef 原地缓冲化)
  └─ 6. --aether-static-memory-plan       (双层 SRAM/DDR 静态 Workspace 规划)
      ▼
.mid.mlir + .midend_manifest.json (Contract #2: aether.midend.v1)
```

---

## 2. 算子降级：`AetherToLinalgMatmulQuant.cpp` 分函数导读

核心文件：`src/midend/lib/Conversion/AetherToLinalgMatmulQuant.cpp`

### 2.1 `LowerGroupedMatmulOp::matchAndRewrite`（稀疏 3D MoE 降级）

```cpp
auto loop = rewriter.create<scf::ForOp>(
    loc, c0, numExperts, c1, ValueRange{filled},
    [&](OpBuilder &lb, Location lloc, Value e, ValueRange iterArgs) {
      Value sInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{e});
      Value tInt = lb.create<tensor::ExtractOp>(lloc, offsets, ValueRange{ePlus1});
      Value len = lb.create<arith::SubIOp>(lloc, tIdx, sIdx);
      Value hasToks = lb.create<arith::CmpIOp>(lloc, arith::CmpIPredicate::sgt, len, c0);
      // hasToks == false 时直接跳过空专家；true 时原地 extract_slice -> linalg.matmul -> insert_slice
      ...
    });
loop->setAttr("aether.semantic_op", rewriter.getStringAttr("grouped_matmul"));
```

- **设计要点 1（零循环内堆分配）**：在 `scf.if` 内对 `acc` 做原地 `tensor.extract_slice` 作为 `linalg.matmul` 的 `outs`，经 `one-shot-bufferize` 后自动变成 `memref.subview` 原地写回，循环体内部不会生成任何 `memref.alloc`。
- **设计要点 2（语义锚点透传）**：`aether.semantic_op = "grouped_matmul"` 在 bufferize 后仍然保留在 `scf.for` 上，让下游 CUDA/NPU 后端能无损识别稀疏 3D MoE 语义（同时不破坏 CPU/RISC-V 的标准 `scf.for + linalg.matmul` 通用执行路径）。

---

## 3. 硬件无关静态内存规划：`AetherStaticMemoryPlan.cpp`

核心文件：`src/midend/lib/Transforms/AetherStaticMemoryPlan.cpp`

### 3.1 核心函数拆解（重构后全函数 `CC <= 28`）
1. `collectLiveIntervals(...)`：遍历函数内每个 `memref.alloc`，记录其 `(birth, death)` 生命周期区间；若形状含动态维 `?`，读取函数属性 `aether.sym_upper_bounds`（由前端 L0 `ops.assume(T, "le", 64)` 注入）求得静态安全上界字节数。
2. `assignDualTierOffsets(...)`：按对齐（默认 64B）贪心着色，优先分配到高速片上 `sram_workspace`；超出 `TargetProfile.fastMem.capacityBytes` 的缓冲自动溢出到 `ddr_workspace`。
3. `rewriteAllocsToViews(...)`：将所有中间 `memref.alloc` 改写为对统一工作区参数 `%ws: memref<Nxi8>` 的 `memref.view %ws[%offset][%dyn_dims]`，实现运行期 **零 `malloc`/`free`**。

### 3.2 工程陷阱：跨层 Buffer 复用对后端融合的影响
- 因为 28 层 Transformer 的各层激活会复用同一段 `memref.view` 槽位，下游后端做算子融合时**绝对不能**用“检查 `buf.hasOneUse()`”判断中间结果是否死亡——必须在基本块程序序上检查**下一个使用点是否为全覆写输出**（见 Ch41 `bufferDeadAfter`）。

---

## 4. 验证中端完全独立性

```bash
cmake -G Ninja -S . -B /tmp/aether-midend-only \
  -DAETHER_ENABLE_BACKEND_RISCV=OFF \
  -DAETHER_ENABLE_BACKEND_NPU=OFF \
  -DAETHER_ENABLE_BACKEND_CUDA=OFF
cmake --build /tmp/aether-midend-only -j"$(nproc)"
ctest --test-dir /tmp/aether-midend-only --output-on-failure
# 预期：39/39 (100%) 通过
```
