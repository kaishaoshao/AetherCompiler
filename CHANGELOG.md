# Changelog

All notable changes to the **Aether AI Graph Compiler (TinyGC-RISCV)** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.31.0] - 2026-12-10

### Added
- **Model Onboarding & ISA Playbook (`docs/MODEL_ONBOARDING_AND_ISA_GUIDE.md`), Multi-Core ISA V1.1 Parallelism Upgrades & Full `whisper-tiny` Encoder-Decoder Support (7/7 Real Models Verified!)**:
  - **Engineering Guide (`docs/MODEL_ONBOARDING_AND_ISA_GUIDE.md`)**: Documented all 6 real-world model onboarding failure classes, the Aether-NPU ISA V1.1 operator coverage matrix, 4-layer Modular MAX/MLIR-style decoupling architecture, and 5-step bring-up checklist across all 7 real HuggingFace models.
  - **Multi-Core ISA V1.1 Parallelism (`compiler/backend/npu_isa.py`, `runtime/npu_simulator.py`, `compiler/backend/npu_multicore_codegen.py`)**:
    - Added `k_start`/`k_end` active-expert slicing to `MAT_MOE_SWIGLU` + multi-core Decode Expert Parallelism across all cores (`granite-3.1-1b-a400m-instruct` 4-Core W4A8 Decode jumped **`827.3 -> 1,515.6 tok/s`**, **`1.83×`** speedup!).
    - Promoted `layernorm` to row-parallel and `gelu`/`fused_gelu_mul`/`scale`/`scaled_add` to element-parallel across all cores (`vit-tiny-patch16-224` 4-Core BF16 dropped **`0.468 -> 0.315 ms`**, **`3,174 img/s`**!).
    - Completed `NpuInstruction.disassemble()` formatting for all ISA V1.1 opcodes (`VEC_LAYERNORM`, `VEC_GELU`, `VEC_SCALE`, `MAT_MOE_SWIGLU`).
  - **Whisper Audio Encoder-Decoder Cloud NPU Runtime (`runtime/npu_whisper_runtime.py`)**:
    - Compiles standard unfused Whisper Encoder (`Conv1d` via `im2col`, 4x bidirectional `LayerNorm` + MHA + `GELU` + cached Cross-Attention `K_enc/V_enc`) & Autoregressive Cross-Attention Decoder (`Sq != Skv`) through `NpuMidendPipeline` -> 1-core & 4-core Cloud NPU microcode.
    - Verified live on real **`whisper-tiny`** (`146.4 MB`): 1-core vs 4-core FP32 **`0.00e+00`** max logit diff, 4-Core BF16 Encoder **`0.083 ms`** / Decoder **`0.985 ms`**!

---

## [0.30.0] - 2026-12-10

### Added
- **Pre-Quantized Checkpoint Loaders (AWQ INT4 GEMM & FP8 E4M3 Block-Scaled) + Vision Transformer (`ViTForImageClassification`) Cloud NPU Bring-Up (`compiler/backend/npu_weight_packer.py`, `runtime/npu_vit_runtime.py`, `tests/test_cloud_npu_awq_fp8_vit.py`)**:
  - **C99 AWQ INT4 GEMM Unpacker (`npu_pack_awq_tensor`)**: Auto-detects HuggingFace AutoAWQ checkpoints (`qweight` `I32`, `qzeros` `I32`, `scales` `F16`, `group_size=128`, canonical bit-order `[0,2,4,6,1,3,5,7]`), unpacks in C99, and packs directly into any target NPU precision. Verified live on real **`Qwen2.5-0.5B-Instruct-AWQ`** (4-Core W4A8: compile `5.60s`, `weights.bin = 473.1 MB`, `TTFT = 2.297 ms`, Decode **`667.8 tok/s`**, fluent Chinese generation).
  - **C99 FP8 E4M3 Block-Scaled Dequantizer (`npu_pack_fp8_block_tensor`)**: Auto-detects `F8_E4M3` weights with companion `[128, 128]` `weight_scale_inv` tensors (Qwen3-FP8 / DeepSeek-V3 style) and packs directly into any target NPU precision. Verified live on real **`Qwen3-0.6B-FP8`** (4-Core W8A8: compile `11.44s`, `weights.bin = 769.4 MB`, `TTFT = 3.011 ms`, Decode **`535.9 tok/s`**, fluent Chinese generation).
  - **Vision Transformer Cloud NPU Runtime (`runtime/npu_vit_runtime.py`)**: Compiles standard unfused `ViTForImageClassification` graphs (`LayerNorm`, `GELU`, bidirectional `attention(causal=False)`) via the exact same model-agnostic `NpuMidendPipeline` + `CloudNpuCodegen` / `MultiCoreNpuCodegen`. Verified live on real **`vit-tiny-patch16-224`** (`21.9 MB`, 12 layers, 72 auto-fused `MatMul+Bias`, **18.1×** liveness HBM compression, `FP32` 1c==4c **`0.00e+00`** diff, `BF16` 4-Core **`0.468 ms` / `2,137 img/s`**).

---

## [0.29.0] - 2026-12-09

### Added
- **Aether-NPU ISA V1.1 + real `granite-3.1-1b-a400m-instruct` (Sparse MoE) bring-up** (`compiler/backend/npu_isa.py`, `runtime/npu_simulator.py`, `compiler/backend/npu_codegen.py`, `compiler/backend/npu_multicore_codegen.py`, `compiler/frontend/model_frontend.py`, `compiler/midend/npu_graph_passes.py`, `compiler/backend/npu_weight_packer.py`, `runtime/bpe_tokenizer.py`, `tests/test_cloud_npu_isa_v11_granite_moe.py`):
  - New opcodes: `VEC_LAYERNORM`, `VEC_GELU` (optionally fused GeGLU), `VEC_SCALE` (optionally fused residual + alpha*x), `MAT_MOE_SWIGLU` (router -> top-K softmax -> active-expert SwiGLU FFN, W8/W4 group-quantized experts, only active experts counted for HBM traffic), plus custom attention scale on `VEC_PAGED_ATTN`.
  - Frontend: `ModelArchSpec` now reads `num_local_experts`, `num_experts_per_tok`, and the MuP multipliers (`embedding_multiplier`, `residual_multiplier`, `attention_multiplier`, `logits_scaling`); 3D expert weights are packed/quantized; quantization lowering handles `moe_swiglu`; Granite chat template supported.
  - Verified on real Granite-3.1-1B-A400M (W4A8, 4-core): `weights.bin = 862.6 MB`, TTFT `3.86 ms`, Decode `827.3 tok/s`, coherent English answer.
  - Known gaps: `scaled_add` (MuP residual) is not yet fused with the following RMSNorm; Whisper-tiny (encoder-decoder, conv, cross-attention) is not supported yet.

---

## [0.28.0] - 2026-12-09

### Added
- **Model-Agnostic Medium/Long-Term Cloud NPU Compiler Stack — Standard-Primitive Frontend, Binary `.onnx` LLM Interop, Automatic Mid-End Fusion & Liveness HBM Allocator (`compiler/frontend/model_frontend.py`, `compiler/midend/npu_graph_passes.py`, `compiler/frontend/onnx_importer.py`, `compiler/rewriter.py`, `compiler/backend/npu_weight_packer.py`, `runtime/npu_llm_runtime.py`, `tests/test_cloud_npu_model_agnostic_pipeline.py`)**:
  - **Modular MAX / MLIR-Style 4-Layer Decoupling**:
    - **Layer 1 (Model-Agnostic Frontends)**:
      - Added `ModelArchSpec` + `build_standard_llm_graph` (`compiler/frontend/model_frontend.py`) auto-inferring architecture axes (`explicit head_dim`, `q_dim`, `attention_bias`, `qk_norm`, `silu`/`gelu`, `tie_word_embeddings`, multi-EOS) across **Qwen2/2.5, Qwen3, Llama-2/3, Mistral, Gemma-2/3** and emitting **100% UNFUSED standard primitive ops** (`embedding`, `rmsnorm`, `matmul`, `add`, `silu`/`gelu`, `mul`, `rope`, `paged_kv_append`, `attention`, `paged_attention`) with zero fused ops, zero quant ops, and zero HBM offsets.
      - Extended zero-dependency binary `.onnx` Protobuf importer & exporter (`compiler/frontend/onnx_importer.py`) with full LLM primitive op round-trip (`RMSNormalization` with optional per-head `head_dim`, `RotaryEmbedding`, `GroupQueryAttention`, `PagedKVAppend`, `PagedAttention`, `Embedding`, `MatMul(transpose_b)`).
    - **Layer 2 (Model-Agnostic Mid-End Passes — `compiler/midend/npu_graph_passes.py`)**:
      - Fixed `RewriteDriver.run()` (`compiler/rewriter.py`) to scan all nodes per fixed-point pass (lifting the old 16-rewrite cap on deep 28-80 layer LLMs) while preserving `region`, `transpose_b`, and pinned `allocated_offset` metadata and guarding `FusedAddRMSNormRewritePattern` against per-head `Q/K-Norm`.
      - Added `NpuFusionPass` (auto-discovers `SwiGLU`, `GeGLU`, `MatMul+Bias`, **both intra- AND inter-layer `Add+RMSNorm`**, and `RoPE+PagedKVAppend` guarded by SSA `len(users) == 1`).
      - Added `NpuQuantizationLoweringPass` (uniformly lowers `matmul` / `fused_matmul_add` with quantized `HbmWeightManifest` weights to `quant_matmul` with bias epilogue).
      - Added `NpuHbmMemoryPlannerPass` (graph-agnostic exact topological liveness `[first_def, last_use]` interval-coloring HBM scratchpad allocator with best-fit coalesced reuse — **8.5×–12.5×** HBM scratchpad compression with zero hardcoded slot heuristics).
      - Added one-call `compile_graph_to_cloud_npu()` entry point lowering ANY graph (Standard Frontend / `.onnx` / FX) to 1-core `CloudNpuCodegen` or N-core `MultiCoreNpuCodegen`.
    - **Layer 3/4 Integration (`runtime/npu_llm_runtime.py`, `compiler/backend/npu_weight_packer.py`)**:
      - Refactored `CloudNpuLLMRuntime` (removing >200 lines of hardcoded model-specific fused graph code) and `pack_llm_weights_to_hbm_bin` onto the unified `ModelArchSpec` + `NpuMidendPipeline` stack, persisting `midend_stats` in `manifest.json`.
  - **Verified End-to-End (`tests/test_cloud_npu_model_agnostic_pipeline.py`, 3/3 passed in 1.27s + live real-weight verification)**:
    - **Real Binary `.onnx` (`199,915 B`) Qwen3-style Decoder Block -> Cloud NPU**: Auto-fused all 4 patterns, compiled to 1-core & 4-core binary microcode, matched 1c==4c bit-exact & FP64 Golden (`err = 1.50e-6`).
    - **Multi-Family End-to-End (Qwen2.5, Qwen3, Llama-3 untied `lm_head`)**: 1-core == 4-core bit-exact tokens with zero backend changes.
    - **Live Real `Qwen3-0.6B` (4-Core W4A8) via New Pipeline**: `weights.bin` dropped **`856.1 MB -> 559.4 MB`** (-34.7% via tied `lm_head` dedup), `CORE_BARRIER`s dropped **`507 -> 479`** (-28 barriers via automatic inter-layer `Add+RMSNorm` fusion!), `TTFT = 2.897 ms` (`81.4%` MAC util), Decode **`566.7 tok/s`**; Live Real `Qwen2.5-0.5B-Instruct` (4-Core W4A8): `TTFT = 2.297 ms` (`84.5%` MAC util, `95.6%` LoadBal), Decode **`667.8 tok/s`**.

---

## [0.27.0] - 2026-12-09

### Added
- **Real HuggingFace `Qwen/Qwen3-0.6B` End-to-End Compiler, Runtime & Multi-Core Cloud NPU Bring-Up (`compiler/backend/npu_weight_packer.py`, `compiler/backend/npu_codegen.py`, `compiler/backend/npu_multicore_codegen.py`, `runtime/npu_llm_runtime.py`, `runtime/bpe_tokenizer.py`, `scripts/run_real_qwen2_5_0_5b_npu.py`, `tests/test_cloud_npu_multicore_and_pcie_m4.py`)**:
  - **Decoupled Explicit `head_dim` & `q_dim`**: Added first-class `head_dim = config.get("head_dim", hidden // num_heads)` across HBM layout planning, weight packing, RoPE table generation, and graph lowering (`Qwen3-0.6B`: `hidden_size=1024`, `num_heads=16`, `head_dim=128` -> `q_dim=2048`, `o_proj=[2048, 1024]`).
  - **Zero-ISA-Change Per-Head `Q-Norm` & `K-Norm`**: Generalized `rmsnorm` lowering in both `CloudNpuCodegen` (single-core SRAM-resident) and `MultiCoreNpuCodegen` (head-parallel across cores) with optional `head_dim` reshaping (`M_eff = S * H, D_eff = head_dim`), emitting native `VEC_RMSNORM` before RoPE and `fused_rope_paged_kv_append` (verified vs FP64 golden `err = 2.66e-7` and 1-core vs 4-core bit-exactness).
  - **Optional `attention_bias` & Tied `lm_head` Deduplication**: Skips Q/K/V bias packing & vector add ops when `attention_bias=False` and deduplicates bit-identical `lm_head.weight` copies when `tie_word_embeddings=True` (reclaiming `311 MB` HBM on `Qwen3-0.6B`).
  - **Atomic Non-Special `added_tokens` & Qwen3 Thinking Template**: Fixed `ByteLevelBPETokenizer` to match all `added_tokens` (including `special=False` tags such as `<think>`=`151667` / `</think>`=`151668`) atomically before BPE splitting, added `enable_thinking` support in `format_chat_prompt()`, and added `QWEN3_0_6B_CONFIG` + `config["eos_token_id"]` handling.
  - **Verified Live on Real `Qwen/Qwen3-0.6B` (28 Layers, `1.50 GB` `model.safetensors`)**:
    - **BF16 (1-Core)**: `TTFT = 12.61 ms`, `TPOT = 10.97 ms` (**`91.2 tok/s`**)
    - **W8A8 (1-Core)**: `TTFT = 9.79 ms`, `TPOT = 6.91 ms` (**`144.8 tok/s`**, `1.59×`)
    - **W4A8 (1-Core)**: `TTFT = 9.41 ms`, `TPOT = 6.53 ms` (**`153.1 tok/s`**, `1.68×`)
    - **W4A8 (4-Core)**: `TTFT = 2.91 ms`, `TPOT = 1.77 ms` (**`566.2 tok/s`**, **`3.70×`** — `92.5%` efficiency)
    - **W4A8 (8-Core)**: `TTFT = 1.92 ms`, `TPOT = 0.96 ms` (**`1,037.3 tok/s`**, **`6.77×`** under 1.0 TB/s shared HBM, character-for-character identical to 4-core).
  - Added automated Qwen3 unit test `test_5_qwen3_architecture_qk_norm_explicit_head_dim_and_multicore` covering per-head RMSNorm FP64 accuracy, decoupled `head_dim`, `attention_bias=False`, 1c/4c parity across `fp32/bf16/w4a8`, and atomic `<think>`/`</think>` tokenization.

---

## [0.26.0] - 2026-12-08

### Added
- **Real HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` Live Bring-Up & Multi-Precision / Multi-Core Runner (`scripts/run_real_qwen2_5_0_5b_npu.py`, `runtime/npu_llm_runtime.py`)**:
  - Added multi-EOS stop token handling (`<|im_end|>`, `<|endoftext|>`, `</s>`) in `CloudNpuLLMRuntime.generate()` for authentic Qwen2.5-Instruct ChatML turn termination.
  - Added `scripts/run_real_qwen2_5_0_5b_npu.py` supporting single-prompt inference, `--compare` multi-precision/multi-core benchmarking, cached `.aether_npu` package reuse, Chrome Trace export, and `--interactive` live chat on the Cloud NPU simulator.
  - Verified end-to-end on real downloaded `Qwen/Qwen2.5-0.5B-Instruct` (`943 MB` `model.safetensors`, `151,665` BPE vocab, `151,387` merges) generating coherent Chinese & English responses directly from assembled Aether-NPU V1 binary microcode:
    - **BF16 (1-Core)**: `weights.bin = 942.3 MB`, `TTFT = 10.00 ms`, `TPOT = 8.85 ms` (**`113.1 tok/s`**)
    - **W8A8 (1-Core)**: `weights.bin = 643.7 MB`, `TTFT = 8.01 ms`, `TPOT = 5.64 ms` (**`177.3 tok/s`**, `1.57×` vs BF16, near-lossless quality)
    - **W4A8 (1-Core)**: `weights.bin = 473.1 MB`, `TTFT = 7.65 ms`, `TPOT = 5.39 ms` (**`185.5 tok/s`**)
    - **W4A8 (4-Core)**: `weights.bin = 473.1 MB`, `TTFT = 2.31 ms`, `TPOT = 1.50 ms` (**`667.9 tok/s`**, **`3.60×`** multi-core)
    - **W4A8 (8-Core)**: `weights.bin = 473.1 MB`, `TTFT = 1.47 ms`, `TPOT = 0.83 ms` (**`1,206.2 tok/s`**, **`6.50×`** multi-core, character-for-character identical to 4-core).

---

## [0.25.0] - 2026-12-08

### Added
- **Cloud NPU/DSA M4 — Single-Chip Multi-Core (`CORE_BARRIER`) SPMD Compiler & Multi-Card PCIe Tensor Parallel (`DMA_P2P_SEND/RECV` + Chunked Overlap) (`runtime/npu_simulator.py`, `runtime/npu_multicore_sim.py`, `compiler/backend/npu_multicore_codegen.py`, `runtime/npu_llm_runtime.py`, `tests/test_cloud_npu_multicore_and_pcie_m4.py`)**:
  - Refactored C99 `npu_simulator.py` around a resumable per-core `NpuCoreState` + `npu_sim_step_core()` and added native C99 lockstep multi-core execution `npu_sim_execute_multicore()` with strictly isolated per-core `32MB` SRAMs, hardware `CORE_BARRIER` synchronization (`8-cycle` on-chip NoC barrier), and realistic shared chip-HBM (`1.0 TB/s`) bandwidth contention modeling.
  - Built `MultiCoreNpuSimulator` (with unified multi-core Chrome Trace export: `Core0_DMA/Matrix64x64/VectorLLM` .. `CoreN_*`) and `MultiCardPcieNpuSimulator` (`runtime/npu_multicore_sim.py`) executing real cross-card isolated-HBM byte transfers for `DMA_P2P_SEND` / `DMA_P2P_RECV` over PCIe Gen4 (`32 GB/s`) / Gen5 (`64 GB/s`) with true async Matrix-vs-PCIe overlap.
  - Built `MultiCoreNpuCodegen` & `compile_2card_pcie_tp_swiglu_ffn()` (`compiler/backend/npu_multicore_codegen.py`): output-channel (`N`-dim) parallel GEMM with quantized group alignment & per-core Ping-Pong double buffering, head-parallel Prefill GQA Attention, row-parallel Prefill RMSNorm, element-parallel SwiGLU/Add, and wired multi-core `.aether_npu` packaging/reload (`decode_c*.bin` / `prefill_b*_c*.bin`) directly into `CloudNpuLLMRuntime`.
  - Verified (`tests/test_cloud_npu_multicore_and_pcie_m4.py`, 4/4 passed in 19.46s):
    - **Full 24-Layer, 494M-Parameter `Qwen2.5-0.5B` (`W4A8`) Live Multi-Core Scaling (100% identical tokens across 1/4/8 cores)**:
      - **1-Core**: Prefill `TTFT = 5.694 ms`, Decode `TPOT = 5.376 ms` (**`186.0 tok/s`**, `1.00×`)
      - **4-Core**: Prefill `TTFT = 1.587 ms` (`3.59×`), Decode `TPOT = 1.485 ms` (**`673.5 tok/s`**, **`3.62×`** — `90.5%` parallel efficiency!)
      - **8-Core**: Prefill `TTFT = 0.883 ms` (`6.45×`), Decode `TPOT = 0.817 ms` (**`1,224.3 tok/s`**, **`6.58×`** under realistic `1.0 TB/s` shared HBM!)
    - **2-Card PCIe Tensor-Parallel Qwen2.5-0.5B SwiGLU FFN (`M=256, D=896, Inter=4864, BF16`)**: bit-exact identical Card-0/Card-1 outputs matching FP64 Golden (`< 1e-5` in FP32); Chunked Compute-Comm Overlap hides **`17,280` PCIe cycles** on PCIe Gen4 (`32 GB/s`, `505,896 -> 488,616 cyc`) and **`11,904` cycles** on PCIe Gen5 (`64 GB/s`).

---

## [0.24.0] - 2026-12-08

### Added
- **Cloud NPU/DSA M3 — Zero-Copy Streaming `.safetensors` Offline Weight Quantizer, Byte-Level BPE Tokenizer, `.aether_npu` Executable Package, & Full 24-Layer `Qwen2.5-0.5B` Live Simulation (`runtime/bpe_tokenizer.py`, `compiler/backend/npu_weight_packer.py`, `runtime/npu_llm_runtime.py`, `runtime/npu_simulator.py`, `compiler/backend/npu_codegen.py`, `tests/test_cloud_npu_qwen2_5_0_5b_m3.py`)**:
  - Built zero-dependency HuggingFace `ByteLevelBPETokenizer` (`runtime/bpe_tokenizer.py`) supporting canonical GPT-2/Qwen2 256-byte Unicode mapping (lossless UTF-8 roundtrip for English, Chinese CJK, code, punctuation), legacy string and list-format BPE merges, special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), and Qwen2.5 ChatML formatting.
  - Built C99-accelerated zero-copy streaming `.safetensors` offline quantizer (`compiler/backend/npu_weight_packer.py`) reading single/sharded HuggingFace checkpoints one tensor at a time (zero Python float lists!), transposing PyTorch `[out, in]` weights, packing `FP32 / BF16 / FP16 / FP8 / INT8 / INT4` + per-group FP32 scales into 64B-aligned `weights.bin`, and supporting zero-copy `tie_word_embeddings=True` via `transpose_b=True` (`FLAG_MAT_TRANSPOSE_B` wired into `CloudNpuCodegen`).
  - Upgraded C99 `AetherNpuSimulator` (`runtime/npu_simulator.py`) with deterministic OpenMP multi-threaded `MAT_GEMM` fast-paths (preserving bit-exact single-core `64×64` cycle accounting) and zero-copy `load_hbm_from_file()`.
  - Built standalone `.aether_npu` executable packager & serving runtime (`runtime/npu_llm_runtime.py`, `CloudNpuLLMRuntime`): compiles Prefill buckets (`prefill_b{S}.bin`) + Decode (`decode.bin`) sharing ONE unified HBM layout (Weights + In-Place Paged KV-Cache + I/O, zero KV copy between Prefill & Decode), Top-K / Top-P / Temperature / Repetition-Penalty sampling, per-layer Roofline analytics, and Chrome Trace export.
  - Verified (`tests/test_cloud_npu_qwen2_5_0_5b_m3.py`, 4/4 passed in 6.19s):
    - Real HF `.safetensors` 2-layer Qwen2 (`tie_word_embeddings=True`) `.aether_npu` reload matches FP64 Golden Oracle across 5 autoregressive tokens (100% identical).
    - **Full 24-Layer, 494M-Parameter `Qwen2.5-0.5B` (`hidden=896, inter=4864, 14Q/2KV, Hd=64, vocab=151,936`, `W4A8`) Live End-to-End Execution**:
      - Compiled & packed in **`2.95s`** (`weights.bin = 473.1 MB`, `prefill_b8.bin = 549.5 KB`, `decode.bin = 416.8 KB`, `PeakSRAM = 3.51 / 32 MB`, `169` DoubleBuf GEMMs, `434` SRAM hits).
      - Live C99 simulation on `1-core 64×64 MAC @ 1.0 GHz, 256 GB/s DMA`: Prefill `S=8` **`TTFT = 5.694 ms`** (`1.29×` overlap, `998 ms` host sim), Decode `S=1` **`TPOT = 5.376 ms/tok` (`186.0 tok/s`, `321 ms/tok` host sim)**, with complete 24-layer + `lm_head` Roofline table & Chrome Trace JSON.

---

## [0.23.0] - 2026-12-02

### Added
- **Cloud NPU/DSA M2 — Explicit 32MB On-Chip SRAM Allocator, 3-Stage Ping-Pong DMA Double Buffering, & Full Graph-to-Microcode Backend (`compiler/backend/npu_sram_planner.py`, `compiler/backend/npu_codegen.py`, `compiler/pipeline.py`, `tests/test_cloud_npu_codegen_and_qwen2.py`)**:
  - Built `SramArena` & `solve_gemm_sram_tiling()` (`compiler/backend/npu_sram_planner.py`) partitioning the `32MB` Core-Local SRAM into strictly disjoint **Resident Activation** (`[0, 12MB)`, free-list managed by exact graph liveness) and **Ping-Pong Workspace** (`[12MB, 32MB)`, 64-byte aligned bump allocator) zones, solving `64×64`-aligned `(BM, BN, BK)` tiles across Prefill and Decode (including `Qwen2.5-0.5B` `4864` FFN & `151,936` LM-Head).
  - Built `CloudNpuCodegen` (`compiler/backend/npu_codegen.py`) compiling optimized Aether Graphs directly into self-contained Aether-NPU V1 `.bin` microcode executables (`CloudNpuCompiledArtifact`) with:
    - Unified 3-Stage Ping-Pong DMA Double Buffering across flattened `(m, n, k)` GEMM tiles via hardware scoreboard events (`SYNC_SET`/`SYNC_WAIT`),
    - Liveness-driven On-Chip SRAM Activation Residency (`enable_sram_fusion=True`) keeping intermediate LLM activations on-chip across producer/consumer chains,
    - 100% SRAM-resident Prefill GQA Attention (`64×64` Matrix `Q@K^T` → Vector `VEC_SOFTMAX(causal)` → `64×64` Matrix `P@V`),
    - Full multi-precision lowering (`FP32`, `BF16`, `FP16`, `FP8_E4M3`, `W8A8`/`W4A8` with on-chip `VEC_DYN_QUANT`, `W4A16`),
    - Upgraded `DMA_COPY_SRAM` to support single-instruction 2D strided SRAM copies and added `FLAG_VEC_RELU` to `VEC_ADD` for fused Bias+ReLU epilogues.
  - Wired `codegen_target="cloud_npu"` and `UnifiedCompileResult.execute_cloud_npu()` into `AetherPipeline`.
  - Verified (`tests/test_cloud_npu_codegen_and_qwen2.py`, 5/5 passed in 1.10s):
    - **2-Layer Qwen2 Prefill + 5-Step Paged-KV Decode vs FP64 Golden**: Prefill `max_err = 4.31e-07`, Worst Decode `max_err = 3.68e-07`, 100% identical autoregressive tokens.
    - **Ablation Study (`S=128, D=256, Inter=512` BF16 SwiGLU)**: Baseline `28,146 cyc / 2048.5 KB HBM` → `+SRAM Fusion` `23,446 cyc / 960.5 KB HBM (-53.1% HBM)` → **`+DoubleBuf+Fusion` `22,162 cyc` (`1.27×` total speedup, `1,656` DMA cycles overlapped, `< 1e-6` diff)**.
    - **All 5 Low-Precision Modes**: `BF16 (5.97e-3)`, `FP8 (1.09e-1)`, `W8A8 (6.59e-3)`, `W4A8 (7.84e-2)`, `W4A16 (8.06e-2)` verified end-to-end.
    - **Exact `Qwen2.5-0.5B` Geometry (`D=896, Inter=4864, 14Q/2KV, Hd=64`) Layer-0 BF16 Decode**: compiled to `404` binary instructions (`12.96 KB`), `PeakSRAM = 9.55/32 MB`, `7/7` Double-Buffered GEMMs, `279,245 cyc` (`75,199` DMA cycles overlapped, projected 24-layer Decode `6.70 ms/tok` = **`149.2 tok/s`** on 1 core @ 1 GHz).

---

## [0.22.0] - 2026-12-02

### Added
- **Cloud NPU/DSA M1 — `64×64 MAC / 32MB SRAM / 64GB HBM` Target, Binary Microcode ISA, & C99 Functional/Cycle Simulator (`compiler/ir/target_desc.py`, `compiler/backend/npu_isa.py`, `runtime/npu_simulator.py`, `tests/test_cloud_npu_isa_and_sim.py`)**:
  - Added `CloudNpuProfile` and `TargetArchitecture.create_cloud_npu_64x64()` modeling a cloud systolic NPU (`64×64` MAC array @ 1.0GHz = `8.192 TFLOPS FP16` / `16.384 TOPS INT8`, `32 MB` explicit scratchpad SRAM/core, `64 GB` HBM @ `1.0 TB/s`, `256 GB/s` per-core 2D DMA, `64-lane` Vector LLM unit, PCIe multi-card ready), and fixed `find_best_engine_for_op()` to honor explicit `supported_ops` declarations before substring fallbacks.
  - Designed **Aether-NPU V1 Fixed-Width 256-bit (32-byte) Binary Microcode ISA** (`compiler/backend/npu_isa.py`) with assembler (`NpuProgram.assemble()` -> `.bin` container with `ANPU` header), disassembler (`disassemble_bytes()` / `disassemble()`), 16 hardware 64-bit HBM Base Registers (`SET_HBM_BASE`), 16 hardware scoreboard events (`SYNC_SET` / `SYNC_WAIT`), async 2D DMA (`DMA_LOAD_2D` / `DMA_STORE_2D` / `DMA_COPY_SRAM`), systolic `MAT_GEMM` (supporting `FP32`, `BF16`, `FP16`, `FP8_E4M3`, `W8A8`, `W4A8`, `W4A16`, K-tile `ACCUM`), full on-chip LLM Vector ops (`VEC_RMSNORM` + fused residual, `VEC_ROPE`, `VEC_SOFTMAX`, `VEC_SILU_MUL`, `VEC_ADD/MUL/CAST`, `VEC_DYN_QUANT`, `VEC_EMBEDDING`, `VEC_PAGED_KV_APPEND`, `VEC_PAGED_ATTN`), and Phase-2 reserved `CORE_BARRIER` / `DMA_P2P_SEND/RECV`.
  - Built native C99-accelerated functional & 3-engine concurrent cycle simulator (`runtime/npu_simulator.py`, `AetherNpuSimulator`) with strict `32MB` SRAM & HBM hardware bounds fault trapping (`NpuHardwareFault` with exact `fault_pc`), 3-engine (DMA / Matrix / Vector) event-synchronized cycle modeling, Roofline bottleneck reporting, and **Chrome Trace (`trace.json`)** timeline export.
  - Verified (`tests/test_cloud_npu_isa_and_sim.py`, 6/6 passed in 0.20s): bit-exact binary roundtrip, all 7 matrix precisions (`FP32=2.23e-6`, `FP8=0.00`, `FP16=3.81e-3`, `BF16=2.72e-2`, `W8A8`, `W4A8`, `W4A16`), Ping-Pong DMA double buffering overlap (`4,072 -> 2,616 cyc`, **`1.56×` speedup**, `78.3%` MAC utilization, bit-exact identical output), full vector LLM & GQA PagedAttention accuracy, and strict 32MB SRAM / HBM OOB fault detection.

---

## [0.21.0] - 2026-11-30

### Added
- **CUDA Graphs Capture & Single-Submission Replay (`compiler/backend/cuda_emitter.py`, `runtime/cuda_jit.py`, `runtime/llm_runtime.py`, `tests/test_cuda_triton_gpu_backend.py`, `benchmarks/benchmark_cuda_gpu.py`)**:
  - Routed every generated CUDA kernel launch (`<<<grid, block, 0, stream>>>`) and `cudaMemcpyAsync` onto a dedicated non-blocking `cudaStream_t`, enabling authentic `cudaStreamBeginCapture` -> `cudaStreamEndCapture` -> `cudaGraphInstantiate` -> `cudaGraphLaunch` capture of the entire multi-layer LLM Decode pass into a single static CUDA Graph.
  - Added async stream H2D/D2H (`aether_gpu_h2d_async` / `aether_gpu_d2h_async` / `aether_gpu_stream_sync`) and `PersistentCudaSession.enable_cuda_graph()`, enabled by default on `NativeLLMRuntime(..., device="cuda", use_cuda_graph=True)` (with dynamic `context_len`, `slot_mapping`, `input_ids`, and RoPE updated in-place in GPU VRAM before each single-submission `cudaGraphLaunch`).
  - Live RTX 5060 (`sm_120`, CUDA 12.8) measured speedups over Eager CUDA launch:
    - 4-layer 128-dim Qwen2 Decode pure GPU `cudaEvent`: **`0.8344 ms -> 0.1670 ms` (`5.00×` faster)**, oracle `max_err = 2.99e-06` with identical tokens.
    - 4-layer 256-dim Qwen2 Decode E2E serving: **FP32 `474.4 -> 1,178.0 tok/s` (`2.48×`)**, **BF16 `228.4 -> 647.6 tok/s` (`2.84×`)**, **INT8 `365.2 -> 538.7 tok/s` (`1.48×`)**, **INT4 `325.8 -> 577.7 tok/s` (`1.77×`)**.

---

## [0.20.0] - 2026-11-30

### Added
- **Direction C — Real NVIDIA CUDA C++ & OpenAI Triton GPU Backend (`compiler/backend/cuda_emitter.py`, `compiler/backend/triton_emitter.py`, `runtime/cuda_jit.py`, `tests/test_cuda_triton_gpu_backend.py`, `benchmarks/benchmark_cuda_gpu.py`)**:
  - Implemented `CudaGpuCodegen` (`compiler/backend/cuda_emitter.py`) compiling Aether Graphs directly into self-contained `.cu` CUDA C++ translation units with:
    - 3 progressive GEMM kernels (`naive`, bank-conflict-free `smem_tiled`, and 64×64 shared-memory + 4×4 register-blocked outer-product `reg_tiled_64x64` with fused Bias/ReLU epilogues),
    - Real packed low-precision GPU kernels for `BF16` (`uint16_t*`), `FP16` (`uint16_t*`), `OCP FP8 E4M3FN` (`uint8_t*` + `__constant__ AETHER_FP8_E4M3_LUT[256]`), `INT8 W8A32` (`int8_t*` + scales), and `INT4 W4A32` (`uint8_t*` nibbles + scales),
    - Full LLM GPU kernel library running 100% in GPU VRAM: `k_embedding`, warp-shuffle (`__shfl_down_sync`) `k_rmsnorm` / `k_fused_add_rmsnorm`, per-head `k_rope`, `k_fused_silu_mul` (SwiGLU), online-softmax `k_gqa_attention`, in-place `k_fused_rope_paged_kv_append` (`slot >= 0` guard), and dynamic `context_len` `k_paged_attention`,
    - Persistent C-ABI GPU VRAM runtime (`aether_gpu_alloc/h2d/d2h/d2d/zero/run/benchmark` with hardware `cudaEventElapsedTime` timing).
  - Implemented `CudaJitExecutor` & `PersistentCudaSession` (`runtime/cuda_jit.py`) auto-detecting `nvcc` and GPU compute capability (`sm_120` on RTX 5060 Blackwell), compiling `.cu -> .so` natively via `nvcc -O3 -arch=sm_XX --use_fast_math`, and supporting direct GPU-to-GPU `cudaMemcpyDeviceToDevice` KV-Cache handoff.
  - Implemented `TritonGpuCodegen` (`compiler/backend/triton_emitter.py`) emitting AST-verified, runnable `@triton.jit` GPU Python modules (L2-swizzled `tl.dot` GEMM with Bias/ReLU epilogue, RMSNorm, SwiGLU).
  - Wired `codegen_target="cuda"|"triton"` into `AetherPipeline` and `device="cuda"` into `ShapeBucketedCompiler` and `NativeLLMRuntime`.
  - Live verified on **NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell `sm_120`, CUDA 12.8)**:
    - `1024×1024×1024` GEMM: **`6.49 TFLOPS`** (`0.3308 ms`, **`6.17×`** speedup over naive `1.05 TFLOPS`, `MaxDiff = 0.00e+00`),
    - `2048×2048×2048` GEMM: **`5.58 TFLOPS`** (`3.0777 ms`, **`5.59×`** speedup, `MaxDiff = 0.00e+00`),
    - End-to-end 2-layer HuggingFace Qwen2 Prefill + 6-step Paged-KV Decode 100% on GPU VRAM: **`worst_err = 9.69e-07`** vs independent FP64 HF oracle (0 host fallbacks).

---

## [0.19.0] - 2026-11-30

### Added
- **Scheme A — End-to-End Dynamic-Shape Native Compiled LLM Runtime (`compiler/runtime_dispatch.py`, `runtime/llm_runtime.py`, `runtime/native_jit.py`, `models/qwen.py`, `tests/test_native_llm_runtime.py`, `benchmarks/benchmark_llm_native_serving.py`)**:
  - Added `PersistentNativeSession` in `runtime/native_jit.py` keeping model weights (FP32 / BF16 / FP16 / INT8 / INT4) and Paged KV-Cache resident in byte-addressed device DRAM across autoregressive decode steps with zero per-token weight re-upload.
  - Added `ShapeBucketedCompiler` (`compiler/runtime_dispatch.py`) compiling dynamic sequence lengths once per power-of-2 bucket (`buckets=(1, 4, 8, 16, 32, ...)`) with resident session caching and hit/miss telemetry.
  - Added runtime dynamic `context_len` tensor input on `ops.paged_attention` (both Python reference and C99 `emit_paged_attention_c`) and `slot >= 0` padding guards on `paged_kv_append` / `fused_rope_paged_kv_append` so padded Prefill buckets never corrupt Paged KV-Cache and a SINGLE compiled Decode binary serves all token positions `0..max_seq_len-1` with ZERO recompilation.
  - Added `build_qwen2_kv_graph(mode="prefill"|"decode")` in `models/qwen.py` and `NativeLLMRuntime` (+ `HFCheckpointTokenizer`) in `runtime/llm_runtime.py`: loads genuine HuggingFace SafeTensors checkpoints (`config.json` + `.safetensors` + optional `tokenizer.json`, including `tie_word_embeddings`), compiles via `AetherPipeline(use_loop_ir_codegen=True)`, fuses `fused_rope_paged_kv_append` / `fused_silu_mul` / `fused_matmul_add`, and supports `fp32`, `bf16`, `fp16`, `int8`, and `int4` deployment.
  - Upgraded `ZenInferenceEngine` (`runtime/inference_engine.py`) with `backend="native_jit"` mode verified token-identical to `backend="simulator"`.
  - Verified 2-layer HF Qwen2 Native C99 Prefill (`P=5` in `bucket=8`) + 6-step Paged-KV Decode matches independent stateless FP64 HF oracle to `worst_err = 8.93e-07` with 0 decode recompiles.

### Fixed
- Upgraded `rope` C99 emitter (`compiler/frontend/standard_ops.py`) to apply per-head `head_dim` rotation matching GQA HuggingFace Qwen2/LLaMA semantics bit-for-bit.
- Added `silu`, `gelu`, `fused_silu_mul`, `fused_gelu_mul`, `paged_kv_append`, and `fused_rope_paged_kv_append` to `FP32_SENSITIVE_OPS` in `MixedPrecisionPass` (`compiler/midend/mixed_precision.py`) for full end-to-end AMP BF16/FP16 LLM C99 compatibility.

---

## [0.18.0] - 2026-11-27

### Added
- **Zero-Dependency Binary ONNX Frontend Importer & Exporter (`compiler/frontend/onnx_importer.py`, `tests/test_onnx_importer.py`)**:
  - Implemented a spec-compliant Protobuf wire-format decoder/encoder (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`, `AttributeProto`, `TypeProto`/`TensorShapeProto`) with zero third-party dependencies.
  - Parses real binary `.onnx` files (including `raw_data`/`float_data` initializers in FP32/FP16/BF16/INT8/INT32/INT64 and symbolic dimensions `dim_param` -> `SymbolicDim`).
  - Lowers `MatMul`, `Gemm` (`transA`, `transB=1` with compile-time PyTorch weight pre-transpose, `alpha`, optional bias `C`), `Add`, `Mul`, `Relu`, `Silu`, `Sigmoid`+`Mul` -> `silu` idiom folding (enabling automatic SwiGLU fusion), `Gelu`, `Softmax`, `RMSNormalization`, `Transpose`, `Reshape`, `Concat`, `Gather`, `Cast`, and `Constant`.
  - Added companion binary `.onnx` serializer (`export_graph_to_onnx_bytes` / `save_onnx_file`) verified bit-exact on Native C JIT round-trip.
- **Real Packed Low-Precision C99 Codegen — INT4 W4A32, INT8 W8A32, FP16, BF16 & OCP FP8 E4M3FN (`compiler/backend/low_precision_c_emitter.py`, `compiler/frontend/numeric_types.py`, `compiler/midend/quantization.py`, `compiler/backend/loop_c_emitter.py`, `runtime/native_jit.py`, `benchmarks/benchmark_low_precision_cpu.py`, `tests/test_packed_low_precision_codegen.py`)**:
  - Added bit-exact binary encoders/decoders (`encode_fp16_u16`, `encode_bf16_u16`, `encode_fp8_e4m3_u8` + exact 256-entry `FP8_E4M3_DECODE_LUT`, `pack_values_to_bytes`, `unpack_bytes_to_values`) and matching C99 inline helpers (`aether_bf16_to_f32`, `aether_fp16_to_f32`, `AETHER_FP8_E4M3_LUT[256]`, RNE `aether_f32_to_fp8_e4m3`).
  - Registered first-class `quant_matmul` op and upgraded `WeightQuantizationPass` (`materialize_packed=True`, supporting both INT4 0.5 B/w and INT8 1.0 B/w) to physically replace FP32 weight tensors with compact `uint8`/`int8` + `scales` tensors in Graph IR and DRAM.
  - Upgraded `MixedPrecisionPass` (`amp`) with compile-time constant weight cast folding so FP16/BF16 (2.0×) and FP8 E4M3 (4.0×) weights physically shrink DRAM instead of carrying duplicate FP32 copies at runtime.
  - Upgraded `NativeCJitExecutor` to a byte-addressed `uint8_t*` DRAM arena with multi-dtype packing/unpacking (`tensor_dtypes`), and wired real packed GEMM/GEMV micro-kernels + typed `cast` C99 into `LoopIRCCodegen` and `AetherPipeline(enable_weight_quant=True)`.

---

## [0.17.0] - 2026-11-26

### Added
- **P0-1 — True Single-Engine Framework Convergence (`compiler/driver.py`, `compiler/pipeline.py`, `compiler/midend/fusion.py`, `compiler/frontend/graph.py`)**:
  - Eliminated ~300 lines of duplicated vertical fusion rules in `compiler/midend/fusion.py`: all legacy `*Pattern` classes now alias directly to `compiler.rewriter.RewritePattern` subclasses, and `OperatorFusionPass` (`"fusion"`) subclasses `RewriteDriver` on a non-destructive `Graph.clone()`.
  - Upgraded `AetherPipeline` to instantiate every pass strictly via `PassRegistry` with named presets (`PIPELINE_PRESETS`: `"unified"`, `"standard"`, `"minimal"`, `"llm-full"`), MLIR-style textual pipeline specs, and list specs.
  - Unified `AetherCompiler.compile()` to delegate directly to `AetherPipeline` (sharing `CompileContext`, `PassRegistry`, and `RewriteDriver`), preserving `original_graph` untouched and exposing `artifact.unified_result`.
  - Updated `Graph.apply_rewrite()` to dispatch directly to `RewriteDriver` and removed the empty leftover `compiler/mlir/` directory tree.
- **P0-2 — Loop-IR-to-C99 Codegen, Host CPU Autotuner & Real CPU GFLOPS Benchmarks (`compiler/backend/loop_c_emitter.py`, `compiler/ir/lowering.py`, `compiler/midend/loop_schedule.py`, `compiler/midend/autotuner.py`, `runtime/native_jit.py`, `benchmarks/benchmark_loop_codegen_cpu.py`, `tests/test_loop_ir_codegen_and_autotuner.py`)**:
  - Added `GemmLoopSchedule` and upgraded `lower_graph_to_loop_ir` to preserve concrete tiling `(BM, BN, BK)`, register blocking `(MR, NR)`, B-panel packing (`pack_b`), K-unrolling, SIMD vector width, and software-pipelining stages directly in Level-2 `LoopModule`.
  - Implemented `LoopIRCCodegen` (`compiler/backend/loop_c_emitter.py`) compiling `LoopModule` directly into specialized C99 (`naive_ijk`, `reordered_ikj`, `tiled_ikj`, and GotoBLAS/BLIS-style `MR×NR` register-blocked `tiled_microkernel` with 64B-aligned contiguous B-panel packing, `#pragma GCC ivdep`/`unroll`, and software-pipelined `__builtin_prefetch`), wired into `AetherPipeline(use_loop_ir_codegen=True)`.
  - Added pure-C wall-clock `NativeCJitExecutor.benchmark()` and `extra_cflags` (`-march=native -ffast-math`), plus hardware-in-the-loop `HostCPUAutotuner` calibrating `UnifiedHardwareCostModel.calibrated_gflops` from real CPU measurements.
  - Measured genuine single-core CPU speedups (Intel Core Ultra 7 251HX, `gcc -O3 -march=native -ffast-math`): **18.7×** at `128³` (`4.11 -> 76.92 GFLOPS`), **23.5×** at `256³` (`3.24 -> 76.12 GFLOPS`), and **31.0×** at `512³` (`2.60 -> 80.58 GFLOPS`, `max_diff <= 3.40e-06`).
- **P2 — Engineering Infrastructure, Pytest, CI, External Golden & ABC Cleanup (`pyproject.toml`, `.github/workflows/ci.yml`, `tests/test_external_golden_reference.py`)**:
  - Added PEP 621 `pyproject.toml` (zero core runtime dependencies, optional `[dev]`/`[torch]`/`[numpy]`, pytest & ruff config) and GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `pytest -v`, `scripts/run_all_tests.sh`, and the CPU GFLOPS benchmark.
  - Made all 30 test modules (`116` tests) 100% clean under `pytest -v` (zero errors, zero warnings) and added `tests/test_external_golden_reference.py` (independent FP64 oracle, `FXImporter` end-to-end Loop-IR JIT, and optional live PyTorch/NumPy golden check).
  - Replaced `NotImplementedError` abstract stubs with proper `abc.ABC` + `@abstractmethod` across `CompilerPass`, `RewritePattern`, `Stmt`, `Command`, and `Module`, plus generic custom-architecture dispatch in `models/arch_registry.py`.

### Fixed
- Fixed `FXImporter.from_fx_nodes()` to bind `tensor_map[node_name] = out_tensor` so downstream FX nodes referencing standard PyTorch node names resolve cleanly.
- Fixed `fused_horizontal_qkv_matmul` C99 emitter argument count in `standard_ops.py` and added missing `fused_matmul_add` bias epilogue in `riscv_emitter.py`.

---

## [0.16.0] - 2026-11-26

### Added
- **Item 1 — Framework Convergence (`compiler/context.py`, `compiler/rewriter.py`, `compiler/pipeline.py`, `compiler/driver.py`, `compiler/frontend/ops.py`)**:
  - Added single-source-of-truth `UnifiedHardwareCostModel` inside `CompileContext.cost_model` wired into `DataMovementRoutingPass`, `RematerializationAndTieringPass`, `GraphSchedulerPass`, and `ComputeCommOverlapPass` (replacing inconsistent hardcoded 128/256/512 FLOPs/cycle).
  - Promoted `RewriteDriver` to a strict superset of legacy `OperatorFusionPass` by adding `FlashAttentionRewritePattern`, `FusedAddRMSNormRewritePattern`, `MatMulAddReLURewritePattern`, and `MatMulAddRewritePattern`.
  - Integrated `GlobalLayoutPropagationPass`, `HorizontalFusionPass`, `FlowDispatchPass`, `SplitKMatMulPass`, `MixedPrecisionPass`, and C99 `execute_native()` into `AetherPipeline`; added `AetherCompiler.compile_unified()` and synchronized `OpNode.get_placement_chip()` / `set_placement()`.
  - Enforced `OpEffect` side-effect ordering in `CSE` and `GraphSchedulerPass`.
- **Item 2 — Strict `GraphVerifier` & Randomized Differential Fuzzing (`compiler/frontend/ir_core.py`, `tests/test_differential_fuzz.py`)**:
  - Upgraded `GraphVerifier.verify()` with concrete `OpRegistry.infer_shapes()` shape contract checking, homogeneous dtype checking, and recursive nested `Region` verification.
  - Added `tests/test_differential_fuzz.py` verifying strict rejection of malformed shapes/dtypes/regions, full LLaMA/Qwen2/DeepSeek convergence, and 30 randomized multi-chip DAGs fuzzed across optimization pipelines (worst `max_diff = 0.00e+00`).
- **Item 3 — Lossless Round-Trip Textual IR (`compiler/frontend/ir_core.py`)**:
  - Extended `dump_aether_ir` / `parse_aether_ir` to serialize and reconstruct nested `Region` blocks (`call`, `cond`, `fused_region`) and base64 IEEE-754 constant weights (`const_b64="..."`), bit-exact verified on execution after round-trip.
- **Item 4 — Real Precision Semantics, FP8, AMP & KV-Cache Quantization (`compiler/frontend/numeric_types.py`, `compiler/frontend/types.py`, `compiler/midend/mixed_precision.py`, `runtime/simulator.py`)**:
  - Added `FP8_E4M3` and `FP8_E5M2` dtypes and bit-accurate software rounding (`round_fp16`, `round_bf16`, `round_fp8_e4m3`, `round_fp8_e5m2`, `quantize_dequantize_int8`) wired directly into `cast`.
  - Upgraded `VirtualNPUSimulator` to byte-indexed DRAM so FP8/INT8/FP16/BF16/FP32 tensors coexist without slot overlap while preserving exact In-Place aliasing.
  - Implemented `MixedPrecisionPass` (`amp`) and `KVQuantizationPass` (`kv-quant`, 4.0× HBM compression for FP8 KV-Cache) with `tests/test_precision_amp_and_fp8.py`.
- **Item 5 — Complete C99 `emit_c` Coverage & Native `gcc` JIT Verification (`compiler/frontend/llm_ops_c_emit.py`, `compiler/frontend/llm_ops.py`, `tests/test_native_jit_llm_ops.py`)**:
  - Implemented self-contained C99 emitters for all 16 new LLM/shape/control-flow ops (`embedding`, `attention`, `paged_attention`, `paged_kv_append`, `fused_rope_paged_kv_append`, `moe_router`, `moe_combine`, `reshape`, `permute`, `concat`, `slice`, `gather`, `topk`, `all_reduce`, `call`, `cond`) plus `mul`.
  - Verified live `gcc -O3 -shared -fPIC -lm` Native C JIT execution matches `VirtualNPUSimulator` (`max_diff <= 2.54e-08`).
- **Item 6 — Authentic MLIR 3-Dialect Codebase & C++17 Verifier (`mlir/`, `compiler/backend/mlir_exporter.py`, `tests/test_mlir_dialect_export_and_cpp_verify.py`)**:
  - Created out-of-tree LLVM/MLIR project `mlir/` with `CMakeLists.txt`, TableGen `.td` definitions for `AetherGraph`, `AetherMem`, and `AetherPlacement`, C++ MLIR passes (`SwiGLUFusionPass.cpp`, `DataMovementRoutingPass.cpp`), `aether-opt.cpp`, lit test `mlir/test/aether_full_4pillar.mlir`, and a compiled C++17 verifier `aether-ir-verify`.
  - Implemented `export_graph_to_aether_mlir()` exporting compiled Python Graphs (including Qwen2 HF CausalLM) directly to 3-dialect MLIR validated by the CMake-built C++17 `aether-ir-verify` binary.
- **Documentation**: Created `docs/compiler/07_UNIFICATION_AUDIT_AND_HARDENING_PLAN.md` and updated `docs/PASSES.md` with all 13 new passes.

---

## [0.15.0] - 2026-11-26

### Added
- **Unified Aether Graph IR Framework (Stages A, B, C — Converging All 4 Architecture Pillars)**:
  - **Architecture Spec (`docs/compiler/06_UNIFIED_AETHER_GRAPH_IR_ARCHITECTURE.md`)**: Formalized how all 4 Pillars converge onto one strongly-typed, verifiable, round-trippable Graph IR core.
  - **Stage A — Typed IR Core, SSA Def-Use, Regions & Verifier (`compiler/frontend/ir_core.py`, `tensor.py`, `ops.py`, `graph.py`, `registry.py`, `llm_ops.py`)**:
    - Added strongly typed `TensorType(shape, dtype, layout, memory_space, sharding)`, `ShardingSpec`, `PlacementSpec`, `OpEffect` (`PURE`, `READ`, `WRITE`, `ALLOC`, `FREE`, `COMM_SYNC`), and nested `Region` (`ops.call` layer reuse & `ops.cond` dynamic Prefill/Decode branching).
    - Added SSA Def-Use chains (`Tensor.producer`, `Tensor.users`), Graph `version` tracking, and atomic mutation primitives (`insert_before`, `insert_after`, `replace_all_uses_with` [RAUW], `erase_node`, `rebuild_def_use`).
    - Added `GraphVerifier` (`graph.verify(strict_storage=..., composition=...)`) checking SSA uniqueness, acyclicity, Def-Use consistency, placement validity, and strict cross-tier storage legality.
    - Added lossless textual IR round-trip (`Graph.to_aether_ir()` <-> `Graph.from_aether_ir()`) preserving all 4 Pillars.
  - **Stage B — Unified Mid-End Engine (`compiler/context.py`, `compiler/rewriter.py`, `compiler/pass_manager.py`, `compiler/extensions/custom_kernel.py`)**:
    - Added `CompileContext` & version-aware cached `AnalysisManager` (`liveness`, `memory_pressure`, `post_dominators`).
    - Added unified `PatternRewriter` & benefit-ordered `RewriteDriver` (`rewrite-driver`), and `CustomKernel.as_rewrite_pattern(match_fn, benefit=10)` so CUDA/Triton/TileLang custom kernels compete directly inside graph rewriting.
    - Upgraded `PassManager` with `verify_after_each=True` automatic per-pass `GraphVerifier` checks.
  - **Stage C — Unified 5-Stage `AetherPipeline` (`compiler/pipeline.py`)**:
    - Orchestrates Stage 1 (RewriteDriver + CustomKernel + Canonicalize/CSE/DCE) → Stage 2 (Placement/TP/CommOverlap) → Stage 3 (Remat + DMA Routing + `strict_storage=True` verify) → Stage 4 (GraphScheduler + InPlace + MemoryPlanning) → Stage 5 (Loop IR + SoftwarePipelining + Command IR) under one `CompileContext`.
  - Added `tests/test_unified_graph_ir_framework.py` verifying all 3 stages and a full 4-Pillar LLM block (`max_diff = 0.00e+00`).

### Fixed
- **On-Chip Staged Buffer Caching & SSA Uniqueness in `DataMovementRoutingPass` (`compiler/midend/data_movement.py`)**: Added `staged_cache[(tensor_name, dst_tier)]` to reuse already-staged on-chip tensors across sibling consumers, eliminating duplicate cross-die DMA transfers and preventing duplicate SSA tensor definitions caught by `GraphVerifier`.
- **Trait-Driven TP Elementwise Recognition (`compiler/midend/distributed.py`)**: Upgraded `TensorParallelPass._find_row_partner()` to check `OpTrait.ELEMENTWISE` via `OpRegistry` so fused ops (`fused_silu_mul`) and Pillar 4 custom kernels flow seamlessly between Column-Parallel and Row-Parallel MatMuls.
- **Side-Effect Awareness in `DeadCodeEliminationPass` (`compiler/midend/dce.py`)**: Preserves stateful `OpEffect.WRITE` / `OpEffect.COMM_SYNC` operations (such as `paged_kv_append`) even when their outputs are unused.

---

## [0.14.0] - 2026-11-26

### Added
- **Complete Graph-IR Optimization Suite**:
  - **Peak-Memory & Latency-Hiding Graph Scheduler (`compiler/midend/graph_scheduler.py`)**: Implemented `GraphSchedulerPass` (`graph-scheduler`) with Sethi-Ullman peak-memory minimizing scheduling (`13,312 B -> 6,144 B`, 53.8% peak reduction) and communication latency-hiding branch interleaving (`120 -> 56 cyc`, 64 cyc hidden).
  - **Global Bidirectional Tensor Layout Propagation (`compiler/midend/global_layout.py`)**: Implemented `GlobalLayoutPropagationPass` (`global-layout`) supporting N-D permute composition & identity cancellation, binary layout factoring (`add(permute(A,p), permute(B,p)) -> permute(add(A,B),p)`), unary layout push-through, compile-time constant weight layout pre-folding, and bidirectional physical layout assignment.
  - **E-Graph Equality Saturation & Cost-Model Extraction (`compiler/midend/egraph.py`)**: Implemented self-contained `EGraph` (`ENode`, `EClass`, Union-Find, Hashconsing, Congruence Closure) and `EGraphOptimizationPass` (`egraph-opt`) supporting Matrix Chain Associativity (`(A@B)@C <-> A@(B@C)`, 4.11× FLOP cost reduction), Matrix Distributivity Factoring (`(X@W1)+(X@W2) -> X@(W1+W2)`, 53.4% cost reduction, `max_diff = 6.94e-17`), and phase-order-free kernel fusion extraction.
  - **Single-GEMM Packed Horizontal Fusion (`compiler/midend/horizontal_fusion.py`)**: Enhanced `HorizontalFusionPass` with `concat_weights=True` to pre-concatenate sibling constant weights (`[W_q, W_k, W_v]`) at compile time into a single large GEMM + slice outputs.
  - Added `tests/test_graph_ir_optimizations.py` (4/4 passing) and updated `docs/compiler/05_COMPILER_OPTIMIZATION_ROADMAP_AND_GAPS.md` marking Section 2.1 Graph-IR optimizations complete.

### Fixed
- **Constant Folding on Nested N-D Weight Tensors (`compiler/midend/constant_folding.py`)**: Normalized `initial_value` via `flatten_nd()` prior to unary/binary/transpose/reshape/matmul constant folding so nested 2D/N-D weight lists are added elementwise instead of concatenated as Python lists.

---

## [0.13.0] - 2026-11-26

### Added
- **Compiler Optimization Roadmap & Agent Governance**:
  - Created `docs/compiler/05_COMPILER_OPTIMIZATION_ROADMAP_AND_GAPS.md` systematically cataloging unimplemented compiler optimizations across Graph IR, Memory/Storage, Loop IR, Precision/Quantization, Distributed Parallelism, Dynamic Specialization, and Backend Codegen.
  - Added **Rule 6 (铁律 6：每次代码修改必须同步更新 CHANGELOG)** to `.agent/AETHER_COMPILER_CORE_SKILLS.md` and `docs/AETHER_COMPILER_CORE_SKILLS.md`.
- **Direction 1 — Decode Split-K / Split-N & Prefill/Decode Dual-Path Specialization (`compiler/midend/specialization.py`, `compiler/midend/flow_dispatch.py`)**:
  - Upgraded `FlowDispatchPass` so small-`M` Decode GEMVs (`M < num_cores`) saturate all NPU cores via adaptive `decode_split_n` / `decode_split_k` workgroup grids instead of degenerating to 1 core.
  - Implemented `SplitKMatMulPass` (`split-k`) supporting both materialized `split_k` (with partial-sum `all_reduce`) and `split_n` (with `concat`), bit-exact verified (`max_diff <= 2.78e-17`).
  - Implemented `PrefillDecodeSpecializer` & `DualPathBundle` compiling a single symbolic `SymInt('S')` graph into compute-bound NPU Prefill (`S > 1`) and memory-bound Split-K/PIM Decode (`S == 1`, lifting 4-core utilization from `25% -> 100%`, `max_diff = 0.00e+00`).
  - Added `tests/test_dual_path_specialization.py` (3/3 passing).
- **Direction 2 — Cost-Model Driven Automatic Rematerialization & Cross-Tier Offload/Prefetch (`compiler/midend/rematerialization.py`)**:
  - Implemented `RematerializationAndTieringPass` (`rematerialization`) evaluating recompute cycles vs cross-tier offload + lookahead prefetch cycles when fast-tier SRAM pressure exceeds budget.
  - Registered `tier_offload` and `tier_prefetch` first-class communication ops; automatically rematerializes lightweight ops (`silu`/`rmsnorm`/`rope`) and offloads heavy `matmul` activations to `3D_DRAM_Stack_Tier` with multi-step lookahead prefetch hiding reload latency (`10,240 B -> 8,192 B`, `max_diff = 0.00e+00`).
  - Added `tests/test_rematerialization_and_tiering.py` (2/2 passing).
- **Direction 3 — General Post-Dominator Tree Operator Fusion & Safe In-Place Buffer Reuse (`compiler/midend/general_fusion.py`, `compiler/midend/inplace.py`)**:
  - Implemented `GeneralFusionPass` (`general-fusion`) using `OpTrait`-derived `FusionKind` (`INJECTIVE`, `REDUCTION`, `OUT_EWISE_FUSABLE`, `OPAQUE`) and Cooper-Harvey-Kennedy Post-Dominator Tree construction to fuse arbitrary chains, MatMul epilogues, and diamond DAGs into `fused_region` macro-ops while preserving Pillar 1 `OPAQUE` boundaries (`max_diff = 0.00e+00`).
  - Implemented `InPlaceBufferPass` (`inplace-buffer`) with liveness-verified buffer aliasing and `plan_memory_with_inplace()` for elementwise, residual-add, normalization, and mutable KV-cache pools (`paged_kv_append`), reducing peak DRAM (`12,416 B -> 10,368 B`; KV pool `580 B -> 324 B`) with bit-exact in-place DRAM execution.
  - Added `tests/test_general_fusion_and_inplace.py` (3/3 passing).
- **Direction 4 — Loop IR Multi-Level Tiling, N-Stage Software Pipelining & Compute-Communication Overlap (`compiler/ir/loop_ir.py`, `compiler/ir/lowering.py`, `compiler/midend/loop_schedule.py`, `compiler/midend/comm_overlap.py`)**:
  - Extended `ForLoop` with `unroll_factor`, `vector_width`, `pipeline_stages`, `annotations`, and added `PipelineSection` (`PROLOGUE`, `STEADY_STATE_KERNEL`, `EPILOGUE`) lowered cleanly through `lower_loop_ir_to_command_ir`.
  - Implemented composable Loop IR transforms (`split_loop`, `reorder_loops`, `unroll_loop`, `vectorize_loop`), 3-level tiling (`HBM -> L2 SRAM -> Core Local SRAM -> Register Micro-Kernel`), and `SoftwarePipeliningPass` (`software-pipelining`) supporting 2-Stage Ping-Pong (`1.29x`) and 3-Stage Multi-Tier Flash→HBM→SRAM→Compute (`1.93x`).
  - Implemented `ComputeCommOverlapPass` (`comm-overlap`) chunking `RowParallel MatMul + AllReduce` into pipelined micro-chunks overlapping `async all_reduce` with next-chunk compute (`max_diff = 2.71e-18`).
  - Added `tests/test_loop_pipelining_and_comm_overlap.py` (4/4 passing).

---

## [0.12.0] - 2026-11-26

### Added
- **AI Model Knowledge Documentation for Compiler Engineers (`docs/models/`)**:
  - Added `README.md` and guides `01_TRANSFORMER_FUNDAMENTALS.md` through `07_PREFILL_DECODE_AND_SERVING_PATTERNS.md` covering Transformer GEMM topology, RMSNorm/SwiGLU fusion, MHA/MQA/GQA/MLA & RoPE, PagedAttention KV-Cache, MoE sparse routing, SafeTensors/model families, and Prefill/Decode specialization.
- **N-Dimensional Virtual NPU Simulator & First-Class LLM Operators (`compiler/frontend/nd_utils.py`, `compiler/frontend/llm_ops.py`, `runtime/simulator.py`)**:
  - Generalized `VirtualNPUSimulator` and standard reference ops to arbitrary N-D tensors with `load_constants()` and `run_reference()`.
  - Registered first-class shape & LLM macro-ops: `reshape`, `permute`, `concat`, `slice_tensor`, `embedding`, `gather`, `topk`, `attention`, `paged_attention`, `paged_kv_append`, `fused_rope_paged_kv_append`, `moe_router`, `moe_combine`, and `all_reduce`.
  - Added `tests/test_nd_simulator_and_shape_ops.py`.
- **End-to-End HuggingFace Qwen2 Golden Reference Verification (`models/qwen.py`, `models/arch_registry.py`, `tests/test_e2e_golden.py`)**:
  - Added HF-exact `Qwen2ForCausalLM` (Embedding + GQA + QKV Bias + Per-Head RoPE + Causal SDPA + SwiGLU + Final RMSNorm + LM Head) and `transpose_linear_weights=True` support in `AutoModelForCausalLM.from_pretrained()`.
  - Verified compiled & fused Qwen2 artifact against an independent HF Qwen2 mathematical oracle (`max_diff = 2.38e-08`, fusion pass invariance `0.00e+00`, Prefill vs PagedDecode `0.00e+00`).
- **Placement-Driven Tensor Parallelism & Ping-Pong Double Buffering (`compiler/midend/distributed.py`, `compiler/midend/data_movement.py`)**:
  - Upgraded `TensorParallelPass` to read per-node `tp_world_size` from `with placement(..., tp_world_size=K):`, insert explicit `all_reduce` nodes, and support `materialize_shards=True` bit-exact simulation (`max_diff = 2.17e-17`).
  - Upgraded `DataMovementRoutingPass` with `DoubleBufferPlan` Ping-Pong overlap analysis and `validate_placements()` (`strict_placement=True`).
  - Added `tests/test_placement_tp_and_double_buffer.py`.
- **Dynamic DeepSeek MoE Routing & `PagedKVCacheAppendPattern` (`models/deepseek.py`, `compiler/midend/fusion.py`)**:
  - Upgraded `DeepseekMoE` to use real `gate` projection + `ops.moe_router` + `ops.moe_combine`.
  - Implemented `PagedKVCacheAppendPattern` fusing `rope -> paged_kv_append` into `fused_rope_paged_kv_append`.
  - Added `tests/test_moe_and_paged_attention.py`.

---

## [0.11.0] - 2026-11-24

### Added
- **Declarative Heterogeneous Chip Composition & Inter-Chip Data Routing Subsystem (`ir/chip_composition.py`)**:
  - Implemented `Chiplet` and `ChipRole` (`HOST_CONTROLLER`, `COMPUTE_ACCELERATOR`, `STORAGE_EXPANSION`, `SPECIALIZED_ASIC`, `PIM_MEMORY`) modeling modular dies with attached memory tiers and compute engines.
  - Implemented `InterconnectLink` and `InterconnectType` (`DIRECT_TSV`, `UCIE_ADVANCED`, `NVLINK_C2C`, `CXL_3_0_PCIE`, `NOC_2D_MESH`, `ETHERNET_SCALE_UP`).
  - Implemented `ChipComposition` with Dijkstra shortest-path inter-chip data routing (`find_shortest_data_path`), multi-hop transfer cost estimation with bottleneck bandwidth analysis, global multi-chip memory placement, and communication-aware operator dispatch.
  - Built-in multi-die reference composition `create_modular_llm_superchip_composition()` (6 chips, 5 interconnect links).
  - Created `test_chip_composition.py` (6/6 phases passing 100%).
  - Added technical manual `docs/arch/05_CHIP_COMPOSITION_AND_DATA_ROUTING.md`.
  - Added architectural guide `docs/arch/06_OPEN_SOURCE_BLUEPRINT_AND_IMPLEMENTATION_GUIDE.md` synthesizing AMD MLIR-AIE, Tenstorrent TT-Metalium, Google IREE, and Chiplet compiler methodologies into a 4-layer unified blueprint.
- **Modular Compiler & Architecture Documentation Library (`docs/` / `docs/`)**:
  - Established structured subdirectories `docs/compiler/` and `docs/arch/` (with `docs/` alias) decoupling middle-end compilation from backend chip targets and focusing on storage media and data movement.
  - **Compiler Algorithms & Paradigms Series (`docs/compiler/`)**:
    - `01_COMPILER_PHILOSOPHY_AND_PARADIGMS.md`: Modern AI compiler paradigms, middle-end decoupling from concrete chips, data-movement-first philosophy, DAE, and cross-compiler study (LLVM, MLIR, TVM, IREE, Modular MAX).
    - `02_PASS_INFRASTRUCTURE_AND_OPTIMIZATIONS.md`: Textual pipeline parsing, constant folding & 4D tile pre-packing, horizontal QKV fusion (66.7% read reduction), pattern-based vertical fusion (FlashAttn, SwiGLU), DCE, and interval-coloring dynamic memory reuse.
    - `03_SYMBOLIC_SHAPE_AND_PRESBURGER_SOLVER.md`: Dynamic shapes in LLM serving, SymInt AST, Presburger linear integer arithmetic, interval bounding, divisibility proofs, and loop guard elimination.
    - `04_DYNAMIC_SCHEDULING_AND_TILING.md`: Multi-dimensional hardware tiling (BM, BN, BK), Ping-Pong double-buffering overlap condition, timeline semaphores, and adaptive multi-core load balancing (Prefill row-split vs Decode column-split).
  - **Architecture, Instruction Sets, Storage & Data Movement Series (`docs/arch/`)**:
    - `01_CHIP_ARCHITECTURE_AND_INTERCONNECT.md`: Reticle limits, 2.5D CoWoS / 3D SoIC advanced packaging, inter-chip/die-to-die interconnects (UCIe, BoW, NVLink-C2C, CXL 3.0), 2D Mesh NoC packet routing, hardware multicast, and case studies (Tenstorrent, Groq, Cerebras).
    - `02_INSTRUCTION_SETS_AND_HARDWARE_INTERFACES.md`: Hybrid ISAs, RISC-V RV64GC scalar control plane, `.insn r` custom-0 systolic matrix instructions, 2D strided DMA descriptors with boundary clamping, and timeline semaphore registers.
    - `03_STORAGE_MEDIA_AND_MEMORY_HIERARCHY.md`: Exhaustive physical parameters of 3D DRAM (HBM3e/4), HBF High-Bandwidth Flash (read/write asymmetry & 4KB page alignment), LPDDR5X, CXL pooled memory, PIM near-memory bank engines, and on-chip SRAM.
    - `04_DATA_MOVEMENT_AND_SYNCHRONIZATION.md`: 6 hardware data mover primitives (1D/2D DMA, NoC Multicast, Gather/Scatter, Streaming FIFO, PIM Direct Reduce), transfer latency formula, credit-based circular buffers, and zero-copy strided views.

---

## [0.10.0] - 2026-11-23

### Added
- **Multi-Tier Memory Hierarchy Subsystem (`ir/memory_space.py`)**:
  - Implemented `MemorySpace` enum with modern & emerging media: `THREE_D_DRAM` (HBM3e/HBM4), `DRAM_HBM`, `HBF_FLASH` (High-Bandwidth Flash for massive MoE models), `LPDDR` (LPDDR5/5X), `CXL_EXPANSION`, `PIM_NEAR_MEMORY`, `L2_SHARED_SRAM`, `CORE_LOCAL_SRAM`, `REGISTER_FILE`, `WEIGHT_FIFO`.
  - Upgraded `MemoryTier` with physical characteristics: asymmetric read vs. write bandwidth (`read_bandwidth_bytes_cycle`, `write_bandwidth_bytes_cycle`), volatility/persistence (`is_volatile`), access alignment/page granularity (`alignment_bytes`), and supported in-situ PIM operations (`near_memory_ops`).
  - Implemented `MemoryHierarchy` with compiler middle-end placement policy (`find_optimal_placement`) automatically assigning static weights to HBF Flash, hot activations to 3D DRAM/L2 SRAM, and reduction candidates to PIM near-memory banks.
  - Formulated hardware data mover primitives (`DataMoverType`: 1D DMA, 2D Strided DMA, NoC Multicast, Gather/Scatter, Streaming FIFO, and `PIM_DIRECT_REDUCE` in-situ reduction).
- **Declarative Heterogeneous Target Architecture (`ir/target_desc.py`)**:
  - Implemented `ComputeEngine` and `EngineKind` (`SCALAR_CPU`, `SYSTOLIC_NPU`, `SIMD_VECTOR`, `FIXED_ASIC`, `PIM_ENGINE`).
  - Implemented `TargetArchitecture` with capability-driven operator router (`find_best_engine_for_op`) directing operators to optimal hardware units (Fast-path Fixed-ASIC routing, Systolic GEMM routing, PIM Near-Memory routing, and Scalar CPU fallback).
  - Built-in heterogeneous chip definitions:
    - `Zen_Hetero_SoC_V2`: 1x Host RV64 CPU, 4x Systolic NPU Cores, 1x Fixed RMSNorm ASIC, 1x Fixed Softmax ASIC, 4-tier memory, 2D DMA, NoC Multicast.
    - `Zen_Ultra_Hetero_Superchip`: 4x RV64 CPU Host Cores, 8x Systolic NPU Cores, 2x Fixed RMSNorm ASICs, 2x Fixed Softmax ASICs, 16x PIM In-Memory Bank Engines, 6-tier storage hierarchy (512GB HBF Flash, 32GB 3D DRAM, 128GB LPDDR5X, 16GB PIM, 2MB L2 SRAM, 64KB Scratchpad SRAM).
- **Heterogeneous Flow Dispatch Pass (`FlowDispatchPass`)**:
  - Upgraded executable and dispatch region generation with `target_engine`, `engine_kind`, and `queue_name` attributes.
  - Emitted multi-queue MLIR Flow dialect representation.
- **Documentation & Technical Specification**:
  - Created `docs/HETEROGENEOUS_MEMORY_AND_CHIP_SPEC.md`: Exhaustive architectural specification on heterogeneous memory hierarchy, DAE data movers, declarative SoC description, and deep comparative study with Tenstorrent Tensix, Google TPU Mosaic, Groq TSP, AMD Versal AIE, and Modular MAX.
- **Verification Suite**:
  - Created and expanded `test_hetero_architecture.py` covering multi-tier memory modeling, target architecture queries, capability-driven dispatch routing, heterogeneous Flow MLIR generation, end-to-end compilation, and ultra-heterogeneous SoC validation (6/6 phases passing 100%).

---

## [0.9.0] - 2026-11-23

### Added
- **Lightweight Autoregressive Inference Engine (`ZenInferenceEngine`)**:
  - Implemented dual-phase execution: Prefill Phase ($M = S$) for prompt ingestion and Decode Phase ($M = 1$) for bandwidth-optimized token generation.
  - Integrated `PagedKVCacheManager` for zero-fragmentation physical block table allocation in simulated HBM, adhering to ADR-4 ("KV cache as runtime concern, not compiler concern").
  - Implemented complete generation loop with token embedding lookup, LM head logit projection, and greedy/temperature sampling.
  - Implemented serving telemetry: Time-To-First-Token (TTFT), Time-Per-Output-Token (TPOT), inference throughput (tokens/s), and physical KV-cache utilization.
- **Verification Suite**:
  - Created `test_inference_engine.py` validating tokenizer roundtrip, multi-block paged KV-cache allocation, prefill/decode phases, autoregressive generation loop, and 100% zero-leak memory block reclamation across sessions (4/4 phases passing 100%).

---

## [0.8.0] - 2026-11-23

### Added
- **LLVM/MLIR-style Dynamic Pass Registry (`PassRegistry`)**:
  - Implemented `@register_pass` class decorator for modular, decoupled Pass registration.
  - Maintained pass metadata (`PassInfo`): CLI flag/name, implementation class, Dialect abstraction stage, aliases, and parameter schemas.
  - Added parameter signature introspection (`inspect.signature`) in `PassRegistry.create_pass()` to automatically filter keyword arguments according to each Pass constructor's accepted parameters.
  - Added self-documenting Markdown table generator: `PassRegistry.generate_table()`.
- **Textual Pipeline Specification & Parsing (`parse_pipeline`)**:
  - Supports string-based pipeline configuration, e.g. `"const-fold,h-fusion,fusion,dce"`.
  - Supports parameterized option blocks with typed auto-casting (int, float, bool, None, string): `"const-fold{sram_capacity_bytes=32768},h-fusion{min_siblings=3},fusion,dce"`.
  - Supports stripping outer MLIR module/function wrappers such as `builtin.module(...)` and `func.func(...)`.
- **Dynamic PassManager Pipeline Execution**:
  - Added `PassManager.add_pipeline(pipeline_spec, **default_kwargs)` and factory `PassManager.from_pipeline_string(...)`.
  - Exposed dynamic pipeline configuration in `AetherCompiler(pipeline="...")`.
- **Comprehensive Verification Suite**:
  - Created `test_pass_registry.py` testing pass discovery, aliases, option block parsing, pipeline execution, compiler driver integration, and Markdown table output (5/5 phases passing 100%).

---

## [0.7.0] - 2026-11-23

### Added
- **Compile-Time Static Shape Contracts**:
  - Added `ShapeMismatchError` with detailed diagnostic reports (e.g. `MatMul inner dimension mismatch: tensor 'a' with shape (32, 64) cannot multiply 'b' with shape (128, 32)`).
  - Enforced shape validation on `matmul`, `rmsnorm`, and `rope` operators.
- **General Multi-Rank Tensor Broadcasting**:
  - Implemented NumPy/PyTorch-standard trailing-aligned dimension broadcasting (`broadcast_shapes`).
  - Added multi-rank broadcasting support to reference numerical simulators `_ref_add` and `_ref_mul`.
- **Dead Code Elimination Pass (`DeadCodeEliminationPass`)**:
  - Reverse-reachability analysis starting from graph outputs, pruning unreachable or unused computation subgraphs.
- **Tile Boundary Clamping & Boundary-Safe 2D DMA**:
  - Emitted `actual_bm`, `actual_bn`, `actual_bk` boundary clamping calculations in freestanding C and RISC-V codegen to guarantee memory safety on unaligned/prime tensor shapes.
  - Implemented 2D strided DMA helper `npu_dma_async_2d` in emitted runtime kernels.
- **Adaptive Multi-Core Parallelism for LLM Decode Phase**:
  - Implemented auto-detection of decode phase ($M < 4$), transitioning parallel scheduling from row partitioning ($M$) to column partitioning ($N$) across all 4 NPU cores.
- **Verification Suite**:
  - Created `test_compiler_polish.py` verifying all 5 engineering polish phases.

---

## [0.6.0] - 2026-11-23

### Added
- **Dynamic Symbolic Constraint Solver (`SymInt`)**:
  - Implemented symbolic dimension AST: `SymVar`, `SymConst`, and composite `SymExpr` with operators `+`, `-`, `*`, `//`, `%`, and `ceil_div`.
  - Implemented algebraic identity simplification and constant folding (associativity, identity elements, neutral elements, annihilators).
- **Presburger-Style Arithmetic & Theorem Prover**:
  - Created `SymbolicConstraintSolver` with interval bounds inference ($[\min, \max]$) and linear inequality proofs (`can_prove_le`, `can_prove_gt`).
  - Added hardware invariant proofs (e.g. proving scratchpad tile memory $\le$ 16KB SRAM for all valid sequence lengths).
- **Mojo/MAX Tiling Loop-Guard Elimination**:
  - Implemented divisibility proofs (`eliminate_loop_guard`) to mathematically eliminate runtime branch boundary guards when tile size divides sequence dimension.
- **Dynamic Shape Propagation & Compilation**:
  - Enabled dynamic graph definition with symbolic sequence lengths (`S`) lowering from Relaxed MO (RMO) to concrete MO via `resolve_shapes()`.
  - Added multi-length dynamic execution verification across $S = 16, 64, 128$.
- **Verification Suite**:
  - Created `test_sym_int_solver.py` with 6/6 verification phases.

---

## [0.5.0] - 2026-11-23

### Added
- **Multi-Format Frontend Ingestion Framework**:
  - **Hugging Face SafeTensors Loader (`SafeTensorsReader` & `SafeTensorsWriter`)**: Binary parser reading 8-byte uint64 JSON header lengths, reconstructing tensor metadata, and memory-mapping raw float32 payload buffers.
  - **PyTorch 2.0 FX Graph Importer (`PyTorchFXImporter`)**: Ingestion bridge translating `torch.fx.GraphModule` node structures (`call_function`, `call_module`, `placeholder`, `output`) directly into `frontend.Graph` DAGs.
  - **Bidirectional MLIR Textual Parser (`MLIRParser`)**: High-level parser roundtripping MLIR Level 1 Graph Dialect text (`graph.matmul`, `graph.rmsnorm`, `graph.fused_*`) back into in-memory computation graphs.
- **Verification Suite**:
  - Created `test_frontend_ingestion.py` verifying SafeTensors storage precision, FX graph lowering, and MLIR bidirectional roundtrip.

---

## [0.4.0] - 2026-11-23

### Added
- **Standardized 4-Level MLIR Progressive Lowering Ladder**:
  - Standardized textual MLIR formatters across all compilation stages:
    - **Level 1**: `graph.*` High-Level Mathematical Graph Dialect
    - **Level 1.5**: `flow.*` IREE Workgroup & Dispatch Executable Dialect
    - **Level 2**: `tir.*` / `memref.*` TVM TensorIR Loop & Scratchpad Buffer Dialect
    - **Level 3**: `hal.*` Hardware Abstraction Layer & Stream Command Dialect
    - **Level 4**: `rv64.*` RISC-V Freestanding C & Custom-0 Coprocessor Assembly
- **Unified Pipeline Manager (`PassManager`)**:
  - Sequential execution of optimization passes with millisecond-level telemetry breakdown.
  - Implemented `--print-after-all` diagnostic intermediate representation dump support.
- **Unified Compiler Driver (`AetherCompiler`)**:
  - Encapsulated target hardware microarchitecture configuration, pass pipeline execution, code generation, and simulation into `AetherCompiler.compile()`.
  - Returned self-contained executable artifact (`CompiledArtifact`).

---

## [0.3.0] - 2026-11-23

### Added
- **Compile-Time Weight Pre-Packing (`ConstantFoldingAndPrepackPass`)**:
  - Reorganized weights into 4D blocked layout $[K/B_K, N/B_N, B_K, B_N]$ matching systolic array tile dimensions, converting multi-line strided DMA loads into contiguous burst transfers.
- **Horizontal QKV Operator Fusion (`HorizontalFusionPass`)**:
  - Detected and merged sibling GEMM projections consuming the same activation into single horizontal dispatches, eliminating 66.7% of activation DRAM read traffic in Multi-Head Attention.
- **Pattern-Based Vertical Operator Fusion (`OperatorFusionPass`)**:
  - Extensible pattern rewriter architecture with `FlashAttentionPattern`, `FusedAddRMSNormPattern`, `SwiGLUPattern`, `GeGLUPattern`, `MatMulAddReLUPattern`, and `MatMulAddPattern`.
- **Vector Loop Unrolling**:
  - Emitted `#pragma unroll(4)` on reduction loops in emitted C kernels.

---

## [0.2.0] - 2026-11-23

### Added
- **Multi-Model LLM Architecture Expansion**:
  - End-to-end support for **DeepSeek-V3** (Multi-Head Latent Attention & SwiGLU FFN).
  - End-to-end support for **Qwen 2.5** (Dual RMSNorm + QKV Projection + RoPE).
  - End-to-end support for **Google Gemma** (Normalized Attention Scaling & GeGLU Gated FFN).
  - End-to-end support for **LLaMA** & Dense **MLP**.
  - End-to-end support for **Hybrid Triton + TileLang** custom DSL kernel ingestion.
- **Hardware-Accurate NPU Microarchitecture Profiler (`NPUPerformanceProfiler`)**:
  - Modeled cycle-level execution metrics: systolic compute cycles, DMA memory stalls, DRAM traffic volume, arithmetic intensity (FLOP/Byte), and scratchpad double-buffering overlap.
- **Benchmark Suite (`benchmark.py`)**:
  - Automated comparative benchmarking against single-core unoptimized baselines.
  - Verified peak 2.40x acceleration and 49.7% physical memory reduction.

---

## [0.1.0] - 2026-11-23

### Added
- **Initial End-to-End AI Graph Compiler Framework**:
  - Frontend computation graph DAG (`frontend.Graph`, `Tensor`, `OpNode`, PyTorch-style `nn.Module`).
  - First-Fit Decreasing Dynamic Memory Planning Pass (`MemoryPlanningPass`) with lifetime interval reuse and zero-copy view aliasing.
  - Multi-Core Workgroup Dispatch Pass (`FlowDispatchPass`) inspired by IREE Flow.
  - Scratchpad Tiling & Software Pipelining Pass (`TilingAndPipelinePass`) inspired by TVM TensorIR.
  - Freestanding C and LLVM RISC-V 64-bit Custom-0 (`.insn r 11, ...`) coprocessor instruction code generator (`RiscvNpuCodeGenerator`).
  - Bit-exact numerical execution on virtual NPU simulator (`VirtualNPUSimulator`).
