// AetherCompiler NVPTX64 FlashAttention & Paged KV-Cache Kernels (9 kernels)

// ============================================================================
// Kernel 7: GPU On-Chip Shared-Memory Online-Softmax FlashAttention (Br=32, Bc=32)
// Inputs: Q[H, Sq, D], Kt[H, D, Sk], V[H, Sk, Dv], optional Mask[Sq, Sk]
// Output: O[H, Sq, Dv] — ZERO [H, Sq, Sk] HBM materialization!
// Grid: (ceil(Sq/32), H, 1), Block: (32, 1, 1) -> 1 warp (1 thread per query row)
// ============================================================================
__attribute__((address_space(3))) static float g_faS[32][33];

__attribute__((nvptx_kernel))
void aether_ptx_flash_attention_f32(const float *Q, i64 q_sh, i64 q_sr,
                                    const float *Kt, i64 kt_sh, i64 kt_sd,
                                    const float *V, i64 v_sh, i64 v_sr,
                                    const float *Mask, i64 m_sr, int has_mask,
                                    float *O, i64 o_sh, i64 o_sr,
                                    i64 H, i64 Sq, i64 Sk, i64 D, i64 Dv,
                                    float scale) {
  int i = __nvvm_read_ptx_sreg_tid_x(); // 0..31 (one query row per thread)
  i64 q0 = (i64)__nvvm_read_ptx_sreg_ctaid_x() * 32;
  i64 h = (i64)__nvvm_read_ptx_sreg_ctaid_y();
  if (h >= H) return;
  i64 q_row = q0 + i;
  int valid_q = (q_row < Sq);

  const float *qh = Q + h * q_sh;
  const float *kth = Kt + h * kt_sh;
  const float *vh = V + h * v_sh;
  float *oh = O + h * o_sh;

  // Initialize output row in global/L2 memory
  if (valid_q) {
    for (i64 d = 0; d < Dv; ++d) oh[q_row * o_sr + d] = 0.0f;
  }
  float m_i = -1.0e30f;
  float l_i = 0.0f;

  for (i64 k0 = 0; k0 < Sk; k0 += 32) {
    int bc_len = (int)((k0 + 32 <= Sk) ? 32 : (Sk - k0));
    float tile_max = -1.0e30f;

    // Phase 1: Compute scaled + masked QK^T tile [i, 0..bc_len) in on-chip .shared g_faS
    if (valid_q) {
      for (int j = 0; j < bc_len; ++j) {
        i64 k_col = k0 + j;
        float dot = 0.0f;
        for (i64 d = 0; d < D; ++d) {
          dot += qh[q_row * q_sr + d] * kth[d * kt_sd + k_col];
        }
        float sc = dot * scale;
        if (has_mask) sc += Mask[q_row * m_sr + k_col];
        g_faS[i][j] = sc;
        if (sc > tile_max) tile_max = sc;
      }

      // Phase 2: Online-Softmax Dao et al. recurrence + streaming P*V accumulation
      float m_new = (m_i > tile_max) ? m_i : tile_max;
      float alpha = ptx_exp_f32(m_i - m_new);
      float p_sum = 0.0f;
      for (int j = 0; j < bc_len; ++j) {
        float p = ptx_exp_f32(g_faS[i][j] - m_new);
        g_faS[i][j] = p;
        p_sum += p;
      }
      for (i64 d = 0; d < Dv; ++d) {
        float acc = oh[q_row * o_sr + d] * alpha;
        for (int j = 0; j < bc_len; ++j) {
          acc += g_faS[i][j] * vh[(k0 + j) * v_sr + d];
        }
        oh[q_row * o_sr + d] = acc;
      }
      l_i = l_i * alpha + p_sum;
      m_i = m_new;
    }
    __asm__ volatile("bar.sync 0;" ::: "memory");
  }

  // Phase 3: Final normalization O[q_row, :] /= l_i
  if (valid_q) {
    float inv_l = 1.0f / l_i;
    for (i64 d = 0; d < Dv; ++d) {
      oh[q_row * o_sr + d] *= inv_l;
    }
  }
}

// ============================================================================
// Kernel 10: Single-Launch Ragged Continuous Batching GPU PagedAttention
//
// Grid:  (total_q_tokens, num_q_heads, 1)
// Block: (32, 1, 1)  -- 1 warp per (ragged_query_token, query_head)
//
// Supports in ONE single GPU kernel launch:
//   - Mixed Prefill (variable-length chunks) + Decode (1 token) in one batch
//   - GQA (num_q_heads >= num_kv_heads)
//   - Paged KV block table indirection [num_seqs, max_blocks_per_seq]
//   - InferGen O(w) Sliding Window (window_tokens > 0) + evicted block (-1) skip
//   - Online-Softmax (Dao et al.) in registers with warp-shuffle reductions
// ============================================================================
__attribute__((address_space(3))) static float g_fdM[8];
__attribute__((address_space(3))) static float g_fdL[8];
__attribute__((address_space(3))) static float g_fdO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_ragged_paged_attention_f32(
    const float *Q,             // [total_q_tokens, num_q_heads, D]
    const float *K_slab,        // [num_blocks, num_kv_heads, block_size, D]
    const float *V_slab,        // [num_blocks, num_kv_heads, block_size, D]
    const int *block_tables,    // [num_seqs, max_blocks_per_seq]
    const int *seq_ids,         // [total_q_tokens]
    const int *q_positions,     // [total_q_tokens]
    float *O,                   // [total_q_tokens, num_q_heads, D]
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    int window_tokens,
    float scale) {
  // FlashDecoding 8-Warp Split-KV: Block = (32, 8, 1) = 256 threads per (q_idx, qh)
  int q_idx = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x(); // 0..31 along head_dim
  int wy = __nvvm_read_ptx_sreg_tid_y();   // 0..7 split-KV warp index

  int seq_id = seq_ids[q_idx];
  int q_pos = q_positions[q_idx];
  int group = num_q_heads / num_kv_heads;
  int kvh = qh / group;

  int start_pos = 0;
  if (window_tokens > 0 && q_pos >= window_tokens) {
    start_pos = q_pos - window_tokens + 1;
  }

  i64 q_base = ((i64)q_idx * (i64)num_q_heads + (i64)qh) * (i64)head_dim;
  const float *q_ptr = Q + q_base;
  float *o_ptr = O + q_base;

  // Support head_dim up to 256 in registers (8 floats/lane)
  float q_reg[8];
  float o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  i64 block_floats = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  const int *bt = block_tables + (i64)seq_id * (i64)max_blocks_per_seq;

  // Phase 1: 8 warps scan KV tokens in parallel (strided by 8)
  for (int t = start_pos + wy; t <= q_pos; t += 8) {
    int lb = t / block_size;
    int off = t - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    i64 kv_base = (i64)pb * block_floats +
                  ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
    const float *k_tok = K_slab + kv_base;
    const float *v_tok = V_slab + kv_base;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        part += q_reg[k] * k_tok[d];
      }
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        o_reg[k] = o_reg[k] * alpha + p * v_tok[d];
      }
    }
  }

  if (lane == 0) {
    g_fdM[wy] = m_i;
    g_fdL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) {
      g_fdO[wy][d] = o_reg[k];
    }
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  // Phase 2: Warp 0 merges all 8 partial online-softmax states exactly!
  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdL[w] > 0.0f && g_fdM[w] > m_global) m_global = g_fdM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          acc += g_fdO[w][d] * w_sc[w];
        }
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}

// ============================================================================
// Kernel 18: GPU Direct Paged KV-Cache Append (`aether_ptx_kv_append_f32`)
//
// Scatters ragged newly-projected K/V tokens directly into GPU-resident
// Paged KV Pool `K_slab` / `V_slab` [num_blocks, num_kv_heads, block_size, D]
// with ZERO host transfer!
// Grid:  (total_q, num_kv_heads, 1)
// Block: (head_dim, 1, 1)  (or stride loop if head_dim > 256)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_kv_append_f32(const float *K_new, const float *V_new,
                              float *K_slab, float *V_slab,
                              const int *block_tables,
                              const int *seq_ids,
                              const int *q_positions,
                              int num_kv_heads, int block_size,
                              int head_dim, int max_blocks_per_seq) {
  int qi = __nvvm_read_ptx_sreg_ctaid_x();
  int kvh = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int ntid = __nvvm_read_ptx_sreg_ntid_x();

  int sid = seq_ids[qi];
  int pos = q_positions[qi];
  int lb = pos / block_size;
  int off = pos - lb * block_size;
  int pb = block_tables[(i64)sid * (i64)max_blocks_per_seq + (i64)lb];
  if (pb < 0) return;

  i64 block_floats = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  i64 dst_base = (i64)pb * block_floats +
                 ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
  i64 src_base = ((i64)qi * (i64)num_kv_heads + (i64)kvh) * (i64)head_dim;

  for (int d = tid; d < head_dim; d += ntid) {
    K_slab[dst_base + d] = K_new[src_base + d];
    V_slab[dst_base + d] = V_new[src_base + d];
  }
}

// ============================================================================
// Route G+ Kernel 25: Fused QKV-Slice NeoX RoPE + Native BF16 Paged KV Append!
//   Reads concatenated QKV[total_q, q_dim + 2*kv_dim] (output of 1 fused QKV GEMM!),
//   applies RoPE to Q (writes Q_out[total_q, q_dim]), applies RoPE to K & casts K,V
//   directly into BF16 Paged KV Pool `K_slab_bf16` / `V_slab_bf16` in ONE kernel!
//   Grid:  (total_q, num_q_heads + num_kv_heads, 1)
//   Block: (head_dim / 2, 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_rope_and_kv_append_bf16(
    const float *QKV_concat,
    float *Q_out,
    u16 *K_slab_bf16,
    u16 *V_slab_bf16,
    const float *cos_tab,
    const float *sin_tab,
    const int *block_tables,
    const int *seq_ids,
    const int *q_positions,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq) {
  int qi = __nvvm_read_ptx_sreg_ctaid_x();
  int hid = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int half = head_dim >> 1;
  if (tid >= half) return;

  int pos = q_positions[qi];
  float c = cos_tab[(i64)pos * (i64)half + (i64)tid];
  float s = sin_tab[(i64)pos * (i64)half + (i64)tid];

  i64 q_dim = (i64)num_q_heads * (i64)head_dim;
  i64 kv_dim = (i64)num_kv_heads * (i64)head_dim;
  i64 qkv_stride = q_dim + 2 * kv_dim;
  const float *row = QKV_concat + (i64)qi * qkv_stride;

  if (hid < num_q_heads) {
    const float *qsrc = row + (i64)hid * (i64)head_dim;
    float *qdst = Q_out + ((i64)qi * (i64)num_q_heads + (i64)hid) * (i64)head_dim;
    float x0 = qsrc[tid], x1 = qsrc[tid + half];
    qdst[tid] = x0 * c - x1 * s;
    qdst[tid + half] = x1 * c + x0 * s;
  } else {
    int kvh = hid - num_q_heads;
    int sid = seq_ids[qi];
    int lb = pos / block_size;
    int off = pos - lb * block_size;
    int pb = block_tables[(i64)sid * (i64)max_blocks_per_seq + (i64)lb];
    if (pb < 0) return;

    const float *ksrc = row + q_dim + (i64)kvh * (i64)head_dim;
    const float *vsrc = row + q_dim + kv_dim + (i64)kvh * (i64)head_dim;
    i64 block_elems = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
    i64 dst_base = (i64)pb * block_elems +
                   ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;

    float k0 = ksrc[tid], k1 = ksrc[tid + half];
    K_slab_bf16[dst_base + tid] = ptx_f32_to_bf16(k0 * c - k1 * s);
    K_slab_bf16[dst_base + tid + half] = ptx_f32_to_bf16(k1 * c + k0 * s);
    V_slab_bf16[dst_base + tid] = ptx_f32_to_bf16(vsrc[tid]);
    V_slab_bf16[dst_base + tid + half] = ptx_f32_to_bf16(vsrc[tid + half]);
  }
}

// ============================================================================
// Route G+ Kernel 26: 8-Warp FlashDecoding Ragged PagedAttention on NATIVE BF16 KV!
//   - Cuts KV Cache VRAM & HBM3e bandwidth by 2x vs FP32 KV!
//   - Directly writes F32 (out_mode=0), BF16 (out_mode=1), or FP8 (out_mode=2)
//     so O-Proj Tensor Core MMA needs ZERO cast kernel!
// ============================================================================
__attribute__((address_space(3))) static float g_fdBfM[8];
__attribute__((address_space(3))) static float g_fdBfL[8];
__attribute__((address_space(3))) static float g_fdBfO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_ragged_paged_attention_bf16(
    const float *Q,
    const u16 *K_slab_bf16,
    const u16 *V_slab_bf16,
    const int *block_tables,
    const int *seq_ids,
    const int *q_positions,
    float *O_f32,
    void *O_low,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    int window_tokens,
    float scale,
    int out_mode) {
  int q_idx = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();

  int seq_id = seq_ids[q_idx];
  int q_pos = q_positions[q_idx];
  int group = num_q_heads / num_kv_heads;
  int kvh = qh / group;
  int start_pos = (window_tokens > 0 && q_pos >= window_tokens) ? (q_pos - window_tokens + 1) : 0;

  i64 q_base = ((i64)q_idx * (i64)num_q_heads + (i64)qh) * (i64)head_dim;
  const float *q_ptr = Q + q_base;

  float q_reg[8], o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  i64 block_elems = (i64)num_kv_heads * (i64)block_size * (i64)head_dim;
  const int *bt = block_tables + (i64)seq_id * (i64)max_blocks_per_seq;

  for (int t = start_pos + wy; t <= q_pos; t += 8) {
    int lb = t / block_size;
    int off = t - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    i64 kv_base = (i64)pb * block_elems +
                  ((i64)kvh * (i64)block_size + (i64)off) * (i64)head_dim;
    const u16 *k_tok = K_slab_bf16 + kv_base;
    const u16 *v_tok = V_slab_bf16 + kv_base;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) part += q_reg[k] * ptx_bf16_to_f32(k_tok[d]);
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p * ptx_bf16_to_f32(v_tok[d]);
    }
  }

  if (lane == 0) {
    g_fdBfM[wy] = m_i;
    g_fdBfL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdBfO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdBfL[w] > 0.0f && g_fdBfM[w] > m_global) m_global = g_fdBfM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdBfL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdBfM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdBfL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdBfO[w][d] * w_sc[w];
        float val = acc * inv_l;
        if (out_mode == 0) O_f32[q_base + d] = val;
        else if (out_mode == 1) ((u16 *)O_low)[q_base + d] = ptx_f32_to_bf16(val);
        else ((u8 *)O_low)[q_base + d] = ptx_f32_to_fp8_e4m3_rn(val);
      }
    }
  }
}


// ============================================================================
// Route H Kernel 27: MLIR `aether.paged_kv_write` Direct GPU Kernel
//   Layout matches Midend `LowerPagedKVWriteOp` exactly:
//     K, V:       [num_tokens, n_kv, head_dim]
//     K_c, V_c:   [num_blocks, block_size, n_kv, head_dim]
//     slot_map:   [num_tokens] (i32; <0 skipped!)
//   Grid:  (num_tokens, n_kv, 1)
//   Block: (min(head_dim, 256), 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_kv_write_f32(
    const float *K, i64 k_st, i64 k_sh,
    const float *V, i64 v_st, i64 v_sh,
    float *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    float *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *slot_mapping,
    int num_tokens, int n_kv, int block_size, int head_dim) {
  int t = __nvvm_read_ptx_sreg_ctaid_x();
  int h = __nvvm_read_ptx_sreg_ctaid_y();
  int tid = __nvvm_read_ptx_sreg_tid_x();
  int ntid = __nvvm_read_ptx_sreg_ntid_x();
  if (t >= num_tokens || h >= n_kv) return;

  int slot = slot_mapping[t];
  if (slot < 0) return;
  int blk = slot / block_size;
  int off = slot - blk * block_size;

  i64 src_k = (i64)t * k_st + (i64)h * k_sh;
  i64 src_v = (i64)t * v_st + (i64)h * v_sh;
  i64 dst_k = (i64)blk * kc_sb + (i64)off * kc_so + (i64)h * kc_sh;
  i64 dst_v = (i64)blk * vc_sb + (i64)off * vc_so + (i64)h * vc_sh;

  for (int d = tid; d < head_dim; d += ntid) {
    K_cache[dst_k + d] = K[src_k + d];
    V_cache[dst_v + d] = V[src_v + d];
  }
}

// ============================================================================
// Route H Kernel 28: MLIR `aether.paged_attention` 8-Warp FlashDecoding GPU Kernel
//   Layout matches Midend `LowerPagedAttentionOp` exactly:
//     Q, Out:     [num_tokens, n_heads, head_dim]
//     K_c, V_c:   [num_blocks, block_size, n_kv, head_dim]
//     block_tbl:  [num_seqs, max_blocks] (i32)
//     ctx_lens:   [num_seqs] (i32)
//     cu_seqlens: [num_seqs + 1] (i32)
//   Grid:  (num_tokens, n_heads, 1)
//   Block: (32, 8, 1) -- 8-Warp FlashDecoding Split-KV + Online-Softmax Merge!
// ============================================================================
__attribute__((address_space(3))) static float g_fdMlirM[8];
__attribute__((address_space(3))) static float g_fdMlirL[8];
__attribute__((address_space(3))) static float g_fdMlirO[8][256];

__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_attention_f32(
    const float *Q, i64 q_st, i64 q_sh,
    const float *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    const float *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *block_tables, i64 bt_sr,
    const int *context_lens,
    const int *cu_seqlens_q,
    float *Out, i64 o_st, i64 o_sh,
    int num_tokens, int num_seqs, int n_heads, int n_kv,
    int block_size, int head_dim, float scale, int is_causal) {
  int tok = __nvvm_read_ptx_sreg_ctaid_x();
  int qh = __nvvm_read_ptx_sreg_ctaid_y();
  int lane = __nvvm_read_ptx_sreg_tid_x();
  int wy = __nvvm_read_ptx_sreg_tid_y();
  if (tok >= num_tokens || qh >= n_heads) return;

  // Locate owning sequence `s` such that cu_seqlens_q[s] <= tok < cu_seqlens_q[s+1]
  int seq_id = 0;
  int q_start = 0, q_len = 1;
  for (int s = 0; s < num_seqs; ++s) {
    int st = cu_seqlens_q[s];
    int en = cu_seqlens_q[s + 1];
    if (tok >= st && tok < en) {
      seq_id = s;
      q_start = st;
      q_len = en - st;
      break;
    }
  }
  int qi = tok - q_start;
  int ctx_len = context_lens[seq_id];
  int max_k = ctx_len;
  if (is_causal) {
    int bound = (ctx_len - q_len) + qi + 1;
    if (bound < max_k) max_k = bound;
  }
  int kvh = qh / (n_heads / n_kv);

  const float *q_ptr = Q + (i64)tok * q_st + (i64)qh * q_sh;
  float *o_ptr = Out + (i64)tok * o_st + (i64)qh * o_sh;

  float q_reg[8], o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  const int *bt = block_tables + (i64)seq_id * bt_sr;

  for (int pos = wy; pos < max_k; pos += 8) {
    int lb = pos / block_size;
    int off = pos - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;

    const float *k_tok = K_cache + (i64)pb * kc_sb + (i64)off * kc_so + (i64)kvh * kc_sh;
    const float *v_tok = V_cache + (i64)pb * vc_sb + (i64)off * vc_so + (i64)kvh * vc_sh;

    float part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) part += q_reg[k] * k_tok[d];
    }
    float score = ptx_warp_reduce_sum(part) * scale;

    float m_new = (score > m_i) ? score : m_i;
    float alpha = ptx_exp_f32(m_i - m_new);
    float p = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p * v_tok[d];
    }
  }

  if (lane == 0) {
    g_fdMlirM[wy] = m_i;
    g_fdMlirL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdMlirO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f && g_fdMlirM[w] > m_global) m_global = g_fdMlirM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdMlirM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdMlirL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdMlirO[w][d] * w_sc[w];
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}

// ============================================================================
// Kernel 33: Native BF16 MLIR 4D PagedKVWrite
//            Converts FP32 K/V [num_tokens, n_kv, hd] -> BF16 K/V cache
//            [num_blocks, block_size, n_kv, hd] (50% VRAM, 2x KV bandwidth!)
//            Grid: (num_tokens, n_kv, 1), Block: (min(hd, 256), 1, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_kv_write_bf16(
    const float *K, i64 k_st, i64 k_sh,
    const float *V, i64 v_st, i64 v_sh,
    u16 *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    u16 *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *slot_mapping,
    int num_tokens, int n_kv, int block_size, int head_dim) {
  int t = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int h = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int tid = (int)__nvvm_read_ptx_sreg_tid_x();
  if (t >= num_tokens || h >= n_kv) return;
  int slot = slot_mapping[t];
  if (slot < 0) return;
  int blk = slot / block_size;
  int off = slot - blk * block_size;
  const float *ks = K + (i64)t * k_st + (i64)h * k_sh;
  const float *vs = V + (i64)t * v_st + (i64)h * v_sh;
  u16 *kd = K_cache + (i64)blk * kc_sb + (i64)off * kc_so + (i64)h * kc_sh;
  u16 *vd = V_cache + (i64)blk * vc_sb + (i64)off * vc_so + (i64)h * vc_sh;
  for (int d = tid; d < head_dim; d += 256) {
    kd[d] = ptx_f32_to_bf16(ks[d]);
    vd[d] = ptx_f32_to_bf16(vs[d]);
  }
}

// ============================================================================
// Kernel 34: 8-Warp FlashDecoding Split-KV GQA PagedAttention over BF16 4D KV
//            Grid: (num_tokens, n_heads, 1), Block: (32, 8, 1)
// ============================================================================
__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_attention_bf16(
    const float *Q, i64 q_st, i64 q_sh,
    const u16 *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    const u16 *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *block_tables, i64 bt_sr,
    const int *context_lens,
    const int *cu_seqlens_q,
    float *O, i64 o_st, i64 o_sh,
    int num_tokens, int num_seqs, int n_heads, int n_kv,
    int block_size, int head_dim, float scale, int is_causal) {
  int tok = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int h = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int lane = (int)__nvvm_read_ptx_sreg_tid_x();
  int wy = (int)__nvvm_read_ptx_sreg_tid_y();
  if (tok >= num_tokens || h >= n_heads) return;

  int seq = 0;
  for (int s = 0; s < num_seqs; ++s) {
    if (tok >= cu_seqlens_q[s] && tok < cu_seqlens_q[s + 1]) {
      seq = s;
      break;
    }
  }
  int q_start = cu_seqlens_q[seq];
  int q_end = cu_seqlens_q[seq + 1];
  int q_len = q_end - q_start;
  int qi = tok - q_start;
  int ctx_len = context_lens[seq];
  int max_k = is_causal ? (ctx_len - q_len + qi + 1) : ctx_len;
  if (max_k > ctx_len) max_k = ctx_len;
  if (max_k < 0) max_k = 0;

  int gqa_group = n_heads / n_kv;
  int kv_h = h / gqa_group;
  const float *q_ptr = Q + (i64)tok * q_st + (i64)h * q_sh;
  const int *bt = block_tables + (i64)seq * bt_sr;
  float *o_ptr = O + (i64)tok * o_st + (i64)h * o_sh;

  float q_reg[8];
  float o_reg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -1.0e30f;
  float l_i = 0.0f;
  for (int pos = wy; pos < max_k; pos += 8) {
    int lb = pos / block_size;
    int bo = pos - lb * block_size;
    int pb = bt[lb];
    if (pb < 0) continue;
    const u16 *k_ptr = K_cache + (i64)pb * kc_sb + (i64)bo * kc_so + (i64)kv_h * kc_sh;
    const u16 *v_ptr = V_cache + (i64)pb * vc_sb + (i64)bo * vc_so + (i64)kv_h * vc_sh;
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) dot += q_reg[k] * ptx_bf16_to_f32(k_ptr[d]);
    }
    float score = ptx_warp_reduce_sum(dot) * scale;
    float m_new = (score > m_i) ? score : m_i;
    float alpha = (l_i > 0.0f) ? ptx_exp_f32(m_i - m_new) : 0.0f;
    float p_val = ptx_exp_f32(score - m_new);
    l_i = l_i * alpha + p_val;
    m_i = m_new;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) o_reg[k] = o_reg[k] * alpha + p_val * ptx_bf16_to_f32(v_ptr[d]);
    }
  }

  if (lane == 0) {
    g_fdMlirM[wy] = m_i;
    g_fdMlirL[wy] = l_i;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int d = lane + k * 32;
    if (d < head_dim) g_fdMlirO[wy][d] = o_reg[k];
  }
  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy == 0) {
    float m_global = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f && g_fdMlirM[w] > m_global) m_global = g_fdMlirM[w];
    }
    float w_sc[8];
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (g_fdMlirL[w] > 0.0f) {
        float sc = ptx_exp_f32(g_fdMlirM[w] - m_global);
        w_sc[w] = sc;
        l_global += g_fdMlirL[w] * sc;
      } else {
        w_sc[w] = 0.0f;
      }
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int d = lane + k * 32;
      if (d < head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += g_fdMlirO[w][d] * w_sc[w];
        o_ptr[d] = acc * inv_l;
      }
    }
  }
}


// ============================================================================
// Kernel 38: ZERO-SPILL GQA-Grouped Vectorized (256B Coalesced) BF16 PagedAttention (hd=128)
//   - Pure scalar register fast-path for gqa==2 (Qwen3) & gqa==4 (Llama3) -> 0 B local spill!
//   - Grid: (num_tokens, n_kv, 1), Block: (32, 8, 1) -> 512 CTAs at B=64, 2x less KV HBM traffic!
//   - Contiguous per-warp KV block slicing -> zero inner integer div & zero per-token bt[] loads!
// ============================================================================
__attribute__((address_space(3))) static float g_gqaM[4][4];
__attribute__((address_space(3))) static float g_gqaL[4][4];
__attribute__((address_space(3), aligned(16))) static float g_gqaO[4][4][128];

__attribute__((nvptx_kernel))
void aether_ptx_mlir_paged_attention_bf16_gqa128(
    const float *Q, i64 q_st, i64 q_sh,
    const u16 *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    const u16 *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *block_tables, i64 bt_sr,
    const int *context_lens,
    const int *cu_seqlens_q,
    float *O, i64 o_st, i64 o_sh,
    u8 *O_fp8,
    int num_tokens, int num_seqs, int n_heads, int n_kv,
    int block_size, float scale, int is_causal) {
  int tok = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int kv_h = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int lane = (int)__nvvm_read_ptx_sreg_tid_x();
  int wy = (int)__nvvm_read_ptx_sreg_tid_y();
  if (tok >= num_tokens || kv_h >= n_kv) return;

  int seq = tok;
  int q_len = 1, qi = 0;
  if (num_tokens != num_seqs) {
    seq = 0;
    for (int s = 0; s < num_seqs; ++s) {
      int s0 = cu_seqlens_q[s];
      int s1 = cu_seqlens_q[s + 1];
      if (tok >= s0 && tok < s1) {
        seq = s; q_len = s1 - s0; qi = tok - s0; break;
      }
    }
  }
  int ctx_len = context_lens[seq];
  int max_k = is_causal ? (ctx_len - q_len + qi + 1) : ctx_len;
  if (max_k > ctx_len) max_k = ctx_len;
  if (max_k < 0) max_k = 0;

  int gqa = n_heads / n_kv;
  int h_base = kv_h * gqa;
  int d4 = lane * 4;
  const int *bt = block_tables + (i64)seq * bt_sr;

  float scale_l2 = scale * 1.4426950408889634f;
  int chunk = (max_k + 3) >> 2;
  int p0 = wy * chunk;
  int p1 = p0 + chunk;
  if (p1 > max_k) p1 = max_k;

  // Specialized zero-spill scalar-register path for gqa == 2 (Qwen3!)
  if (gqa == 2) {
    f32x4 q0 = *(const f32x4 *)(Q + (i64)tok * q_st + (i64)(h_base + 0) * q_sh + d4);
    f32x4 q1 = *(const f32x4 *)(Q + (i64)tok * q_st + (i64)(h_base + 1) * q_sh + d4);
    q0.x *= scale_l2; q0.y *= scale_l2; q0.z *= scale_l2; q0.w *= scale_l2;
    q1.x *= scale_l2; q1.y *= scale_l2; q1.z *= scale_l2; q1.w *= scale_l2;
    f32x4 o0 = {0.0f, 0.0f, 0.0f, 0.0f};
    f32x4 o1 = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;

    int pos = p0;
    while (pos < p1) {
      int lb = pos / block_size;
      int bo = pos - lb * block_size;
      int pb = bt[lb];
      int blk_end = (lb + 1) * block_size;
      if (blk_end > p1) blk_end = p1;
      int steps = blk_end - pos;
      pos = blk_end;
      if (pb < 0) continue;

      const u16 *kp = K_cache + (i64)pb * kc_sb + (i64)bo * kc_so + (i64)kv_h * kc_sh + d4;
      const u16 *vp = V_cache + (i64)pb * vc_sb + (i64)bo * vc_so + (i64)kv_h * vc_sh + d4;
      int st = 0;
      if (steps >= 2) {
        // Software-pipelined 2-token K/V prefetch: overlap next-pair HBM loads with warp shfl + ex2!
        u32x2 kr0 = *(const u32x2 *)kp;
        u32x2 kr1 = *(const u32x2 *)(kp + kc_so);
        u32x2 vr0 = *(const u32x2 *)vp;
        u32x2 vr1 = *(const u32x2 *)(vp + vc_so);
        kp += kc_so * 2;
        vp += vc_so * 2;
        for (; st + 1 < steps; st += 2) {
          u32x2 nkr0 = kr0, nkr1 = kr1, nvr0 = vr0, nvr1 = vr1;
          if (st + 3 < steps) {
            nkr0 = *(const u32x2 *)kp;
            nkr1 = *(const u32x2 *)(kp + kc_so);
            nvr0 = *(const u32x2 *)vp;
            nvr1 = *(const u32x2 *)(vp + vc_so);
            kp += kc_so * 2;
            vp += vc_so * 2;
          }
          f32x4 kv0 = ptx_bf16x4_to_f32x4(kr0);
          f32x4 kv1 = ptx_bf16x4_to_f32x4(kr1);
          float s00 = ptx_warp_reduce_sum(q0.x * kv0.x + q0.y * kv0.y + q0.z * kv0.z + q0.w * kv0.w);
          float s01 = ptx_warp_reduce_sum(q0.x * kv1.x + q0.y * kv1.y + q0.z * kv1.z + q0.w * kv1.w);
          float s10 = ptx_warp_reduce_sum(q1.x * kv0.x + q1.y * kv0.y + q1.z * kv0.z + q1.w * kv0.w);
          float s11 = ptx_warp_reduce_sum(q1.x * kv1.x + q1.y * kv1.y + q1.z * kv1.z + q1.w * kv1.w);

          f32x4 vv0 = ptx_bf16x4_to_f32x4(vr0);
          f32x4 vv1 = ptx_bf16x4_to_f32x4(vr1);

          float m0t = (s00 > s01) ? s00 : s01;
          float m0n = (m0t > m0) ? m0t : m0;
          float a0 = (l0 > 0.0f) ? ptx_ex2_f32(m0 - m0n) : 0.0f;
          float e00 = ptx_ex2_f32(s00 - m0n);
          float e01 = ptx_ex2_f32(s01 - m0n);
          l0 = l0 * a0 + e00 + e01; m0 = m0n;
          o0.x = o0.x * a0 + e00 * vv0.x + e01 * vv1.x;
          o0.y = o0.y * a0 + e00 * vv0.y + e01 * vv1.y;
          o0.z = o0.z * a0 + e00 * vv0.z + e01 * vv1.z;
          o0.w = o0.w * a0 + e00 * vv0.w + e01 * vv1.w;

          float m1t = (s10 > s11) ? s10 : s11;
          float m1n = (m1t > m1) ? m1t : m1;
          float a1 = (l1 > 0.0f) ? ptx_ex2_f32(m1 - m1n) : 0.0f;
          float e10 = ptx_ex2_f32(s10 - m1n);
          float e11 = ptx_ex2_f32(s11 - m1n);
          l1 = l1 * a1 + e10 + e11; m1 = m1n;
          o1.x = o1.x * a1 + e10 * vv0.x + e11 * vv1.x;
          o1.y = o1.y * a1 + e10 * vv0.y + e11 * vv1.y;
          o1.z = o1.z * a1 + e10 * vv0.z + e11 * vv1.z;
          o1.w = o1.w * a1 + e10 * vv0.w + e11 * vv1.w;

          kr0 = nkr0; kr1 = nkr1; vr0 = nvr0; vr1 = nvr1;
        }
      }
      for (; st < steps; ++st) {
        f32x4 kv = ptx_bf16x4_to_f32x4(*(const u32x2 *)kp);
        f32x4 vv = ptx_bf16x4_to_f32x4(*(const u32x2 *)vp);
        kp += kc_so; vp += vc_so;
        float s0 = ptx_warp_reduce_sum(q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w);
        float s1 = ptx_warp_reduce_sum(q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w);
        float m0n = (s0 > m0) ? s0 : m0;
        float a0 = (l0 > 0.0f) ? ptx_ex2_f32(m0 - m0n) : 0.0f;
        float e0 = ptx_ex2_f32(s0 - m0n);
        l0 = l0 * a0 + e0; m0 = m0n;
        o0.x = o0.x * a0 + e0 * vv.x; o0.y = o0.y * a0 + e0 * vv.y;
        o0.z = o0.z * a0 + e0 * vv.z; o0.w = o0.w * a0 + e0 * vv.w;
        float m1n = (s1 > m1) ? s1 : m1;
        float a1 = (l1 > 0.0f) ? ptx_ex2_f32(m1 - m1n) : 0.0f;
        float e1 = ptx_ex2_f32(s1 - m1n);
        l1 = l1 * a1 + e1; m1 = m1n;
        o1.x = o1.x * a1 + e1 * vv.x; o1.y = o1.y * a1 + e1 * vv.y;
        o1.z = o1.z * a1 + e1 * vv.z; o1.w = o1.w * a1 + e1 * vv.w;
      }
    }

    if (lane == 0) {
      g_gqaM[wy][0] = m0; g_gqaL[wy][0] = l0;
      g_gqaM[wy][1] = m1; g_gqaL[wy][1] = l1;
    }
    *(f32x4 __attribute__((address_space(3))) *)(&g_gqaO[wy][0][d4]) = o0;
    *(f32x4 __attribute__((address_space(3))) *)(&g_gqaO[wy][1][d4]) = o1;
  } else {
    // General zero-spill path for gqa == 1, 3, 4 (processes each head in scalar regs)
    for (int g = 0; g < gqa; ++g) {
      f32x4 q0 = *(const f32x4 *)(Q + (i64)tok * q_st + (i64)(h_base + g) * q_sh + d4);
      f32x4 o0 = {0.0f, 0.0f, 0.0f, 0.0f};
      float m0 = -1.0e30f, l0 = 0.0f;
      int pos = p0;
      while (pos < p1) {
        int lb = pos / block_size;
        int bo = pos - lb * block_size;
        int pb = bt[lb];
        int blk_end = (lb + 1) * block_size;
        if (blk_end > p1) blk_end = p1;
        int steps = blk_end - pos;
        pos = blk_end;
        if (pb < 0) continue;
        const u16 *kp = K_cache + (i64)pb * kc_sb + (i64)bo * kc_so + (i64)kv_h * kc_sh + d4;
        const u16 *vp = V_cache + (i64)pb * vc_sb + (i64)bo * vc_so + (i64)kv_h * vc_sh + d4;
        for (int st = 0; st < steps; ++st) {
          f32x4 kv = ptx_bf16x4_to_f32x4(*(const u32x2 *)kp);
          f32x4 vv = ptx_bf16x4_to_f32x4(*(const u32x2 *)vp);
          kp += kc_so; vp += vc_so;
          float d0 = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
          float s0 = ptx_warp_reduce_sum(d0) * scale_l2;
          float m0n = (s0 > m0) ? s0 : m0;
          float a0 = (l0 > 0.0f) ? ptx_ex2_f32(m0 - m0n) : 0.0f;
          float e0 = ptx_ex2_f32(s0 - m0n);
          l0 = l0 * a0 + e0; m0 = m0n;
          o0.x = o0.x * a0 + e0 * vv.x; o0.y = o0.y * a0 + e0 * vv.y;
          o0.z = o0.z * a0 + e0 * vv.z; o0.w = o0.w * a0 + e0 * vv.w;
        }
      }
      if (lane == 0) { g_gqaM[wy][g] = m0; g_gqaL[wy][g] = l0; }
      *(f32x4 __attribute__((address_space(3))) *)(&g_gqaO[wy][g][d4]) = o0;
    }
  }

  __asm__ volatile("bar.sync 0;" ::: "memory");

  if (wy < gqa) {
    int g = wy;
    float mg = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (g_gqaL[w][g] > 0.0f && g_gqaM[w][g] > mg) mg = g_gqaM[w][g];
    }
    float lg = 0.0f;
    f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (g_gqaL[w][g] > 0.0f) {
        float sc = ptx_ex2_f32(g_gqaM[w][g] - mg);
        lg += g_gqaL[w][g] * sc;
        f32x4 tmp = *(const f32x4 __attribute__((address_space(3))) *)(&g_gqaO[w][g][d4]);
        acc.x += tmp.x * sc; acc.y += tmp.y * sc; acc.z += tmp.z * sc; acc.w += tmp.w * sc;
      }
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    i64 out_off = (i64)tok * o_st + (i64)(h_base + g) * o_sh + d4;
    *(f32x4 *)(O + out_off) = acc;
    if (O_fp8) *(u32 *)(O_fp8 + out_off) = ptx_f32x4_to_fp8x4(acc);
  }
}


// ============================================================================
// Kernel 43: Fused Q/K 3D RMSNorm + NeoX RoPE + BF16/F32 Paged KV Write
//   - Collapses 5 kernels/layer (Q-Norm, K-Norm, Q-RoPE, K-RoPE, KV-Write) -> 1!
//   - Grid: (num_tokens, n_q + n_kv, 1), Block: (half_hd, 1, 1) [64 threads for hd=128]
//   - Zero intermediate Q_norm / K_norm / K_rot global memory traffic!
// ============================================================================
__attribute__((address_space(3))) static float g_qkSsq[8];

__attribute__((nvptx_kernel))
void aether_ptx_fused_qk_norm_rope_kv_write(
    const float *Q_in, i64 q_st, i64 q_sh, const float *Wq,
    const float *K_in, i64 k_st, i64 k_sh, const float *Wk,
    const float *V_in, i64 v_st, i64 v_sh,
    const void *positions, int is_i64,
    void *K_cache, i64 kc_sb, i64 kc_so, i64 kc_sh,
    void *V_cache, i64 vc_sb, i64 vc_so, i64 vc_sh,
    const int *slot_mapping,
    float *Q_out, i64 qo_st, i64 qo_sh,
    int num_tokens, int n_q, int n_kv, int block_size, int head_dim,
    float eps, float rope_theta, int kv_is_bf16) {
  int t = (int)__nvvm_read_ptx_sreg_ctaid_x();
  int bh = (int)__nvvm_read_ptx_sreg_ctaid_y();
  int i = (int)__nvvm_read_ptx_sreg_tid_x();
  int half = head_dim >> 1;
  if (t >= num_tokens || bh >= (n_q + n_kv) || i >= half) return;

  int wid = i >> 5;
  int lane = i & 31;
  int nwarps = (half + 31) >> 5;

  const float *src;
  const float *w;
  int is_q = (bh < n_q);
  int h = is_q ? bh : (bh - n_q);
  if (is_q) {
    src = Q_in + (i64)t * q_st + (i64)h * q_sh;
    w = Wq;
  } else {
    src = K_in + (i64)t * k_st + (i64)h * k_sh;
    w = Wk;
  }

  float x0 = src[i];
  float x1 = src[i + half];
  float ssq = ptx_warp_reduce_sum(x0 * x0 + x1 * x1);
  if (lane == 0) g_qkSsq[wid] = ssq;
  __asm__ volatile("bar.sync 0;" ::: "memory");

  float tot = 0.0f;
  for (int wi = 0; wi < nwarps; ++wi) tot += g_qkSsq[wi];
  float inv_rms = ptx_rsqrt_f32(tot / (float)head_dim + eps);

  float n0 = x0 * inv_rms * w[i];
  float n1 = x1 * inv_rms * w[i + half];

  i64 pos = is_i64 ? ((const i64 *)positions)[t] : (i64)((const int *)positions)[t];
  float exp_arg = -((float)(2 * i) / (float)head_dim) * ptx_lg2_f32(rope_theta);
  float angle = (float)pos * ptx_ex2_f32(exp_arg);
  float c = ptx_cos_f32(angle);
  float s = ptx_sin_f32(angle);
  float r0 = n0 * c - n1 * s;
  float r1 = n1 * c + n0 * s;

  if (is_q) {
    float *qd = Q_out + (i64)t * qo_st + (i64)h * qo_sh;
    qd[i] = r0;
    qd[i + half] = r1;
  } else {
    int slot = slot_mapping[t];
    if (slot < 0) return;
    int blk = slot / block_size;
    int off = slot - blk * block_size;
    const float *vs = V_in + (i64)t * v_st + (i64)h * v_sh;
    float v0 = vs[i];
    float v1 = vs[i + half];
    i64 koff = (i64)blk * kc_sb + (i64)off * kc_so + (i64)h * kc_sh;
    i64 voff = (i64)blk * vc_sb + (i64)off * vc_so + (i64)h * vc_sh;
    if (kv_is_bf16) {
      u16 *kd = (u16 *)K_cache + koff;
      u16 *vd = (u16 *)V_cache + voff;
      kd[i] = ptx_f32_to_bf16(r0);
      kd[i + half] = ptx_f32_to_bf16(r1);
      vd[i] = ptx_f32_to_bf16(v0);
      vd[i + half] = ptx_f32_to_bf16(v1);
    } else {
      float *kd = (float *)K_cache + koff;
      float *vd = (float *)V_cache + voff;
      kd[i] = r0;
      kd[i + half] = r1;
      vd[i] = v0;
      vd[i + half] = v1;
    }
  }
}
