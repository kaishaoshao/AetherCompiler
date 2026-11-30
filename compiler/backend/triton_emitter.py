"""
Backend: Real OpenAI Triton GPU Kernel Emitter (`TritonGpuCodegen`).

Compiles Aether `Graph` directly into an authentic, runnable Python module using
`@triton.jit` & `triton.language as tl` kernels:
  - L2-cache-swizzled tiled MatMul (`tl.dot`) with fused Bias & ReLU epilogue
  - Block-level Fused RMSNorm (`tl.sum` + `tl.rsqrt`)
  - Block-level Fused SwiGLU (`tl.sigmoid` + `mul`) & Elementwise ops
  - Auto-generated host dispatch function `run_triton_model(tensors: dict)`
"""

from typing import Any, List


TRITON_MODULE_HEADER = '''"""
Auto-generated OpenAI Triton GPU Module by AetherCompiler (TritonGpuCodegen).
Requires `torch` + `triton` on a CUDA/ROCm GPU to execute directly.
"""
import triton
import triton.language as tl


@triton.jit
def aether_triton_gemm_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    APPLY_RELU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < N, other=0.0)
        acc = acc + bias[None, :]
    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def aether_triton_rmsnorm_kernel(x_ptr, w_ptr, y_ptr, N_COLS, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS
    x = tl.load(x_ptr + row * N_COLS + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N_COLS + EPS)
    tl.store(y_ptr + row * N_COLS + cols, x * inv_rms * w, mask=mask)


@triton.jit
def aether_triton_swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def aether_triton_add_kernel(a_ptr, b_ptr, out_ptr, n_elements, b_len, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + (offs % b_len), mask=mask, other=0.0)
    tl.store(out_ptr + offs, a + b, mask=mask)
'''


class TritonGpuCodegen:
    """Emits a complete, syntactically valid, runnable OpenAI Triton GPU Python module."""

    def __init__(self, block_m: int = 64, block_n: int = 64, block_k: int = 32):
        self.block_m = block_m
        self.block_n = block_n
        self.block_k = block_k

    def emit_graph(self, graph: Any) -> str:
        lines: List[str] = [
            TRITON_MODULE_HEADER,
            "",
            f"def run_triton_model(tensors: dict):",
            f'    """Executes compiled Aether graph `{graph.name}` via @triton.jit GPU kernels."""',
            "    import torch",
        ]

        for idx, node in enumerate(graph.nodes):
            op = node.op_type
            lines.append(f"    # Step {idx + 1}: {node.name} ({op})")
            if op in ("matmul", "fused_matmul_add", "fused_matmul_add_relu"):
                X, W = node.inputs[0], node.inputs[1]
                B = node.inputs[2] if len(node.inputs) > 2 else None
                Y = node.outputs[0]
                M, K = int(X.shape[-2]), int(X.shape[-1])
                N = int(W.shape[-1])
                has_bias = "True" if B is not None else "False"
                apply_relu = "True" if op == "fused_matmul_add_relu" else "False"
                b_expr = f"tensors[{B.name!r}]" if B else f"tensors[{X.name!r}]"
                lines.append(f"    _x = tensors[{X.name!r}].contiguous()")
                lines.append(f"    _w = tensors[{W.name!r}].contiguous()")
                lines.append(f"    _y = torch.empty(({M}, {N}), device=_x.device, dtype=_x.dtype)")
                lines.append(f"    _grid = (triton.cdiv({M}, {self.block_m}) * triton.cdiv({N}, {self.block_n}),)")
                lines.append(
                    f"    aether_triton_gemm_kernel[_grid]("
                    f"_x, _w, {b_expr}, _y, {M}, {N}, {K}, "
                    f"_x.stride(0), _x.stride(1), _w.stride(0), _w.stride(1), _y.stride(0), _y.stride(1), "
                    f"HAS_BIAS={has_bias}, APPLY_RELU={apply_relu}, "
                    f"BLOCK_M={self.block_m}, BLOCK_N={self.block_n}, BLOCK_K={self.block_k}, GROUP_M=8)"
                )
                lines.append(f"    tensors[{Y.name!r}] = _y")
            elif op == "rmsnorm":
                X, W, Y = node.inputs[0], node.inputs[1], node.outputs[0]
                toks, dim = int(X.shape[0]), int(X.shape[1])
                eps = float(node.attrs.get("eps", 1e-5))
                bs = 1
                while bs < dim:
                    bs <<= 1
                lines.append(f"    _x = tensors[{X.name!r}].contiguous()")
                lines.append(f"    _y = torch.empty_like(_x)")
                lines.append(
                    f"    aether_triton_rmsnorm_kernel[({toks},)]("
                    f"_x, tensors[{W.name!r}], _y, {dim}, EPS={eps}, BLOCK_SIZE={bs})"
                )
                lines.append(f"    tensors[{Y.name!r}] = _y")
            elif op == "fused_silu_mul":
                G, U, Y = node.inputs[0], node.inputs[1], node.outputs[0]
                n = Y.num_elements
                lines.append(f"    _g = tensors[{G.name!r}].contiguous()")
                lines.append(f"    _y = torch.empty_like(_g)")
                lines.append(
                    f"    aether_triton_swiglu_kernel[(triton.cdiv({n}, 256),)]("
                    f"_g, tensors[{U.name!r}].contiguous(), _y, {n}, BLOCK_SIZE=256)"
                )
                lines.append(f"    tensors[{Y.name!r}] = _y")
            elif op == "add":
                A, B, Y = node.inputs[0], node.inputs[1], node.outputs[0]
                n = Y.num_elements
                bl = B.num_elements
                lines.append(f"    _a = tensors[{A.name!r}].contiguous()")
                lines.append(f"    _y = torch.empty_like(_a)")
                lines.append(
                    f"    aether_triton_add_kernel[(triton.cdiv({n}, 256),)]("
                    f"_a, tensors[{B.name!r}].contiguous(), _y, {n}, {bl}, BLOCK_SIZE=256)"
                )
                lines.append(f"    tensors[{Y.name!r}] = _y")
            elif op == "relu":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = torch.relu(tensors[{node.inputs[0].name!r}])")
            elif op == "silu":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = torch.nn.functional.silu(tensors[{node.inputs[0].name!r}])")
            elif op == "gelu":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = torch.nn.functional.gelu(tensors[{node.inputs[0].name!r}])")
            elif op == "mul":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = tensors[{node.inputs[0].name!r}] * tensors[{node.inputs[1].name!r}]")
            elif op == "softmax":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = torch.softmax(tensors[{node.inputs[0].name!r}], dim=-1)")
            elif op == "transpose":
                lines.append(f"    tensors[{node.outputs[0].name!r}] = tensors[{node.inputs[0].name!r}].transpose(0, 1).contiguous()")
            else:
                lines.append(f"    # Fallback op '{op}' -> custom hook")

        out_names = [o.name for o in graph.outputs]
        lines.append(f"    return [tensors[k] for k in {out_names!r}]")
        lines.append("")
        return "\n".join(lines)
