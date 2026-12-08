"""Zero-dependency pure-Python tensor container for reference execution & CI.

在未安装 PyTorch/NumPy 的最小环境下，提供确定性、位可复现的 N 维张量算术，
让 aether.interpreter 与 Mini-Llama 端到端测试在任何 Python 3.10+ 环境中开箱即跑。
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def _prod(shape: Sequence[int]) -> int:
    acc = 1
    for s in shape:
        acc *= s
    return acc


def _strides(shape: Sequence[int]) -> tuple[int, ...]:
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


class RefTensor:
    """轻量 N 维张量（扁平 list + shape），支持原地 Buffer 写入与基本 LLM 算子。"""

    def __init__(self, data: list[float] | list[int], shape: Sequence[int]):
        self.shape = tuple(int(s) for s in shape)
        expected = _prod(self.shape)
        if len(data) != expected:
            raise ValueError(f"Data length {len(data)} != shape product {expected}")
        self.data = list(data)

    @classmethod
    def zeros(cls, shape: Sequence[int]) -> RefTensor:
        return cls([0.0] * _prod(shape), shape)

    @classmethod
    def randn(cls, shape: Sequence[int], seed: int = 0, scale: float = 0.05) -> RefTensor:
        rng = random.Random(seed)
        return cls([rng.gauss(0.0, scale) for _ in range(_prod(shape))], shape)

    def clone(self) -> RefTensor:
        return RefTensor(list(self.data), self.shape)

    def flat_index(self, coords: Sequence[int]) -> int:
        st = _strides(self.shape)
        return sum(c * s for c, s in zip(coords, st))

    def get(self, *coords: int) -> float:
        return self.data[self.flat_index(coords)]

    def set(self, coords: Sequence[int], val: float) -> None:
        self.data[self.flat_index(coords)] = val

    def reshape(self, new_shape: Sequence[int]) -> RefTensor:
        return RefTensor(list(self.data), new_shape)

    def transpose(self, perm: Sequence[int]) -> RefTensor:
        new_shape = tuple(self.shape[p] for p in perm)
        old_st = _strides(self.shape)
        new_st = _strides(new_shape)
        out = [0.0] * len(self.data)
        rank = len(self.shape)
        for flat_out in range(len(out)):
            rem = flat_out
            new_coords = [0] * rank
            for d in range(rank):
                new_coords[d], rem = divmod(rem, new_st[d])
            old_flat = 0
            for new_d, old_d in enumerate(perm):
                old_flat += new_coords[new_d] * old_st[old_d]
            out[flat_out] = self.data[old_flat]
        return RefTensor(out, new_shape)

    def broadcast_to(self, target_shape: Sequence[int]) -> RefTensor:
        t_shape = tuple(int(s) for s in target_shape)
        t_rank = len(t_shape)
        s_rank = len(self.shape)
        pad = t_rank - s_rank
        padded = (1,) * pad + self.shape
        old_st = (0,) * pad + _strides(self.shape)
        new_st = _strides(t_shape)
        out = [0.0] * _prod(t_shape)
        for flat_out in range(len(out)):
            rem = flat_out
            old_flat = 0
            for d in range(t_rank):
                coord, rem = divmod(rem, new_st[d])
                if padded[d] > 1:
                    old_flat += coord * old_st[d]
            out[flat_out] = self.data[old_flat]
        return RefTensor(out, t_shape)


def ref_add(a: RefTensor, b: RefTensor) -> RefTensor:
    assert a.shape == b.shape, f"Strict aether.add shape mismatch: {a.shape} vs {b.shape}"
    return RefTensor([x + y for x, y in zip(a.data, b.data)], a.shape)


def ref_mul(a: RefTensor, b: RefTensor) -> RefTensor:
    assert a.shape == b.shape, f"Strict aether.mul shape mismatch: {a.shape} vs {b.shape}"
    return RefTensor([x * y for x, y in zip(a.data, b.data)], a.shape)


def ref_silu(x: RefTensor) -> RefTensor:
    return RefTensor([v / (1.0 + math.exp(-v)) for v in x.data], x.shape)


def ref_rms_norm(x: RefTensor, w: RefTensor, eps: float) -> RefTensor:
    hidden = x.shape[-1]
    assert w.shape == (hidden,)
    outer = len(x.data) // hidden
    out = [0.0] * len(x.data)
    for row in range(outer):
        base = row * hidden
        mean_sq = sum(x.data[base + j] ** 2 for j in range(hidden)) / hidden
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        for j in range(hidden):
            out[base + j] = x.data[base + j] * inv_rms * w.data[j]
    return RefTensor(out, x.shape)


def ref_embedding(indices: RefTensor, table: RefTensor) -> RefTensor:
    _, hidden = table.shape
    out: list[float] = []
    for tok in indices.data:
        idx = int(tok)
        base = idx * hidden
        out.extend(table.data[base : base + hidden])
    return RefTensor(out, indices.shape + (hidden,))


def ref_matmul(a: RefTensor, b: RefTensor) -> RefTensor:
    assert len(a.shape) == len(b.shape) and len(a.shape) >= 2
    assert a.shape[:-2] == b.shape[:-2], f"Batch dims must be pre-broadcast: {a.shape} vs {b.shape}"
    m, k = a.shape[-2], a.shape[-1]
    k2, n = b.shape[-2], b.shape[-1]
    assert k == k2, f"Contraction dim mismatch: {k} vs {k2}"
    batch = _prod(a.shape[:-2])
    out = [0.0] * (batch * m * n)
    for bi in range(batch):
        a_off = bi * m * k
        b_off = bi * k * n
        o_off = bi * m * n
        for i in range(m):
            row_a = a_off + i * k
            row_o = o_off + i * n
            for j in range(n):
                s = 0.0
                for p in range(k):
                    s += a.data[row_a + p] * b.data[b_off + p * n + j]
                out[row_o + j] = s
    return RefTensor(out, a.shape[:-2] + (m, n))


def ref_softmax(x: RefTensor, axis: int) -> RefTensor:
    assert axis == len(x.shape) - 1, "Phase 1 ref_softmax supports last axis"
    width = x.shape[-1]
    outer = len(x.data) // width
    out = [0.0] * len(x.data)
    for row in range(outer):
        base = row * width
        row_slice = x.data[base : base + width]
        m = max(row_slice)
        exps = [math.exp(v - m) for v in row_slice]
        denom = sum(exps)
        for j in range(width):
            out[base + j] = exps[j] / denom
    return RefTensor(out, x.shape)


def cosine_similarity(a: RefTensor, b: RefTensor) -> float:
    assert a.shape == b.shape
    dot = sum(x * y for x, y in zip(a.data, b.data))
    na = math.sqrt(sum(x * x for x in a.data))
    nb = math.sqrt(sum(y * y for y in b.data))
    if na == 0.0 and nb == 0.0:
        return 1.0
    return dot / (na * nb + 1e-12)


def max_abs_diff(a: RefTensor, b: RefTensor) -> float:
    assert a.shape == b.shape
    return max((abs(x - y) for x, y in zip(a.data, b.data)), default=0.0)
