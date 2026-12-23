#!/usr/bin/env python3
"""Golden test vectors for Qwen2.5 layer GEMV slices, in RTL arithmetic.

The tile arithmetic is the shared prototype's fixed-point emulation
(``shared/golden.py``, mirroring ``shared/rtl/piranha_tile.v``): FP4
E2M1 weights decode to ``value*2`` integers, FP8 E4M3 activations to
``value*32`` integers (truncating subnormal shift, saturate at +/-511,
NaN code -> 0), products accumulate in int32, and group scales are
applied outside the tile. The decoders here are a deliberate copy so
this directory stands alone; ``test_model.py`` cross-checks every code
against ``shared/golden.py`` so the copy cannot drift silently.

A "layer slice" is a small set of output rows of one real Qwen
projection (q/k/v/o/gate/up/down/lm_head) over a K-window of its real
input width, filled with the deterministic code pattern shared with
the cluster testbench (``weight_code``/``act_code`` from
``shared/golden.py``, generalised to any row/k). That gives directed
vectors whose shapes are the real layer shapes but whose size a
testbench can actually load, plus boundary rows (first/last row of
each projection) and K-windows at the start/middle/end of the row.

Also here: float reference implementations of the non-MAC layer ops
(RMSNorm, RoPE, softmax, SiLU/SwiGLU, one GQA attention head) so a
future layer-slice testbench has something exact to compare against.
These are host references, not a claim about RTL implementation.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from fractions import Fraction

from qwen25 import QWEN25_0_5B, QwenConfig, layer_tensors

ACT_CODES = [0x38, 0x3C, 0x30, 0xB8, 0x00, 0x44, 0x34, 0xBC]
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


# ------------------------------------------------------- RTL arithmetic

def dec_fp4(code: int) -> int:
    """E2M1 -> value * 2 (exact). Mirrors shared/golden.py."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError("fp4 code must be an int")
    if not 0 <= code <= 15:
        raise ValueError(f"fp4 code out of range: {code}")
    sign = -1 if code & 0x8 else 1
    exp, man = (code >> 1) & 0x3, code & 0x1
    mag = (man if exp == 0 else
           2 + man if exp == 1 else
           4 + 2 * man if exp == 2 else
           8 + 4 * man)
    return sign * mag


def dec_fp8(code: int) -> int:
    """E4M3 -> value * 32, truncating, saturate +/-511, NaN -> 0.
    Mirrors shared/golden.py / the RTL exactly, including the lossy
    corners (subnormals truncate to 0; large exponents saturate)."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError("fp8 code must be an int")
    if not 0 <= code <= 255:
        raise ValueError(f"fp8 code out of range: {code}")
    sign = -1 if code & 0x80 else 1
    exp, man = (code >> 3) & 0xF, code & 0x7
    if exp == 15 and man == 7:
        return 0
    if exp == 0:
        mag = man >> 3
    elif exp >= 5:
        mag = (8 + man) << (exp - 5)
    else:
        mag = (8 + man) >> (5 - exp)
    return sign * min(mag, 511)


def weight_code(row: int, k: int) -> int:
    """Deterministic FP4 pattern shared with shared/tb (generalised)."""
    if row < 0 or k < 0:
        raise ValueError("row and k must be >= 0")
    return (row * 31 + k * 7 + (k // 8) * 3 + 5) % 16


def act_code(batch: int, k: int) -> int:
    if batch < 0 or k < 0:
        raise ValueError("batch and k must be >= 0")
    return ACT_CODES[(k + batch * 3) % len(ACT_CODES)]


def acc_bound(k_len: int) -> int:
    """Worst-case |accumulator| for a K-length dot product in RTL
    arithmetic: max |dec_fp4| = 12, max |dec_fp8| = 511. Even the
    longest Qwen row (down_proj K=8960 on the 1.5B) bounds at
    54,940,320 -- 39x inside int32, so int32 accumulation cannot
    overflow on any Qwen2.5-0.5B/1.5B row, whatever the codes."""
    if isinstance(k_len, bool) or not isinstance(k_len, int):
        raise TypeError("k_len must be an int")
    if k_len < 0:
        raise ValueError("k_len must be >= 0")
    return 12 * 511 * k_len


def gemv_acc(weight_codes, act_codes) -> int:
    """One output element: sum of dec_fp4(w)*dec_fp8(a), int32-checked."""
    w, a = list(weight_codes), list(act_codes)
    if len(w) != len(a):
        raise ValueError(f"length mismatch: {len(w)} weights, {len(a)} acts")
    acc = sum(dec_fp4(x) * dec_fp8(y) for x, y in zip(w, a))
    if not INT32_MIN <= acc <= INT32_MAX:
        raise OverflowError(f"accumulator {acc} outside int32")
    return acc


def scaled_value(acc: int, weight_scale: float = 1.0,
                 act_scale: float = 1.0) -> Fraction:
    """Real-valued result of an accumulator once group scales (applied
    outside the tile) are folded in: dec_fp4 is value*2 and dec_fp8 is
    value*32, so acc = 64 * sum(w*a) before scales. Returned as an
    exact Fraction when scales are rational-friendly floats."""
    return Fraction(acc, 64) * Fraction(weight_scale).limit_denominator(
        1 << 30) * Fraction(act_scale).limit_denominator(1 << 30)


# ------------------------------------------------------------ layer slices

@dataclass(frozen=True)
class SliceVector:
    """One directed GEMV slice of a real projection."""

    op: str
    rows_total: int        # real projection output width
    k_total: int           # real projection input width
    row: int               # which output row this vector is
    k_start: int           # K-window start within the row
    batch: int             # activation pattern index
    weight_codes: tuple    # FP4 codes over the K-window
    act_codes: tuple       # FP8 codes over the K-window
    acc: int               # expected int32 accumulator

    @property
    def k_len(self) -> int:
        return len(self.weight_codes)


def _projection_shapes(cfg: QwenConfig) -> dict:
    shapes = {t.name: (t.rows, t.cols) for t in layer_tensors(cfg)
              if t.kind == "matrix"}
    shapes["lm_head"] = (cfg.vocab_rows, cfg.hidden)
    return shapes


def layer_slice_vectors(cfg: QwenConfig = QWEN25_0_5B, k_window: int = 64,
                        batch: int = 0) -> list[SliceVector]:
    """Directed vectors for every projection of one layer (+ lm_head):
    first row, last row, and a middle row, each over K-windows at the
    start, middle and end of the row. ``k_window`` must divide evenly
    into the window placements; 64 matches the existing testbench K."""
    if isinstance(k_window, bool) or not isinstance(k_window, int):
        raise TypeError("k_window must be an int")
    if k_window < 1:
        raise ValueError("k_window must be >= 1")
    if batch < 0:
        raise ValueError("batch must be >= 0")
    out = []
    for op, (rows, cols) in _projection_shapes(cfg).items():
        if k_window > cols:
            raise ValueError(f"k_window {k_window} exceeds {op} K={cols}")
        row_choices = sorted({0, rows // 2, rows - 1})
        k_starts = sorted({0, (cols - k_window) // 2, cols - k_window})
        for row in row_choices:
            for ks in k_starts:
                w = tuple(weight_code(row, ks + i) for i in range(k_window))
                a = tuple(act_code(batch, ks + i) for i in range(k_window))
                out.append(SliceVector(op, rows, cols, row, ks, batch,
                                       w, a, gemv_acc(w, a)))
    return out


def random_slice_vectors(cfg: QwenConfig = QWEN25_0_5B, n: int = 12,
                         k_window: int = 64, seed: int = 20261223
                         ) -> list[SliceVector]:
    """Seeded-random slices: random projection/row/K-window and random
    FP4/FP8 codes (full code range, including NaN/saturating FP8)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    shapes = _projection_shapes(cfg)
    ops = sorted(shapes)
    out = []
    for _ in range(n):
        op = rng.choice(ops)
        rows, cols = shapes[op]
        if k_window > cols:
            raise ValueError(f"k_window {k_window} exceeds {op} K={cols}")
        row = rng.randrange(rows)
        ks = rng.randrange(cols - k_window + 1)
        w = tuple(rng.randrange(16) for _ in range(k_window))
        a = tuple(rng.randrange(256) for _ in range(k_window))
        out.append(SliceVector(op, rows, cols, row, ks, -1, w, a,
                               gemv_acc(w, a)))
    return out


def full_row_acc(cfg: QwenConfig, op: str, row: int, batch: int = 0) -> int:
    """Accumulator over a projection's full real K (host-side check
    that a whole row, not just a window, matches and fits int32)."""
    shapes = _projection_shapes(cfg)
    if op not in shapes:
        raise ValueError(f"unknown projection {op!r}; have {sorted(shapes)}")
    rows, cols = shapes[op]
    if not 0 <= row < rows:
        raise ValueError(f"row {row} outside [0, {rows}) for {op}")
    return gemv_acc([weight_code(row, k) for k in range(cols)],
                    [act_code(batch, k) for k in range(cols)])


def vectors_to_json(vectors) -> str:
    return json.dumps([
        {"op": v.op, "rows_total": v.rows_total, "k_total": v.k_total,
         "row": v.row, "k_start": v.k_start, "batch": v.batch,
         "weight_codes": list(v.weight_codes),
         "act_codes": list(v.act_codes), "acc": v.acc}
        for v in vectors], indent=1) + "\n"


def vectors_to_vh(vectors) -> str:
    """Verilog include in the style of shared/tb/vectors.vh: one
    localparam per expected accumulator, named by op/row/k_start."""
    lines = ["// Generated by variants/local/model/vectors.py. "
             "Do not edit by hand."]
    for v in vectors:
        lit = f"-32'sd{-v.acc}" if v.acc < 0 else f"32'sd{v.acc}"
        lines.append(
            f"localparam signed [31:0] EXP_{v.op.upper()}"
            f"_R{v.row}_K{v.k_start}_B{v.batch} = {lit};"
            f"  // {v.op} {v.rows_total}x{v.k_total}, window {v.k_len}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------- non-MAC float references

def rmsnorm(x, weight, eps: float = 1e-6) -> list[float]:
    """Qwen RMSNorm: x / sqrt(mean(x^2)+eps) * weight (no mean centre,
    no bias). Computed in float64 host reference."""
    xs, ws = list(x), list(weight)
    if not xs or len(xs) != len(ws):
        raise ValueError("x and weight must be non-empty and equal length")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    ms = sum(v * v for v in xs) / len(xs)
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv * w for v, w in zip(xs, ws)]


def rope_rotate(vec, position: int, theta: float = 1_000_000.0
                ) -> list[float]:
    """RoPE on one head vector, Qwen rotate-half convention: pair
    (i, i+head_dim/2) rotates by position * theta^(-2i/head_dim)."""
    v = list(vec)
    d = len(v)
    if d == 0 or d % 2:
        raise ValueError("head_dim must be a positive even number")
    if position < 0:
        raise ValueError("position must be >= 0")
    if theta <= 0:
        raise ValueError("theta must be > 0")
    half = d // 2
    out = [0.0] * d
    for i in range(half):
        ang = position * theta ** (-2.0 * i / d)
        c, s = math.cos(ang), math.sin(ang)
        a, b = v[i], v[i + half]
        out[i] = a * c - b * s
        out[i + half] = b * c + a * s
    return out


def softmax(scores) -> list[float]:
    """Numerically stable softmax (max-subtracted, as the reduction
    tree's max pass exists to enable)."""
    xs = list(scores)
    if not xs:
        raise ValueError("softmax of empty input")
    m = max(xs)
    exps = [math.exp(v - m) for v in xs]
    total = sum(exps)
    return [e / total for e in exps]


def silu(x: float) -> float:
    if x >= 0:
        return x / (1.0 + math.exp(-x))
    e = math.exp(x)
    return x * e / (1.0 + e)


def swiglu(gate, up) -> list[float]:
    g, u = list(gate), list(up)
    if len(g) != len(u):
        raise ValueError("gate and up must have equal length")
    return [silu(a) * b for a, b in zip(g, u)]


def gqa_kv_head(q_head: int, cfg: QwenConfig = QWEN25_0_5B) -> int:
    """Which KV head a query head attends to under GQA grouping."""
    if not 0 <= q_head < cfg.q_heads:
        raise ValueError(f"q_head {q_head} outside [0, {cfg.q_heads})")
    return q_head // cfg.gqa_group


def attention_head_reference(q, keys, values) -> list[float]:
    """One decode attention head: softmax(q.K/sqrt(d)) . V over the
    cached positions. ``keys``/``values`` are per-position head vectors
    (already RoPE'd for K). Host float reference for slice tests."""
    qv = list(q)
    ks = [list(k) for k in keys]
    vs = [list(v) for v in values]
    if not qv or not ks or len(ks) != len(vs):
        raise ValueError("need q and equal non-zero numbers of K/V rows")
    if any(len(k) != len(qv) for k in ks) or \
            any(len(v) != len(vs[0]) for v in vs):
        raise ValueError("head_dim mismatch between q/K or within V")
    scale = 1.0 / math.sqrt(len(qv))
    scores = [sum(a * b for a, b in zip(qv, k)) * scale for k in ks]
    weights = softmax(scores)
    return [sum(w * vs[t][i] for t, w in enumerate(weights))
            for i in range(len(vs[0]))]


if __name__ == "__main__":
    vecs = layer_slice_vectors()
    print(f"{len(vecs)} directed layer-slice vectors "
          f"({QWEN25_0_5B.name}, K-window 64)")
    for v in vecs:
        print(f"{v.op:9s} row {v.row:6d}/{v.rows_total:<6d} "
              f"k {v.k_start:5d}..{v.k_start + v.k_len:<5d} "
              f"of {v.k_total:<5d} acc {v.acc}")
