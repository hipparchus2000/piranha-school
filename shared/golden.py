#!/usr/bin/env python3
"""Host golden model for the piranha FPGA prototype slice.

Mirrors rtl/piranha_tile.v arithmetic exactly: FP4 E2M1 weights decoded
to value*2 integers, FP8 E4M3 activations to value*32 integers
(truncating subnormal shift, NaN code -> 0), int accumulation, group
scales outside the tile. Also the cycle model the testbench checks.

Test vector pattern (shared with tb/tb_cluster.v via generated
tb/vectors.vh): K=64, 4 tiles (one GEMV row each), batch=2.
  weight code(row, k) = (row*31 + k*7 + (k//8)*3 + 5) % 16
  activation code(batch, k) = ACT_CODES[(k + batch*3) % len(ACT_CODES)]
"""
from __future__ import annotations

import argparse
import math

LANES = 16
K = 64
NTILE = 4
BATCH = 2
ACT_CODES = [0x38, 0x3C, 0x30, 0xB8, 0x00, 0x44, 0x34, 0xBC]


def dec_fp4(code: int) -> int:
    """E2M1 -> value * 2 (exact)."""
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
    """E4M3 -> value * 32, truncating, saturate +/-511, NaN -> 0. Mirrors RTL."""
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
    return sign * min(mag, 511)  # RTL saturation


def weight_code(row: int, k: int) -> int:
    return (row * 31 + k * 7 + (k // 8) * 3 + 5) % 16


def act_code(batch: int, k: int) -> int:
    return ACT_CODES[(k + batch * 3) % len(ACT_CODES)]


def gemv_row(row: int, batch: int, k_len: int = K) -> int:
    return sum(dec_fp4(weight_code(row, k)) * dec_fp8(act_code(batch, k))
               for k in range(k_len))


def pack_weight_word(row: int, chunk: int) -> int:
    """64-bit word: LANES FP4 codes, lane i at bits [4i+3:4i]."""
    word = 0
    for i in range(LANES):
        word |= weight_code(row, chunk * LANES + i) << (4 * i)
    return word


def pack_act_half(batch: int, chunk: int, half: int) -> int:
    """64-bit half of a 128-bit activation word: 8 FP8 codes."""
    word = 0
    for i in range(8):
        lane = half * 8 + i
        word |= act_code(batch, chunk * LANES + lane) << (8 * i)
    return word


def run_cycles(k_chunks: int, batch: int) -> int:
    """Tile RUN cycles start->done pulse, as counted in the testbench.

    Sequencer: 1 prime cycle (BRAM prefetch) + k_chunks*batch issue
    cycles (1 chunk/cycle into the 5-stage MAC pipeline, weight chunk
    reused across batch) + 4 drain cycles + 1 done cycle. Pipeline
    added after the Gowin stage-1 rerun timing fail (combinational
    w_mem->dot->acc 71.925 ns, Fmax 13.905 MHz); throughput unchanged,
    latency +4 (measured). Cluster adds cfg/start/finish overhead; TB measures
    both and prints.
    """
    if k_chunks < 0 or batch < 1:
        raise ValueError("k_chunks >= 0 and batch >= 1 required")
    if k_chunks == 0:
        return 1
    return k_chunks * batch + 6


def cluster_run_cycles(k_chunks: int, batch: int) -> int:
    """RUN descriptor accept->desc_done cycles, measured in tb_cluster.v:
    tile cycles + 5 (cfg, start, barrier detect, finish, done pulse)."""
    return run_cycles(k_chunks, batch) + 5


def reduce_cycles(ntile: int) -> int:
    """REDUCE descriptor accept->desc_done cycles: snapshot +
    ceil(log2(ntile)) registered tree levels + result + finish.
    Pipelined after the Gowin NTILE=8 timing fail (combinational
    acc->reduce_result tree, 32.811 ns)."""
    _check_range("ntile", ntile, 1, 32)
    levels = (ntile - 1).bit_length()
    return 3 + levels


def decode_layer_cycles(macs_per_layer: float, layers: int, tiles: int,
                        lanes: int, clock_hz: float,
                        dma_bytes_per_s: float,
                        bytes_per_weight: float = 0.53) -> dict:
    """Rough decode cycle accounting for tok/s basis statements.

    macs_per_layer for the Qwen2.5-0.5B shape in PIPELINE-JOB.md:
    q/o 896x896, k/v 128x896, gate/up 2x4864x896, down 896x4864
    ~= 14.0M MAC/layer, 24 layers. Excludes embedding/lm_head and KV
    re-reads, so tok/s is an upper-bound estimate, not a measurement.
    Compute cycles vs weight-DMA cycles overlapped (max).
    """
    compute_cycles = macs_per_layer / (tiles * lanes)
    weight_bytes = macs_per_layer * bytes_per_weight
    dma_cycles = weight_bytes / dma_bytes_per_s * clock_hz
    layer_cycles = max(compute_cycles, dma_cycles)
    total_cycles = layer_cycles * layers
    return {"macs_per_layer": macs_per_layer,
            "compute_cycles_per_layer": compute_cycles,
            "dma_cycles_per_layer": dma_cycles,
            "tok_per_s": clock_hz / total_cycles,
            "bound": "compute" if compute_cycles >= dma_cycles else "dma"}


# ------------------------------------------------- descriptor / layer seq
# Descriptor ops (docs/DESCRIPTOR-ISA.md). 1..7 go to the cluster;
# 0xF0.. are controller-local micro-ops, never issued to the cluster.
OP_DMA_W, OP_DMA_A, OP_RUN, OP_BARRIER = 1, 2, 3, 4
OP_REDUCE, OP_CFG, OP_VEC = 5, 6, 7
OP_LOCAL_NOP, OP_LOCAL_END = 0xF0, 0xF1
OP_LOCAL_SET_TIMEOUT, OP_LOCAL_WAIT_EVENT = 0xF2, 0xF3
FLAG_WIDE_MASK = 0x20          # flags[5]: mask[31:8] in desc[151:128]
# OP_VEC stage ids (aux[7:0]); aux[15:8] = variant, aux[31:16] = param16.
VEC_RMSNORM, VEC_ROPE, VEC_KV_APPEND = 1, 2, 3
VEC_ATTENTION, VEC_RESIDUAL, VEC_SWIGLU = 4, 5, 6
# Layer-slice projections in execution order; row = proj*NTILE + tile.
LAYER_PROJS = ("Q", "K", "V", "O", "GATE", "UP", "DOWN")
LAYER_RUN_EVENTS = {"Q": 0x91, "K": 0x92, "V": 0x93, "O": 0x94,
                    "GATE": 0x95, "UP": 0x96, "DOWN": 0x97}


def _check_range(name, value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if not lo <= value <= hi:
        raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
    return value


def encode_desc(op, mask=0, length=0, dst=0, src=0, event=0, expert=0,
                batch=1, flags=0, aux=0):
    """256-bit descriptor as an int. Legacy encoding when mask < 256
    (flags[5] clear, stride/count field zero, byte-identical to the
    pre-widening format); wide encoding sets flags[5] and puts
    mask[31:8] in desc[151:128] (the formerly unused stride/count
    field), desc[159:152] reserved zero."""
    _check_range("op", op, 0, 255)
    _check_range("mask", mask, 0, (1 << 32) - 1)
    _check_range("length", length, 0, 0xFFFF)
    _check_range("dst", dst, 0, 0xFFFFFFFF)
    _check_range("src", src, 0, (1 << 64) - 1)
    _check_range("event", event, 0, 255)
    _check_range("expert", expert, 0, 255)
    _check_range("batch", batch, 0, 255)
    _check_range("flags", flags, 0, 255)
    _check_range("aux", aux, 0, (1 << 64) - 1)
    if flags & FLAG_WIDE_MASK:
        raise ValueError("flags[5] is owned by the mask encoding")
    wide = mask >> 8
    if wide:
        flags |= FLAG_WIDE_MASK
    return (op | ((mask & 0xFF) << 8) | (length << 16) | (dst << 32)
            | (src << 64) | (wide << 128) | (event << 160)
            | (expert << 168) | (batch << 176) | (flags << 184)
            | (aux << 192))


def decode_mask(desc: int) -> int:
    """Tile mask from a descriptor int, legacy or wide encoding."""
    _check_range("desc", desc, 0, (1 << 256) - 1)
    mask = (desc >> 8) & 0xFF
    if (desc >> 184) & FLAG_WIDE_MASK:
        if (desc >> 152) & 0xFF:
            raise ValueError("wide-mask reserved bits [159:152] nonzero")
        mask |= ((desc >> 128) & 0xFFFFFF) << 8
    return mask


def vec_checksum_update(checksum: int, stage: int, aux: int) -> int:
    """Cluster OP_VEC sequence checksum (piranha_cluster.v): proves
    stage order/parameters were sequenced; it is NOT vector math."""
    _check_range("checksum", checksum, 0, 0xFFFFFFFF)
    _check_range("stage", stage, 0, 255)
    _check_range("aux", aux, 0, (1 << 64) - 1)
    rot = ((checksum << 5) | (checksum >> 27)) & 0xFFFFFFFF
    return (rot + stage + ((aux >> 8) & 0xFF)
            + ((aux >> 16) & 0xFFFF)) & 0xFFFFFFFF


def layer_sequence(ntile=4, mask=None, k_chunks=4, batch=1, position=0,
                   w_src=0, act_src=8192, kv_base=0x100000000, expert=0):
    """Golden descriptor sequence for one layer slice, mirroring
    rtl/piranha_layer_seq.v exactly (order, fields, events).

    RMSNorm -> DMA_A -> Q/K/V (per-tile DMA_W + RUN) -> RoPE ->
    KV append -> attention -> O -> residual -> RMSNorm(post) ->
    gate/up -> SwiGLU -> down -> residual -> REDUCE -> BARRIER.
    MAC stages execute on tiles; OP_VEC stages sequence the vector
    ops (RMSNorm/RoPE/KV/attention/residual/SwiGLU datapath is not
    in the tile -- see DESCRIPTOR-ISA.md). Activations are loaded
    once and reused from tile BRAM for every projection in the
    slice (a_base=0); per-projection activation refresh is a host/
    vector-unit DMA_A between RUNs in a full layer.
    Weight layout: proj p, tile t at w_src + ((p*ntile)+t)*k_chunks*8.
    """
    _check_range("ntile", ntile, 1, 32)
    if mask is None:
        mask = (1 << ntile) - 1
    _check_range("mask", mask, 0, (1 << 32) - 1)
    _check_range("k_chunks", k_chunks, 0, 0xFFFF)
    _check_range("batch", batch, 0, 255)
    _check_range("position", position, 0, 0xFFFF)
    seq = []

    def vec(stage, variant, param, event, src=0):
        aux = stage | (variant << 8) | (param << 16)
        seq.append(encode_desc(OP_VEC, mask, 0, 0, src, event,
                               expert, batch, 0, aux))

    def proj(p, name):
        for t in range(ntile):
            if mask & (1 << t):
                src = w_src + ((p * ntile) + t) * k_chunks * 8
                seq.append(encode_desc(OP_DMA_W, 1 << t, k_chunks, 0, src,
                                       0x90, expert, batch, 0, 0))
        seq.append(encode_desc(OP_RUN, mask, k_chunks, 0, 0,
                               LAYER_RUN_EVENTS[name], expert, batch,
                               0x01, 0))  # weight-stationary

    seq.append(encode_desc(OP_CFG, mask, 0, 0, kv_base, 0x80,
                           expert, batch, 0x02, 1))  # kv_base, prefill
    vec(VEC_RMSNORM, 0, k_chunks * LANES, 0x81)
    seq.append(encode_desc(OP_DMA_A, mask, k_chunks * batch * 2, 0,
                           act_src, 0x82, expert, batch, 0, 0))
    proj(0, "Q")
    proj(1, "K")
    proj(2, "V")
    vec(VEC_ROPE, 0, position, 0x83)
    vec(VEC_KV_APPEND, 0, position, 0x84, src=kv_base)
    vec(VEC_ATTENTION, 0, position + 1, 0x85, src=kv_base)
    proj(3, "O")
    vec(VEC_RESIDUAL, 0, 0, 0x86)
    vec(VEC_RMSNORM, 1, k_chunks * LANES, 0x87)
    proj(4, "GATE")
    proj(5, "UP")
    vec(VEC_SWIGLU, 0, 0, 0x88)
    proj(6, "DOWN")
    vec(VEC_RESIDUAL, 1, 0, 0x89)
    seq.append(encode_desc(OP_REDUCE, mask, 0, 0, 0, 0x98,
                           expert, batch, 0, 0))
    seq.append(encode_desc(OP_BARRIER, mask, 0, 0, 0, 0x99,
                           expert, batch, 0, 0))
    return seq


def layer_vec_checksum(seq) -> int:
    checksum = 0
    for desc in seq:
        if desc & 0xFF == OP_VEC:
            aux = desc >> 192
            checksum = vec_checksum_update(checksum, aux & 0xFF, aux)
    return checksum


# ------------------------------------------------------- vector unit
# Fixed-point mirror of rtl/piranha_vector_unit.v. Elements are
# signed 16-bit Q6.10 (range +-32, LSB 1/1024). Every function here
# replicates the RTL rounding/saturation exactly (floor shifts,
# round-half-up adds), so testbenches check bit-exact against this
# mirror and separately against the float references within the
# stated tolerances (inputs |x|<=8, RMSNorm weights |w|<=2,
# SwiGLU |up|<=4, n<=256):
#   RMSNorm  <= 16 LSB (0.0156)   RoPE (quantised cos/sin) <= 12 LSB
#   softmax  <=  4 LSB (0.0039)   SiLU <= 4 LSB, SwiGLU <= 12 LSB
#   residual exact (saturating)   KV append address exact
# exp(-x)/sigmoid use 257-entry LUTs + linear interpolation; the
# Verilog tables are generated from EXP_LUT/SIG_LUT below
# (--emit-vec-lut-v), never hand-edited.
VEC_FRAC = 10
VEC_ONE = 1 << VEC_FRAC
VEC_OP_RMSNORM, VEC_OP_ROPE, VEC_OP_KV_APPEND = 1, 2, 3
VEC_OP_SOFTMAX, VEC_OP_RESIDUAL, VEC_OP_SWIGLU, VEC_OP_SILU = 4, 5, 6, 7
# OP_VEC descriptor stage -> vector-unit op (stage 4 attention runs
# the softmax step; QK^T and weighted-V MACs are tile work).
VEC_STAGE_TO_OP = {VEC_RMSNORM: VEC_OP_RMSNORM, VEC_ROPE: VEC_OP_ROPE,
                   VEC_KV_APPEND: VEC_OP_KV_APPEND,
                   VEC_ATTENTION: VEC_OP_SOFTMAX,
                   VEC_RESIDUAL: VEC_OP_RESIDUAL,
                   VEC_SWIGLU: VEC_OP_SWIGLU}

EXP_LUT = [round(math.exp(-i / 16.0) * 65536) for i in range(257)]
SIG_LUT = [round(65536 / (1.0 + math.exp(-(-16.0 + i / 8.0))))
           for i in range(257)]


def _sat16(v: int) -> int:
    return -32768 if v < -32768 else 32767 if v > 32767 else v


def _check_elems(name, xs):
    xs = list(xs)
    if not xs:
        raise ValueError(f"{name} must be non-empty")
    for v in xs:
        _check_range(name, v, -32768, 32767)
    return xs


def vec_mul(a: int, b: int) -> int:
    """Q6.10 * Q6.10 -> Q6.10, round-half-up, saturating."""
    return _sat16((a * b + 512) >> 10)


def vec_exp_neg(x: int) -> int:
    """exp(-x) for x Q6.10 >= 0, result Q0.16 (0..65536). LUT+interp.
    x is a difference of elements, so up to 65535 is accepted."""
    _check_range("x", x, -32768, 65535)
    if x <= 0:
        return 65536
    if x >= 16384:
        return 0
    i, frac = x >> 6, x & 63
    return EXP_LUT[i] + (((EXP_LUT[i + 1] - EXP_LUT[i]) * frac + 32) >> 6)


def vec_sigmoid(x: int) -> int:
    """sigmoid(x), x Q6.10 clamped to [-16,16), result Q0.16."""
    _check_range("x", x, -32768, 32767)
    x = max(-16384, min(16383, x))
    u = x + 16384
    i, frac = u >> 7, u & 127
    return SIG_LUT[i] + (((SIG_LUT[i + 1] - SIG_LUT[i]) * frac + 64) >> 7)


def vec_rmsnorm(xs, ws) -> list:
    """x / sqrt(mean(x^2)+eps) * w, eps_q20 = 1 (eps ~= 9.5e-7,
    Qwen rms_norm_eps=1e-6). inv_rms in Q16.16 via integer sqrt of
    mean-square scaled to Q32 and a floor reciprocal, as in RTL."""
    xs, ws = _check_elems("x", xs), _check_elems("w", ws)
    if len(xs) != len(ws):
        raise ValueError("x and w must have equal length")
    ms_q32 = ((sum(v * v for v in xs) // len(xs)) + 1) << 12
    s_q16 = math.isqrt(ms_q32)              # sqrt(ms) in Q16
    inv_q16 = (1 << 32) // s_q16           # 1/sqrt(ms) in Q16.16
    return [_sat16((x * inv_q16 * w + (1 << 25)) >> 26)
            for x, w in zip(xs, ws)]


def vec_rope(xs, cos_q10, sin_q10) -> list:
    """Rotate-half RoPE: pair (i, i+n/2) by (cos[i], sin[i]) Q6.10.
    Trig values are supplied (host/config table), rotation is RTL."""
    xs = _check_elems("x", xs)
    cos_q10, sin_q10 = _check_elems("cos", cos_q10), _check_elems("sin", sin_q10)
    n = len(xs)
    if n % 2 or len(cos_q10) != n // 2 or len(sin_q10) != n // 2:
        raise ValueError("rope needs even n and n/2 cos/sin values")
    half, out = n // 2, [0] * n
    for i in range(half):
        a, b, c, s = xs[i], xs[i + half], cos_q10[i], sin_q10[i]
        out[i] = _sat16(((a * c - b * s) + 512) >> 10)
        out[i + half] = _sat16(((b * c + a * s) + 512) >> 10)
    return out


def vec_softmax(xs) -> list:
    """Max-subtracted softmax, Q6.10 in/out (outputs in [0,1024])."""
    xs = _check_elems("x", xs)
    m = max(xs)
    exps = [vec_exp_neg(m - x) for x in xs]
    inv_q16 = (1 << 32) // sum(exps)       # 1/sum(exp) in Q16.16
    return [_sat16((e * inv_q16 + (1 << 21)) >> 22) for e in exps]


def vec_silu(x: int) -> int:
    _check_range("x", x, -32768, 32767)
    return _sat16((x * vec_sigmoid(x) + 32768) >> 16)


def vec_swiglu(gate, up) -> list:
    gate, up = _check_elems("gate", gate), _check_elems("up", up)
    if len(gate) != len(up):
        raise ValueError("gate and up must have equal length")
    return [vec_mul(vec_silu(g), u) for g, u in zip(gate, up)]


def vec_residual(xs, ys) -> list:
    xs, ys = _check_elems("x", xs), _check_elems("y", ys)
    if len(xs) != len(ys):
        raise ValueError("x and y must have equal length")
    return [_sat16(a + b) for a, b in zip(xs, ys)]


# out_checksum fold (piranha_vector_unit.v fold_word): every written
# A word (RoPE: lo^hi word) and every KV beat word folds in, in
# order. The RTL pipelines the fold over three registered stages
# (capture word -> low+high partial -> rotl5+partial; Gowin
# mem_a DO -> out_checksum timing fix), one fold/cycle throughput,
# but the arithmetic below is bit-identical to the combinational
# fold. A successful op's done pulse is VEC_CKSUM_PIPE_LATENCY
# cycles later than the combinational fold because S_DONE waits
# for the pipeline to drain, so done still implies the checksum
# is final.
VEC_CKSUM_PIPE_LATENCY = 2

# Shared-multiplier pipeline (piranha_vector_unit.v mul_phase):
# a multiplier micro-step takes 3 cycles (capture operands ->
# capture product -> FSM consumes mul_prod_r; Gowin mem_b DO ->
# work_word timing fix), i.e. VEC_MUL_PIPE_LATENCY extra cycles
# per multiplier micro-step vs the combinational multiplier.
# Arithmetic is bit-identical (same operands/product/rounding);
# multiplier throughput is one micro-step per 3 cycles, not
# preserved (serial dependent micro-steps; the vector unit is
# not the throughput bottleneck). Lane loops run over whole
# VEC_LANES-wide words, masked lanes included, so counts use
# ceil(n/VEC_LANES)*VEC_LANES lane steps. RMSNorm also pays
# 22 isqrt trial multiplies; RoPE pays 4 multiplies per pair
# lane (n/2 lanes); softmax only its apply pass multiplies
# (max/exp-sum do not); residual/KV never multiply.
VEC_LANES = 4
VEC_MUL_PIPE_LATENCY = 2


def vec_mul_pipe_extra_cycles(op: int, n: int) -> int:
    """Extra op latency from the multiplier pipeline, by op/n."""
    _check_range("op", op, VEC_OP_RMSNORM, VEC_OP_SILU)
    _check_range("n", n, 1, 256)
    lane_steps = ((n + VEC_LANES - 1) // VEC_LANES) * VEC_LANES
    if op == VEC_OP_RMSNORM:
        steps = lane_steps + 22 + 2 * lane_steps
    elif op == VEC_OP_ROPE:
        if n % (2 * VEC_LANES):
            raise ValueError("rope n must be a multiple of 2*VEC_LANES")
        steps = 4 * (n // 2)
    elif op in (VEC_OP_KV_APPEND, VEC_OP_RESIDUAL):
        steps = 0
    elif op == VEC_OP_SWIGLU:
        steps = 2 * lane_steps
    else:  # softmax apply, silu
        steps = lane_steps
    return VEC_MUL_PIPE_LATENCY * steps


def vec_out_checksum_update(checksum: int, word: int) -> int:
    """One out_checksum fold of a 64-bit (LANES=4) scratch word."""
    _check_range("checksum", checksum, 0, 0xFFFFFFFF)
    _check_range("word", word, 0, (1 << 64) - 1)
    rot = ((checksum << 5) | (checksum >> 27)) & 0xFFFFFFFF
    return (rot + (word & 0xFFFFFFFF) + (word >> 32)) & 0xFFFFFFFF


def kv_append_addr(base, layer, head, position, head_dim, kv_heads,
                   max_ctx) -> int:
    """Byte address of K/V row (layer, head, position): rows are
    head_dim int16 elements, layout [layer][head][position][dim]."""
    _check_range("base", base, 0, (1 << 64) - 1)
    _check_range("layer", layer, 0, 255)
    _check_range("head_dim", head_dim, 1, 65535)
    _check_range("kv_heads", kv_heads, 1, 65535)
    _check_range("max_ctx", max_ctx, 1, 65535)
    _check_range("head", head, 0, kv_heads - 1)
    _check_range("position", position, 0, max_ctx - 1)
    return base + (((layer * kv_heads + head) * max_ctx + position)
                   * head_dim) * 2


# float references (tolerance checks only; mirror above is exact)
def vec_rmsnorm_f(xs, ws, eps=1e-6):
    ms = sum((x / VEC_ONE) ** 2 for x in xs) / len(xs)
    inv = 1.0 / math.sqrt(ms + eps)
    return [(x / VEC_ONE) * inv * (w / VEC_ONE) for x, w in zip(xs, ws)]


def vec_softmax_f(xs):
    m = max(xs) / VEC_ONE
    exps = [math.exp(x / VEC_ONE - m) for x in xs]
    return [e / sum(exps) for e in exps]


def vec_silu_f(x):
    v = x / VEC_ONE
    return v / (1.0 + math.exp(-v)) if v >= -30 else 0.0


def emit_vec_lut_v() -> str:
    """rtl/piranha_vec_lut.v: exp(-x)/sigmoid ROMs from the tables
    above. Synchronous-read ROMs (BRAM-inferable, one read port;
    the vector unit reads T[i] then T[i+1] serially). Generated;
    do not edit by hand."""
    lines = ["// Generated by shared/golden.py --emit-vec-lut-v.",
             "// Do not edit by hand: EXP_LUT/SIG_LUT in golden.py are",
             "// the source (257 entries each, Q0.16, linear interp in",
             "// piranha_vector_unit.v). Sync-read ROM for BRAM mapping.",
             "`timescale 1ns/1ps"]
    for name, table in (("piranha_vec_exp_lut", EXP_LUT),
                        ("piranha_vec_sig_lut", SIG_LUT)):
        lines += [f"module {name} (input wire clk,",
                  "    input wire [8:0] addr,",
                  "    output reg [16:0] data);",
                  "    reg [16:0] mem [0:256];",
                  "    initial begin"]
        lines += [f"        mem[{i}] = 17'd{v};"
                  for i, v in enumerate(table)]
        lines += ["    end",
                  "    always @(posedge clk) data <= mem[addr];",
                  "endmodule", ""]
    return "\n".join(lines) + "\n"

def _lit(v: int) -> str:
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"


def emit_vh() -> str:
    lines = ["// Generated by golden.py --emit-vh. Do not edit by hand.",
             f"localparam EXP_K = {K};",
             f"localparam EXP_BATCH = {BATCH};"]
    for row in range(NTILE):
        for b in range(BATCH):
            lines.append(f"localparam signed [31:0] EXP_ACC_{row}_{b} = "
                         f"{_lit(gemv_row(row, b))};")
    for b in range(BATCH):
        total = sum(gemv_row(r, b) for r in range(NTILE))
        lines.append(f"localparam signed [31:0] EXP_RED_SUM_{b} = {_lit(total)};")
        lines.append(f"localparam signed [31:0] EXP_RED_MAX_{b} = "
                     f"{_lit(max(gemv_row(r, b) for r in range(NTILE)))};")
    # defect case: tile 2 disabled -> excluded from reduction
    total_def = sum(gemv_row(r, 0) for r in range(NTILE) if r != 2)
    lines.append(f"localparam signed [31:0] EXP_RED_SUM_DEFECT = {_lit(total_def)};")
    lines.append(f"localparam EXP_RUN_CYCLES = {run_cycles(K // LANES, BATCH)};")
    lines.append(f"localparam EXP_CLUSTER_RUN_CYCLES = "
                 f"{cluster_run_cycles(K // LANES, BATCH)};")
    return "\n".join(lines) + "\n"


def emit_wide_vh() -> str:
    """tb_wide_mask.v vectors: acc per row 0..31, K=64, batch 0/1."""
    lines = ["// Generated by golden.py --emit-wide-vh. Do not edit."]
    for row in range(32):
        for b in range(2):
            lines.append(f"localparam signed [31:0] EXP_WIDE_ACC_{row}_{b}"
                         f" = {_lit(gemv_row(row, b))};")
    for name, rows in (("HI16", range(8, 16)), ("LO8", range(8)),
                       ("ALL16", range(16)), ("DEFECT15", range(15))):
        total = sum(gemv_row(r, 0) for r in rows)
        lines.append(f"localparam signed [31:0] EXP_WIDE_RED_{name}"
                     f" = {_lit(total)};")
    return "\n".join(lines) + "\n"


def emit_layer_vh() -> str:
    """tb_layer_seq.v vectors: NTILE=4, K=64, batch=1, position=3.
    Slot for projection p tile t is p*4+t (layer_sequence layout);
    its weight-pattern seed row is p*11+t so projections do not
    alias under the pattern's period-16 row cycle."""
    seq = layer_sequence(ntile=4, k_chunks=4, batch=1, position=3)
    lines = ["// Generated by golden.py --emit-layer-vh. Do not edit.",
             f"localparam EXP_LAYER_NDESC = {len(seq)};",
             f"localparam [31:0] EXP_LAYER_VEC_CKSUM = "
             f"32'h{layer_vec_checksum(seq):08x};"]
    for p, name in enumerate(LAYER_PROJS):
        for t in range(4):
            lines.append(f"localparam signed [31:0] EXP_LAYER_{name}_{t}"
                         f" = {_lit(gemv_row(p * 11 + t, 0))};")
        total = sum(gemv_row(p * 11 + t, 0) for t in range(4))
        lines.append(f"localparam signed [31:0] EXP_LAYER_RED_{name}"
                     f" = {_lit(total)};")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-vh", action="store_true")
    ap.add_argument("--emit-wide-vh", action="store_true")
    ap.add_argument("--emit-layer-vh", action="store_true")
    ap.add_argument("--emit-vec-lut-v", action="store_true")
    args = ap.parse_args()
    if args.emit_vh:
        print(emit_vh(), end="")
    elif args.emit_wide_vh:
        print(emit_wide_vh(), end="")
    elif args.emit_vec_lut_v:
        print(emit_vec_lut_v(), end="")
    elif args.emit_layer_vh:
        print(emit_layer_vh(), end="")
    else:
        for row in range(NTILE):
            print(row, [gemv_row(row, b) for b in range(BATCH)])
        for label, tiles, clock, dma in (
                ("Tang Nano 9K slice: 4 tiles x16, 50MHz, 100MB/s host DMA (assumed)",
                 4, 50e6, 100e6),
                ("Tang Mega scale: 64 tiles x16, 100MHz, 4GB/s DDR (assumed)",
                 64, 100e6, 4e9)):
            d = decode_layer_cycles(14.0e6, 24, tiles, LANES, clock, dma)
            print(label, d)


if __name__ == "__main__":
    main()
