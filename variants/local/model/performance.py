#!/usr/bin/env python3
"""Prefill/decode cycle and bandwidth scenarios for the local variant.

EVERY figure here is an estimate on stated assumptions, not a
measurement: there is no board, no Gowin place-and-route, no Fmax, and
no measured DDR bandwidth. The point of the model is to show which
resource binds under which (tiles, lanes, clock, DDR bandwidth)
scenario, and how sensitive the answer is to each assumption, so the
first board measurements have predictions to be checked against.

Model structure, per decode token (batch 1, the local design point):

* Compute cycles are counted the way the RTL actually runs a GEMV:
  row-split across tiles, each tile doing ``lanes`` MACs/cycle over
  K in chunks, with the tile sequencer cost from ``shared/golden.py``
  (``run_cycles(k_chunks, batch) = k_chunks*batch + 6``) and +5 cycles
  cluster overhead per RUN descriptor (measured in the Icarus
  testbench at K=64/batch=2/4 tiles -- a simulation result, not
  hardware). Row counts that do not divide by the tile count waste
  the tail wave; that quantisation is counted, not smoothed away.
  The current descriptor tile_mask is 8 bits, so more than 8 tiles
  needs multiple descriptors per op (or the mask-widening slice);
  ``mask_tiles`` models that.
* DDR bytes per decode token are the full stored weight stream
  (matrices + tied lm_head, scales included) plus the KV re-read at
  the stated context plus one KV position written. Norms/biases are
  assumed SRAM-resident (they are ~0.1% of bytes; the flag exists to
  check that claim). Activations are assumed on-chip.
* Time is max(compute, DDR) with descriptor overhead and non-MAC
  elementwise work added serially (they are not overlapped in this
  model; both are small and the breakdown shows their share).
  ``mac_efficiency`` and ``ddr_efficiency`` are scenario knobs for
  stalls/refresh/bank conflicts, defaulting to 1.0 so the raw
  ceilings are visible; sensitivity tables turn them down.

Prefill processes a prompt in chunks; weights stream once per chunk
(layer by layer), matrix MACs scale with prompt length, attention
MACs with causal pairs, and KV is written once. Prefill is
compute-bound at FPGA tile counts, which is where lanes pay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from qwen25 import (
    FP4_G32, QWEN25_0_5B, QWEN25_1_5B, QuantSpec, QwenConfig,
    attention_macs_decode, attention_macs_prefill, final_norm_tensor,
    kv_bytes, kv_bytes_per_position, layer_tensors,
    matrix_macs_per_token,
    non_mac_ops_decode, storage_bytes, tensor_bytes,
)

# Cluster overhead per RUN descriptor beyond tile cycles, from the
# shared testbench/golden model (simulation, K=64/batch=2/4 tiles).
CLUSTER_OVERHEAD_CYCLES = 5


def _check(name, value, lo, hi, *, integer=False, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer, got {value}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < lo or (value == lo and not lo_inclusive) or value > hi:
        raise ValueError(f"{name}={value} outside allowed range")
    return int(value) if integer else float(value)


@dataclass(frozen=True)
class Hardware:
    """One scenario point. ``tiles`` x ``lanes`` MACs/cycle peak.
    ``mask_tiles`` is the descriptor tile-mask width (8 in the current
    RTL slice); ops over more tiles than that issue ceil(tiles/8)
    descriptors. Efficiencies default to the raw ceiling."""

    name: str
    tiles: int
    lanes: int
    clock_hz: float
    ddr_bytes_per_s: float
    mac_efficiency: float = 1.0
    ddr_efficiency: float = 1.0
    mask_tiles: int = 8
    vector_width: int | None = None   # non-MAC elements/cycle; default tiles*lanes

    def __post_init__(self):
        _check("tiles", self.tiles, 1, 1_000_000, integer=True)
        _check("lanes", self.lanes, 1, 100_000, integer=True)
        _check("clock_hz", self.clock_hz, 0, 1e12, lo_inclusive=False)
        _check("ddr_bytes_per_s", self.ddr_bytes_per_s, 0, 1e15,
               lo_inclusive=False)
        _check("mac_efficiency", self.mac_efficiency, 0, 1,
               lo_inclusive=False)
        _check("ddr_efficiency", self.ddr_efficiency, 0, 1,
               lo_inclusive=False)
        _check("mask_tiles", self.mask_tiles, 1, 1_000_000, integer=True)
        if self.vector_width is not None:
            _check("vector_width", self.vector_width, 1, 10_000_000,
                   integer=True)

    @property
    def mac_per_cycle(self) -> int:
        return self.tiles * self.lanes

    @property
    def peak_mac_per_s(self) -> float:
        return self.mac_per_cycle * self.clock_hz

    @property
    def descriptors_per_op(self) -> int:
        return -(-self.tiles // self.mask_tiles)

    @property
    def eff_vector_width(self) -> int:
        return self.vector_width or self.mac_per_cycle


# Scenario points. Clocks and DDR bandwidths are ASSUMED (no board, no
# PnR): Tang Mega DDR3 sustained 2-6 GB/s was the repo's earlier
# estimate; 50/100 MHz brackets a plausible FPGA clock. 8x16 is the
# current Mega RTL top; 32x16 and 64x16 are scaled hypotheticals
# needing descriptor-mask widening (modelled via mask_tiles=8, so
# their descriptor overhead is charged honestly).
SCENARIOS = (
    Hardware("Mega RTL top 8x16, 50 MHz, DDR 2 GB/s (assumed)",
             tiles=8, lanes=16, clock_hz=50e6, ddr_bytes_per_s=2e9),
    Hardware("Mega RTL top 8x16, 100 MHz, DDR 4 GB/s (assumed)",
             tiles=8, lanes=16, clock_hz=100e6, ddr_bytes_per_s=4e9),
    Hardware("scaled 32x16, 100 MHz, DDR 4 GB/s (hypothetical)",
             tiles=32, lanes=16, clock_hz=100e6, ddr_bytes_per_s=4e9),
    Hardware("scaled 64x16, 100 MHz, DDR 4 GB/s (hypothetical)",
             tiles=64, lanes=16, clock_hz=100e6, ddr_bytes_per_s=4e9),
    Hardware("scaled 64x16, 100 MHz, DDR 8 GB/s (hypothetical)",
             tiles=64, lanes=16, clock_hz=100e6, ddr_bytes_per_s=8e9),
)


def gemv_cycles(rows: int, cols: int, hw: Hardware, batch: int = 1) -> dict:
    """Cycles for one row-split GEMV/GEMM op the way the RTL runs it:
    ceil(rows/tiles) waves, each wave run_cycles(ceil(cols/lanes),
    batch) tile cycles, plus cluster overhead per descriptor.
    ``batch`` is tokens sharing the weight stream (1 decode, chunk
    size prefill; weight-stationary chunk-outer/batch-inner loop)."""
    _check("rows", rows, 1, 10_000_000, integer=True)
    _check("cols", cols, 1, 10_000_000, integer=True)
    _check("batch", batch, 1, 1_000_000, integer=True)
    waves = -(-rows // hw.tiles)
    k_chunks = -(-cols // hw.lanes)
    tile_cycles = waves * (k_chunks * batch + 6)
    overhead = CLUSTER_OVERHEAD_CYCLES * hw.descriptors_per_op
    useful_macs = rows * cols * batch
    return {
        "waves": waves,
        "k_chunks": k_chunks,
        "tile_cycles": tile_cycles,
        "overhead_cycles": overhead,
        "total_cycles": tile_cycles + overhead,
        "wave_efficiency": rows / (waves * hw.tiles),
        "useful_macs": useful_macs,
        "mac_utilisation": useful_macs / (tile_cycles * hw.mac_per_cycle),
    }


def _ops(cfg: QwenConfig):
    """(name, rows, cols, repeats) for every matrix op in a token."""
    ops = [(t.name, t.rows, t.cols, cfg.layers)
           for t in layer_tensors(cfg) if t.kind == "matrix"]
    ops.append(("lm_head", cfg.vocab_rows, cfg.hidden, 1))
    return ops


def weight_stream_bytes(cfg: QwenConfig, q: QuantSpec = FP4_G32,
                        resident_small: bool = True) -> dict:
    """Bytes streamed from DDR per decode token (or per prefill chunk):
    every matrix + scales, plus norms/biases unless SRAM-resident."""
    stored = storage_bytes(cfg, q)
    small = 0
    if not resident_small:
        for t in layer_tensors(cfg):
            if t.kind != "matrix":
                small += tensor_bytes(t, q)["total"] * cfg.layers
        small += tensor_bytes(final_norm_tensor(cfg), q)["total"]
    return {
        "matrix_and_scale_bytes": stored["total"] - _small_bytes(cfg, q),
        "small_tensor_bytes_streamed": small,
        "total": stored["total"] - _small_bytes(cfg, q) + small,
        "stored_total": stored["total"],
    }


def _small_bytes(cfg: QwenConfig, q: QuantSpec) -> int:
    total = sum(tensor_bytes(t, q)["total"] for t in layer_tensors(cfg)
                if t.kind != "matrix") * cfg.layers
    return total + tensor_bytes(final_norm_tensor(cfg), q)["total"]


def decode_estimate(cfg: QwenConfig, hw: Hardware, context: int = 4096,
                    q: QuantSpec = FP4_G32,
                    resident_small: bool = True) -> dict:
    """One decode token at the stated context. Estimate, not measured.
    Returns the full breakdown so the binding resource is visible."""
    _check("context", context, 1, cfg.max_positions, integer=True)
    per_op = {}
    compute_cycles = 0
    overhead_cycles = 0
    for name, rows, cols, reps in _ops(cfg):
        g = gemv_cycles(rows, cols, hw, batch=1)
        per_op[name] = {**g, "repeats": reps,
                        "total_cycles_all": g["total_cycles"] * reps}
        compute_cycles += g["tile_cycles"] * reps
        overhead_cycles += g["overhead_cycles"] * reps
    attn_macs = attention_macs_decode(cfg, context)
    attn_cycles = math.ceil(attn_macs / hw.mac_per_cycle)
    non_mac = non_mac_ops_decode(cfg, context)["all_layers"]["total_elements"]
    non_mac_cycles = math.ceil(non_mac / hw.eff_vector_width)

    stream = weight_stream_bytes(cfg, q, resident_small)
    kv_read = kv_bytes(cfg, context)
    kv_write = kv_bytes_per_position(cfg)
    ddr_bytes = stream["total"] + kv_read + kv_write

    compute_s = (compute_cycles + attn_cycles) / hw.clock_hz \
        / hw.mac_efficiency
    ddr_s = ddr_bytes / (hw.ddr_bytes_per_s * hw.ddr_efficiency)
    serial_s = (overhead_cycles + non_mac_cycles) / hw.clock_hz
    total_s = max(compute_s, ddr_s) + serial_s
    matrix_macs = matrix_macs_per_token(cfg)["total"]
    return {
        "model": cfg.name, "hardware": hw.name, "context": context,
        "label": "estimate, not measured",
        "per_op": per_op,
        "matrix_macs": matrix_macs,
        "attention_macs": attn_macs,
        "compute_cycles": compute_cycles + attn_cycles,
        "attention_cycles": attn_cycles,
        "overhead_cycles": overhead_cycles,
        "non_mac_cycles": non_mac_cycles,
        "weight_bytes": stream["total"],
        "kv_read_bytes": kv_read,
        "kv_write_bytes": kv_write,
        "ddr_bytes": ddr_bytes,
        "compute_seconds": compute_s,
        "ddr_seconds": ddr_s,
        "serial_seconds": serial_s,
        "seconds_per_token": total_s,
        "tok_per_s_estimate": 1.0 / total_s,
        "bound": "compute" if compute_s >= ddr_s else "ddr",
        "mac_utilisation": (matrix_macs + attn_macs)
        / (hw.peak_mac_per_s * total_s),
        "ddr_utilisation": ddr_bytes
        / (hw.ddr_bytes_per_s * total_s),
    }


def prefill_estimate(cfg: QwenConfig, hw: Hardware, prompt: int,
                     chunk: int = 128, prior_context: int = 0,
                     q: QuantSpec = FP4_G32) -> dict:
    """Prefill of ``prompt`` tokens in chunks of ``chunk`` (weights
    stream once per chunk). Estimate, not measured. Time-to-first-
    token is this plus one decode step."""
    _check("prompt", prompt, 1, cfg.max_positions, integer=True)
    _check("chunk", chunk, 1, cfg.max_positions, integer=True)
    _check("prior_context", prior_context, 0, cfg.max_positions,
           integer=True)
    if prompt + prior_context > cfg.max_positions:
        raise ValueError("prompt + prior_context exceeds max_positions")
    chunks = []
    remaining, prior = prompt, prior_context
    while remaining > 0:
        take = min(chunk, remaining)
        chunks.append((take, prior))
        prior += take
        remaining -= take
    compute_cycles = overhead_cycles = 0
    for take, _ in chunks:
        for _name, rows, cols, reps in _ops(cfg):
            g = gemv_cycles(rows, cols, hw, batch=take)
            compute_cycles += g["tile_cycles"] * reps
            overhead_cycles += g["overhead_cycles"] * reps
    attn_macs = attention_macs_prefill(cfg, prompt, prior_context)
    attn_cycles = math.ceil(attn_macs / hw.mac_per_cycle)
    stream = weight_stream_bytes(cfg, q)
    kv_write = kv_bytes_per_position(cfg) * prompt
    ddr_bytes = stream["total"] * len(chunks) + kv_write
    compute_s = (compute_cycles + attn_cycles) / hw.clock_hz \
        / hw.mac_efficiency
    ddr_s = ddr_bytes / (hw.ddr_bytes_per_s * hw.ddr_efficiency)
    serial_s = overhead_cycles / hw.clock_hz
    total_s = max(compute_s, ddr_s) + serial_s
    matrix_macs = matrix_macs_per_token(cfg)["total"] * prompt
    return {
        "model": cfg.name, "hardware": hw.name, "prompt": prompt,
        "chunk": chunk, "chunks": len(chunks),
        "prior_context": prior_context,
        "label": "estimate, not measured",
        "matrix_macs": matrix_macs,
        "attention_macs": attn_macs,
        "compute_cycles": compute_cycles + attn_cycles,
        "overhead_cycles": overhead_cycles,
        "ddr_bytes": ddr_bytes,
        "kv_write_bytes": kv_write,
        "compute_seconds": compute_s,
        "ddr_seconds": ddr_s,
        "serial_seconds": serial_s,
        "seconds": total_s,
        "prefill_tok_per_s_estimate": prompt / total_s,
        "bound": "compute" if compute_s >= ddr_s else "ddr",
        "mac_utilisation": (matrix_macs + attn_macs)
        / (hw.peak_mac_per_s * total_s),
    }


def sensitivity(cfg: QwenConfig, hw: Hardware, context: int = 4096) -> dict:
    """One-at-a-time decode sensitivity around a scenario point:
    clock, DDR bandwidth, tiles, efficiencies, context. Estimates."""
    base = decode_estimate(cfg, hw, context)
    variants = {
        "base": base,
        "clock_x0.5": decode_estimate(
            cfg, replace(hw, clock_hz=hw.clock_hz * 0.5), context),
        "clock_x2": decode_estimate(
            cfg, replace(hw, clock_hz=hw.clock_hz * 2), context),
        "ddr_x0.5": decode_estimate(
            cfg, replace(hw, ddr_bytes_per_s=hw.ddr_bytes_per_s * 0.5),
            context),
        "ddr_x2": decode_estimate(
            cfg, replace(hw, ddr_bytes_per_s=hw.ddr_bytes_per_s * 2),
            context),
        "tiles_x2": decode_estimate(
            cfg, replace(hw, tiles=hw.tiles * 2), context),
        "mac_eff_0.7": decode_estimate(
            cfg, replace(hw, mac_efficiency=0.7), context),
        "ddr_eff_0.7": decode_estimate(
            cfg, replace(hw, ddr_efficiency=0.7), context),
        "context_512": decode_estimate(cfg, hw, 512),
        "context_32768": decode_estimate(cfg, hw, 32768),
    }
    return {k: {"tok_per_s_estimate": v["tok_per_s_estimate"],
                "bound": v["bound"],
                "ratio_to_base": v["tok_per_s_estimate"]
                / base["tok_per_s_estimate"]}
            for k, v in variants.items()}


def scenario_table_markdown(context: int = 4096, prompt: int = 512) -> str:
    lines = [
        f"Decode at context {context} and prefill of {prompt} tokens "
        "(chunk 128). All figures are estimates on the stated assumed "
        "clock/DDR bandwidth; no board, no PnR, nothing measured.",
        "",
        "| model | scenario | decode tok/s est | bound | MAC util | "
        "DDR util | prefill s est | prefill bound |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]
    for cfg in (QWEN25_0_5B, QWEN25_1_5B):
        for hw in SCENARIOS:
            d = decode_estimate(cfg, hw, context)
            p = prefill_estimate(cfg, hw, prompt)
            lines.append(
                f"| {cfg.name} | {hw.name} | "
                f"{d['tok_per_s_estimate']:.2f} | {d['bound']} | "
                f"{d['mac_utilisation']:.1%} | {d['ddr_utilisation']:.1%} | "
                f"{p['seconds']:.2f} | {p['bound']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(scenario_table_markdown(), end="")
