#!/usr/bin/env python3
"""FP4 g32 quantisation error vs FP16 / Q8 -- measured, labelled.

Stdlib only. Formats compared, all on the same reference weights:

* ``fp4_g32``  repo format (qwen25.QuantSpec): FP4 E2M1 codes, one
  FP8 E4M3 scale per group of 32 weights along the row, scale chosen
  as max|w|/6 rounded to E4M3. 0.53125 B/weight.
* ``q8_g32``   int8 symmetric, one FP16 scale per group of 32
  (Q8_0-style blocking), scale = max|w|/127. 1.0625 B/weight.
* ``fp16``     IEEE half round-trip, no grouping. 2 B/weight.

Reference weights, in order of preference (task rule):
1. Real Qwen2.5 weights already on this machine: a q4_k_m GGUF
   dequantised by gguf.py. LABEL: that reference already carries
   Q4_K_M-mix error, so FP4 numbers are *requantisation* error on
   top of it, not error vs the original FP16 checkpoint, and no
   perplexity claim follows. Rows are sampled deterministically
   across layers/tensor kinds.
2. Synthetic distributions (Gaussian, Laplace, outlier-contaminated,
   uniform) with stated parameters/seeds -- for format behaviour
   (clipping, scale rounding, tail sensitivity), never presented as
   model quality.

Metrics per format: MSE/RMSE, max abs error, relative Frobenius
error ||w-q||/||w||, cosine(w, q), SNR dB, fraction quantised to
zero. Plus a *perplexity proxy*: sampled rows act as a toy lm_head --
seeded Gaussian activations produce reference logits, quantised
weights produce perturbed logits, and we report mean KL(ref||quant)
and exp(mean cross-entropy increase) as a perplexity *ratio proxy*.
It is a logit-perturbation sensitivity measure on sampled rows, NOT
model perplexity (no forward pass, no corpus); it is named proxy
everywhere it appears.

Run: ``python3 fp4_quality.py`` (synthetic) or
``python3 fp4_quality.py --gguf <path>`` (real sampled rows).
"""
from __future__ import annotations

import argparse
import math
import random
import struct

# ------------------------------------------------------------ FP4 E2M1
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # magnitudes


def fp4_decode(code: int) -> float:
    if isinstance(code, bool) or not isinstance(code, int) \
            or not 0 <= code <= 15:
        raise ValueError(f"fp4 code out of range: {code!r}")
    v = FP4_VALUES[code & 0x7]
    return -v if code & 0x8 else v


def fp4_encode(value: float) -> int:
    """Nearest E2M1 code; ties to the even magnitude index, saturates
    at +/-6, -0.0 encodes as +0 (code 0)."""
    if math.isnan(value):
        raise ValueError("cannot encode NaN as FP4")
    sign = 0x8 if value < 0 else 0
    a = min(abs(value), 6.0)
    best = min(range(8), key=lambda i: (abs(FP4_VALUES[i] - a),
                                        i % 2, i))
    # key above: nearest; on exact tie prefer even index, then lower.
    return sign | best


# ------------------------------------------------------------ FP8 E4M3
def fp8_e4m3_decode(code: int) -> float:
    """OCP E4M3: bias 7, subnormals at exp 0, NaN only S.1111.111,
    max finite 448."""
    if isinstance(code, bool) or not isinstance(code, int) \
            or not 0 <= code <= 255:
        raise ValueError(f"fp8 code out of range: {code!r}")
    sign = -1.0 if code & 0x80 else 1.0
    exp, man = (code >> 3) & 0xF, code & 0x7
    if exp == 15 and man == 7:
        return math.nan
    if exp == 0:
        return sign * (man / 8.0) * 2.0 ** -6
    return sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7)


def fp8_e4m3_encode(value: float) -> int:
    """Nearest E4M3 code, ties to even code magnitude, saturates at
    +/-448. Scales are positive in this module but the codec is
    general."""
    if math.isnan(value):
        raise ValueError("cannot encode NaN as FP8 scale")
    sign = 0x80 if value < 0 else 0
    a = min(abs(value), 448.0)
    best = min(range(0x7F),  # 0x7F is NaN, never a scale
               key=lambda c: (abs(fp8_e4m3_decode(c) - a), c % 2, c))
    return sign | best


def fp16_roundtrip(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", value))[0]


# ------------------------------------------------------------ quantisers
def _groups(row, group_size):
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    for i in range(0, len(row), group_size):
        yield row[i:i + group_size]


def quantize_fp4_g32(row, group_size: int = 32) -> list[float]:
    """Dequantised values after FP4 E2M1 + FP8 E4M3 group scales.
    A zero group gets scale 0 and stays exactly zero."""
    out = []
    for g in _groups(list(row), group_size):
        peak = max((abs(v) for v in g), default=0.0)
        if peak == 0.0:
            out.extend([0.0] * len(g))
            continue
        scale = fp8_e4m3_decode(fp8_e4m3_encode(peak / 6.0))
        if scale == 0.0:      # peak below smallest E4M3 subnormal/2
            out.extend([0.0] * len(g))
            continue
        out.extend(fp4_decode(fp4_encode(v / scale)) * scale for v in g)
    return out


def quantize_q8_g32(row, group_size: int = 32) -> list[float]:
    """Dequantised values after int8 symmetric + FP16 group scales."""
    out = []
    for g in _groups(list(row), group_size):
        peak = max((abs(v) for v in g), default=0.0)
        if peak == 0.0:
            out.extend([0.0] * len(g))
            continue
        scale = fp16_roundtrip(peak / 127.0)
        for v in g:
            q = max(-127, min(127, round(v / scale)))
            out.append(q * scale)
    return out


def quantize_fp16(row) -> list[float]:
    return [fp16_roundtrip(v) for v in row]


FORMATS = {
    "fp4_g32": (quantize_fp4_g32, 0.5 + 1 / 32),
    "q8_g32": (quantize_q8_g32, 1.0 + 2 / 32),
    "fp16": (quantize_fp16, 2.0),
}


# ------------------------------------------------------------ metrics
def error_metrics(ref, quant) -> dict:
    ref, quant = list(ref), list(quant)
    if len(ref) != len(quant) or not ref:
        raise ValueError("ref/quant must be non-empty and equal length")
    n = len(ref)
    se = sum((a - b) ** 2 for a, b in zip(ref, quant))
    ref_sq = sum(a * a for a in ref)
    mse = se / n
    dot = sum(a * b for a, b in zip(ref, quant))
    q_sq = sum(b * b for b in quant)
    return {
        "n": n,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "max_abs_err": max(abs(a - b) for a, b in zip(ref, quant)),
        "rel_frobenius": math.sqrt(se / ref_sq) if ref_sq else 0.0,
        "cosine": dot / math.sqrt(ref_sq * q_sq)
        if ref_sq and q_sq else (1.0 if ref_sq == q_sq else 0.0),
        "snr_db": 10 * math.log10(ref_sq / se) if se else math.inf,
        "ref_rms": math.sqrt(ref_sq / n),
        "zero_frac": sum(1 for b in quant if b == 0.0) / n,
        "ref_zero_frac": sum(1 for a in ref if a == 0.0) / n,
    }


def compare_rows(rows, formats=("fp4_g32", "q8_g32", "fp16")) -> dict:
    """Aggregate metrics over sampled rows (flattened)."""
    flat_ref: list[float] = []
    flat_q = {f: [] for f in formats}
    for row in rows:
        row = list(row)
        flat_ref.extend(row)
        for f in formats:
            flat_q[f].extend(FORMATS[f][0](row))
    return {f: {**error_metrics(flat_ref, flat_q[f]),
                "bytes_per_weight": FORMATS[f][1]}
            for f in formats}


def perplexity_proxy(rows, formats=("fp4_g32", "q8_g32", "fp16"),
                     n_activations: int = 64, seed: int = 987654321,
                     activation_std: float = 1.0) -> dict:
    """Logit-perturbation proxy (NOT model perplexity; see module
    docstring). Rows = toy lm_head; each seeded Gaussian activation
    gives reference logits y and quantised logits y'; report mean
    KL(softmax(y) || softmax(y')), mean CE increase, exp of it, and
    argmax agreement."""
    rows = [list(r) for r in rows]
    if len(rows) < 2:
        raise ValueError("proxy needs at least 2 rows (logits)")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("proxy rows must share a width")
    quant_rows = {f: [FORMATS[f][0](r) for r in rows] for f in formats}
    rng = random.Random(seed)
    agg = {f: {"kl": 0.0, "dce": 0.0, "agree": 0} for f in formats}
    for _ in range(n_activations):
        x = [rng.gauss(0.0, activation_std) for _ in range(width)]
        y = [sum(w * a for w, a in zip(r, x)) for r in rows]
        m = max(y)
        exps = [math.exp(v - m) for v in y]
        p = [e / sum(exps) for e in exps]
        ref_argmax = max(range(len(y)), key=lambda i: y[i])
        for f in formats:
            yq = [sum(w * a for w, a in zip(r, x))
                  for r in quant_rows[f]]
            mq = max(yq)
            lse_q = mq + math.log(sum(math.exp(v - mq) for v in yq))
            # KL(p||q) and CE increase are the same quantity here:
            # CE(q) - CE(p) under p-distributed targets = KL(p||q).
            kl = sum(pi * ((yi - (m + math.log(sum(exps))))
                           - (yqi - lse_q))
                     for pi, yi, yqi in zip(p, y, yq) if pi > 0)
            agg[f]["kl"] += kl
            agg[f]["dce"] += kl
            agg[f]["agree"] += (
                max(range(len(yq)), key=lambda i: yq[i]) == ref_argmax)
    return {f: {"mean_kl_nats": a["kl"] / n_activations,
                "ppl_ratio_proxy": math.exp(a["dce"] / n_activations),
                "argmax_agreement": a["agree"] / n_activations,
                "n_activations": n_activations, "rows": len(rows),
                "width": width}
            for f, a in agg.items()}


# ------------------------------------------------- synthetic references
def synthetic_rows(distribution: str, n_rows: int = 64, width: int = 896,
                   seed: int = 20261223, std: float = 0.02
                   ) -> list[list[float]]:
    """Labelled synthetic weight rows. ``std`` ~0.02 matches the
    scale of sampled Qwen projection weights; distributions:
    gaussian | laplace (same variance) | outlier (Gaussian + 0.1%
    of weights at 10x) | uniform (same variance)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        row = []
        for _ in range(width):
            if distribution == "gaussian":
                v = rng.gauss(0.0, std)
            elif distribution == "laplace":
                b = std / math.sqrt(2.0)
                u = rng.random() - 0.5
                v = -b * math.copysign(math.log(1 - 2 * abs(u)), u)
            elif distribution == "outlier":
                v = rng.gauss(0.0, std)
                if rng.random() < 0.001:
                    v *= 10.0
            elif distribution == "uniform":
                v = rng.uniform(-std * math.sqrt(3.0),
                                std * math.sqrt(3.0))
            else:
                raise ValueError(f"unknown distribution {distribution!r}")
            row.append(v)
        rows.append(row)
    return rows


# ------------------------------------------------------ real GGUF rows
def sample_gguf_rows(path, rows_per_tensor: int = 16,
                     seed: int = 20261223) -> tuple[dict, dict]:
    """Deterministically sample matrix rows across tensor kinds from
    a local GGUF. Returns ({label: rows}, provenance dict). Labels
    carry the source ggml type so the reference's own quantisation
    is visible in every table."""
    from gguf import GGUFFile
    rng = random.Random(seed)
    picked: dict[str, list] = {}
    with GGUFFile(path) as g:
        name = g.metadata.get("general.name", "?")
        # One tensor per (kind, layer-band): embedding, attn q/k/v/o,
        # ffn gate/up/down at early/middle/late layers.
        layers = sorted({int(n.split(".")[1]) for n in g.tensors
                         if n.startswith("blk.")})
        bands = sorted({layers[0], layers[len(layers) // 2], layers[-1]})
        wanted = ["token_embd.weight"]
        for l in bands:
            for kind in ("attn_q", "attn_k", "attn_v", "attn_output",
                         "ffn_gate", "ffn_up", "ffn_down"):
                wanted.append(f"blk.{l}.{kind}.weight")
        total_weights = 0
        for tname in wanted:
            if tname not in g.tensors:
                continue
            info = g.tensors[tname]
            n_rows, cols = info.rows_cols
            idx = sorted(rng.sample(range(n_rows),
                                    min(rows_per_tensor, n_rows)))
            rows = g.dequantize_rows(tname, idx)
            label = f"{tname} [{info.type_name}] {n_rows}x{cols}"
            picked[label] = rows
            total_weights += sum(len(r) for r in rows)
    provenance = {
        "source": str(path), "model_name": name,
        "reference": "Q4_K_M-mix dequantised weights (already "
                     "quantised; NOT the FP16 checkpoint)",
        "tensors_sampled": len(picked),
        "rows_per_tensor": rows_per_tensor,
        "weights_sampled": total_weights, "seed": seed,
    }
    return picked, provenance


def _table(title: str, results: dict, proxy: dict | None) -> str:
    lines = [f"### {title}", "",
             "| format | B/w | rel Frobenius | cosine | SNR dB | "
             "RMSE | max err | zero % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f, m in results.items():
        lines.append(
            f"| {f} | {m['bytes_per_weight']:.4f} | "
            f"{m['rel_frobenius']:.4%} | {m['cosine']:.6f} | "
            f"{m['snr_db']:.1f} | {m['rmse']:.3e} | "
            f"{m['max_abs_err']:.3e} | {m['zero_frac']:.1%} |")
    if proxy:
        lines += ["",
                  "Perplexity proxy (logit perturbation on sampled "
                  "rows; NOT model perplexity):", "",
                  "| format | mean KL nats | ppl-ratio proxy | "
                  "argmax agreement |",
                  "|---|---:|---:|---:|"]
        for f, p in proxy.items():
            lines.append(
                f"| {f} | {p['mean_kl_nats']:.3e} | "
                f"{p['ppl_ratio_proxy']:.4f} | "
                f"{p['argmax_agreement']:.1%} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gguf", help="local Qwen GGUF for real rows")
    ap.add_argument("--rows-per-tensor", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261223)
    a = ap.parse_args(argv)
    if a.gguf:
        picked, prov = sample_gguf_rows(
            a.gguf, rows_per_tensor=a.rows_per_tensor, seed=a.seed)
        print("FP4 quality vs real sampled rows")
        for k, v in prov.items():
            print(f"- {k}: {v}")
        print()
        all_rows = [r for rows in picked.values() for r in rows]
        # Proxy needs equal widths: use the embedding rows (896 wide
        # on the 0.5B) as the toy lm_head.
        emb = next(rows for label, rows in picked.items()
                   if label.startswith("token_embd"))
        print(_table(f"all sampled tensors ({prov['weights_sampled']:,} "
                     "weights)", compare_rows(all_rows),
                     perplexity_proxy(emb, seed=a.seed + 1)))
        for label, rows in picked.items():
            print(_table(label, compare_rows(rows), None))
    else:
        print("FP4 quality vs SYNTHETIC distributions (labelled "
              "synthetic; not model quality)\n")
        for dist in ("gaussian", "laplace", "outlier", "uniform"):
            rows = synthetic_rows(dist, seed=a.seed)
            print(_table(f"synthetic {dist} std=0.02, "
                         f"{len(rows)}x{len(rows[0])}",
                         compare_rows(rows),
                         perplexity_proxy(rows, seed=a.seed + 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
