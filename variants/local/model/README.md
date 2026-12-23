# Local model — Qwen2.5-0.5B/1.5B shapes, accounting, scenarios, vectors

Pre-Gowin slice C (23 Dec 2026). Stdlib Python only. Byte/MAC counts are
exact given the stated formats; every cycle/time/tok/s figure is an
**estimate on stated assumed clock and DDR bandwidth — no board, no
Gowin place-and-route, no Fmax, nothing measured.**

| file | contents |
|---|---|
| `qwen25.py` | exact published shapes, tensor/param accounting, FP4+scale storage bytes, MAC and non-MAC op accounting, KV bytes, tokenizer/host-protocol bounds |
| `performance.py` | prefill/decode cycle + bandwidth scenarios (tiles/lanes/clock/DDR), sensitivity |
| `vectors.py` | golden layer-GEMV-slice test vectors in RTL arithmetic (JSON/.vh emit), RMSNorm/RoPE/softmax/SiLU/GQA float references |
| `test_model.py` | 31 tests: directed exact values, boundaries, seeded random, cross-check vs `shared/golden.py` |
| `sampling.py` / `tokenizer_sim.py` / `kv_cache.py` / `simulate.py` | sampling reference (greedy/temp/top-k/top-p, SplitMix64), byte-BPE tokenizer + byte fallback, full GQA KV simulation, simulated TOKEN path — see `SIMULATION.md` |
| `fp4_quality.py` / `gguf.py` | FP4 g32 vs Q8/FP16 error metrics + perplexity proxy on synthetic and real sampled rows; minimal GGUF reader/dequant for local reference data |

Run: `python3 -m unittest -v` in this directory; `python3 qwen25.py`,
`python3 performance.py`, `python3 vectors.py` print the tables below.

## Shapes (published config, cross-checked vs repo docs)

Basis: `Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-1.5B-Instruct`
config values, agreeing with `docs/original/PIPELINE-JOB.md`. Parameter
totals computed from tensor shapes reproduce the published rounded
totals exactly (494M / 1,544M).

| | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
|---|---:|---:|
| hidden / intermediate | 896 / 4864 | 1536 / 8960 |
| layers | 24 | 28 |
| q heads / kv heads / head_dim | 14 / 2 / 64 | 12 / 2 / 128 |
| kv_dim (K width per layer) | 128 | 256 |
| vocab rows / tokenizer ids / spare | 151,936 / 151,665 / 271 | 151,936 / 151,665 / 271 |
| max positions / rope_theta / rms_eps | 32,768 / 1e6 / 1e-6 | 32,768 / 1e6 / 1e-6 |
| embedding params | 136,134,656 | 233,373,696 |
| params per layer | 14,912,384 | 46,797,824 |
| total params (exact) | 494,032,768 | 1,543,714,304 |
| FP4 g32 stored bytes | 262,560,000 | 820,311,040 |
| effective bytes/param | 0.5315 | 0.5314 |
| KV bytes/position FP8+scales | 6,240 | 14,448 |
| KV bytes at 4096 FP8+scales | 25,559,040 | 59,179,008 |
| matrix MACs/token incl lm_head | 493,961,216 | 1,543,569,408 |

Facts the hardware must not get wrong:

- **Tied embeddings** both sizes: one `151,936 × hidden` matrix stored
  once, used as input embedding (row lookup) and lm_head (full GEMV
  every decode token — 136M of the 0.5B's 494M MACs/token, 28%).
  Decode streams essentially every stored weight byte per token.
- **Vocab rows ≠ tokenizer length.** Byte-BPE vocab 151,643 + 22
  special tokens = 151,665 producible ids (`<|endoftext|>` 151643,
  `<|im_start|>` 151644, `<|im_end|>` 151645 = instruct EOS). The last
  271 embedding rows are padding. Host protocol (`HOST-INTERFACE.md`
  PROMPT/DECODE/TOKEN) must reject ids ≥ 151,665 on input — distinctly
  from ≥ 151,936 — and sampling must mask rows ≥ 151,665, or argmax
  over all logits could emit a padding row. `validate_token_id`,
  `validate_prompt`, `validate_session`, `argmax_masked` implement
  and test exactly this, plus prompt+decode ≤ context ≤ 32,768.
- **Qwen2 biases**: q/k/v projections only; no o/MLP bias. RMSNorm
  weights: 2 per layer + final. Small tensors are counted exactly and
  kept FP16 in the storage model (~143 KB on the 0.5B, 0.05% — the
  SRAM-resident assumption in `performance.py` is safe).

## FP4 storage accounting

Repo format: FP4 E2M1, one FP8 scale per group of 32 weights along
each row's input dimension, norms/biases FP16. That is
0.5 + 1/32 = 0.53125 B/weight before small tensors (0.5315 effective),
matching the ~0.53 B/weight in the datacentre token-cost model. Every
Qwen column count (896/1536/4864/8960) is a multiple of 32, so there
is zero row-padding waste at group 32. Alternatives, 0.5B total bytes:
group 16 = 277,996,288; group 64 = 254,841,856; FP8 weights =
494,104,320. Dropping the 271 spare embedding rows saves 128,996 B
(0.5B) / 221,136 B (1.5B) — negligible, keep checkpoint fidelity
unless lm_head row count matters for wave quantisation (it does not
at these tile counts).

Per-layer slice accounting (0.5B, one layer): q/o 896×896, k/v
128×896, gate/up 4864×896, down 896×4864 → 14,909,440 matrix
MACs/layer; MLP is 88% of layer MACs. Non-MAC elements per decode
token at context 4096 (all layers): softmax 14×4096×24 ≈ 1.38M
elements dominates; RMSNorm/RoPE/SiLU/residual/bias together are
~0.4M. `non_mac_ops_decode` breaks it down; at vector width =
tiles×lanes these cost 12,655 cycles/token on 8×16 (0.24% of compute
cycles) — non-MAC ops are not the local bottleneck at 4k context,
softmax at 32k context is the one to watch.

## KV cache bytes

FP8 KV with per-head scale byte per position (repo decision);
data-only figures are ~1.6% smaller and match the older repo table.

| context | 0.5B KV FP8+scales | 1.5B KV FP8+scales |
|---:|---:|---:|
| 512 | 3,194,880 | 7,397,376 |
| 1024 | 6,389,760 | 14,794,752 |
| 2048 | 12,779,520 | 29,589,504 |
| 4096 | 25,559,040 | 59,179,008 |
| 8192 | 51,118,080 | 118,358,016 |
| 16384 | 102,236,160 | 236,716,032 |
| 32768 | 204,472,320 | 473,432,064 |

KV re-read per decode token equals the whole cache at current
context: at 4k that is 25.6 MB vs 262.4 MB of weight stream (0.5B,
~9% overhead); at 32k it is 204 MB and attention MACs
(2·layers·hidden·context = 1.41B) exceed matrix MACs — long context
flips decode from DDR-bound to compute/KV-bound (sensitivity below).

## Cycle/bandwidth scenarios (estimates)

Decode counted as the RTL runs it: row-split GEMV waves over tiles,
`run_cycles(k_chunks, batch)` tile cost from `shared/golden.py`, +5
cycles cluster overhead per RUN descriptor (Icarus testbench figure,
simulation not hardware), descriptor count charged at the current
8-bit tile mask (64 tiles = 8 descriptors/op until mask widening).
DDR bytes/token = weight stream + KV re-read + one KV position.
Time = max(compute, DDR) + serial overhead/non-MAC. Clocks and DDR
bandwidths are assumed; 8×16 is the current Mega RTL top, 32×16/64×16
are scaled hypotheticals.

Decode at context 4096 and prefill of 512 tokens (chunk 128):

| model | scenario | decode tok/s est | bound | MAC util | DDR util | prefill s est | prefill bound |
|---|---|---:|---|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct | Mega RTL top 8x16, 50 MHz, DDR 2 GB/s (assumed) | 6.93 | ddr | 72.6% | 99.8% | 40.41 | compute |
| Qwen2.5-0.5B-Instruct | Mega RTL top 8x16, 100 MHz, DDR 4 GB/s (assumed) | 13.86 | ddr | 72.6% | 99.8% | 20.20 | compute |
| Qwen2.5-0.5B-Instruct | scaled 32x16, 100 MHz, DDR 4 GB/s (hypothetical) | 13.88 | ddr | 18.2% | 99.9% | 5.05 | compute |
| Qwen2.5-0.5B-Instruct | scaled 64x16, 100 MHz, DDR 4 GB/s (hypothetical) | 13.87 | ddr | 9.1% | 99.9% | 2.53 | compute |
| Qwen2.5-0.5B-Instruct | scaled 64x16, 100 MHz, DDR 8 GB/s (hypothetical) | 27.72 | ddr | 18.1% | 99.8% | 2.53 | compute |
| Qwen2.5-1.5B-Instruct | Mega RTL top 8x16, 50 MHz, DDR 2 GB/s (assumed) | 2.27 | ddr | 67.3% | 99.9% | 125.27 | compute |
| Qwen2.5-1.5B-Instruct | Mega RTL top 8x16, 100 MHz, DDR 4 GB/s (assumed) | 4.55 | ddr | 67.3% | 99.9% | 62.63 | compute |
| Qwen2.5-1.5B-Instruct | scaled 32x16, 100 MHz, DDR 4 GB/s (hypothetical) | 4.55 | ddr | 16.8% | 100.0% | 15.66 | compute |
| Qwen2.5-1.5B-Instruct | scaled 64x16, 100 MHz, DDR 4 GB/s (hypothetical) | 4.55 | ddr | 8.4% | 100.0% | 7.83 | compute |
| Qwen2.5-1.5B-Instruct | scaled 64x16, 100 MHz, DDR 8 GB/s (hypothetical) | 9.09 | ddr | 16.8% | 99.9% | 7.83 | compute |

Reading:

- **Decode is DDR-bound in every base scenario**, including the
  current 8×16 top at assumed 100 MHz/4 GB/s: 0.5B compute 53.5 ms
  vs DDR 72.0 ms per token. The 13.9 tok/s estimate at 4 GB/s matches
  the earlier simulator figure quoted in `../README.md` (13.9 with
  scales/KV/embedding) — same basis, now itemised: 262,416,896 B
  weights + 25,559,040 B KV read + 6,240 B KV write per token.
  More tiles buy decode nothing until DDR bandwidth rises; at
  8 GB/s the 8×16 top becomes compute-bound (18.7 tok/s est).
- **Prefill is compute-bound and slow at FPGA tile counts**: 512
  prompt tokens ≈ 20 s est on 8×16/100 MHz (0.5B), 2.5 s at 64×16.
  Prompt length, not decode rate, will dominate perceived latency
  for long prompts; chunk size trades weight re-streaming (DDR)
  against nothing compute-side. This is where lanes pay, and the
  strongest argument for tile-count scaling or host-side prefill
  assistance — stated as a model result, not a measurement.
- Descriptor overhead is negligible (845 cycles/token, 0.5B, even
  charged per-op); wave-tail waste is small at these row counts.
  lm_head is 1,101,541 of 5,349,344 compute cycles (21%) on 8×16 —
  tied-vocab cost made visible.
- Sensitivity (0.5B, 8×16/100 MHz/4 GB/s, context 4096, ratio to
  base 13.86): DDR ×0.5 → 0.50, DDR ×2 → 1.35 (compute-bound),
  clock ×0.5 → 0.67, clock ×2 → 1.00, tiles ×2 → 1.00,
  MAC efficiency 0.7 → 0.94, DDR efficiency 0.7 → 0.70,
  context 512 → 1.09, context 32768 → 0.48. DDR sustained bandwidth
  and its efficiency are the numbers board bring-up must measure
  first; clock second.

## Golden vectors

`vectors.py` emits directed slices of every real projection
(q/k/v/o/gate/up/down/lm_head): first/middle/last rows ×
start/middle/end 64-wide K-windows (72 vectors per model), filled
with the testbench code pattern, accumulated in exact RTL arithmetic
(FP4 E2M1 ×2, FP8 E4M3 ×32 truncating/saturating, NaN→0, int32).
Decoders are cross-checked against `shared/golden.py` for all 16+256
codes so the copy cannot drift. Seeded-random slices cover the full
code range. Worst-case accumulator bound for the longest Qwen row
(K=8960) is 54,940,320 — int32 accumulation cannot overflow on any
0.5B/1.5B row. Group scales apply outside the tile:
`scaled_value(acc) = acc/64 × w_scale × a_scale` exactly.
Float references for RMSNorm (eps 1e-6), RoPE (theta 1e6, rotate-half),
softmax, SiLU/SwiGLU and one GQA head (0.5B: 7 query heads per KV
head; 1.5B: 6) are included for layer-slice testbenches.

## Limits

- FP4 quality is now measured on real sampled rows vs
  Q4_K_M-dequantised reference (rel Frobenius 10.67%, cosine
  0.994304; `SIMULATION.md`), but end-to-end perplexity vs the FP16
  checkpoint is still owed — no forward pass/corpus yet, and the
  proxy there is labelled as a proxy.
- Activation/KV SRAM residency, DDR refresh/bank behaviour, host-link
  latency and sampling cost are scenario knobs or excluded, stated
  in `performance.py`; board measurements replace them.
- Prefill attention is charged as MACs on the tile array; a real
  implementation may stage it differently.
