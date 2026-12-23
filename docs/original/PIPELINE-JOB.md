> **SUPERSEDED / SCRAPPED (Jeff, 23 Dec 2026 13:31).** The original
> many-F00-per-lane idea in this document is scrapped in favour of the
> Muse design: MAC tile + lane sequencer + one F00-class controller per
> cluster, in two separated variants (local / datacentre). This file is
> preserved as history only; do not build from it. See ../../README.md
> and ../HISTORY.md.

# Pipeline job — Piranha-school inference accelerator

Jeff, 22 Dec 2026: put piranha-school in the Pipeline, tailor it to run
our Qwen model perhaps, Muse to decide best approaches. 2D mesh like
Inmos transputer.

## Placement

Staged **after** F64 coherence slice and LenaOS 1.1 list clear. Separate
core programme; does not block LenaOS, F64, mobile or product work.
Evaluation/design only until those gates clear; no board purchases.

## Target model — the Qwen LenaOS actually uses

LenaOS runs **Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, Q4_K_M
GGUF** (README/book, verified in tree 22 Dec 2026).

| | 0.5B | 1.5B |
|---|---:|---:|
| Params | 494M | 1,544M |
| Hidden / layers | 896 / 24 | 1,536 / 28 |
| Query / KV heads, head dim | 14 / 2, 64 | 12 / 2, 128 |
| FFN intermediate | 4,864 | 8,960 |
| Vocab (tied embedding) | 151,936 | 151,936 |
| Raw FP4 weights | ~247 MB | ~772 MB |
| Raw FP8 weights | ~494 MB | ~1,544 MB |
| KV cache FP8, 4k context | ~25 MB | ~59 MB |
| KV cache FP16, 4k context | ~50 MB | ~117 MB |

Raw weight bytes exclude scales/metadata; block scales add roughly
3–6% estimate. Decode reads essentially all weights per token
(lm_head is the tied embedding matrix), so tokens/s ≈ sustained
bandwidth ÷ weight bytes, before overhead:

| Sustained BW | 0.5B FP4 | 1.5B FP4 | 0.5B FP8 | 1.5B FP8 |
|---|---:|---:|---:|---:|
| 2 GB/s | 8.1 tok/s | 2.6 | 4.0 | 1.3 |
| 4 GB/s | 16.2 | 5.2 | 8.1 | 2.6 |
| 6 GB/s | 24.3 | 7.8 | 12.1 | 3.9 |
| 8 GB/s | 32.4 | 10.4 | 16.2 | 5.2 |

Estimates, upper bound; real rate lower with KV reads, scales,
non-MAC ops and DMA inefficiency. Tang Mega DDR3 sustained estimate
2–6 GB/s: **0.5B FP4 is the FPGA demonstrator target (usable chat
rate), 1.5B FP4 the stretch target, FP8 weights a quality mode for
0.5B only on FPGA.** ASIC/gate-array with LPDDR-class bandwidth is
where 1.5B FP4 at 10+ tok/s lives.

## Quantisation decision

- Weights FP4 E2M1 with per-group block scales (group 32), activations
  FP8 E4M3, accumulate FP16 with FP32 rescale on long K (896/1536/4864/
  8960 dot lengths). Matches Q4_K_M quality class LenaOS already ships;
  requantise from source checkpoint, validate perplexity/outputs vs
  Q4_K_M reference before RTL commits to format.
- KV cache FP8 with per-head scales; FP16 fallback mode. 4k context
  default, 8k stretch (KV doubles, still fits 1 GB DDR beside 0.5B;
  1.5B FP4 + 8k FP8 KV ≈ 890 MB estimate, tight).
- RMSNorm, RoPE, SiLU, softmax on F00 lanes + reduction tree, not
  fixed-function, until profiling says otherwise.

## Architecture (from evaluation + comms study)

F00 lane controller + 16-wide FP8 / 32-wide FP4 MAC, private IRAM/DRAM,
output-stationary row-split decode (activation broadcast, no partial
reduction), tile reuse prefill, 2D mesh neighbour links (transputer
spirit), broadcast tree, reduction tree (softmax/RMSNorm), edge staging
SRAM, explicit DMA, no coherence. Host queue driver: LenaOS **F64 variant only** (Jeff, 23 Dec 2026), not x86/Pi LenaOS generally.
64-lane Tang Mega target ≈0.21 TOPS estimate; decode is
bandwidth-bound so lane count beyond feeding bandwidth is waste —
size array to bandwidth, spend area on DMA/staging.

## Slices and gates

1. Quantisation validation: FP4/FP8 Qwen 0.5B vs Q4_K_M outputs.
2. One lane simulation, GEMV row-split golden-model, cycle-counted.
3. Four lanes: broadcast/reduction/mesh/barrier, softmax, one full
   Qwen layer end-to-end vs host reference.
4. Tang Nano 4-lane bring-up; Tang Mega 64-lane when board + PnR exist.
5. LenaOS driver (F64 variant only) + demo: Qwen2.5-0.5B FP4 measured tok/s vs table.
6. Later/future only (Jeff, 23 Dec 2026): consider USB-key accelerator for Pi, a Pi HAT, or a PC accelerator. Not started/designed/purchased now; current driver remains F64 variant only.
Kill criteria as evaluation paper: lane >2,500 LUT, <80 MHz,
interconnect >20% lane LUT, barrier/reduce >5% layer time, quantised
quality materially below Q4_K_M.

## Comparison variants (Jeff, 23 Dec 2026 12:29)

After current work completes, isolated directories, local commits only,
no push until synthesis complete: A) F00 per lane (baseline), B) one CPU
per cluster (F00 cluster controller + lane sequencers/FSMs), C) RISC-V
in the Tang (exact core/source/licence recorded), D) any other worthwhile
idea (e.g. pure custom sequencer, no per-lane CPU). Compare on same
Qwen2.5-0.5B FP4 basis: cycles, synthesis LUT/FF/BRAM/DSP/Fmax where
feasible, TMAC/s, decode tok/s at stated bandwidth, prefill, area/MAC,
control overhead, toolchain/verification burden. Simulator vs synthesis
vs hardware labelled; no hardware claims without a run.

Future demonstrator route (Jeff, 23 Dec 2026 12:32): Tang board as USB
accelerator, model resident in Tang DDR, host Pi/PC running
llama.cpp/llama-style front end with custom backend/protocol, tokens
streamed back. Future only; capacity/bandwidth to be verified from
actual Tang board specs before any claims. No purchase/push.
