# Local variant — appliance / private inference

Private, airgapped inference on Tang FPGA first, appliance silicon
later if it earns it. Single user, batch 1, latency and watts matter,
tokens never leave the house. LenaOS-adjacent (host may be LenaOS/F64,
Pi, or PC — host interface in `HOST-INTERFACE.md`).

## Design point

- **Target models:** Qwen2.5-0.5B-Instruct FP4 first (usable chat rate
  on Tang Mega-class DDR bandwidth), 1.5B FP4 stretch, FP8 weights as
  quality mode for 0.5B. Shapes/bandwidth table preserved in
  `../../docs/original/PIPELINE-JOB.md` (history; model choice stands).
- **Hardware:** shared tile/cluster primitives at FPGA scale —
  Tang Nano 9K top 2 tiles × 8 lanes, Tang Mega 138K top 8 tiles ×
  16 lanes (`fpga/rtl/tang_tops.v`), one F00-class cluster controller
  (stub in this slice), weights in board DDR streamed by descriptor
  DMA, activations/KV in tile BRAM, row-split decode (activation
  broadcast, no partial reduction), reduction tree for softmax/RMSNorm.
- **Decode reality:** batch-1 decode is bandwidth-bound
  (tok/s ≈ DDR BW ÷ weight bytes). Lane count beyond feeding the
  bandwidth is waste; spend area on DMA/staging. Prefill is
  compute-bound and is where lanes pay.
- **Privacy:** no network in the inference path, model resident on
  device, host link carries prompts/tokens only to the local host.
  Deterministic reductions, explicit DMA, no caches/coherence.

## Status (simulation/synthesis only, no board, no hardware claim)

- Testbench PASS (Icarus): DMA + broadcast + GEMV batch-2 vs golden,
  reduction sum/max, defect disable, event wait, MoE placement
  (shared primitive, unused locally at first), mesh, stub ring walk.
  RUN descriptor 15 cycles at K=64/batch=2/4 tiles.
- Synthesis Yosys 0.33 Gowin target (`fpga/synth_nano.ys`, manual
  script minus pathological SAT SHARE pass): Nano top 8,682 LUT +
  3,450 ALU + ~1,468 FF + 6 SDPX9 BRAM — **does not fit Tang Nano 9K
  (8,640 LUT) yet**. Optimisation slice: narrower descriptor/datapath,
  DSP-mapped FP8 multipliers (Yosys mapped to fabric; no DSP claim),
  accumulator mux trim, or 1×8 Nano config. Mega 8×16 synthesis
  timed out in ABC at 240 s in this VM — blocker recorded, Mega fit
  is an estimate from smaller runs (4×16 earlier datapath:
  38,787 LUT + 13,110 ALU), not a synthesis result. No Fmax: Gowin
  PnR needs Gowin tools/Jeff/board.
- Tok/s estimate (golden model, Qwen0.5B-shaped, excl. embedding/KV):
  ~0.56 tok/s for 4×16 at assumed 100 MB/s host DMA (DMA-bound);
  ~22 tok/s upper bound at 64×16/100 MHz/assumed 4 GB/s DDR vs
  13.9 tok/s full accounting incl. scales/KV/embedding. Estimates to
  be replaced by board measurements.

## Next slices

1. Nano-fit optimisation + Gowin PnR (Jeff/board), pinout/clock/host
   link bring-up, measured cycles vs testbench.
2. Host interface implementation (`HOST-INTERFACE.md`): model load,
   descriptor ring over host link, token streaming.
3. Mega DDR weight streaming; one full Qwen layer end-to-end vs host
   reference; quantisation quality vs Q4_K_M on real weights.
4. Real F00 cluster controller behind the stub interface.
