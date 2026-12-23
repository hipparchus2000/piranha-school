# Local variant — appliance / private inference

Private, airgapped inference on Tang Mega 138K FPGA first, appliance
silicon later if it earns it. Single user, batch 1, latency and watts
matter, tokens never leave the house. LenaOS-adjacent (host may be
LenaOS/F64, Pi, or PC — host interface in `HOST-INTERFACE.md`).

Jeff demoted Tang Nano 9K on 23 Dec 2026 to an optional tile smoke
test only. The Nano top and its history are preserved, but Nano-fit
optimisation is stopped: the small board cannot hold a useful model
resident and cannot evidence local-inference performance. Tang Mega
138K is the primary local target.

## Design point

- **Target models:** Qwen2.5-0.5B-Instruct FP4 first (usable chat rate
  on Tang Mega-class DDR bandwidth), 1.5B FP4 stretch, FP8 weights as
  quality mode for 0.5B. Shapes/bandwidth table preserved in
  `../../docs/original/PIPELINE-JOB.md` (history; model choice stands).
- **Hardware:** shared tile/cluster primitives at FPGA scale —
  Tang Mega 138K top 8 tiles × 16 lanes is the primary local target
  (`fpga/rtl/tang_tops.v`), with cluster scaling beyond 8 tiles a
  later descriptor-mask slice. Tang Nano 9K top 2 tiles × 8 lanes is
  preserved only as an optional tile smoke test. One F00-class cluster
  controller (stub in this slice), weights in Mega board DDR3 streamed
  by descriptor DMA, activations/KV in tile BRAM, row-split decode
  (activation broadcast, no partial reduction), reduction tree for
  softmax/RMSNorm.
- **Decode reality:** batch-1 decode is bandwidth-bound
  (tok/s ≈ DDR BW ÷ weight bytes). Lane count beyond feeding the
  bandwidth is waste; spend area on DMA/staging. Prefill is
  compute-bound and is where lanes pay.
- **Privacy:** no network in the inference path, model resident on
  device, host link carries prompts/tokens only to the local host.
  Deterministic reductions, explicit DMA, no caches/coherence.

## Status (simulation/synthesis only, no board, no hardware claim)

Pre-Gowin slice 23 Dec 2026; full account in
`../../docs/PRE-GOWIN-STATUS.md`, board evidence in
`../../docs/TANG-MEGA-BOARD.md`.

- Board RTL (`fpga/rtl/board/`): reset sync, UART, CRC32, framed
  host protocol + controller (HELLO/STATUS/LOAD/DESC/RUN/
  SET_PARAMS/PROMPT/DECODE/RESET/SD_LOAD/SD_INIT, bounds-checked),
  descriptor queue, DDR adapter (abstract 256-bit burst IF),
  SD SPI host. Testbenches PASS (Icarus): uart_crc, host_proto,
  desc_ddr, sd_spi, board_top, bring-up banner/echo. Cluster TB
  PASS, RUN 15 cycles K=64/batch=2/4 tiles. Verilog only.
- Stages for Gowin (`fpga/board/`): stage 0 bring-up top, stage 1
  full design same pins DDR/SD tied off, NTILE 1/2/4/8 fallback.
  Evidenced pins only; SD/DDR pins commented TODO, none invented.
  Host client `host/piranha_host.py` (8 tests). Token ids 32-bit;
  >=151,665 rejected (Qwen padding rows).
- Model (`model/`, 31 tests): Qwen2.5-0.5B/1.5B exact shapes,
  FP4 g32 storage 262,560,000 / 820,311,040 B, KV bytes, golden
  layer-slice vectors in RTL arithmetic, scenarios. Decode
  estimate 0.5B 13.86 tok/s at assumed 100 MHz + 4 GB/s DDR
  (DDR-bound), 1.5B 4.55 tok/s; prefill compute-bound. Estimates
  on stated assumptions, not measurements.
- Synthesis Yosys 0.33 Gowin target: stage-1 NTILE=1 10,683 LUT +
  5,516 ALU + 2,560 FF + 42 RAM16SDP4 + 4 SDPX9 + 5 DPX9.
  NTILE=8: 61,004 LUT + 27,503 ALU + 5,406 FF + 44 RAM16SDP4 +
  32 SDPX9 + 33 DPX9 — plausible-fit indication only. Nano history:
  8,682 LUT does not fit Nano 9K; Nano demoted, fit work stopped.
  No Fmax: Gowin PnR needs Gowin tools/Jeff/board.

## Next slices

1. Board day: identify B/C + revisions, Gowin stage 0 then stage 1
   (NTILE fallback as PnR dictates), SRAM-first programming,
   banner/HELLO/STATUS/RUN checks (checklist in TANG-MEGA-BOARD).
2. DDR3 IP generation for actual B/C, bind adapter, measure
   sustained bandwidth; SD CS pin from schematic/board, then
   SD_LOAD model into DDR.
3. Layer-slice sequencing end-to-end vs golden vectors; sampling
   (TOKEN placeholder replaced); FP4 quality vs Q4_K_M real weights.
4. Real F00 cluster controller behind stub; descriptor mask >8 tiles.
5. Optional only: Tang Nano tile smoke test; no Nano-fit programme.
