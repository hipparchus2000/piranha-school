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
  (`fpga/rtl/tang_tops.v`); the descriptor tile mask is 32-bit
  (cluster/controller NTILE≤32, board top ports still 8-bit).
  Tang Nano 9K top 2 tiles × 8 lanes is preserved only as an
  optional tile smoke test. One F00-class cluster controller
  (microcoded sequencer in this slice), weights in Mega board DDR3
  streamed by descriptor DMA, activations/KV in tile BRAM, row-split decode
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
  SET_PARAMS/PROMPT/DECODE/RESET/SD_LOAD/SD_INIT/LAYER/VEC_LOAD/
  VEC_READ, bounds-checked), descriptor queue + source mux
  (host DESC queue | layer sequencer through F00-class controller),
  vector unit on OP_VEC (Q6.10 RMSNorm/RoPE/softmax/SiLU/SwiGLU/
  residual/KV-append addressing, scratch via VEC_LOAD/READ),
  DDR adapter (abstract 256-bit burst IF) + on-chip SRAM binding,
  SD SPI host. Testbenches PASS (Icarus): uart_crc, host_proto,
  desc_ddr, sd_spi, board_top, bring-up banner/echo, stage-1
  end-to-end LAYER slice, vector unit directed/randomised vs
  float reference. Cluster TB PASS, RUN 19 cycles K=64/batch=2/
  4 tiles. Verilog only.
- Stages for Gowin (`fpga/board/`): stage 0 bring-up top, stage 1
  full design same pins, DDR IF on 32 KiB SRAM (layer slices run
  before DDR3 IP exists), SD tied off, NTILE 1/2/4/8 fallback
  (board NTILE<=8; wide 32-bit mask is cluster/controller-level).
  Evidenced pins only; SD/DDR pins commented TODO, none invented.
  Host client `host/piranha_host.py` (15 tests). Token ids 32-bit;
  >=151,665 rejected (Qwen padding rows).
- Model (`model/`, 31 tests): Qwen2.5-0.5B/1.5B exact shapes,
  FP4 g32 storage 262,560,000 / 820,311,040 B, KV bytes, golden
  layer-slice vectors in RTL arithmetic, scenarios. Decode
  estimate 0.5B 13.86 tok/s at assumed 100 MHz + 4 GB/s DDR
  (DDR-bound), 1.5B 4.55 tok/s; prefill compute-bound. Estimates
  on stated assumptions, not measurements.
- Synthesis Yosys 0.33 Gowin target, stage-1 NTILE=1 with
  layer/vector/SRAM slice: 32,949 LUT + 11,325 ALU + ~10,788 FF +
  123 RAM16SDP4 + 10 SDPX9 + 21 DPX9 (183 s). Yosys is far
  pessimistic vs Gowin: pre-slice NTILE=8 Gowin actual (B
  provisional) 7,497 logic / 4,942 FF / BSRAM 9, Fmax 30.398 MHz
  timing FAIL on old combinational reduction (pipelined since;
  rerun owed, docs/GOWIN-RESULTS.md). No fit/Fmax claim from
  Yosys. Nano demoted, fit work stopped.

## Next slices

1. Board day: identify B/C + revisions, Gowin stage 0 then stage 1
   (NTILE fallback as PnR dictates), SRAM-first programming,
   banner/HELLO/STATUS/RUN checks (checklist in TANG-MEGA-BOARD).
2. DDR3 IP generation for actual B/C, bind adapter, measure
   sustained bandwidth; SD CS pin from schematic/board, then
   SD_LOAD model into DDR.
3. Route tile accumulators into vector scratch + KV beats into
   DDR (activations/KV currently cross via host/DMA_A and counted
   sink beats); sampling (TOKEN placeholder replaced); FP4
   quality vs Q4_K_M real weights.
4. Full F00 CPU core behind the microcoded controller interface.
5. Optional only: Tang Nano tile smoke test; no Nano-fit programme.
