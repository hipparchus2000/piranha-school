# Pre-Gowin status — what is done, what waits for the board

Jeff direction 23 Dec 2026 18:13: "same thing for piranha, there
should only be gowin left when the board arrives". This file is the
honest account of how close that is. Verilog only; licence undecided,
no licence file. Tang Mega 138K primary; Tang Nano optional smoke
test only.

## Done and verified in this VM (23 Dec 2026)

Tests (Icarus Verilog 12.0, Yosys 0.33, Verilator 5.020, Python 3.12):

- Shared golden+vector: 18 tests OK. RTL testbenches PASS:
  cluster (RUN 19 cycles K=64/batch=2/4 tiles; pipelined REDUCE
  latency-checked 5 cycles NTILE=4), controller, wide-mask
  NTILE=16/32, layer sequencer, vector unit (directed +
  randomised vs float reference, stated tolerances).
- Board RTL testbenches PASS: `tb_uart_crc`, `tb_host_proto`,
  `tb_desc_ddr`, `tb_sd_spi`, `tb_board_top`, bring-up top
  `tb_piranha_board_top`, plus `tb_stage1_layer`: end-to-end
  LAYER slice through `piranha_stage1_top` over framed UART
  (LOAD_MODEL into SRAM, VEC_LOAD, LAYER 33 descriptors/8 vector
  ops at NTILE=2, STATUS 40B, VEC_READ vs golden, error paths,
  legacy DESC/RUN after).
- Local Qwen model: 31 tests OK (`variants/local/model/`).
- Datacentre: 48 tests OK (26 token-cost + 22 simulator).
- Host client: 15 tests OK (`variants/local/host/`).
- Board file checks PASS (`make -C variants/local/fpga/board check`):
  .gprj XML/device/files, active .cst pin set exactly the 8 evidenced
  balls, .sdc 20 ns, Tcl dry-runs B and C, refuses without
  DEVICE_VERSION.
- Verilator lint on full `piranha_stage1_top` (layer+controller+
  vector+SRAM): 155 warnings, no latch/errors — 93 unused signal,
  36 width-expand, 21 width-trunc, 2 unused param, 2 blocking-in-
  sequential (CRC, intentional), 1 empty pin (controller ring
  addr). Reviewed classes, not suppressed.

Synthesis (Yosys 0.33, Gowin target stages minus SAT SHARE):

- Bring-up top generic: 902 cells, 186 FF, 0 memories.
- Stage-1 top NTILE=1 with layer/controller/vector/SRAM slice
  (`synth_stage1.ys`, 183 s): 32,949 LUT + 11,325 ALU + ~10,788 FF
  + 123 RAM16SDP4 + 10 SDPX9 + 21 DPX9 + 2 SPX9. Yosys is far
  pessimistic vs Gowin (pre-slice NTILE=8: Yosys 88,507 LUT+ALU
  vs Gowin 7,497 logic; SRAM byte-enable and adapter staging map
  poorly in Yosys). Indication only, no fit/Fmax claim; Gowin
  rerun is the evidence. Same slice NTILE=8 Yosys (421 s):
  80,726 LUT + 32,861 ALU + ~16,333 FF + 125 RAM16SDP4 + 38 SDPX9
  + 49 DPX9. Pre-slice Yosys NTILE=1 was 10,683 LUT +
  5,516 ALU + 2,560 FF; NTILE=8 61,004 + 27,503 + 5,406 FF.

## What exists, by stage

Stage 0 — bring-up (`piranha_board_top`): clock/reset/UART/LED only,
banner `PIRANHA MEGA138K BRINGUP`, echo, `?` re-banners. Gowin
projects B/C + `build.tcl` ready. Pins evidenced from Sipeed
official examples at commit 77e5003 (see `TANG-MEGA-BOARD.md`):
clk50 V22, rst_n AB13 (KEY.1; AA13 KEY.0 fallback), uart_tx U15,
uart_rx V14, led T18/R17/U21/R19 (PMOD_LED LEFT, active-low,
dual-purpose CPU/SSPI must be enabled).

Stage 1 — full design (`piranha_stage1_top`, NTILE 1/2/4/8 tops,
board NTILE<=8; wide 32-bit mask is cluster/controller-level):
UART host protocol (framed, CRC32-gated, bounds-checked),
descriptor queue, tile/cluster MAC array, pipelined reduction,
DDR adapter (abstract 256-bit burst user IF) bound to 32 KiB
on-chip SRAM (slices, not full model), SD SPI host tied off
(CS pin unevidenced). LAYER command runs the layer sequencer
through the F00-class controller (microcoded sequencer, not a
full F00 CPU) with descriptor-source mux vs legacy DESC, OP_VEC
executing on the fixed-point vector unit (RMSNorm/RoPE/softmax/
SiLU/SwiGLU/residual/KV-append addressing, Q6.10 scratch,
host VEC_LOAD/VEC_READ). STATUS 40B exposes layer/controller/
vector state. Same physical pins as stage 0. TOKEN remains a
labelled placeholder (sampling not implemented); KV beats are
counted/sunk on board pending DDR binding; tile accumulators
are not yet routed into vector scratch (host-mediated slice).
Gowin PC trial (B provisional): stage 0 PASS Fmax 157.666 MHz;
stage 1 NTILE=8 pre-slice timing FAIL Fmax 30.398 MHz on the
old combinational reduction — pipelined since, rerun owed
(`docs/GOWIN-RESULTS.md`, incl. scaling assessment: logic ample
to NTILE=32, BSRAM binds first).

Stage 2 — DDR3 + SD bound to real pins/IP: **not done, cannot be
done pre-board** (below).

Models: Qwen2.5-0.5B/1.5B exact shapes/accounting, FP4 g32 storage
(262,560,000 / 820,311,040 bytes), KV bytes, layer-slice golden
vectors in RTL arithmetic, RMSNorm/RoPE/softmax/SiLU/GQA references,
decode/prefill scenarios (estimates: 0.5B decode 13.86 tok/s at
assumed 100 MHz + 4 GB/s DDR, DDR-bound; prefill compute-bound).
Datacentre simulator validated the token-cost assumptions and its
corrections are applied in `token_cost_model.py`: shared HBM
(0.82-0.85x dense at batch 64 vs old model), MoE expert-touch
(0.44-0.49x), saturation batch redefined (90% of asymptote).
Corrected headline (volume, batch 64, decode-only): 7B 1.65p/M,
MoE 70B/10B 4.60p/M, 70B 6.33p/M, all HBM-bound
(`variants/datacentre/RESULTS.md`, `SIMULATOR.md`). Prefill
pricing (prompt:output mix) remains a later slice.

## Exact blockers — only Gowin/board, plus these unknowns

1. **Device version B vs C** and board/SOM revisions: read FPGA
   laser marking line 3 char 5 when the board arrives. Projects for
   both exist; build.tcl refuses to guess.
2. **Gowin rerun**: Education 1.9.11.03 trial done (B provisional,
   above). Rerun stage 1 NTILE=8 after reduction pipeline +
   layer/vector/SRAM slice; clock_route_order matrix and PLL
   plan in .sdc/GOWIN-RESULTS.md. DDR examples need
   >= 1.9.12.02_SP1, upgrade before stage 2.
3. **DDR3 IP generation** in Gowin for the actual B/C, PLL, pin
   constraints from that flow (official .cst sources cited in
   TANG-MEGA-BOARD.md; DRIVE 8-vs-12 and addr[15] conflicts flagged,
   not guessed), then bind `ddr_adapter` user IF to the IP and
   measure sustained bandwidth — the number decode tok/s hangs on.
4. **SD SPI CS pin**: clk/cmd/dat0 balls evidenced (V15/Y16/AA15,
   commented in .cst); dat3/CS, card-detect, pulls unknown from
   accessible official text. Needs schematic/board inspection.
   SD RTL itself is testbench-proven against a card model.
5. **Physical tests**: PMOD_LED in LEFT connector, DIP switches,
   SRAM-first programming, banner/echo, stage-1 HELLO/STATUS/RUN
   via host client, LED meanings. Checklist in TANG-MEGA-BOARD.md.
6. **Later slices**: sampling (TOKEN placeholder), tile-acc ->
   vector-scratch routing + KV beats to DDR (autonomous layer
   dataflow), attention QK^T/weighted-V completion, FP4 quality
   vs Q4_K_M on real weights, prefill pricing. Controller is
   F00-class microcoded sequencer; a full F00 CPU is not claimed.

So: everything that can be proved without Gowin/the board is proved
above. What remains is Gowin trial with the board, the B/C and
revision identification, DDR3 IP generation/binding, SD CS pin
confirmation, and physical bring-up — in that order.
