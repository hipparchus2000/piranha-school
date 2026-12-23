# Pre-Gowin status — what is done, what waits for the board

Jeff direction 23 Dec 2026 18:13: "same thing for piranha, there
should only be gowin left when the board arrives". This file is the
honest account of how close that is. Verilog only; licence undecided,
no licence file. Tang Mega 138K primary; Tang Nano optional smoke
test only.

## Done and verified in this VM (23 Dec 2026)

Tests (Icarus Verilog 12.0, Yosys 0.33, Verilator 5.020, Python 3.12):

- Shared golden model: 6 tests OK. Cluster testbench PASS, RUN
  descriptor 15 cycles at K=64/batch=2/4 tiles.
- Board RTL testbenches PASS: `tb_uart_crc`, `tb_host_proto`,
  `tb_desc_ddr`, `tb_sd_spi`, `tb_board_top`
  (`variants/local/fpga/tb/run_board_tests.sh`), plus bring-up top
  `tb_piranha_board_top` PASS (banner/echo/`?`/heartbeat/reset).
- Local Qwen model: 31 tests OK (`variants/local/model/`).
- Datacentre: 38 tests OK (16 token-cost + 22 simulator).
- Host client: 8 tests OK (`variants/local/host/`).
- Board file checks PASS (`make -C variants/local/fpga/board check`):
  .gprj XML/device/files, active .cst pin set exactly the 8 evidenced
  balls, .sdc 20 ns, Tcl dry-runs B and C, refuses without
  DEVICE_VERSION.
- Verilator lint on `tang_mega_board_top`: 99 warnings, no errors —
  48 unused signal, 32 width-expand, 15 width-trunc, 2 unused param,
  2 blocking-in-sequential (CRC16 function, intentional). Width
  truncations are byte-slice extractions; reviewed, not suppressed.

Synthesis (Yosys 0.33, Gowin target stages minus SAT SHARE):

- Bring-up top generic: 902 cells, 186 FF, 0 memories.
- Stage-1 top NTILE=1 (`synth_stage1.ys`, 61 s): 10,683 LUT +
  5,516 ALU + 2,560 FF + 42 RAM16SDP4 + 4 SDPX9 + 5 DPX9.
  BRAM inference works in the Gowin-target flow. Generic `synth`
  maps the same memories to FF/mux (271,929 cells) — that is a
  generic-flow artefact, not the design's size.
- Stage-1 NTILE=8 (276 s, ABC 85 s): 61,004 LUT + 27,503 ALU +
  5,406 FF + 44 RAM16SDP4 + 32 SDPX9 + 33 DPX9. LUT+ALU = 88,507
  against 138,240 LUT4 on the device — a plausible-fit indication
  only: Yosys ALU/LUT mapping is not Gowin's, and PnR/timing are
  unproven. Fallback ladder 4/2/1 ready if Gowin disagrees.

## What exists, by stage

Stage 0 — bring-up (`piranha_board_top`): clock/reset/UART/LED only,
banner `PIRANHA MEGA138K BRINGUP`, echo, `?` re-banners. Gowin
projects B/C + `build.tcl` ready. Pins evidenced from Sipeed
official examples at commit 77e5003 (see `TANG-MEGA-BOARD.md`):
clk50 V22, rst_n AB13 (KEY.1; AA13 KEY.0 fallback), uart_tx U15,
uart_rx V14, led T18/R17/U21/R19 (PMOD_LED LEFT, active-low,
dual-purpose CPU/SSPI must be enabled).

Stage 1 — full design, DDR/SD tied off (`piranha_stage1_top`,
NTILE 1/2/4/8 tops): UART host protocol (framed, CRC32-gated,
bounds-checked), descriptor queue, tile/cluster MAC array,
broadcast/reduction/barrier/mesh, DDR adapter (abstract 256-bit
burst user IF, arbiter, staging, timeout), SD SPI host
(CMD0/8/55/41/58, CMD17/18/12, CRC7/16). Same physical pins as
stage 0. HELLO/STATUS/DESC/RUN/PROMPT work; LOAD/SD time out
honestly. Host client ready (`variants/local/host/`).
Token ids are 32-bit on the wire (Qwen2.5 ids reach 151,664);
ids >= 151,665 rejected host-side (padding rows).

Stage 2 — DDR3 + SD bound to real pins/IP: **not done, cannot be
done pre-board** (below).

Models: Qwen2.5-0.5B/1.5B exact shapes/accounting, FP4 g32 storage
(262,560,000 / 820,311,040 bytes), KV bytes, layer-slice golden
vectors in RTL arithmetic, RMSNorm/RoPE/softmax/SiLU/GQA references,
decode/prefill scenarios (estimates: 0.5B decode 13.86 tok/s at
assumed 100 MHz + 4 GB/s DDR, DDR-bound; prefill compute-bound).
Datacentre simulator validates token-cost assumptions: shared HBM
correction 0.82–0.85x at batch 64, MoE expert-touch 0.44–0.49x,
saturation batch higher than analytic. Headline p/M figures should
be read with those factors; token_cost_model.py not yet updated
(recommendations in `variants/datacentre/SIMULATOR.md`).

## Exact blockers — only Gowin/board, plus these unknowns

1. **Device version B vs C** and board/SOM revisions: read FPGA
   laser marking line 3 char 5 when the board arrives. Projects for
   both exist; build.tcl refuses to guess.
2. **Gowin synthesis/PnR/timing/bitstream**: Jeff installing
   Education 1.9.11.03 on PC 23 Dec (meets wiki educational floor;
   DDR examples need >= 1.9.12.02_SP1, upgrade before stage 2).
   Stage 0/1 trial can proceed on 1.9.11.03. Commands ready:
   `make -C variants/local/fpga/board gowin DEVICE_VERSION=B|C`
   and `... DESIGN=stage1 NTILE=8` (fallback 4/2/1).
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
6. **Not pre-board work, later slices**: real F00 cluster controller
   (stub now), layer-slice sequencing end-to-end (vectors ready,
   sequencer integration owed), sampling (TOKEN is a labelled
   placeholder), FP4 quantisation quality vs Q4_K_M on real weights,
   descriptor mask widening beyond 8 tiles, token-cost model update
   from simulator findings.

So: everything that can be proved without Gowin/the board is proved
above. What remains is Gowin trial with the board, the B/C and
revision identification, DDR3 IP generation/binding, SD CS pin
confirmation, and physical bring-up — in that order.
