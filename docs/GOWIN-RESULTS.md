# Gowin results — PC trial 23 Dec 2026

Gowin Education 1.9.11.03 on Jeff's PC, device version **B
provisional** (board not arrived; B/C from FPGA marking still
owed). Trial only, nothing programmed.

## Stage 0 bring-up — PASS

- Logic 280 (249 LUT + 31 ALU), 179 FF.
- Fmax 157.666 MHz vs 50 MHz constraint, no violations.
- Bitstream generated.

## Stage 1 NTILE=8 — bitstream, timing FAIL

- Logic 7,497 / 138,240 (6%): 6,850 LUT + 647 ALU; FF 4,942;
  CLS 6,051; BSRAM 9 / 340.
- Fmax 30.398 MHz vs 50 MHz. Setup violated paths 114,
  TNS -443.590 ns, hold 0. Worst slack -12.897 ns:
  tile `acc_packed` -> cluster `reduce_result`, data delay
  32.811 ns. PR1014 generic clock routing.
- Resource headroom is large (6% logic, 3% BSRAM): the design
  is timing-bound, not area-bound, at NTILE=8. Yosys estimate
  (88,507 LUT+ALU) was far pessimistic vs Gowin 7,497 —
  memories infer to BSRAM and MACs pack efficiently.

## Stage 1 rerun (faster PnR) — timing FAIL, MAC path

- PnR completed with faster settings. Fmax 13.905 MHz vs 50 MHz.
  Worst path: tile `w_mem` DO -> `acc_packed`, 71.925 ns,
  57 logic levels — the combinational BRAM-out -> FP decode ->
  16-lane serial dot-product add chain -> accumulator register.
  (Synthesis of this larger stage-1: logic 44,050/138,240 = 31.9%,
  BSRAM 128/340, per the rerun synthesis report.)
- Fix implemented: 5-stage MAC pipeline in `piranha_tile.v`
  (operand capture / decode+products / 4 partial sums / dot /
  accumulate, batch-tagged). Throughput unchanged 1 chunk/cycle;
  RUN latency +4 cycles measured (golden run_cycles k*batch+6,
  cluster RUN K=64/batch2 = 19 cycles); protocol, arithmetic and product
  truncation bit-identical. Tile TB `tb_tile_pipe.v` covers
  batch-1 same-accumulator hazard, batch-2 tags, FP8-weight mode.
- Next-worst path unknown until timing-driven rerun (below).

## Stage 1 rerun (faster PnR, MAC-pipelined) — timing FAIL, vector checksum path

- Faster PnR settings (place/route/clock 0/0/0), 50 MHz
  constraint unchanged, Tang Mega 138K device B provisional.
  Fmax 31.285 MHz (up from 13.905 MHz pre-MAC-pipeline), setup
  violated 375 endpoints, TNS -2018.586 ns, worst slack
  -11.964 ns, data delay 31.907 ns, 27 logic levels. Worst
  path: `u_board/u_vec/...mem_a.../DO[15]` ->
  `u_board/u_vec/out_checksum_31_s1/D` — the vector-unit
  checksum fold (BRAM out -> result/mask mux -> two serial
  32-bit adds). The MAC path is no longer worst.
- Resources: logic 40,394 / 138,240 (30%), registers 11,969,
  BSRAM 189 / 340 (56%), DSP 41 / 298.
- Fix implemented: 3-stage pipelined checksum fold in
  `piranha_vector_unit.v` (capture fold word -> low+high
  32-bit partial -> rotl5+partial into `out_checksum`), one
  32-bit add per stage at most, one fold/cycle throughput.
  Recurrence/arithmetic bit-identical (golden
  `vec_out_checksum_update`, exact directed checks in
  `tb_vector_unit.v`); checksum latency +2 cycles per fold
  and a successful op's `done` pulse +2 cycles (`S_DONE`
  drains the pipeline, so done still implies `out_checksum`
  final; golden `VEC_CKSUM_PIPE_LATENCY = 2`). Protocol
  otherwise unchanged.
- No 50 MHz closure claim: the 50 MHz constraint is not
  relaxed, and the next-worst path is unknown until the
  Gowin rerun measures it.

## Stage 1 rerun (faster PnR, checksum-pipelined) — timing FAIL, vector multiplier path

- Stage 1 NTILE=8, 50 MHz constraint unchanged. Fmax
  36.592 MHz (up from 31.285 MHz pre-checksum-pipeline), worst
  slack -7.328 ns. Worst path: vector-unit `mem_b` DO[15] ->
  `work_word` — BRAM out -> lane/operand mux -> shared 33x33
  multiplier -> rounding/saturate -> `work_word` lane insert,
  all in one cycle (the SwiGLU final multiply is the direct
  instance; every multiplier consumer shared the path).
- Fix implemented: 3-cycle pipelined shared multiplier in
  `piranha_vector_unit.v` (capture selected operands into
  `mul_a_r`/`mul_b_r` -> capture product into `mul_prod_r` ->
  original FSM micro-step consumes `mul_prod_r`), so no stage
  contains more than one of {BRAM+mux, multiply,
  rounding/saturate/insert}. The FSM stalls with state/sub/lane
  held during the two capture cycles. Arithmetic and protocol
  bit-identical (same operand selection, product and rounding;
  directed + randomised TB values and checksums unchanged).
- Latency: +2 cycles per multiplier micro-step (golden
  `VEC_MUL_PIPE_LATENCY` / `vec_mul_pipe_extra_cycles`, exact
  TB cycle checks): SwiGLU n=4 26->42, SiLU n=7 40->56,
  softmax n=4 87->95 (apply pass only), RoPE n=8 26->58,
  RMSNorm n=4 124->192 (includes 22 isqrt trial multiplies).
  Multiplier throughput is one micro-step per 3 cycles, not
  preserved: the serial micro-steps are dependent (tmp/silu/
  accumulator/isqrt trial) and the vector unit is not the
  throughput bottleneck next to the MAC array. Residual, KV,
  max, exp-sum and LUT micro-steps are unchanged.
- No 50 MHz closure claim: the constraint is not relaxed, and
  the next-worst path (LUT interpolation, divider, KV address
  calculation are candidates by construction) is unknown
  until the Gowin rerun measures it.

## Stage 1 rerun (faster PnR, multiplier-pipelined) — timing FAIL, payload-address path

- Stage 1 NTILE=8, faster PnR settings (place/route/clock
  0/0/0), 50 MHz constraint unchanged, Tang Mega 138K device B
  provisional. Fmax **42.705 MHz** (up from 36.592 MHz
  pre-multiplier-pipeline), worst slack -3.416 ns, setup TNS
  -95.314 ns over 89 violated endpoints, hold clean (worst
  +0.140 ns). PnR 3m18s, peak 1,817 MB, bitstream
  41,469,867 bytes, not programmed. PR1014 generic clock
  routing warning remains.
- Worst path: `u_ctrl/idx_2_s1/Q` ->
  `u_proto/payload_mem.../ADB[3]`, data delay 23.450 ns — the
  board controller's payload index (merged by synthesis with
  `pl_rd_addr`) driving the host-protocol payload BRAM address
  pins through the idx+1 adder/mux, combinationally. The
  vector multiplier path is no longer worst.
- Resources: logic 40,329 / 138,240 (30%), registers 12,069
  (9%), CLS 37%, BSRAM 189 / 340 (56%), DSP 41 / 298 (14%).
- Fix implemented: registered payload-read address stage in
  `host_proto.v` (`pl_addr_pipe` drives the payload BRAM
  address; the idx adder now only drives that register's D
  input), with a one-cycle `pl_wait` per payload byte in
  `board_ctrl.v` (header/PROMPT scan, LOAD_MODEL stream,
  VEC_LOAD stream). Payload reads run at two cycles/byte —
  the host link is UART-paced and LOAD chunks are <=512 B,
  so this is not a throughput limit — and the wait cycle
  holds address/data stable under `ld_ready` backpressure.
  Frame format, byte order and protocol unchanged.
- No 50 MHz closure claim: the constraint is not relaxed,
  and the next-worst path is unknown until the Gowin rerun
  measures it. Rerun after the F00 Gowin work to avoid PC
  contention, closing all existing Gowin windows first
  (16 GB PC; multiple ~1.8 GB instances exhaust it).

## Fixes implemented in slice/board-layer-vector (awaiting Gowin rerun)

1. **Pipelined reduction** (`piranha_cluster.v`): REDUCE snapshots
   masked tile accumulators into partial registers, then one
   pairwise tree level per cycle (one 32-bit add/compare depth).
   Latency accept -> desc_done = 3+ceil(log2 NTILE) cycles
   (NTILE=8: 6), protocol unchanged, TB latency-checked. The
   32.811 ns combinational path is gone by construction; the
   next-worst path is unknown until rerun.
2. **Clock routing prep** (no pin invented): SDC documents the
   PR1014 rerun matrix (clock_route_order 1 vs 0, place/route
   options) and the PLL plan if generic routing still costs
   margin — Gowin PLL IP generated on PC for actual B/C,
   50->50 MHz into global network for stage 1, generated-clock
   constraint from the IP instance path (template in .sdc,
   inactive until IP exists). Stage-2 DDR PLL plan unchanged
   (DDR3-SD-PREP.md).
3. **Stage 1 grew**: LAYER command (layer sequencer + F00-class
   controller in board path), vector unit (serial shared-
   multiplier datapath, BRAM LUTs), 32 KiB SRAM behind the DDR
   interface. Rerun numbers will not compare like-for-like with
   the tied-off trial above: with DDR tied off, tile BRAM
   contents were constant-optimised (hence BSRAM 9); SRAM-bound
   memory now infers real BRAM.

## Scaling assessment (labelled extrapolation, not measurement)

Basis: Gowin NTILE=8 logic 7,497 (tied-off caveat above);
Yosys old NTILE1->8 logic delta 10,330 LUT+ALU/tile scaled by
the Gowin/Yosys ratio at NTILE=8 (0.085) gives ~880 logic/tile
and ~500 fixed. FF from Yosys delta ~407/tile. Tile BRAM at
WDEPTH=1024/ADEPTH=256 is 96 Kbit/tile = 5.3 BSRAM blocks
(18 Kbit each) at ideal packing, before SRAM/vector/host BRAM.

| NTILE | logic est. | %138,240 | FF est. | tile BSRAM est. |
|---|---|---|---|---|
| 16 | ~14,500 | 11% | ~8,200 | ~85 / 340 |
| 32 | ~28,500 | 21% | ~14,700 | ~171 / 340 |
| 64 (2 clusters) | ~57,000 | 41% | ~27,700 | ~341 / 340 — over |

Logic headroom is ample to NTILE=32; **BSRAM binds first** at
current tile depths, and NTILE=64 needs shallower tile BRAM
(WDEPTH/ADEPTH are overprovisioned for streamed projections)
or shared activation storage. Timing at 16/32 is unproven:
reduction is pipelined, but DMA broadcast fan-out and descriptor
decode paths grow. `piranha_cluster_ntile16/32_top`
(`variants/local/fpga/rtl/tang_tops.v`, abstract ports, wide
mask) exist for Gowin scaling trials; board top stays NTILE<=8.

Rerun stage 1 NTILE=8 (then ladder) on PC; pass = Fmax >= 50 MHz,
setup/hold clean, exact 8 pins. Capture next-worst path, logic/
FF/BSRAM/DSP/PLL, PR1014 presence, clock_route_order used.

### Timing-driven rerun pack (MAC-, checksum- and multiplier-pipelined)

Do NOT use the faster PnR settings for the verdict run; they were
for turnaround only. Timing-driven = build.tcl defaults
PLACE_OPTION=2 ROUTE_OPTION=1 CLOCK_ROUTE_ORDER=1, global_freq 50.
On the PC, from the extracted pack root:

    set DEVICE_VERSION=B
    set DESIGN=stage1
    set NTILE=8
    gw_sh variants\local\fpga\board\gowin\build.tcl

(or `make gowin DEVICE_VERSION=B DESIGN=stage1 NTILE=8` in
variants/local/fpga/board where make exists). B provisional until
board marking read. Synthesis + PnR + bitstream generation only —
do not program. Report: Fmax, setup/hold violations + TNS, worst
path endpoints/delay/logic levels, logic/FF/CLS/BSRAM/DSP, PR1014,
bitstream size. If Fmax still <50 MHz, the worst path decides the
next pipeline cut; do not relax the 50 MHz constraint to pass.

### Payload-address pipelined rerun, 24 Dec 2026

Stage1 NTILE=8, device B provisional, faster PnR 0/0/0 (same
basis as the 42.705 MHz run), 50 MHz constraint, Gowin
Education 1.9.11.03 on Jeff's PC, pack
`piranha-stage1-payloadpipe.tar.gz`, extracted to
`piranha-payloadpipe\`. PnR completed, bitstream generated
(`piranha_stage1.fs` 41,725,537 bytes), **not programmed**.
PR1014 (clk50_d generic routing) still present.

- **Fmax 48.048 MHz** (was 42.705), still short of 50.
- Setup TNS **-8.714 ns / 23 endpoints** (was -95.314 / 89);
  hold clean, TNS 0.000 / 0.
- Worst path now in the vector unit, not the controller:
  slack -0.812 ns, delay 26.013 ns, from
  `u_board/u_vec/gowin_add_SDPB_mem_a...` through
  `ser_a_4`/`exp_diff_4/5`/`exp_interp_3/6` (exp LUT +
  interpolation chain). The controller-index ->
  payload-address path that capped the previous run is gone
  from the top paths; the payload-address register did its job.
- Next cut, if pursued: pipeline the vector exp path
  (register between exp_diff and exp_interp, or split the
  interpolation multiply), same protocol-preserving pattern.
  Timing-driven PnR (2/1/1) also still owed for a verdict run;
  faster settings prove fit/bitstream only.

### Release decision, 24 Dec 2026

Jeff: release at 48 MHz with the caveat, as with F00 at
9 MHz. `docs/RELEASE-48MHZ.md` is the release note. The
48.048 MHz figure is Fmax under a 50 MHz constraint; the
board clock is still 50 MHz, so a PLL derate to 48 MHz (or
lower, for margin) plus a clean rerun is required before
programming. No 50 MHz closure claim.
