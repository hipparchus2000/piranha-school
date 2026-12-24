# Shared primitives

Only what is genuinely common to the local and datacentre variants.
If a primitive needs variant-specific behaviour, it forks into the
variant directories instead of growing flags here.

- `rtl/piranha_tile.v` — MAC tile: LANES-wide FP4×FP8 dot-product array
  (multiplier-free shift/add FP4 product; FP8-weight mode LANES/2
  multipliers), private weight/activation BRAM, lane sequencer FSM
  (bounded loops, event wait, precision/scale config, defect disable),
  chunk-outer/batch-inner weight-stationary loop, 5-stage MAC
  pipeline (operand capture -> products -> partial sums -> dot ->
  accumulate; 1 chunk/cycle throughput, RUN latency +4 vs the
  pre-pipeline design, golden.py run_cycles). Parameterised LANES/
  depths: local variant uses 8–16 lanes, datacentre design point is
  256 MAC/tile in silicon (same sequencer/descriptor contract).
  Arithmetic labelled fixed-point emulation: FP4 E2M1 × FP8 E4M3 →
  integers (×2 / ×32 saturating, NaN→0), int32 accumulation, group
  scales outside the tile.
- `rtl/piranha_cluster.v` — cluster fabric: 256-bit descriptor DMA
  (64-bit src), activation broadcast, sum/max reduction tree, barrier
  + epoch, mesh skid buffer, MoE expert placement table, mode/KV
  registers, defect mask.
- `rtl/f00_cluster_ctrl.v` — one F00-class controller per cluster:
  16-bit microcoded descriptor sequencer (ring walk + program stream,
  validation, watchdog timeout, status/error), honestly not a full
  F00 CPU. `rtl/piranha_layer_seq.v` — layer-slice descriptor
  program (RMSNorm→QKV→RoPE→KV→attention→O→residual→MLP) driving
  the controller's program port; VEC stages sequence vector ops,
  MAC stages execute on tiles.
- `rtl/piranha_vector_unit.v` (+ generated `piranha_vec_lut.v`) —
  Q6.10 fixed-point vector unit, 4 lanes, A/B/C scratch:
  RMSNorm, RoPE, softmax, SiLU/SwiGLU, residual, KV-append
  addressing. `out_checksum` fold is a 3-stage pipeline (word
  capture -> low+high partial -> rotl5+partial; bit-identical
  recurrence, done +2 cycles while it drains, golden
  `vec_out_checksum_update`). The shared 33x33 multiplier is
  likewise 3-cycle pipelined (operand capture -> product
  capture -> FSM consume; bit-identical arithmetic, +2 cycles
  per multiplier micro-step, golden
  `vec_mul_pipe_extra_cycles`). Board descriptor mux starts it on
  OP_VEC and holds completion until it finishes.
- `golden.py` / `test_golden.py` / `test_vector.py` — host golden
  model mirroring RTL arithmetic (incl. bit-exact `vec_*`) and
  cycle counts; boundary + seeded-random tolerance tests.
- `tb/` — self-checking testbench + generated vectors. Run via
  `../variants/local/fpga/Makefile` (`make sim`) or directly with
  iverilog from the repo root.
- Verilog only: Icarus simulation, Yosys synthesis; no VHDL/GHDL.
