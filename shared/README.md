# Shared primitives

Only what is genuinely common to the local and datacentre variants.
If a primitive needs variant-specific behaviour, it forks into the
variant directories instead of growing flags here.

- `rtl/piranha_tile.v` — MAC tile: LANES-wide FP4×FP8 dot-product array
  (multiplier-free shift/add FP4 product; FP8-weight mode LANES/2
  multipliers), private weight/activation BRAM, lane sequencer FSM
  (bounded loops, event wait, precision/scale config, defect disable),
  chunk-outer/batch-inner weight-stationary loop. Parameterised LANES/
  depths: local variant uses 8–16 lanes, datacentre design point is
  256 MAC/tile in silicon (same sequencer/descriptor contract).
  Arithmetic labelled fixed-point emulation: FP4 E2M1 × FP8 E4M3 →
  integers (×2 / ×32 saturating, NaN→0), int32 accumulation, group
  scales outside the tile.
- `rtl/piranha_cluster.v` — cluster fabric: 256-bit descriptor DMA
  (64-bit src), activation broadcast, sum/max reduction tree, barrier
  + epoch, mesh skid buffer, MoE expert placement table, mode/KV
  registers, defect mask.
- `rtl/f00_cluster_ctrl_stub.v` — labelled stub for the one F00-class
  controller per cluster (ring walk, wide descriptor load, event wait).
- `golden.py` / `test_golden.py` — host golden model mirroring RTL
  arithmetic and cycle counts; boundary tests.
- `tb/` — self-checking testbench + generated vectors. Run via
  `../variants/local/fpga/Makefile` (`make sim`) or directly with
  iverilog from the repo root.
- `rtl-vhdl/` + `tb-vhdl/` + `run_ghdl.sh` — VHDL-2008 port of the
  tile/cluster/stub and testbench for GHDL (GHDL cannot read the
  Verilog reference RTL). Same golden vectors, same 15-cycle RUN;
  GHDL synth succeeds for tile/cluster/Tang tops (generic netlist,
  not target-mapped LUT/FF/BRAM/DSP). Keep the two RTL versions in
  step: any Verilog change must be mirrored and both TBs re-run.
