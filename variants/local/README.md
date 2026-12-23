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

- Testbench PASS (Icarus Verilog reference RTL and GHDL 4.1.0 VHDL
  port): DMA + broadcast + GEMV batch-2 vs golden, reduction sum/max,
  defect disable, event wait, MoE placement (shared primitive, unused
  locally at first), mesh, stub ring walk. RUN descriptor 15 cycles
  at K=64/batch=2/4 tiles in both simulators, identical results.
  GHDL is VHDL-only and reference RTL is Verilog-2001, so
  `shared/rtl-vhdl/` + `fpga/rtl-vhdl/tang_tops.vhd` are a faithful
  VHDL-2008 translation; `shared/run_ghdl.sh` runs test + synthesis.
  GHDL synth succeeds tile/cluster/Nano/Mega (generic VHDL netlists
  305/407/271/423 KB, RAM inference recognised); generic netlist size
  is not target LUT/FF/BRAM/DSP and proves synthesisability only.
- Synthesis Yosys 0.33 Gowin target (`fpga/synth_nano.ys`, manual
  script minus pathological SAT SHARE pass): Nano top 8,682 LUT +
  3,450 ALU + ~1,468 FF + 6 SDPX9 BRAM — **does not fit Tang Nano 9K
  (8,640 LUT)**. This is recorded history, not a work item: Nano-fit
  optimisation is stopped, multipliers mapped to fabric, and no DSP
  claim is made. Mega 8×16 synthesis timed out in ABC at 240 s in this
  VM — blocker recorded, Mega fit is an estimate from smaller runs
  (4×16 earlier datapath: 38,787 LUT + 13,110 ALU), not a synthesis
  result. Bounded retry 23 Dec 2026: `timeout 120 yosys synth_mega.ys`
  timed out (exit 124) before `stat`, so no new Mega LUT/FF/BRAM/DSP
  numbers. Further bounded retry 23 Dec 2026 `timeout 180` also timed
  out exit 124 in OPT after techmap, before `stat`. No Fmax: Gowin PnR
  needs Gowin tools/Jeff/board.
- Cycle/bandwidth estimates only, explicit assumptions, not board
  measurements: golden-model Qwen0.5B-shaped accounting excl.
  embedding/KV gives ~0.56 tok/s for 4×16 at assumed 100 MB/s host DMA
  (DMA-bound); ~22 tok/s upper bound at 64×16/100 MHz/assumed 4 GB/s
  DDR vs 13.9 tok/s full accounting incl. scales/KV/embedding. No
  board, Fmax, or tok/s claim without Gowin place-and-route and
  hardware measurement. Estimates to be replaced by board measurements.

## Next slices

1. Tang Mega 138K cluster scaling + DDR3 interface/controller work:
   descriptor-mask widening beyond 8 tiles, DDR3 weight streaming,
   staging SRAM/DMA sizing, bounded synthesis attempts with timeouts
   reported honestly, then Gowin PnR with Jeff/board for measured
   LUT/FF/BRAM/DSP/Fmax.
2. Host interface implementation (`HOST-INTERFACE.md`): model load
   into Mega DDR3, descriptor ring over host link, token streaming,
   pinout/clock/host-link bring-up, measured cycles vs testbench.
3. Qwen2.5-0.5B/1.5B FP4 layer slices end-to-end vs host reference;
   quantisation quality vs Q4_K_M on real weights; cycle/bandwidth
   model updated from measured DDR behaviour, assumptions stated.
4. Real F00 cluster controller behind the stub interface.
5. Optional only: Tang Nano tile smoke test if a fitted 1×8/2×8 top
   falls out of shared work; no Nano-fit optimisation programme.
