# Piranha-school

Inference accelerator silicon/FPGA design in two separated variants,
sharing only genuinely common primitives. Jeff, 22–23 Dec 2026.

**The original idea is scrapped.** Jeff's original piranha-school
(many F00 CPUs, one per lane, each with private IRAM/DRAM) was evaluated
22 Dec and **superseded 23 Dec 13:31** in favour of the Muse design:
MAC tile + local SRAM + lane sequencer (FSM, not a CPU) + mesh /
broadcast / reduction, with **one 16-bit F00-class controller per
cluster**. The original documents are preserved under `docs/original/`
as history, marked superseded; do not build from them. See
`docs/HISTORY.md`.

## Variants — separated on purpose

| | `variants/local/` | `variants/datacentre/` |
|---|---|---|
| Purpose | private/appliance inference, airgapped, LenaOS-adjacent | minimise £/million tokens at scale |
| Target | Tang Mega 138K primary; Tang Nano 9K optional tile smoke test only | tile → cluster → chip → node → rack → pod |
| Batch | 1 (latency, single user) | 32–256 (batching-first, continuous cohorts) |
| Models | Qwen2.5-0.5B/1.5B class, FP4 weights | 7B–70B dense, MoE 70B/200B total |
| Memory | tile BRAM + board DDR, weights streamed | SRAM-resident shards + HBM streaming, KV hierarchy |
| Optimises | tok/s at batch 1, watts, privacy, simplicity | p/M tokens: capex/TMAC, utilisation, wholesale power |
| Status | RTL prototype slice: simulation PASS, synthesis recorded, no board yet | design + quantitative token-cost model + same RTL slice as first prototype |

The variants differ enough (batch regime, memory system, scheduling,
economics) that they are separate directories with separate designs.
They share only the primitives in `shared/` that are genuinely common:
the MAC tile, cluster fabric (descriptor DMA, broadcast, reduction,
barrier, mesh, defect mask, MoE placement table), the F00 cluster
controller interface/stub, the descriptor format, and the golden model.
Anything variant-specific lives in the variant directory; if a shared
primitive needs to diverge, it forks into the variants rather than
growing variant flags.

## Layout

```
docs/
  HISTORY.md            original idea, why scrapped, what replaced it
  DESCRIPTOR-ISA.md     shared descriptor format + F00 extension proposals
  original/             superseded evaluation + pipeline job (history)
shared/
  rtl/                  piranha_tile.v, piranha_cluster.v,
                        f00_cluster_ctrl_stub.v (labelled stub, not a CPU)
  rtl-vhdl/             VHDL-2008 port for GHDL (Verilog is reference)
  tb-vhdl/              GHDL testbench mirror, same golden vectors
  run_ghdl.sh           GHDL test + synthesis script
  golden.py             host golden model (mirrors RTL arithmetic/cycles)
  test_golden.py        boundary tests
  tb/                   self-checking testbench + generated vectors
variants/local/         appliance/private inference, Tang FPGA, host interface
variants/datacentre/    DESIGN.md, token_cost_model.py, RESULTS.md, tests
```

## Status and blockers

- Simulation: testbench PASS in both Icarus Verilog (reference RTL)
  and GHDL 4.1.0 (VHDL-2008 port in `shared/rtl-vhdl/`, because GHDL
  cannot read Verilog), RUN descriptor 15 cycles at K=64/batch=2/4
  tiles vs golden model, identical expected accumulators/reductions.
  GHDL synthesis (`ghdl synth`, generic VHDL netlist, not target-mapped)
  succeeds for tile, cluster, Tang Nano top and Tang Mega top; RAM
  inference recognised (Mega tile: w_mem 64x1024, a_mem halves 64x256).
  Generic netlist size is not LUT/FF/BRAM/DSP. No board in hand; no
  hardware claim; no Fmax (Gowin PnR needs Gowin tools/Jeff/board).
  Run: `GHDL=/path/to/ghdl sh shared/run_ghdl.sh all`.
- Synthesis (Yosys 0.33 Gowin target): Nano top 2×8 lanes = 8,682 LUT +
  3,450 ALU + ~1,468 FF + 6 BRAM — does not fit Tang Nano 9K.
  Jeff demoted Tang Nano 23 Dec 2026 to optional tile smoke test only;
  Nano-fit optimisation is stopped and the Nano top/history are preserved.
  Tang Mega 138K is the primary local target. Mega 8×16 synthesis timed
  out in ABC at 240 s in this VM (blocker recorded in
  `variants/local/README.md`); Mega fit is an estimate from smaller
  runs, not a synthesis result. Bounded retry 23 Dec 2026 at 180 s
  also timed out (exit 124, in OPT after techmap, before `stat`).
  No board, Fmax, or tok/s claim without
  Gowin place-and-route and hardware measurement.
- Datacentre headline (parametric estimate, volume scenario, batch 64):
  7B 1.36p/M, MoE 70B/10B-active 2.04p/M, 70B dense 5.37p/M.
  Basis/caveats in `variants/datacentre/DESIGN.md`. Next datacentre
  slice: simulator validation of efficiency and saturation assumptions.
- Repo: https://github.com/hipparchus2000/piranha-school
  Licence: undecided; no licence file added.
