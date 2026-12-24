# Piranha-school

**Support LenaOS Team:** [Ko-fi — one-off £1](https://ko-fi.com/lenaosteam) · [Patreon — £5, £15 or £100 a month](https://www.patreon.com/c/LenaOSTeam)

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
controller (16-bit microcoded sequencer, not a full F00 CPU), the
layer-slice sequencer, the descriptor format, and the golden model.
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
                        f00_cluster_ctrl.v (microcoded sequencer,
                        not a full F00 CPU), piranha_layer_seq.v
  golden.py             host golden model (mirrors RTL arithmetic/cycles)
  test_golden.py        boundary tests
  tb/                   self-checking testbench + generated vectors
variants/local/         appliance/private inference, Tang FPGA, host interface
variants/datacentre/    DESIGN.md, token_cost_model.py, RESULTS.md, tests
```

## Status and blockers

**48 MHz caveat release (24 Dec 2026):** stage-1 NTILE=8
measured **Fmax 48.048 MHz** in Gowin (50 MHz constraint, 23
violated endpoints, bitstream generated, not programmed, no
board yet). Released at measured speed per Jeff, with the
clock caveat and PLL derate steps in `docs/RELEASE-48MHZ.md`;
full timing record in `docs/GOWIN-RESULTS.md`. Plainly: the
generated bitstream is still clocked from the board's 50 MHz
oscillator, so it is timing-violating as generated — a real
48 MHz (or 45 MHz for margin) bitstream needs the Gowin PLL
derate and a clean rerun before programming. 50 MHz closure
(vector exp pipeline and/or timing-driven PnR) is future work,
not a release gate. Parked for a week from 24 December 2026;
the Tang Mega board had not arrived.

Pre-Gowin slice complete 23 Dec 2026 (Jeff: "there should only be
gowin left when the board arrives"). Full account:
`docs/PRE-GOWIN-STATUS.md`; board evidence/checklist:
`docs/TANG-MEGA-BOARD.md`.

- RTL is **Verilog only** (Jeff, 23 Dec 2026). Verified: shared
  golden 6 tests, cluster TB PASS (RUN 19 cycles K=64/batch=2),
  board TBs PASS (uart/crc, host protocol, descriptor/DDR adapter,
  SD SPI, board top, bring-up banner/echo), local Qwen model 31
  tests, datacentre 48 tests (26 token-cost + 22 simulator), host
  client 8 tests, board file checks PASS. Verilator lint: 99
  warnings, no errors (unused/width, reviewed).
- Board stages ready for Gowin: stage 0 bring-up (banner/echo/LED,
  evidenced pins clk50 V22, rst AB13, UART U15/V14, LED
  T18/R17/U21/R19) and stage 1 full host/cluster design behind the
  same pins with DDR/SD tied off, NTILE 1/2/4/8 fallback tops.
  Gowin projects B/C + build.tcl for both stages; B/C unknown until
  FPGA marking is read, build refuses to guess.
- Synthesis (Yosys 0.33 Gowin target): stage-1 NTILE=1 =
  10,683 LUT + 5,516 ALU + 2,560 FF + 42 RAM16SDP4 + 4 SDPX9 +
  5 DPX9 (BRAM inference works). NTILE=8: 61,004 LUT + 27,503 ALU
  + 5,406 FF + 44 RAM16SDP4 + 32 SDPX9 + 33 DPX9 (276 s) —
  plausible-fit indication only, not a fit claim. Nano history
  preserved (8,682 LUT, does not
  fit Nano 9K; Nano demoted to optional smoke test, fit work
  stopped). Gowin PnR has since measured Fmax 48.048 MHz
  (above); no tok/s claim without hardware.
- Local model: Qwen2.5-0.5B/1.5B exact accounting, FP4 g32 bytes,
  KV, golden layer-slice vectors; decode estimate 13.86 tok/s
  (0.5B, assumed 100 MHz + 4 GB/s DDR, DDR-bound) — estimate, not
  measurement. Token ids 32-bit on wire; >=151,665 rejected.
- Datacentre headline (corrected analytic, volume, batch 64,
  decode-only): 7B 1.65p/M, MoE 70B/10B 4.60p/M, 70B 6.33p/M, all
  HBM-bound. Simulator corrections (shared HBM 0.82–0.85x dense,
  MoE expert touch 0.44–0.49x at batch 64 vs the old model) are
  applied in the token-cost model
  (`variants/datacentre/SIMULATOR.md`, `RESULTS.md`).
- Remaining: PLL derate + clean rerun, board arrival, B/C +
  revision ID, DDR3 IP generation/binding + bandwidth
  measurement, SD CS pin confirmation, physical bring-up.
  Exact blockers in PRE-GOWIN-STATUS.
- Repo: https://github.com/hipparchus2000/piranha-school

## Licence

Software and documentation are MIT licensed (`LICENSES/MIT.txt`).
RTL and hardware design source are licensed under CERN-OHL-P v2
(`LICENSES/CERN-OHL-P-2.0.txt`). See `LICENSE` for the exact split.
The Piranha / Piranha-school name and any logos are not licensed;
no trademark rights are granted and no endorsement is implied.
