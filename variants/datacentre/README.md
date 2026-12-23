# Datacentre variant — minimise £/million tokens

Batching-first, MoE-aware inference silicon: tile (256 FP4 MAC/cycle,
80 KiB SRAM, lane sequencer) → cluster (16 tiles, one F00-class
controller) → chip (1024 tiles, 655 TOPS FP4 peak, 80 MiB SRAM, HBM)
→ node → rack → pod. Weights SRAM-resident where reuse pays,
HBM-streamed at cohort ≥64 (preferably 128), KV hierarchy, disaggregated
prefill/decode, speculative decoding, defect-tolerant tiles, optical
inter-rack, liquid cooling, wholesale power.

- `DESIGN.md` — full architecture, scheduling, security, risks, slices.
- `token_cost_model.py` — runnable stdlib model (throughput ceilings,
  £/M split hw/energy/opex, whole-system capex, sensitivities,
  parametric GPU scenarios, Mac Studio reconciliation, cloud ~1p/M
  reference). `--markdown` regenerates `RESULTS.md`, `--json` headlines.
- `RESULTS.md` — generated tables; all figures parametric estimates.
- `test_token_cost_model.py` — boundary tests.
- `simulator.py` + `test_simulator.py` (22 tests) + `SIMULATOR.md` —
  discrete cohort/queue validation of the analytic assumptions.
  Its corrections (shared HBM 0.82–0.85x dense at batch 64, MoE
  expert-touch 0.44–0.49x, saturation batch redefined) are now
  applied in `token_cost_model.py`; headline p/M below is the
  corrected analytic model, decode-only.

Headline (volume £12k/chip-system, batch 64, 70% utilisation,
10p/kWh, decode-only): 7B dense 1.65p/M, 32B 4.06p/M, MoE
70B/10B-active 4.60p/M, 70B dense 6.33p/M, MoE 200B/20B 10.02p/M
— all HBM-bound at batch 64 (70B reaches compute at batch 128,
5.37p/M). Batch 1 is 3–30× dearer. ~1p/M cloud reference is below
even 7B dense on this scenario; that gap is the design target.
First engineering slice is the shared RTL prototype
(`../../shared/`, `../local/fpga/` synthesis tops) — same tile/cluster/
descriptor contract at FPGA scale. Tang Mega 138K is the primary FPGA
target; Tang Nano 9K is an optional tile smoke test only. Simulator
corrections are folded into `token_cost_model.py` (additive HBM
traffic, MoE touch, saturation redefined; efficiency stays the
compute-ceiling assumption, achieved efficiency an output). Next
datacentre slice: prompt:output mix so prefill is priced, and
expert placement/residency simulation before booking its gains.
