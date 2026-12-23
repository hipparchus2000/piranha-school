# Datacentre variant — minimise £/million tokens

Batching-first, MoE-aware inference silicon: tile (256 FP4 MAC/cycle,
80 KiB SRAM, lane sequencer) → cluster (16 tiles, one F00-class
controller) → chip (1024 tiles, 655 TOPS FP4 peak, 80 MiB SRAM, HBM)
→ node → rack → pod. Weights SRAM-resident where reuse pays,
HBM-streamed at batch ≥ saturation (~32), KV hierarchy, disaggregated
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
  discrete cohort/queue validation of the analytic assumptions:
  shared-HBM correction 0.82–0.85x at batch 64, MoE expert-touch
  0.44–0.49x, saturation batch higher than analytic. Headline p/M
  below is the analytic model; read it with those factors.

Headline (volume £12k/chip-system, batch 64, 70% utilisation,
10p/kWh): 7B dense 1.36p/M (KV-bound), MoE 70B/10B-active 2.04p/M,
70B dense 5.37p/M (compute-bound). Batch 1 is 14–35× dearer.
First engineering slice is the shared RTL prototype
(`../../shared/`, `../local/fpga/` synthesis tops) — same tile/cluster/
descriptor contract at FPGA scale. Tang Mega 138K is the primary FPGA
target; Tang Nano 9K is an optional tile smoke test only. Simulator
validation is done (above); next datacentre slice: fold its
corrections (additive HBM traffic, MoE touch factor, conditional
efficiency, prompt:output mix) into `token_cost_model.py`.
