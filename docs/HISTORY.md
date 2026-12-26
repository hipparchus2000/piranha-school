# History — original idea, superseded

22 Dec 2026, Jeff: *"make lite gpu by piling loads of f00 in with Fp4
and fp8 sort of thing. loads of them on parallel, each with their own
instruction ram and data ram. piranha-school."*

Evaluation (`original/PIRANHA-SCHOOL-EVALUATION.md`, preserved) found:
useful as a programmable many-core accelerator only with a vector MAC
unit per core — bare scalar F00 lanes would be ~100× too slow; decode
at batch 1 is bandwidth-bound, not TOPS-bound; hybrid broadcast +
reduction trees + 2D mesh (transputer spirit) is the right comms
arrangement; row-split decode needs no partial reduction. Pipeline job
(`original/PIPELINE-JOB.md`) tailored it to Qwen2.5-0.5B/1.5B FP4 on
Tang FPGA. A host simulator slice measured those claims (decode
bandwidth-bound at every lane count ≥4 at 4 GB/s, 64 lanes at 3.3% MAC
utilisation in decode, FP4 quantisation Q4-class).

23 Dec 2026 13:04, Jeff redirected to datacentre-style inference
silicon to minimise token cost, then to an FPGA prototype, then
13:31: **scrap the original idea, use the Muse design, separate
local and datacentre variants in one piranha-school repo.**

What changed and why:

- **F00 per lane → sequencer per tile, one F00-class controller per
  cluster.** Per-lane CPUs spend area/power/verification on control
  where decisions aren't; MACs are the product, control centralises.
- **One design → two variants.** Local appliance inference (batch 1,
  latency, privacy, Tang FPGA) and datacentre inference (batch 32–256,
  MoE, HBM/SRAM hierarchy, £/M tokens) optimise opposite things.
  Shared primitives only where genuinely common (`../shared/`).
- Kept from the original: FP4 weights + FP8 activations, private
  SRAM per tile, mesh/broadcast/reduction, explicit DMA, no cache
  coherence, deterministic reductions, Qwen-class local target,
  Tang Nano → Mega FPGA path, F00 heritage as cluster controller.

26 Dec 2026: display name and repo shortened to **Piranha**
(github.com/hipparchus2000/piranha; old piranha-school URL redirects).
Many small mouths, one big bite — provided each mouth has teeth
(the MAC array) and the river (bandwidth, or batch) can feed them.
