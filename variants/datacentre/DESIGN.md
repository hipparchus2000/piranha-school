# Piranha datacentre — inference silicon to minimise £/million tokens

Jeff, 23 Dec 2026 13:04: stop all other piranha work; sole stream is
datacentre-style inference silicon starting from piranha tiles
(MAC + local SRAM + sequencer + mesh), one 16-bit F00-class controller
per cluster, batching-first, MoE-aware, weights near MACs.
Follow-up same day: prototype it on FPGA as the first engineering slice.

Status: design + quantitative model + FPGA RTL prototype slice (simulation
and generic/Gowin-target synthesis only; no board in hand, no hardware
claims, nothing pushed, no spend). All figures are estimates with basis
stated. Companion files: `token_cost_model.py` (runnable model),
`RESULTS.md` (generated tables); shared RTL/testbench/golden model in
`../../shared/`, FPGA synthesis tops in `../local/fpga/`. Local variant
is separated in `../local/`; original many-F00 idea superseded
(`../../docs/HISTORY.md`).

Prior work this builds on (read, not continued): piranha-school evaluation
and pipeline job (many small cores, FP4/FP8, mesh/broadcast/reduction,
Qwen2.5-0.5B/1.5B shapes) and the host-simulator results (decode is
bandwidth-bound at batch 1; 64 lanes at 3.3% MAC utilisation in decode;
row-split decode needs no partial reduction). The datacentre design
inverts the local-inference problem: at datacentre scale we choose the
batch, so the design point is **batching-first** — keep MACs fed by
amortising every weight byte over 32–256 sequences, keep weights resident
next to MACs where that pays, and treat utilisation and capex per
effective TMAC/s as the cost drivers they are.

## Headline numbers (basis in RESULTS.md)

Reference chip: 1024 tiles × 256 FP4 MAC/cycle × 1.25 GHz = 327.7 TMAC/s
(655 TOPS FP4 peak), 80 MiB aggregate tile SRAM, 3 TB/s HBM (parametric),
450 W whole-system share, 0.65 achieved efficiency. Whole-system capex
scenarios per chip (silicon + HBM + board + host/network/rack/PSU/cooling
share, never chip-only): £40k low-volume / £12k volume / £6k high-volume.
Economics: 5-year life, 70% utilisation, 10p/kWh wholesale electricity
scenario, PUE 1.15, opex 5% capex/year, straight-line amortisation.
Context 4096, FP4 weights 0.53 B/weight incl. group scales, FP8 KV.

Total pence per million tokens, batch 64, volume scenario:

| model | tok/s/chip-equiv | bound | hw | energy | opex | total p/M |
|---|---:|---|---:|---:|---:|---:|
| 7B dense | 9,191 | HBM | 1.18 | 0.17 | 0.30 | **1.65** |
| 32B dense | 3,741 | HBM | 2.90 | 0.43 | 0.73 | **4.06** |
| 70B dense | 2,399 | HBM | 4.53 | 0.66 | 1.13 | **6.33** |
| MoE 70B total / 10B active | 3,300 | HBM | 3.29 | 0.48 | 0.82 | **4.60** |
| MoE 200B total / 20B active | 1,514 | HBM | 7.18 | 1.05 | 1.79 | **10.02** |

Corrected basis (simulator validation applied 23 Dec 2026,
SIMULATOR.md): weight streaming and KV re-reads share one HBM
ceiling (traffic summed); MoE traffic is experts actually touched
per step (64 experts, top-2, shared 25% of active, uniform routing
headline; skew 0.8 gives MoE 70/10 ~3,660 tok/s, ~4.15p/M). The
64/2/25% structure is simulator-modelled for MoE 70B/10B; applying
it to MoE 200B/20B is a stated assumption, not simulator-validated.
Decode-only: prefill not priced (prompt:output mix is the next
slice). Efficiency 0.65 is the compute-ceiling assumption; achieved
MAC efficiency at batch 64 is an HBM-bound output (~0.23 7B / 0.55
70B), not lowered to fit.

Three lessons, in order of strength:

1. **Batch is the product.** 70B dense at batch 1 costs 191.0p/M
   (HBM weight-stream bound); batch 8, 26.9p/M; batch 64, 6.33p/M;
   batch 128 reaches the compute ceiling at 5.37p/M. The old
   ~30-35 "saturation batch" was only the weight-stream/compute
   crossover (`B* = MAC/s x eff x bytes/weight / HBM BW`), a
   diagnostic: KV traffic shares the same HBM, so HBM keeps binding
   well past it. Saturation batch properly defined (90% of the
   asymptotic ceiling min(compute, HBM/(context x KV bytes))) is
   125 (7B), 285 (32B), 73 (70B), 830 (MoE 70/10), 1777 (MoE
   200/20) -- the MoE figures are asymptote-chasing, not a
   scheduler recommendation; latency there is absurd for most
   serving. Practical target cohort >=64, preferably 128 where
   latency allows (gains 64->128: 7B +10%, 70B +18% to compute,
   MoE 70/10 +32%, MoE 200/20 +47%, because touched-expert bytes
   amortise). Below cohort ~64 you are buying HBM bandwidth and
   wasting MACs; the scheduler's first job is to never run there
   except for latency-critical traffic that pays for it. For MoE,
   structural fixes (expert residency/replication, hot-expert
   SRAM, fewer/larger experts) beat batch; not booked until
   placement is simulated.
2. **HBM is one wall with two loads; KV is the part batch cannot
   amortise.** Weight streaming and KV re-reads draw on the same
   3 TB/s and their times add -- treating them as independent
   ceilings double-counted HBM (the 0.82-0.85x dense correction;
   32B, where the two loads are comparable, corrected most, 0.67x).
   Every sequence re-reads `context x KV bytes/position` every
   token. 7B at 4k context asymptotes to 11.2k tok/s/chip-equiv
   only as batch->infinity (9,191 at batch 64); at 32k context it
   is 1,360 tok/s at batch 64 (RESULTS.md context table). KV
   precision, GQA/MLA-style KV compression, SRAM-resident KV for
   hot sequences, and prefix sharing are therefore first-class
   design features, not afterthoughts. MoE expert touch is the
   same wall from the other side: at batch 64 uniform top-2-of-64
   touches ~87% of experts, 6.12x the active-parameter bytes
   (0.44x the old headline tok/s; at batch 1 it reverses, 0.46x
   active bytes).
3. **Hardware amortisation dominates at wholesale power.** At 10p/kWh,
   energy is ~10% of total for 70B; capex + opex is ~90%. Utilisation
   (30%→90% moves 70B from 14.2p/M to 5.0p/M) and capex per effective
   TMAC/s matter more than pJ/MAC heroics until electricity is
   domestic-priced. Energy efficiency still sets rack density and how
   much compute a power-capped site can hold — it is a capacity lever
   even when it is not the largest cost line.

Reference points, honestly labelled:

- **Cloud/Muse tokens ~1p/M** (Jeff: 2B tokens £18 = 0.9p/M, 19 Dec;
  500M £9 = 1.8p/M, 9 Dec). Token mix, model active size and subsidy are
  unknown; it is a price, not a measured cost. On the corrected
  volume scenario at batch 64, ~1p/M is below even 7B dense
  (1.65p/M) and needs batch ~256 plus high-volume capex (GBP6k,
  batch 256 ~0.79p/M by scaling) or smaller-active models; 70B
  dense lands at 6.33p/M. Closing that gap needs capex,
  utilisation or efficiency beyond the scenario -- stated as the
  design target, not assumed away.
- **Mac Studio M5 Max 64GB ~28p/M single-stream** (estimate; reconciliation
  in RESULTS.md). Memory inputs (£3,799 whole unit, 106 tok/s, 140 W,
  5 years continuous 7B) give 31.9p/M at an assumed 25p/kWh, split
  71% hardware / 29% energy. The remembered 57.5/42.5 split at 28p/M is
  reproduced only at ~150 tok/s and ~45.7p/kWh; 28p/M total is reproduced
  by 122 tok/s (MLX figure) at ~25p/kWh with a 71/29 split. So 28p/M is
  the right order for continuous batch-1 7B on that unit, with the split
  dependent on unrecorded inputs. Crucially it is batch-1: a batched
  server workload on the same unit would be far cheaper per token until
  its compute/KV ceiling, and this design must not claim that whole
  factor for custom silicon. The datacentre advantage is batching +
  utilisation + wholesale power + purpose-built MAC/SRAM density, in
  that order.
- **GPU-class parametric scenarios** (not vendor prices/specs): £25k/0.7kW/
  250 TMAC/s, £45k/1.2kW/650 TMAC/s, £70k/2.0kW/1400 TMAC/s whole-system
  shares land at 16.9 / 11.6 / 12.0p/M for 70B batch 64 on the same
  economics and the same shared-HBM/MoE-touch physics (scenario C
  is HBM-bound under the corrected model; A/B unchanged,
  compute-bound there) -- worse than the piranha volume scenario
  mainly through
  capex per effective TMAC/s and the 0.55 efficiency assumption. These
  rows exist to show which combinations land where; anyone with a real
  quote can drop it into the model.

## Architecture

### Tile

The tile is the unit of replication, defect tolerance and weight residency.

- **MAC array:** 256 FP4 MAC/cycle as 16 subarrays × 16, each subarray
  with its own SRAM bank so weight operand bandwidth is local and wide
  (128 B/cycle of FP4 weights per tile from banked SRAM, never over a
  shared bus). FP8 mode: 128 MAC/cycle. Weights FP4 E2M1 with per-group
  (16/32) block scales, activations FP8 E4M3, accumulate FP16 with FP32
  periodic rescale on long K (the simulator slice found hybrid
  accumulation within ~0.05% of FP32 on synthetic data; real-model
  validation is still owed). Optional 2:4 structured sparsity, only if
  it survives quality validation — sparsity that costs accuracy to save
  bandwidth we already amortised with batch is a bad trade.
- **Local SRAM:** 64 KiB weight SRAM + 16 KiB activation/KV scratch per
  tile (80 KiB × 1024 tiles = 80 MiB/chip). Weight SRAM is the residency
  store: a tile's weight shard stays put across tokens (weight-stationary)
  in SRAM-resident mode, or is double-buffered from HBM in streaming mode.
  ECC on SRAM, row sparing, scrub on tenant reallocation.
- **Lane sequencer, not a CPU:** a bounded-loop FSM/microsequencer per
  tile executing MAC/DMA/reduce/wait micro-ops from a small instruction
  store. No branches except loop/event, no interrupts, no general-purpose
  state to verify or to attack. This is the deliberate inversion of the
  original piranha-school F00-per-lane idea at datacentre scale: control
  is centralised per cluster where decisions are, sequencing is local
  where cycles are. The FPGA slice implements exactly this sequencer.
- **Mesh/broadcast/reduction interfaces:** neighbour links (E/W/N/S,
  credit flow control) for tile exchange and MoE all-to-all staging;
  broadcast input for activation multicast; reduction output into the
  cluster tree. Deterministic reduction order (fixed tree) so results
  are reproducible run-to-run, unlike atomic-add collectives.

### Cluster: one F00-class controller

16 tiles (4×4) + **one 16-bit F00-class CPU controller** + shared staging
SRAM + broadcast tree + reduction tree + barrier hardware + DMA engines.

The controller runs signed firmware and does everything that needs
judgement: descriptor ring walk, MoE routing decisions, batch formation
input from the host scheduler, fault handling, defect remapping, power/
thermal throttling response. It does not touch per-MAC control. F00-class
means: 16-bit datapath heritage, simple decode, small verifiable state,
ours — with explicit extensions, because pure 16-bit addressing cannot
name a datacentre:

- **Descriptor addressing, 32/64-bit:** global host/HBM addresses are
  64-bit in descriptors; cluster-local addresses 32-bit; tile-local SRAM
  offsets 16-bit (natural F00 width, 64 KiB bank). The controller never
  forms a 64-bit address in registers; it loads descriptors.
- **Wide descriptor loads:** a 256-bit descriptor (op, tile mask, lengths,
  src64, dst32, stride/count, event id, expert id, batch, flags, aux64)
  is fetched in one wide SRAM read (`PDESC`) and issued to the cluster
  DMA/sequencer fabric. The FPGA slice implements this descriptor format
  and a 16-bit microcoded controller sequencer (ring walk, program
  stream, validation, watchdog, status/error; not a full CPU); a
  real F00 core drops in behind the same interface.
- **ISA extensions (proposed, encoding is a next slice):** `PDESC`
  (load+issue descriptor), `PDMA`, `PWAIT imm8` (event wait with timeout
  to watchdog interrupt — deadlock must fault, never hang a rack),
  `PBAR` (barrier, epoch advance), `PRED` (sum/max reduction),
  `PMACCFG` (precision/scale-shift/sparsity config), `PEXPERT`
  (MoE placement select), `PSTAT` (busy mask, epoch, fault readback).
- **Barrier/reduction hardware:** cluster barrier counts tile completions
  against an epoch counter (no ABA reuse), defect-masked tiles excluded;
  reduction tree with FP32 add/max nodes for softmax/RMSNorm/split-K
  partials. Row-split decode partitioning avoids partial reduction in
  the common case (simulator result); the tree exists for attention
  statistics and prefill split-K.
- **Event wait:** scoreboard events for DMA completion, mesh credit,
  reduction completion; sequencers and controller wait on events, never
  poll. Every wait has a timeout path to the controller.

### Chip, node, rack, pod

| unit | tiles | peak FP4 | SRAM | HBM (param.) | power share | capex scenario |
|---|---:|---:|---:|---:|---:|---:|
| tile | 1 | 0.64 TOPS | 80 KiB | — | ~0.44 W | — |
| cluster | 16 | 10.2 TOPS | 1.25 MiB | — | ~7 W | — |
| chip | 1,024 | 655 TOPS | 80 MiB | 3 TB/s | 450 W | £12k volume |
| node (8 chips) | 8,192 | 5.2 POPS | 640 MiB | 24 TB/s | 3.6 kW | £96k |
| rack (128 chips) | 131k | 84 POPS | 10 GiB | 384 TB/s | 57.6 kW | £1.54M |
| pod (1024 chips) | 1.05M | 671 POPS | 80 GiB | 3 PB/s | 461 kW | £12.3M |

Power/capex are whole-system shares per chip on the volume scenario;
PUE/cooling in the economics, not the kW column. 70B dense batch-64
throughput scales 2,399 tok/s/chip-equiv → ~307k tok/s/rack if
interconnect does not bind (collectives budget below is the condition).

### Memory hierarchy: SRAM / HBM / host

- **Tile SRAM (80 MiB/chip):** weight-stationary shards, hot experts,
  activation tiles, KV for hot/short sequences. Aggregate SRAM bandwidth
  is enormous and local; capacity is the constraint. Holding all weights
  in SRAM needs 53 chips for 7B FP4, 521 for 70B, 1,487 for 200B-total
  MoE (85% usable) — residency is a latency/determinism/small-model
  play, not the default for large dense models.
- **HBM per chip (parametric 3 TB/s):** streamed weights in batched mode,
  KV cache bulk, expert cold storage -- one bandwidth shared by
  weight streaming and KV re-reads. Cohort >=64 (preferably 128)
  makes HBM streaming approach the compute/KV asymptote with far
  fewer chips than residency; this is the default large-model
  regime.
- **Host DRAM/NVMe:** model loading, prefix-cache spill, checkpoint of
  KV for preemption. Never in the per-token path.
- Placement policy is explicit and scheduler-owned: hot experts and
  shared/attention weights SRAM-resident; dense FFN weights HBM-streamed
  batched; KV SRAM for the sequences in the current decode cohort where
  it fits, HBM otherwise. Weights near MACs where reuse is high,
  streamed where batch already amortises the journey.

### Batching-first scheduling

- Continuous batching with a target cohort >=64, preferably 128
  where latency allows (not the asymptote-chasing saturation
  batch, especially for MoE);
  admission control holds requests briefly to form cohorts rather than
  running batch-4 steps at 4× the token cost, with a latency budget that
  bounds the hold. Latency-tier traffic pays batch-1 prices knowingly.
- Chunked prefill interleaved with decode so prefill bursts do not stall
  decode cohorts; prefill is GEMM-shaped and compute-bound, decode is
  the bandwidth/KV-shaped problem above.
- **Disaggregated prefill/decode pools:** prefill nodes optimised for
  compute density and large tiles; decode nodes for HBM bandwidth, KV
  capacity and interconnect. KV transfers prefill→decode over the
  optical fabric. Pool ratio follows measured prompt:output mix; the
  model treats them as the same chip differently scheduled first, and
  silicon variants only if data demands it.
- **Speculative decoding:** a small draft model SRAM-resident on spare
  clusters (or a draft head), target verifies a tree of candidate tokens
  in one batched step. Modelled as a net factor (accepted tokens ÷ extra
  compute): 1.3x moves 70B volume batch 64 from 6.33 to ~4.9p/M;
  below 1.0x it
  loses money and the scheduler must disable it per-workload based on
  measured acceptance, not hope.

### MoE-aware placement and routing

- Expert parallelism: experts placed across clusters/chips by measured
  load, hot experts replicated, cold experts HBM-resident and streamed.
  Placement table in cluster hardware (FPGA slice implements a 16-expert
  table); controller + host scheduler own rebalancing.
- Tokens grouped by expert before dispatch (sort/cohort formation) so
  each expert sees a batch, not a trickle — MoE without grouping
  recreates the batch-1 problem per expert. Capacity factor and token
  dropping are explicit policy with quality accounting, never silent.
- All-to-all activation exchange over mesh (intra-chip), electrical
  SerDes (intra-node/rack) and optical (inter-rack); shared-expert and
  attention weights stay SRAM-resident. The cost model charges MoE
  weight traffic by experts actually touched per step (expected
  touch fraction; simulator-validated for 70B/10B). Expert
  residency/replication gains are not booked until placement is
  simulated.

### Interconnect: electrical inside, optical between

Intra-chip mesh + broadcast/reduction trees (electrical, deterministic).
Chip-to-chip within node/rack: electrical SerDes, collectives offloaded
to cluster controllers + reduction hardware, not host CPUs. Rack-to-rack
and prefill↔decode KV transfer: optical, because copper reach/power at
pod scale is the wrong physics; optical also decouples pool placement
from rack adjacency. Collectives budget: activation all-reduce traffic
per token is `layers × hidden × bytes` order (70B: 80×8192×1B FP8 ≈
0.66 MB/token if reduced every layer); at 2,399 tok/s/chip-equiv that is
~1.6 GB/s per chip-equiv of reduction traffic — trivial against a
200 GB/s-class link, provided tensor-parallel degree is kept inside the
rack and pipeline parallelism crosses racks. The model has a comms
ceiling term; it does not bind on these parameters, and the design rule
is to keep it that way by partitioning, not by buying bandwidth.

### Defect tolerance and yield

Tiles are the defect unit: fuse off bad tiles/clusters, remap mesh routes
around them, bin chips by live cluster count, sell/deploy binned parts
in pools that tolerate them. SRAM ECC + row sparing; HBM ECC assumed.
Rack-level N+1 nodes and cohort migration on node loss; a token cohort
must survive a chip failure by recompute/replay from KV checkpoint, not
by hoping. Defect mask is a hardware register in the FPGA slice and
barrier/reduction exclude masked tiles — tested, including accumulator
clearing semantics. Yield economics belong in capex scenarios: the £6k
high-volume figure implicitly assumes defect-tolerant binning works;
the £40k low-volume figure is what immature yield/volume does to p/M.

### Power, cooling, site

Liquid cooling (direct-to-chip cold plates) as the default at 57.6 kW/rack
class densities; air only for small pools. Wholesale electricity
scenarios 5/10/20p/kWh in the sensitivity table (45p shown as the
domestic-priced cautionary case); PUE 1.15 base. Power capping per rack
with controller-level throttling: when a site is power-capped, tokens
per watt is the binding metric and the scheduler sheds batch/latency
tiers before it sheds utilisation. Waste-heat reuse is a site negotiation,
not a silicon feature, and is not credited in the model.

### Host scheduling and security

- Host CPUs own admission, cohort formation, placement and billing;
  cluster controllers own per-cluster execution; tiles own nothing but
  bounded sequencing. No tenant code runs on controllers or sequencers:
  tenants submit model + requests; descriptors are constructed/validated
  host-side and bounds-checked in hardware (tile mask, address windows,
  lengths) against a per-tenant capability table. A malformed descriptor
  faults the cohort, never the chip.
- Tenant isolation: cluster-granular partitioning (no cross-tenant batch
  cohorts — batching across tenants is a side-channel and accounting
  hazard), SRAM/HBM scrub on reallocation, signed controller firmware,
  attestation of firmware + defect map before keys/models are released
  to a node. Deterministic reductions help auditability of outputs.
- Model weights are the asset: encrypted at rest/in transit to the node,
  decrypted into HBM/SRAM under node keys, never readable back through
  the descriptor interface (DMA is write-weights/read-activations only,
  with readback windows explicitly capability-gated).

## FPGA prototype — first engineering slice

Jeff: prototype that on FPGA. Implemented in `../../shared/` +
`../local/fpga/`:

- **RTL (synthesizable Verilog-2001):** `piranha_tile.v` (LANES-wide
  FP4×FP8 MAC dot-product array, multiplier-free shift/add FP4 product,
  private weight/activation BRAM, lane sequencer FSM with
  chunk-outer/batch-inner weight-stationary loop, event wait,
  precision config FP4/FP8, defect disable), `piranha_cluster.v`
  (parameterised tiles, 256-bit descriptor DMA engine
  with 64-bit src addressing, activation broadcast, sum/max reduction
  tree, barrier+epoch, mesh skid buffer, MoE expert placement table,
  prefill/decode + weight-stationary mode and KV-base registers),
  `f00_cluster_ctrl.v` (microcoded sequencer: ring walk, program
  stream, validation, timeout, status/error; not a full F00 CPU)
  + `piranha_layer_seq.v` (layer-slice descriptor program), `tang_nano_top.v` / `tang_mega_top` (synthesis tops, abstract
  host pins).
- **Arithmetic, labelled:** FP4 E2M1 × FP8 E4M3 decoded to fixed-point
  integers (×2 / ×32 saturating, truncating subnormal, NaN→0), int32
  accumulation, group scales outside the tile. Fixed-point emulation of
  the datapath, not IEEE floating point.
- **Golden model + testbench:** `golden.py` mirrors RTL arithmetic and
  cycle model exactly and generates `tb/vectors.vh`; `tb/tb_cluster.v`
  is self-checking (DMA load, GEMV batch-2 vs golden, reduction sum/max,
  defect-tile disable + excluded reduction, event-wait run, MoE expert
  placement, KV/mode registers, mesh pass-through, controller ring
  walk). Simulation result: **TB PASS**, RUN descriptor 15 cycles for
  K=64/batch=2/4 tiles (tile model 10 = 1 prime + 8 MAC + 1 done, +5
  cluster overhead), barrier epoch correct. Icarus Verilog simulation
  only — no board, no hardware claim.
- **Synthesis (Yosys 0.33 Gowin target, manual script minus the
  pathological SAT SHARE pass, recorded in `../local/README.md`):** Nano top
  (2 tiles × 8 lanes) = 8,682 LUT + 3,450 ALU + ~1,468 FF + 6 SDPX9 BRAM
  — **does not fit Tang Nano 9K (8,640 LUT)**; BRAM inference works,
  multipliers mapped to fabric (no DSP claim). Jeff demoted Tang Nano
  23 Dec 2026 to optional tile smoke test only and stopped Nano-fit
  optimisation. Mega 138K is the primary FPGA target; its scaling top
  is 8 tiles × 16 lanes (descriptor mask widening beyond 8 tiles is a
  later slice). Gowin place-and-route, timing (Fmax) and board bring-up
  need Gowin tools / Jeff / boards in hand and are not claimed.
- **Tok/s basis (estimate, not measurement):** golden-model accounting
  for a Qwen2.5-0.5B-shaped layer (~14M MAC/layer × 24, excluding
  embedding/KV) gives ~0.56 tok/s for a 4-tile slice if host DMA
  is 100 MB/s (DMA-bound), and ~22 tok/s upper bound for a 64-tile Mega
  scale at assumed 4 GB/s DDR — above the earlier simulator's 13.9 tok/s
  at 4 GB/s because that accounting included scales, KV re-reads and
  embedding. Both are labelled estimates with explicit assumptions, to
  be replaced by board measurements. No board, Fmax, or tok/s claim
  without Gowin place-and-route and hardware measurement.

## Risks

- **Capex per effective TMAC/s is the whole game** and the least certain
  input: HBM pricing/availability, advanced-node wafer cost, yield.
  The £6k/£12k/£40k spread is a 5.5× p/M spread on 70B. No volume
  commitment is justified by this document.
- **Efficiency 0.65 is an assumption.** Attention, norms, sampling,
  MoE routing imbalance and cohort bubbles all eat it. Every 0.1 of
  efficiency is ~15% of p/M on compute-bound models.
- **KV wall at long context** can dominate everything (context table);
  KV compression quality at FP4/MLA-style latents is unvalidated here.
- **Quantisation quality:** FP4 weights are Q4-class (~11–15% weight
  rel-RMSE synthetic, cosine ~0.99 from the simulator slice); real-model
  perplexity vs FP8/BF16 at datacentre batch is unmeasured. If quality
  forces FP8 weights, weight traffic doubles and the
  weight-stream crossover/saturation batch roughly double;
  compute-bound p/M roughly doubles if MAC rate halves.
- **Software is the product:** scheduler, cohort formation, placement,
  compiler/kernel library, quantisation toolchain. Budget more than RTL.
- **Interconnect/collectives at pod scale**, optical cost/power, and
  failure recovery are designed on paper only.
- **Market:** cloud token prices (~1p/M reference) may be subsidised
  below cost; competing with a subsidised price is a business risk no
  architecture fixes. MoE active-parameter shrinkage is the strongest
  tailwind; dense-model revival is the headwind.

## Next slices (in order)

1. **Prefill-pricing slice:** prompt:output mix input to
   `token_cost_model.py` so prefill MACs are priced explicitly
   (decode-only basis until then; SIMULATOR.md workload runs show
   the size). Simulator validation itself is done and its
   shared-HBM / MoE-touch / saturation corrections are applied;
   next simulator work is expert placement/residency policy, whose
   gains are not booked until simulated.
2. **FPGA board slice:** Tang Mega 138K cluster scaling + DDR3 weight
   streaming, host interface, Gowin PnR (needs Jeff/board), pinout +
   host link, measured LUT/FF/BRAM/DSP/Fmax, GEMV cycle counts on
   hardware vs TB. Tang Nano 9K optional tile smoke test only.
3. **Tile RTL slice:** pipelined MAC subarray with banked SRAM at
   datacentre tile width (256 MAC), FP16/FP32 accumulation, group-scale
   datapath; synthesis area/power estimates per tile on a stated node
   assumption (estimates labelled, no foundry claims).
4. **Cluster ISA slice:** freeze F00 extension encodings, descriptor
   format v1, event/barrier semantics, fault model; replace controller
   microcoded sequencer with a real F00 core behind the same
   interface; formal/
   differential tests on descriptor bounds checking.
5. **Memory slice:** HBM controller interface model, SRAM/HBM placement
   policy experiments, KV compression quality study.
6. **Scheduler slice:** cohort formation + admission + disaggregated
   prefill/decode simulation against workload traces; speculative
   decoding acceptance measurement on a real small model.

Kill criteria: FPGA tile cannot close timing at a useful clock on Mega;
simulator efficiency <0.4 at batch 64 with a competent scheduler;
quantised quality materially below FP8 at equal p/M; capex scenarios
cannot credibly reach the volume row. Success criterion for the stream:
measured FPGA cycles matching the golden model, then a simulator whose
p/M predictions survive contact with a real workload trace.
