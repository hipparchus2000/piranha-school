> **SUPERSEDED / SCRAPPED (Jeff, 23 Dec 2026 13:31).** The original
> many-F00-per-lane idea in this document is scrapped in favour of the
> Muse design: MAC tile + lane sequencer + one F00-class controller per
> cluster, in two separated variants (local / datacentre). This file is
> preserved as history only; do not build from it. See ../../README.md
> and ../HISTORY.md.

# Piranha-School — many F00 cores + FP4/FP8 lite GPU/NPU

Jeff idea, 22 Dec 2026: *"make lite gpu by piling loads of f00 in with Fp4 and fp8 sort of thing. loads of them on parallel, each with their own instruction ram and data ram. piranha-school. do you think that would be useful at all for anything. totally separate core"*

Evaluation only. No build. All figures are estimates with basis stated; nothing here is measured silicon or synthesis.

## Verdict

**Yes, useful — but as a programmable many-core accelerator (lite NPU / shader-like array), not as a general GPU replacement, and only if each F00 gets a vector FP4/FP8 MAC unit. Bare F00 cores doing scalar FP in software would be pointless.**

The idea is sound and has respectable ancestry: many small in-order cores with private SRAM, tiled, is roughly Cell SPEs, Epiphany (Adapteva), Tilera, and in spirit GPU SMs / TPU systolic neighbours. The differentiator Jeff adds: a real general-purpose 16-bit ISA per lane (F00) instead of fixed-function tensor hardware, FP4/FP8 as the arithmetic, private IRAM/DRAM per core so no cache coherence, separate accelerator die/block hosted by F64 or LenaOS.

Where it wins: deterministic, airgapped, low-power dense linear algebra and embarrassingly parallel kernels where the software stack is ours. Where it loses: anything needing CUDA-scale ecosystem, FP32 graphics pipelines, or memory bandwidth we cannot afford.

## The one design decision that matters

Throughput = cores × MACs/cycle/core × clock × 2 (MAC = 2 ops).

| Config (estimate) | TOPS FP4/FP8 |
|---|---:|
| 64 cores × 4 MAC × 100 MHz (FPGA) | 0.05 |
| 128 × 4 × 100 MHz | 0.10 |
| 64 × 16 × 100 MHz | 0.21 |
| 128 × 16 × 100 MHz | 0.41 |
| 256 × 16 × 150 MHz | 1.23 |
| 1,024 × 16 × 500 MHz (ASIC) | 16.4 |
| 4,096 × 16 × 1 GHz (ASIC) | 131 |

A scalar F00 retiring ~1 FP op/cycle at 100 MHz × 128 cores = 0.026 TOPS — two orders below a phone NPU. **The vector MAC unit is the product; F00 is its controller.** Recommended lane: F00 + 16-wide FP8 / 32-wide FP4 MAC array, FP16 or FP32 accumulation, one vector instruction issued by F00, operands from private DRAM registers/SRAM banks. That is a shader core in all but name.

## Memory is the wall, as always

Private IRAM/DRAM removes coherence and cache misses, but data must still arrive.

**LLM decode (GEMV) is bandwidth-bound, not TOPS-bound.** Tokens/s ≈ bandwidth ÷ weight bytes per token:

| Bandwidth | 1B FP4 (0.5 B/w) | 3B FP4 | 7B FP4 | 7B FP8 |
|---|---:|---:|---:|---:|
| 2 GB/s | 4.0 tok/s | 1.3 | 0.57 | 0.29 |
| 8 GB/s | 16 | 5.3 | 2.3 | 1.1 |
| 32 GB/s | 64 | 21 | 9.1 | 4.6 |

Tang Mega 138K has 1 GB DDR3; realistic sustained bandwidth estimate 2–6 GB/s. So FPGA piranha-school runs a 1B FP4 model at a usable few tok/s, 7B only as a demonstration. Compute needed for 7B FP4 at 2.3 tok/s is only ~32 GOPS — 1/10 of the array. **For decode, buy bandwidth, not cores.** Prefill/prompt processing and batched inference are GEMM: arithmetic intensity rises with tile size (~tile/2 FLOP/byte), and there the TOPS table matters.

Consequence: tile weights into private DRAM, double-buffer DMA from DDR, keep activations on-chip, stream weights once per token. Sparsity (2:4 structured) helps bandwidth if weights stored compressed; unstructured sparsity mostly wastes the lane.

## FPGA feasibility — Tang Mega 138K

Basis: 138,240 LUTs, 298 DSPs, 6,120 Kb BSRAM (~765 KB), 1 GB DDR3 (board notes, Dec 2026).

- BSRAM: 4 KB/core (2 KB IRAM + 2 KB DRAM) → 191 cores by SRAM alone; 8 KB/core → 95.
- LUTs: stripped F00 + 16-wide FP8 MAC estimated 1,200–2,500 LUT/core (FP8 MAC ~30–60 LUT each in fabric, less in DSPs; F00 core itself a few hundred). At 70% usable: **roughly 40–80 lanes**.
- DSPs: 298 hard DSPs cap hard-multiplier lanes; FP4/FP8 multipliers are small enough for fabric LUTs, which is precisely why low precision suits FPGA.
- Clock estimate 80–150 MHz with careful pipelining; routing congestion, not logic, will set the limit.

Realistic FPGA demonstrator: **64 lanes × 16 FP8 MAC × 100 MHz ≈ 0.21 TOPS**, ~256 KB aggregate private SRAM. That is a credible, demonstrable accelerator — comparable to early NPUs, far below a modern phone (10–40 TOPS) or GPU (tens–hundreds TFLOPS FP16). Its value is openness, determinism and LenaOS integration, not beating Apple/NVIDIA.

Tang Nano 9K: perhaps 4–8 lanes; a toy/bring-up, still useful for ISA and compiler work.

## ASIC / gate-array path

Jeff's "ASIC" = metallisation-only/gate-array. At 1,024 lanes × 16 MAC × 500 MHz ≈ 16 TOPS; 4,096 × 1 GHz ≈ 131 TOPS — genuinely useful local inference if paired with LPDDR/HBM-class bandwidth, which then dominates cost. Area estimate: lane (F00 + MAC array + 8 KB SRAM) roughly 0.05–0.15 mm² in a mature node (SRAM dominated); 1,024 lanes ≈ 50–150 mm². Power estimate at FP8, mature node: order 0.1–1 pJ/MAC plus SRAM/NoC overhead → 16 TOPS at a few watts to ~15 W depending node and utilisation. All estimates; SRAM and memory PHY, not logic, set die cost. No ASIC without partner money, consistent with hardware plan.

## F00 ISA suitability

Good: 16-bit, simple decode, small state, deterministic, ours, already has assembler/simulator/DOS heritage, easy to replicate and verify. Gaps to add as a **vector extension, separate from base F00**:

- Vector load/store to private DRAM, strided/broadcast operand fetch.
- `VMAC` FP8×FP8→FP16/FP32 accumulate, FP4 variant (E2M1) with per-group scales (microscaling, MXFP4-style block scales every 16/32 elements).
- Horizontal reduce, activation helpers (SiLU/GELU approx, softmax pieces), quantise/dequantise.
- DMA descriptor instruction, barrier/sync, neighbour exchange (mesh NoC) for halo/reduction.
- 16-bit addressing is enough inside 4–64 KB private SRAM; host/DMA handles global addresses. Accumulators must not be 16-bit float only: FP8 E4M3 inputs, FP16 accumulate minimum, FP32 for long dot products (K > ~512) or periodic rescale.

FP4 alone is too coarse without block scales; FP4 weights + FP8 activations + FP16 accumulate is the sweet spot, matching current quantisation practice. FP8 E4M3 for weights/activations, E5M2 where range matters.

## Programming model

SPMD kernel launch from host (F64/LenaOS): host DMAs tiles, broadcasts kernel to IRAMs (or per-core variants), cores run to barrier, host collects. Compiler path: C subset → F00 + vector intrinsics; kernel library first (GEMM, GEMV, attention pieces, conv, FFT, raster tile), not a general CUDA clone. Deterministic scheduling, no caches, explicit DMA — painful for general code, ideal for kernels, and honest about it. Verification: golden-model each lane, differential test array vs host reference, Rattle-style contracts on DMA/barrier if mirrored later.

Interconnect: 2D mesh neighbour links for reductions/halos plus a broadcast/command tree; avoid global shared memory. Host interface: memory-mapped queue + DMA over whatever bus F64 exposes; on FPGA, DDR controller + AXI-like internal bus estimate.

## Workloads, ranked

1. **Local LLM inference** — prefill GEMM strong; decode bandwidth-capped as above. 1–3B FP4 models on FPGA, larger on ASIC with real memory. Fits LenaOS airgapped story perfectly.
2. **Graphics raster/shader-lite** — 720p60 = 55 Mpixel/s, 1080p60 = 124 Mpixel/s; 64 lanes at 100 MHz can shade simple pixels, but texture filtering, ROPs, depth, display pipeline are separate hardware. A tile-based software renderer for LenaOS desktop/2D and simple 3D is plausible; a Vulkan GPU is not.
3. **DSP** — FIR/FFT/beamforming, radio (Jeff interest), audio. Excellent fit, deterministic.
4. **Simulation** — cellular, particles, physics, Monte Carlo. Good fit.
5. **Crypto** — hashes/mining-style brute force fit parallelism, but ASICs already own it; only as a demo.
6. **General compute** — poor: no caches, tiny private memory, explicit DMA.

## Risks

- Bandwidth wall (above) — mitigated by tiling, FP4, sparsity, honest model-size targets.
- Software stack is the real product: compiler, kernel library, quantisation toolchain. Budget more time than RTL.
- Verification of 64 replicated lanes is easy; NoC/DMA/barrier corner cases are not.
- F00 VHDL completeness/synthesis must be proven per lane before replication (Tang bring-up pending).
- Competing on TOPS with phone NPUs is unwinnable; compete on open, deterministic, airgapped, integrated with LenaOS/F64.

## Recommendation

**GO as a separate accelerator programme, staged, after F64 single-core/coherence and LenaOS 1.1 list — not instead of them.**

Smallest prototype slice:
1. One lane in simulation: F00 + 16-wide FP8 MAC, private IRAM/DRAM, DMA stub; golden-model GEMM tile 64×64×64, cycle-counted.
2. Four lanes + mesh/barrier in GHDL; benchmark GEMM, GEMV 1B-model layer, FIR, raster tile vs F64 host alone.
3. Tang Nano 9K 4-lane bring-up; then Tang Mega 64-lane when board lands and Gowin PnR numbers exist.
4. Kernel library + C intrinsics; LenaOS driver queue; demo: 1B FP4 model token rate measured against bandwidth model above.

Kill criteria: lane >2,500 LUT or <80 MHz on Tang Mega, GEMM efficiency <50% of TOPS table, or compiler effort dwarfing F64 programme. Success criterion: measured, not modelled, tok/s and GFLOPS/W on FPGA with LenaOS driving it.

Name is good. Piranha-school: many small mouths, one big bite — provided each mouth has teeth (the MAC array) and the river (bandwidth) can feed them.

## Inter-CPU communications design study (Jeff follow-up, 22 Dec 2026)

Jeff: inference use, unsure best inter-CPU comms arrangement. All figures estimates, basis: 64 lanes (8x8) at 100 MHz FPGA unless stated, link width 16 B/cycle/direction (1.6 GB/s/link), activation FP8, partials/accumulators FP16, weights FP4. ASIC scales clock/link width roughly linearly.

### What inference actually communicates

Per transformer layer, decode (GEMV, batch 1): weight matrix streamed from DDR (dominant, 2048x2048 FP4 = 2 MB, 0.5 ms at 4 GB/s), activation vector broadcast (2048 FP8 = 2 KB), partial sums reduced if K split across lanes (2048 FP16 = 4 KB per lane naive), attention scores/KV reads, barrier per sub-layer. Communication volume is tiny vs weights: the interconnect must be low-latency and not serialise, but it does not need huge bandwidth. Prefill (GEMM, batch/tile 64-512): activations become tiles, arithmetic intensity rises, neighbour exchange of tiles and split-K reductions grow; bandwidth and bisection matter more. Attention: QK^T and softmax need row max/sum all-reduce (small, latency-critical), KV cache streamed from DDR/SRAM, heads embarrassingly parallel across lanes.

Key partitioning choice first, interconnect second:
- **Output-stationary / row-split (recommended decode):** each lane owns whole output rows, activation broadcast to all, no partial reduction at all. Only broadcast + barrier per layer.
- **Split-K:** lanes share output, partials must all-reduce every layer: 64 lanes x 4 KB = 256 KB moved per projection, ~40 us at aggregate mesh bandwidth estimate, comparable to weight streaming time. Avoid for decode; useful prefill when K large and tiles reuse.
- **Weight-stationary systolic:** weights pinned in lane SRAM, activations flow neighbour-to-neighbour. Excellent prefill/GEMM reuse, poor decode: weights (GB) cannot pin in 256 KB aggregate SRAM, re-pinning per token costs the same DDR traffic plus fill latency.

### Options compared

| Arrangement | Latency (64 lanes) | Bandwidth/bisection | FPGA routing | Fits |
|---|---|---|---|---|
| Broadcast/multicast bus/tree | tree depth 6 hops; 2 KB activation = 128 cycles at 16 B/cyc | one-to-all efficient, all-to-all poor | cheap, one tree, congestion at root for reductions | activation broadcast, kernel launch, barrier |
| 2D mesh neighbour links | diameter 14 hops; neighbour 1 hop | bisection 8 links = 12.8 GB/s est | local wires, scales, moderate LUT for routers | tile halo, split-K reduce, attention head exchange, systolic flow |
| Ring | diameter 32 hops, all-reduce 2(N-1) steps | bisection 2 links, bandwidth-optimal all-reduce for large vectors | simplest wiring | large all-reduce prefill, poor latency small vectors |
| Tree reduction | depth 6, log latency | root bottleneck for large vectors unless pipelined | cheap, dedicated adders possible | softmax max/sum, norms, barrier, small all-reduce |
| Shared SRAM banks | 1-2 cycles local bank, contention | bank bandwidth aggregate high, hotspots | BSRAM ports scarce on Tang Mega, arbitration logic | activation/KV staging, mailbox; not global shared memory |
| Full NoC (packet, virtual channels) | mesh-like plus router pipeline | highest, flexible | most LUT/routing, verification heavy | ASIC 1024+ lanes; overkill FPGA 64 |
| Systolic array (fixed neighbour flow) | fill/drain O(array dimension) | neighbour only, very high reuse | very local, efficient | prefill GEMM weight/output stationary; inflexible decode/attention |

Estimates: barrier tree ~6-20 cycles; activation broadcast 2 KB ~128 cycles + tree latency; softmax all-reduce (few FP16 values) ~30-60 cycles tree vs ~200+ ring; split-K all-reduce 4 KB/lane ring ~2x4 KB/16 B = 512 cycles bandwidth term + 126 step latencies, tree similar bytes with root contention. All small vs 50,000-cycle weight stream per projection at 4 GB/s (0.5 ms). Conclusion: interconnect latency is not decode bottleneck if reductions are avoided by partitioning; it becomes visible in prefill and attention softmax.

### Recommended architecture

**Hybrid, boring on purpose:**
1. **Broadcast tree** host->lanes: kernel launch, activation vector multicast, barrier release. One-to-all is the common case.
2. **Reduction tree** lanes->host/root with FP16 add/max units at nodes: softmax, RMSNorm, dot-product partials when split-K used, completion barrier. Log latency, dedicated hardware, F00s not involved.
3. **2D mesh neighbour links** (16 B/cycle, simple credit flow, no virtual channels): tile exchange prefill, KV/head movement, halo, optional systolic mode where F00 program sets neighbour forwarding. Mesh is the escape hatch that makes array programmable, not just a GEMV engine.
4. **Shared staging SRAM banks** at array edge (not per-lane coherent memory): DMA double-buffer for weight tiles and KV cache, activation staging. Lanes DMA from staging to private DRAM; no lane reads another lane's DRAM directly except via mesh message.
5. **DMA/NoC-lite:** descriptor DMA host/DDR<->staging<->lanes, message = (dest, addr, len) over mesh; no cache coherence, explicit sync, deterministic. Full packet NoC deferred to ASIC scale >256 lanes.

Dataflow: **output-stationary row-split for decode** (broadcast activation, lane owns rows, stream weights, no reduce), **tile output-stationary with mesh tile reuse for prefill**, weight-stationary systolic as optional prefill mode only if benchmarks show mesh tile exchange insufficient. Attention: head-per-lane-group, KV in staging/DDR streamed, softmax via reduction tree, output concat via mesh/broadcast.

Programming model SPMD: host launches kernel id + tile descriptors; lane id/coords in F00 registers; intrinsics bcast_recv, reduce_add/max, barrier, mesh_send/recv neighbour, dma_tile. Compiler/library hides partitioning; deterministic order for reductions (tree order fixed) so results reproducible, unlike GPU atomics.

Tang Mega routing estimate: 8x8 mesh links local, trees global but narrow (16 B), staging BSRAM banks; router per lane simple FIFO+arbiter estimated 100-300 LUT/lane, acceptable within 40-80 lane budget; full NoC routers would eat lane budget. Clock risk is tree root and staging arbitration, pipeline both.

### Smallest slice

1. Four lanes (2x2) simulation: broadcast tree, reduction tree, mesh neighbour, barrier; GEMV row-split and softmax all-reduce cycle-counted vs golden.
2. Sixteen lanes GHDL: prefill tile GEMM mesh exchange, split-K comparison measured, prove row-split decode needs no reduce.
3. Tang Nano 4-lane, then Tang Mega 64-lane; benchmark tok/s vs bandwidth model, prefill GFLOPS, barrier/reduce latency measured.
Kill criteria: interconnect >20% lane LUT, barrier/reduce >5% layer time decode, or mesh clock <80 MHz.

## Pipeline placement (Jeff, 22 Dec 2026)

In Pipeline staged after F64 coherence + LenaOS 1.1 list, tailored to Qwen2.5-0.5B/1.5B LenaOS uses. Job spec: PIPELINE-JOB.md alongside this paper. Parent to add board row (artifact edit is parent-side).
