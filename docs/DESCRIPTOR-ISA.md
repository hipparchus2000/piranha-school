# Shared descriptor format + F00 cluster-controller ISA extensions

Common to both variants. Implemented in `../shared/rtl/piranha_cluster.v`
(descriptor engine) and `../shared/rtl/f00_cluster_ctrl_stub.v`
(labelled stub: ring walk + wide load + event wait, not a CPU).

## Addressing

- Global host/HBM addresses: 64-bit, in descriptors only.
- Cluster-local addresses: 32-bit.
- Tile-local SRAM offsets: 16-bit (natural F00 width).
- The 16-bit controller never forms a 64-bit address in registers;
  it loads descriptors.

## 256-bit wide descriptor

Loaded in one wide SRAM read (`PDESC`), issued to cluster fabric:

| bits | field |
|---|---|
| [7:0] | op: 1=DMA_W 2=DMA_A 3=RUN 4=BARRIER 5=REDUCE 6=CFG |
| [15:8] | tile_mask (8 tiles in current slice; widening is a later slice) |
| [31:16] | len_words (64-bit DMA beats; k_chunks for RUN) |
| [63:32] | dst_addr32 (tile BRAM offset; RUN: w_base) |
| [127:64] | src_addr64 (host/HBM; RUN: a_base in [79:64]) |
| [143:128] | stride16 |
| [159:144] | count16 |
| [167:160] | event_id (completion event) |
| [175:168] | expert_id (MoE placement select; 0 = none) |
| [183:176] | batch (sequences per RUN, weight-stationary reuse) |
| [191:184] | flags: [0] weight_stationary [1] prefill [2] wait_event [3] precision_fp8 [4] reduce_max |
| [255:192] | aux64 (CFG id/value, KV base, scale pointer) |

CFG ids (aux[7:0]): 1=kv_base (src64), 2=expert placement
(expert_id → tile_mask), 3=set event, 4=clear event.

Semantics: descriptor completes with `desc_done` + event_id; RUN waits
for all non-defect tiles in mask (barrier, epoch advance); defect-masked
tiles clear accumulators and are excluded from barrier/reduction;
unknown op completes as no-op (fault model to freeze in ISA slice —
datacentre variant requires bounds-check faulting, see its DESIGN.md).

## Proposed F00 ISA extensions (encoding is a next slice)

`PDESC rD` load+issue descriptor · `PDMA rD` DMA descriptor ·
`PWAIT imm8` event wait with watchdog timeout · `PBAR` barrier ·
`PRED imm8` sum/max reduction · `PMACCFG imm8` precision/scale config ·
`PEXPERT imm8` MoE placement select · `PSTAT rD` status readback.
