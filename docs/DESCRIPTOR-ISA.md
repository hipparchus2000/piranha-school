# Shared descriptor format + F00-class cluster controller

Common to both variants. Implemented in `../shared/rtl/piranha_cluster.v`
(descriptor engine), `../shared/rtl/f00_cluster_ctrl.v` (controller:
16-bit microcoded descriptor sequencer — ring walk, program stream,
validation, watchdog timeout, status/error; **honestly not a full
F00 CPU**, no general-purpose ISA fetch/decode),
`../shared/rtl/piranha_layer_seq.v` (layer-slice descriptor program)
and `../shared/rtl/piranha_vector_unit.v` (fixed-point vector
datapath for VEC stages). Golden mirror: `../shared/golden.py`
(`encode_desc`, `decode_mask`, `layer_sequence`, `vec_*`).

## Addressing

- Global host/HBM addresses: 64-bit, in descriptors only.
- Cluster-local addresses: 32-bit.
- Tile-local SRAM offsets: 16-bit (natural F00 width).
- The 16-bit controller never forms a 64-bit address in registers;
  it loads descriptors. (The layer sequencer steps a 64-bit weight
  pointer by descriptor stride when building its program; that is
  descriptor formation in the sequencer, not controller registers.)

## 256-bit wide descriptor

Loaded in one wide SRAM read (`PDESC`), issued to cluster fabric:

| bits | field |
|---|---|
| [7:0] | op: 1=DMA_W 2=DMA_A 3=RUN 4=BARRIER 5=REDUCE 6=CFG 7=VEC |
| [15:8] | tile_mask[7:0] (legacy encoding, unchanged) |
| [31:16] | len_words (64-bit DMA beats; k_chunks for RUN) |
| [63:32] | dst_addr32 (tile BRAM offset; RUN: w_base) |
| [127:64] | src_addr64 (host/HBM; RUN: a_base in [79:64]) |
| [151:128] | tile_mask[31:8] when flags[5] set; otherwise the old stride16/count16 field, unused by the engine |
| [159:152] | reserved; must be 0 when flags[5] set |
| [167:160] | event_id (completion event) |
| [175:168] | expert_id (MoE placement select; 0 = none) |
| [183:176] | batch (sequences per RUN, weight-stationary reuse) |
| [191:184] | flags: [0] weight_stationary [1] prefill [2] wait_event [3] precision_fp8 [4] reduce_max [5] wide_mask |
| [255:192] | aux64 (CFG id/value, KV base, scale pointer; VEC stage/params) |

### 32-bit tile mask, backward compatible

NTILE is 1..32 in cluster and controller. A descriptor with
flags[5]=0 is byte-identical to the pre-widening format and means
mask = tile_mask[7:0] (tiles 0..7). With flags[5]=1 ("wide"), the
full mask is `{desc[151:128], desc[15:8]}`, reusing the previously
unused stride/count field; a wide descriptor therefore has no
stride/count. Reserved bits [159:152] nonzero is a fault. Old
descriptors run unchanged on new RTL; a wide descriptor on old RTL
would address only its low 8 tiles, so producers must only emit
wide encodings to widened clusters (the controller validates mask
bits against its NTILE before issue). The board descriptor path
(host DESC frame → `board_ctrl` → `desc_queue` → cluster) carries
the 256-bit descriptor unchanged, wide mask included; the Tang Mega
board top's defect/busy ports remain 8-bit, so that top stays
NTILE≤8 until its status ports widen.

CFG ids (aux[7:0]): 1=kv_base (src64), 2=expert placement
(expert_id → 32-bit tile_mask), 3=set event, 4=clear event.

VEC (op 7) sequences a vector stage at a barrier boundary:
aux[7:0]=stage (1=RMSNorm 2=RoPE 3=KV-append 4=attention
5=residual 6=SwiGLU), aux[15:8]=variant, aux[31:16]=param16
(position / context length / slice width). The cluster records the
stage, advances the barrier epoch and folds stage+params into
`vec_checksum`. On the board path (`tang_mega_board_top`) the
descriptor mux also starts `piranha_vector_unit` on its scratch
and holds the source completion until both cluster and vector
unit finish (no further descriptor accepted meanwhile), so VEC
stages execute in program order: stage 1 RMSNorm n=param (latched
as slice width), 2 RoPE n=slice width (cos/sin Q6.10 in scratch
B/C), 3 KV-append n=slice width (base=src64, position=param;
beats counted/sunk on the board until DDR binding), 4 attention
runs the softmax step n=param (QK^T/weighted-V MACs are tile
work), 5 residual, 6 SwiGLU n=slice width. Vector fault completes
the descriptor with `desc_error` code 5. A bare cluster (no board
mux) still only sequences/checksums VEC; MAC stages execute on
the tiles either way.

Vector unit: Q6.10 int16 elements, 4 lanes, scratch banks A/B/C
256 elements each, results in A; RMSNorm (eps 2^-20), RoPE
rotate-half, softmax (max-subtracted), SiLU/SwiGLU, residual
saturating add, KV-append addressing
`base+((layer*kv_heads+head)*max_ctx+pos)*head_dim*2` with
range checks. exp/sigmoid via 257-entry Q0.16 LUTs + interpolation
(generated from golden.py). Bit-exact golden mirror `vec_*`;
float tolerances (|x|<=8, RMSNorm |w|<=2, SwiGLU |up|<=4):
RMSNorm <=16 LSB, softmax/SiLU <=4, SwiGLU/RoPE <=12, residual
and KV address exact (LSB=1/1024). Scratch is host-loaded/read
(VEC_LOAD/VEC_READ); tile accumulators are not yet routed into
scratch, so activations cross via host/DMA_A in this slice.

Semantics: descriptor completes with `desc_done` + event_id; RUN
waits for all non-defect tiles in mask (barrier, epoch advance);
REDUCE sums/maxes over masked, non-defect tiles only;
defect-masked tiles clear accumulators and are excluded from
barrier/reduction. REDUCE is pipelined (snapshot + registered
pairwise tree, after the Gowin NTILE=8 timing fail on the
combinational tree): accept -> desc_done = 3+ceil(log2 NTILE)
cycles, desc_ready low meanwhile, result valid before done. Faults (unknown op, unknown CFG id, bad VEC
stage, wide reserved bits, vector-unit fault on the board path)
complete the descriptor with
`desc_done` + `desc_error` pulse + `desc_err_code` (1=op 2=CFG
3=VEC 4=wide 5=vector), so queues drain and the controller can
stop the program. This replaces the old unknown-op no-op.

## Controller (`f00_cluster_ctrl.v`)

Two program sources, one issue/wait engine:

- **Ring**: `start_ring` + `ring_count` walks that many descriptors
  from combinational-read SRAM (`ring_addr`/`ring_data`).
  `ring_count=0` completes immediately; `> RING_DEPTH` faults.
- **Program stream**: `start_prog` takes `prog_*` descriptors until
  `prog_last` (the layer sequencer drives this). `prog_done` pulses
  per completed descriptor; `prog_abort` pulses on fault.

Every descriptor is validated before issue: op in 1..7, mask
nonzero for DMA/RUN/REDUCE/VEC, no mask bits ≥ NTILE, wide reserved
bits zero, RUN batch in 1..8. Issue (`desc_ready`) and wait
(`desc_done` with matching event) phases each have a watchdog
(`timeout_cfg`, ring `SET_TIMEOUT`, or `TIMEOUT_CYCLES` parameter).
Status/error (`PSTAT`): `status[15:0]`, sticky `error_code` +
`error_index`, `cluster_err`, issued/completed counters, last
op/event, `irq_done`/`irq_error` pulses. Error codes: 1=op 2=mask
3=batch 4=wide 5=timeout-issue 6=timeout-wait 7=event-mismatch
8=cluster 9=abort 10=ring. On error the program stops; a descriptor
already accepted by the cluster still completes there.

Controller-local ring micro-ops (never issued to the cluster):
`F0` NOP · `F1` END (stop ring, irq_done) · `F2` SET_TIMEOUT
(aux[31:0] cycles, 0=default) · `F3` WAIT_EVENT (wait for external
`desc_done` with event_id, watchdog applies).

## Layer-slice program (`piranha_layer_seq.v`)

One transformer layer slice as a descriptor program:

CFG kv_base → VEC RMSNorm → DMA_A → Q, K, V (per-tile DMA_W + RUN
each) → VEC RoPE → VEC KV-append → VEC attention → O → VEC
residual → VEC RMSNorm(post) → gate, up → VEC SwiGLU → down → VEC
residual → REDUCE → BARRIER.

47 descriptors at NTILE=4, 131 at NTILE=16 (per-tile weight DMA
dominates). Sparse masks skip DMA_W for tiles outside the mask.
Activations are loaded once and reused from tile BRAM for every
projection in the slice; a full layer refreshes them with DMA_A as
the vector unit produces new activations. Weight layout:
projection p, tile t at `w_src + ((p*NTILE)+t)*k_chunks*8` bytes.
Golden-checked end to end in `shared/tb/tb_layer_seq.v` (all 28
projection accumulators at NTILE=4, VEC order/checksum, counts),
and on the board path in
`variants/local/fpga/board/tb/tb_stage1_layer.v`: host LAYER
command through `piranha_stage1_top` (NTILE=2, SRAM-backed DDR
interface) — 33 descriptors, REDUCE and final vector scratch
checked against the golden mirror. Board top is NTILE<=8
(8-bit defect/busy ports; LAYER mask bits >=NTILE rejected);
the wide 32-bit mask remains a cluster/controller feature.

## Proposed F00 ISA extensions (encoding still a future slice)

`PDESC rD` load+issue descriptor · `PDMA rD` DMA descriptor ·
`PWAIT imm8` event wait with watchdog timeout · `PBAR` barrier ·
`PRED imm8` sum/max reduction · `PMACCFG imm8` precision/scale config ·
`PEXPERT imm8` MoE placement select · `PSTAT rD` status readback.
The microcoded sequencer implements the behaviours behind these
names; a full F00 core with these encodings drops in behind the
same ring + descriptor + irq interface.
