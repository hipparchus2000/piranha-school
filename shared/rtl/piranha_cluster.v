// Piranha cluster (FPGA prototype slice, synthesizable Verilog-2001).
//
// NTILE tiles + descriptor DMA engine + activation broadcast (DMA_A with
// mask=all writes every tile's activation BRAM in lockstep) + reduction
// tree (sum/max over tile accumulators, defect-masked) + barrier with
// epoch counter + mesh neighbour skid buffer + MoE expert placement
// table + mode registers (prefill/decode, weight-stationary, KV base).
//
// One F00-class controller per cluster drives this block through the
// 256-bit wide descriptor port (see f00_cluster_ctrl.v: 16-bit
// microcoded sequencer, honestly not a full F00 CPU). Lane sequencers
// are FSMs in the tiles, not CPUs. NTILE 1..32.
//
// Descriptor (256-bit wide load, fields):
//   [7:0]     op: 1=DMA_W 2=DMA_A 3=RUN 4=BARRIER 5=REDUCE 6=CFG 7=VEC
//   [15:8]    tile_mask[7:0] (legacy encoding, unchanged)
//   [31:16]   len_words (64-bit beats for DMA; k_chunks for RUN)
//   [63:32]   dst_addr32 (tile BRAM word offset; RUN: w_base)
//   [127:64]  src_addr64 (host/HBM byte address; RUN: a_base in [79:64])
//   [151:128] tile_mask[31:8] when flags[5] (wide mask); else stride16/
//             count16 field, unused by this engine as before
//   [159:152] reserved, must be 0 when flags[5] set (else desc_error)
//   [167:160] event_id
//   [175:168] expert_id
//   [183:176] batch
//   [191:184] flags: [0]=weight_stationary [1]=prefill [2]=wait_event
//                    [3]=precision_fp8 [4]=reduce_max [5]=wide_mask
//   [255:192] aux64 (CFG id/value, KV base, scale pointer; VEC:
//             [7:0]=stage [15:8]=variant [31:16]=param16)
// VEC sequences a vector stage (RMSNorm/RoPE/KV/attention/residual/
// SwiGLU) at a barrier boundary and folds stage+params into
// vec_checksum so order/params are observable in RTL. It does NOT
// execute vector math: that datapath is owed (host/vector unit);
// MAC stages (QKV/O/MLP) execute on the tiles. See DESCRIPTOR-ISA.md.
// REDUCE is pipelined (Gowin stage-1 NTILE=8 timing fail 23 Dec
// 2026: acc_packed -> reduce_result 32.811 ns through the old
// combinational tree): snapshot masked tile accumulators into
// partial registers, then one pairwise tree level per cycle.
// Latency accept -> desc_done = 3 + ceil(log2(NTILE)) cycles
// (NTILE=1:3, 8:6, 32:8); protocol unchanged (desc_ready drops
// while reducing, done/event handshake as before), reduce_result
// valid before desc_done pulses.
// Faults (unknown op/CFG id/VEC stage, wide reserved bits) complete
// the descriptor with desc_done + desc_error pulse + desc_err_code,
// so queues drain and the controller can stop the program.
`timescale 1ns/1ps
module piranha_cluster #(
    parameter NTILE  = 4,
    parameter LANES  = 16,
    parameter WDEPTH = 512,
    parameter ADEPTH = 128,
    parameter CLUSTER_X = 0,
    parameter CLUSTER_Y = 0
) (
    input  wire        clk,
    input  wire        rst,
    // wide descriptor port (controller -> cluster)
    input  wire        desc_valid,
    output wire        desc_ready,
    input  wire [255:0] desc,
    output reg         desc_done,      // pulse: descriptor completed
    output reg  [7:0]  desc_event,     // event_id of completed descriptor
    output reg         desc_error,     // pulse with desc_done on fault
    output reg  [7:0]  desc_err_code,  // valid with desc_error
    // host memory read port (DMA source: host RAM / HBM model)
    output reg         mem_req_valid,
    input  wire        mem_req_ready,
    output reg  [63:0] mem_req_addr,
    input  wire        mem_rsp_valid,
    input  wire [63:0] mem_rsp_data,
    // defect tolerance + status
    input  wire [NTILE-1:0] defect_mask_in,
    output wire [NTILE-1:0] tile_busy,
    output reg  [15:0] barrier_epoch,
    output reg         barrier_done,
    // reduction result
    output reg signed [31:0] reduce_result,
    // accumulator readback (host/controller)
    input  wire [4:0]  acc_tile_sel,  // 0..31 (NTILE<=32)
    input  wire [2:0]  acc_batch_sel,
    output wire signed [31:0] acc_out,
    // mesh neighbour link (32-bit, valid/ready, 1-deep skid)
    input  wire        mesh_in_valid,
    output wire        mesh_in_ready,
    input  wire [31:0] mesh_in_data,
    output reg         mesh_out_valid,
    input  wire        mesh_out_ready,
    output reg  [31:0] mesh_out_data,
    // mode / placement status
    output reg  [7:0]  vec_stage,      // last VEC stage sequenced
    output reg  [15:0] vec_count,      // VEC descriptors completed
    output reg  [31:0] vec_checksum,   // stage order/param checksum
    output reg         mode_prefill,
    output reg         mode_weight_stationary,
    output reg  [63:0] kv_base,
    output reg  [7:0]  active_expert
);
    localparam OP_DMA_W = 8'd1, OP_DMA_A = 8'd2, OP_RUN = 8'd3,
               OP_BARRIER = 8'd4, OP_REDUCE = 8'd5, OP_CFG = 8'd6,
               OP_VEC = 8'd7;
    localparam ERR_OP = 8'd1, ERR_CFG = 8'd2, ERR_VEC = 8'd3,
               ERR_WIDE = 8'd4;

    wire [7:0]  d_op     = desc[7:0];
    // Legacy descriptors (flags[5]=0) decode exactly as before.
    wire [31:0] d_mask   = desc[189] ? {desc[151:128], desc[15:8]}
                                     : {24'b0, desc[15:8]};
    wire        d_wide_bad = desc[189] && (desc[159:152] != 8'b0);
    wire [15:0] d_len    = desc[31:16];
    wire [31:0] d_dst    = desc[63:32];
    wire [63:0] d_src    = desc[127:64];
    wire [7:0]  d_event  = desc[167:160];
    wire [7:0]  d_expert = desc[175:168];
    wire [7:0]  d_batch  = desc[183:176];
    wire [7:0]  d_flags  = desc[191:184];
    wire [63:0] d_aux    = desc[255:192];

    // MoE placement: expert -> tile mask (16 experts, 32-bit masks)
    reg [31:0] expert_mask [0:15];
    reg [15:0] expert_valid;
    integer ei;
    initial begin
        expert_valid = 16'b0;
        for (ei = 0; ei < 16; ei = ei + 1) expert_mask[ei] = 32'b0;
    end

    // descriptor mask after MoE expert placement intersection
    wire [31:0] effective_mask =
        (d_expert != 8'd0 && expert_valid[d_expert[3:0]])
            ? (d_mask & expert_mask[d_expert[3:0]]) : d_mask;

    // ---- tiles ----
    reg  [NTILE-1:0] tile_start;
    reg              tile_cfg_valid;
    reg  [15:0]      run_k_chunks;
    reg  [3:0]       run_batch;
    reg              run_precision, run_wait_event;
    reg              event_reg;
    wire [NTILE-1:0] tile_done;
    wire signed [31:0] tile_acc [0:NTILE-1];

    // DMA write fan-out
    reg              dma_w_en, dma_a_en, dma_a_half;
    reg  [15:0]      dma_addr;
    reg  [63:0]      dma_data;
    reg  [31:0]      dma_mask;

    genvar g;
    generate
        for (g = 0; g < NTILE; g = g + 1) begin : tiles
            piranha_tile #(.LANES(LANES), .WDEPTH(WDEPTH), .ADEPTH(ADEPTH)) t (
                .clk(clk), .rst(rst),
                .disable_tile(defect_mask_in[g]),
                .cfg_valid(tile_cfg_valid),
                .cfg_w_base(dst_r[15:0]),  // private BRAM per tile: same offset
                .cfg_a_base(src_r[15:0]),
                .cfg_k_chunks(run_k_chunks),
                .cfg_batch(run_batch),
                .cfg_precision(run_precision),
                .cfg_scale_shift(5'd0),
                .cfg_wait_event(run_wait_event),
                .event_in(event_reg),
                .start(tile_start[g]),
                .busy(tile_busy[g]),
                .done(tile_done[g]),
                .acc_sel(acc_batch_sel),
                .acc_out(tile_acc[g]),
                .w_wr_en(dma_w_en & dma_mask[g]),
                .w_wr_addr(dma_addr),
                .w_wr_data(dma_data),
                .a_wr_en(dma_a_en & dma_mask[g]),
                .a_wr_addr(dma_addr),
                .a_wr_half(dma_a_half),
                .a_wr_data(dma_data)
            );
        end
    endgenerate

    assign acc_out = tile_acc[acc_tile_sel % NTILE];

    // ---- pipelined reduction tree (registered partials) ----
    // Snapshot cycle registers masked tile accumulators (neutral
    // element for excluded/defect tiles: 0 sum, INT_MIN max), then
    // each S_RED_TREE cycle registers one pairwise level: one
    // 32-bit add/compare depth per cycle at any NTILE<=32.
    reg signed [31:0] red_part [0:31];
    reg [5:0]  red_count;              // live partials this level
    reg [31:0] red_include;            // mask & ~defect, at accept
    reg        red_max_mode;
    integer ri;
    function signed [31:0] red_combine;
        input signed [31:0] a;
        input signed [31:0] b;
        input max_mode;
        begin
            red_combine = max_mode ? ((a > b) ? a : b) : (a + b);
        end
    endfunction

    // ---- mesh skid buffer ----
    assign mesh_in_ready = !mesh_out_valid || mesh_out_ready;
    always @(posedge clk) begin
        if (rst) begin
            mesh_out_valid <= 1'b0; mesh_out_data <= 32'b0;
        end else if (mesh_in_valid && mesh_in_ready) begin
            mesh_out_valid <= 1'b1; mesh_out_data <= mesh_in_data;
        end else if (mesh_out_ready) begin
            mesh_out_valid <= 1'b0;
        end
    end

    // ---- descriptor engine ----
    localparam S_IDLE = 4'd0, S_DMA_REQ = 4'd1, S_DMA_WAIT = 4'd2,
               S_RUN_CFG = 4'd3, S_RUN_START = 4'd4, S_RUN_WAIT = 4'd5,
               S_FINISH = 4'd6, S_RED_SNAP = 4'd7, S_RED_TREE = 4'd8;
    reg [3:0] state;
    reg [7:0]  op_r, event_r, flags_r;
    reg [31:0] mask_r;
    reg [7:0]  err_r;
    reg [15:0] len_r, beat;
    reg [31:0] dst_r;
    reg [63:0] src_r;
    reg [NTILE-1:0] run_mask, done_seen;
    assign desc_ready = (state == S_IDLE);

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; desc_done <= 1'b0; desc_error <= 1'b0;
            desc_err_code <= 8'b0; err_r <= 8'b0;
            vec_stage <= 8'b0; vec_count <= 16'b0; vec_checksum <= 32'b0;
            desc_event <= 8'b0; mem_req_valid <= 1'b0; mem_req_addr <= 64'b0;
            tile_start <= {NTILE{1'b0}}; tile_cfg_valid <= 1'b0;
            dma_w_en <= 1'b0; dma_a_en <= 1'b0; dma_a_half <= 1'b0;
            dma_addr <= 16'b0; dma_data <= 64'b0; dma_mask <= 32'b0;
            barrier_epoch <= 16'b0; barrier_done <= 1'b0;
            reduce_result <= 32'sd0; event_reg <= 1'b0;
            mode_prefill <= 1'b0; mode_weight_stationary <= 1'b0;
            kv_base <= 64'b0; active_expert <= 8'b0;
            op_r <= 0; mask_r <= 0; event_r <= 0; flags_r <= 0;
            len_r <= 0; beat <= 0; dst_r <= 0; src_r <= 0;
            run_mask <= 0; done_seen <= 0;
            red_count <= 6'b0; red_include <= 32'b0;
            red_max_mode <= 1'b0;
            for (ri = 0; ri < 32; ri = ri + 1) red_part[ri] <= 32'sd0;
            run_k_chunks <= 0; run_batch <= 4'd1;
            run_precision <= 1'b0; run_wait_event <= 1'b0;
        end else begin
            desc_done <= 1'b0;
            desc_error <= 1'b0;
            barrier_done <= 1'b0;
            tile_start <= {NTILE{1'b0}};
            tile_cfg_valid <= 1'b0;
            dma_w_en <= 1'b0;
            dma_a_en <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (desc_valid) begin
                        op_r <= d_op; event_r <= d_event; flags_r <= d_flags;
                        mask_r <= effective_mask;
                        len_r <= d_len; dst_r <= d_dst; src_r <= d_src;
                        beat <= 16'b0;
                        err_r <= d_wide_bad ? ERR_WIDE : 8'b0;
                        active_expert <= d_expert;
                        mode_weight_stationary <= d_flags[0];
                        mode_prefill <= d_flags[1];
                        case (d_op)
                            OP_DMA_W, OP_DMA_A: state <= S_DMA_REQ;
                            OP_RUN: begin
                                run_k_chunks <= d_len;
                                run_batch <= d_batch[3:0];
                                run_precision <= d_flags[3];
                                run_wait_event <= d_flags[2];
                                run_mask <= effective_mask[NTILE-1:0]
                                            & ~defect_mask_in;
                                done_seen <= {NTILE{1'b0}};
                                state <= S_RUN_CFG;
                            end
                            OP_BARRIER: begin
                                barrier_epoch <= barrier_epoch + 16'd1;
                                barrier_done <= 1'b1;
                                state <= S_FINISH;
                            end
                            OP_REDUCE: begin
                                red_max_mode <= d_flags[4];
                                // defect zero-extends; only bits
                                // < NTILE are consumed at snapshot
                                red_include <= effective_mask &
                                               ~defect_mask_in;
                                state <= S_RED_SNAP;
                            end
                            OP_CFG: begin
                                // aux[7:0]=cfg id: 1=kv_base 2=expert place
                                // 3=set event 4=clear event
                                case (d_aux[7:0])
                                    8'd1: kv_base <= d_src;
                                    8'd2: begin
                                        expert_mask[d_expert[3:0]] <= d_mask;
                                        expert_valid[d_expert[3:0]] <= 1'b1;
                                    end
                                    8'd3: event_reg <= 1'b1;
                                    8'd4: event_reg <= 1'b0;
                                    default: err_r <= ERR_CFG;
                                endcase
                                state <= S_FINISH;
                            end
                            OP_VEC: begin
                                if (d_aux[7:0] == 8'b0 || d_aux[7:0] > 8'd6)
                                    err_r <= ERR_VEC;
                                else begin
                                    vec_stage <= d_aux[7:0];
                                    vec_count <= vec_count + 16'd1;
                                    vec_checksum <=
                                        {vec_checksum[26:0],
                                         vec_checksum[31:27]}
                                        + {24'b0, d_aux[7:0]}
                                        + {24'b0, d_aux[15:8]}
                                        + {16'b0, d_aux[31:16]};
                                    barrier_epoch <= barrier_epoch + 16'd1;
                                    barrier_done <= 1'b1;
                                end
                                state <= S_FINISH;
                            end
                            default: begin
                                err_r <= ERR_OP;  // complete with fault
                                state <= S_FINISH;
                            end
                        endcase
                    end
                end
                S_DMA_REQ: begin
                    if (beat >= len_r) begin
                        state <= S_FINISH;
                    end else begin
                        mem_req_valid <= 1'b1;
                        mem_req_addr <= src_r + {45'b0, beat, 3'b0}; // 8B beats
                        if (mem_req_ready) state <= S_DMA_WAIT;
                    end
                end
                S_DMA_WAIT: begin
                    mem_req_valid <= 1'b0;
                    if (mem_rsp_valid) begin
                        dma_data <= mem_rsp_data;
                        dma_mask <= mask_r;
                        if (op_r == OP_DMA_W) begin
                            dma_w_en <= 1'b1;
                            dma_addr <= dst_r[15:0] + beat;
                        end else begin
                            // activation: two 64-bit beats per 128-bit word
                            dma_a_en <= 1'b1;
                            dma_a_half <= beat[0];
                            dma_addr <= dst_r[15:0] + {1'b0, beat[15:1]};
                        end
                        beat <= beat + 16'd1;
                        state <= S_DMA_REQ;
                    end
                end
                S_RUN_CFG: begin
                    tile_cfg_valid <= 1'b1;   // tiles latch cfg from dst_r/src_r
                    state <= S_RUN_START;
                end
                S_RUN_START: begin
                    // start defect-masked tiles too: they clear acc and
                    // complete instantly; barrier wait uses run_mask.
                    tile_start <= mask_r[NTILE-1:0];
                    state <= S_RUN_WAIT;
                end
                S_RUN_WAIT: begin
                    done_seen <= done_seen | tile_done;
                    if (((done_seen | tile_done) & run_mask) == run_mask) begin
                        barrier_epoch <= barrier_epoch + 16'd1;
                        barrier_done <= 1'b1;
                        state <= S_FINISH;
                    end
                end
                S_RED_SNAP: begin
                    for (ri = 0; ri < 32; ri = ri + 1) begin
                        if (ri < NTILE && red_include[ri])
                            red_part[ri] <= tile_acc[ri];
                        else
                            red_part[ri] <= red_max_mode ?
                                            {1'b1, 31'b0} : 32'sd0;
                    end
                    red_count <= NTILE[5:0];
                    state <= S_RED_TREE;
                end
                S_RED_TREE: begin
                    if (red_count <= 6'd1) begin
                        reduce_result <= red_part[0];
                        state <= S_FINISH;
                    end else begin
                        for (ri = 0; ri < 16; ri = ri + 1) begin
                            if ((2*ri + 1) < red_count)
                                red_part[ri] <= red_combine(
                                    red_part[2*ri], red_part[2*ri+1],
                                    red_max_mode);
                            else if ((2*ri) < red_count)
                                red_part[ri] <= red_part[2*ri];
                        end
                        red_count <= (red_count + 6'd1) >> 1;
                    end
                end
                S_FINISH: begin
                    desc_done <= 1'b1;
                    desc_event <= event_r;
                    desc_error <= (err_r != 8'b0);
                    desc_err_code <= err_r;
                    err_r <= 8'b0;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
