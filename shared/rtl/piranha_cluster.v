// Piranha cluster (FPGA prototype slice, synthesizable Verilog-2001).
//
// NTILE tiles + descriptor DMA engine + activation broadcast (DMA_A with
// mask=all writes every tile's activation BRAM in lockstep) + reduction
// tree (sum/max over tile accumulators, defect-masked) + barrier with
// epoch counter + mesh neighbour skid buffer + MoE expert placement
// table + mode registers (prefill/decode, weight-stationary, KV base).
//
// One F00-class controller per cluster drives this block through the
// 256-bit wide descriptor port (see f00_cluster_ctrl_stub.v, labelled
// stub). Lane sequencers are FSMs in the tiles, not CPUs.
//
// Descriptor (256-bit wide load, fields):
//   [7:0]     op: 1=DMA_W 2=DMA_A 3=RUN 4=BARRIER 5=REDUCE 6=CFG
//   [15:8]    tile_mask (up to 8 tiles in this slice; NTILE<=8)
//   [31:16]   len_words (64-bit beats for DMA; k_chunks for RUN)
//   [63:32]   dst_addr32 (tile BRAM word offset; RUN: w_base)
//   [127:64]  src_addr64 (host/HBM byte address; RUN: a_base in [79:64])
//   [143:128] stride16
//   [159:144] count16
//   [167:160] event_id
//   [175:168] expert_id
//   [183:176] batch
//   [191:184] flags: [0]=weight_stationary [1]=prefill [2]=wait_event
//                    [3]=precision_fp8 [4]=reduce_max
//   [255:192] aux64 (CFG value / KV base / scale pointer)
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
    input  wire [2:0]  acc_tile_sel,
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
    output reg         mode_prefill,
    output reg         mode_weight_stationary,
    output reg  [63:0] kv_base,
    output reg  [7:0]  active_expert
);
    localparam OP_DMA_W = 8'd1, OP_DMA_A = 8'd2, OP_RUN = 8'd3,
               OP_BARRIER = 8'd4, OP_REDUCE = 8'd5, OP_CFG = 8'd6;

    wire [7:0]  d_op     = desc[7:0];
    wire [7:0]  d_mask   = desc[15:8];
    wire [15:0] d_len    = desc[31:16];
    wire [31:0] d_dst    = desc[63:32];
    wire [63:0] d_src    = desc[127:64];
    wire [7:0]  d_event  = desc[167:160];
    wire [7:0]  d_expert = desc[175:168];
    wire [7:0]  d_batch  = desc[183:176];
    wire [7:0]  d_flags  = desc[191:184];
    wire [63:0] d_aux    = desc[255:192];

    // MoE placement: expert -> tile mask (16 experts in this slice)
    reg [7:0] expert_mask [0:15];
    reg [15:0] expert_valid;
    integer ei;
    initial begin
        expert_valid = 16'b0;
        for (ei = 0; ei < 16; ei = ei + 1) expert_mask[ei] = 8'b0;
    end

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
    reg  [7:0]       dma_mask;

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

    // ---- reduction tree (combinational tree + registered result) ----
    reg signed [31:0] red_sum, red_max;
    integer ri;
    always @* begin
        red_sum = 32'sd0;
        red_max = {1'b1, 31'b0};
        for (ri = 0; ri < NTILE; ri = ri + 1) begin
            if (!defect_mask_in[ri]) begin
                red_sum = red_sum + tile_acc[ri];
                if (tile_acc[ri] > red_max) red_max = tile_acc[ri];
            end
        end
    end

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
    localparam S_IDLE = 3'd0, S_DMA_REQ = 3'd1, S_DMA_WAIT = 3'd2,
               S_RUN_CFG = 3'd3, S_RUN_START = 3'd4, S_RUN_WAIT = 3'd5,
               S_FINISH = 3'd6;
    reg [2:0] state;
    reg [7:0]  op_r, mask_r, event_r, flags_r;
    reg [15:0] len_r, beat;
    reg [31:0] dst_r;
    reg [63:0] src_r;
    reg [NTILE-1:0] run_mask, done_seen;
    assign desc_ready = (state == S_IDLE);

    wire [7:0] effective_mask =
        (d_expert != 8'd0 && expert_valid[d_expert[3:0]])
            ? (d_mask & expert_mask[d_expert[3:0]]) : d_mask;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; desc_done <= 1'b0;
            desc_event <= 8'b0; mem_req_valid <= 1'b0; mem_req_addr <= 64'b0;
            tile_start <= {NTILE{1'b0}}; tile_cfg_valid <= 1'b0;
            dma_w_en <= 1'b0; dma_a_en <= 1'b0; dma_a_half <= 1'b0;
            dma_addr <= 16'b0; dma_data <= 64'b0; dma_mask <= 8'b0;
            barrier_epoch <= 16'b0; barrier_done <= 1'b0;
            reduce_result <= 32'sd0; event_reg <= 1'b0;
            mode_prefill <= 1'b0; mode_weight_stationary <= 1'b0;
            kv_base <= 64'b0; active_expert <= 8'b0;
            op_r <= 0; mask_r <= 0; event_r <= 0; flags_r <= 0;
            len_r <= 0; beat <= 0; dst_r <= 0; src_r <= 0;
            run_mask <= 0; done_seen <= 0;
            run_k_chunks <= 0; run_batch <= 4'd1;
            run_precision <= 1'b0; run_wait_event <= 1'b0;
        end else begin
            desc_done <= 1'b0;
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
                                reduce_result <= d_flags[4] ? red_max : red_sum;
                                state <= S_FINISH;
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
                                    default: begin end
                                endcase
                                state <= S_FINISH;
                            end
                            default: state <= S_FINISH; // unknown op: complete, no-op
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
                S_FINISH: begin
                    desc_done <= 1'b1;
                    desc_event <= event_r;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
