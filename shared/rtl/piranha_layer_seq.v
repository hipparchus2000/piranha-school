// Layer-slice descriptor sequencer (synthesizable Verilog-2001).
//
// Emits the descriptor program for one transformer layer slice to
// f00_cluster_ctrl's prog_* port (which validates, issues to the
// cluster, waits events, and watchdogs each descriptor):
//
//   CFG kv_base -> VEC RMSNorm -> DMA_A activations
//   -> Q, K, V   (per-tile DMA_W + RUN each)
//   -> VEC RoPE -> VEC KV-append -> VEC attention
//   -> O         (per-tile DMA_W + RUN)
//   -> VEC residual -> VEC RMSNorm(post)
//   -> gate, up  (per-tile DMA_W + RUN each)
//   -> VEC SwiGLU -> down (per-tile DMA_W + RUN)
//   -> VEC residual -> REDUCE sum -> BARRIER (last)
//
// MAC stages (QKV/O/gate/up/down) execute on the tiles and their
// accumulators are golden-checked in tb_layer_seq.v. VEC stages
// sequence the vector ops at barrier boundaries with their
// parameters (position, context length, slice width) in aux; the
// vector datapath itself (RMSNorm/RoPE/softmax/residual/SwiGLU
// arithmetic) is NOT in this module or the tile -- it is owed as a
// host/vector-unit slice, and the cluster folds VEC stage+params
// into vec_checksum so the sequence is observable, not claimed as
// math. Activations are DMA'd once and reused from tile BRAM
// (a_base=0) for every projection in the slice; a full layer
// refreshes activations with DMA_A between RUNs as the vector unit
// produces them. Weight layout in host/HBM: projection p (Q,K,V,O,
// gate,up,down), tile t at w_src + ((p*NTILE)+t)*k_chunks*8 bytes.
// Tiles outside cfg_mask are skipped for DMA_W (sparse masks work);
// RUN/REDUCE/VEC use cfg_mask as given (wide encoding when the mask
// reaches past tile 7). Golden mirror: shared/golden.py
// layer_sequence().
`timescale 1ns/1ps
module piranha_layer_seq #(
    parameter NTILE = 4,               // 1..32
    parameter LANES = 16
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    // slice configuration, sampled at start
    input  wire [31:0] cfg_mask,
    input  wire [15:0] cfg_k_chunks,
    input  wire [7:0]  cfg_batch,
    input  wire [15:0] cfg_position,
    input  wire [63:0] cfg_w_src,
    input  wire [63:0] cfg_act_src,
    input  wire [63:0] cfg_kv_base,
    input  wire [7:0]  cfg_expert,
    output reg         busy,
    output reg         done,           // pulse: final BARRIER completed
    output reg         err_sticky,     // controller aborted the program
    output reg  [15:0] step_count,     // descriptors accepted
    output reg  [7:0]  stage_id,       // VEC stage, or 8'h10+proj on RUN
    // descriptor program stream out (to f00_cluster_ctrl prog_*)
    output wire        desc_valid,
    input  wire        desc_ready,
    output wire [255:0] desc,
    output wire        desc_last,
    // controller feedback
    input  wire        prog_done,      // pulse per completed descriptor
    input  wire        prog_abort      // pulse: program faulted
);
    localparam OP_DMA_W = 8'd1, OP_DMA_A = 8'd2, OP_RUN = 8'd3,
               OP_BARRIER = 8'd4, OP_REDUCE = 8'd5, OP_CFG = 8'd6,
               OP_VEC = 8'd7;
    localparam VEC_RMSNORM = 8'd1, VEC_ROPE = 8'd2,
               VEC_KV_APPEND = 8'd3, VEC_ATTENTION = 8'd4,
               VEC_RESIDUAL = 8'd5, VEC_SWIGLU = 8'd6;

    localparam P_IDLE = 5'd0, P_CFG = 5'd1, P_RMS1 = 5'd2,
               P_DMA_A = 5'd3, P_PROJ_DMA = 5'd4, P_PROJ_RUN = 5'd5,
               P_ROPE = 5'd6, P_KV = 5'd7, P_ATTN = 5'd8,
               P_RES1 = 5'd9, P_RMS2 = 5'd10, P_SWIGLU = 5'd11,
               P_RES2 = 5'd12, P_REDUCE = 5'd13, P_BARRIER = 5'd14,
               P_WAIT_DONE = 5'd15, P_ERROR = 5'd16;
    reg [4:0]  phase;
    reg [2:0]  proj;                   // 0=Q 1=K 2=V 3=O 4=gate 5=up 6=down
    reg [5:0]  tile;                   // DMA_W tile loop 0..NTILE
    reg [15:0] outstanding;            // accepted - completed

    reg [31:0] mask_r;
    reg [15:0] k_chunks_r, position_r;
    reg [7:0]  batch_r, expert_r;
    reg [63:0] act_src_r, kv_base_r, w_ptr_r;

    wire tile_in_mask = (tile < NTILE[5:0]) && mask_r[tile[4:0]];
    wire emitting = (phase != P_IDLE) && (phase != P_WAIT_DONE) &&
                    (phase != P_ERROR) &&
                    !((phase == P_PROJ_DMA) && !tile_in_mask);
    assign desc_valid = emitting;
    assign desc_last  = (phase == P_BARRIER);
    wire accept = desc_valid && desc_ready;

    // ---- descriptor builder (legacy or wide mask encoding) ----
    function [255:0] mkdesc;
        input [7:0]  op;
        input [31:0] mask;
        input [15:0] len;
        input [63:0] src;
        input [7:0]  ev;
        input [7:0]  flags;
        input [63:0] aux;
        reg [7:0] fl;
        begin
            fl = flags | ((mask[31:8] != 24'b0) ? 8'h20 : 8'h00);
            mkdesc = {aux, fl, batch_r, expert_r, ev,
                      8'b0, mask[31:8], src, 32'b0, len,
                      mask[7:0], op};
        end
    endfunction

    wire [15:0] slice_width = k_chunks_r * LANES[15:0];
    reg [255:0] desc_r;
    always @* begin
        case (phase)
            P_CFG: desc_r = mkdesc(OP_CFG, mask_r, 16'b0, kv_base_r,
                                   8'h80, 8'h02, 64'd1);
            P_RMS1: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                    8'h81, 8'h00,
                                    {32'b0, slice_width, 8'd0,
                                     VEC_RMSNORM});
            P_DMA_A: desc_r = mkdesc(OP_DMA_A, mask_r,
                                     k_chunks_r * {8'b0, batch_r} * 16'd2,
                                     act_src_r, 8'h82, 8'h00, 64'b0);
            P_PROJ_DMA: desc_r = mkdesc(OP_DMA_W,
                                        (32'd1 << tile[4:0]),
                                        k_chunks_r, w_ptr_r,
                                        8'h90, 8'h00, 64'b0);
            P_PROJ_RUN: desc_r = mkdesc(OP_RUN, mask_r, k_chunks_r,
                                        64'b0, 8'h91 + {5'b0, proj},
                                        8'h01, 64'b0);
            P_ROPE: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                    8'h83, 8'h00,
                                    {32'b0, position_r, 8'd0, VEC_ROPE});
            P_KV: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, kv_base_r,
                                  8'h84, 8'h00,
                                  {32'b0, position_r, 8'd0,
                                   VEC_KV_APPEND});
            P_ATTN: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, kv_base_r,
                                    8'h85, 8'h00,
                                    {32'b0, position_r + 16'd1, 8'd0,
                                     VEC_ATTENTION});
            P_RES1: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                    8'h86, 8'h00,
                                    {48'b0, 8'd0, VEC_RESIDUAL});
            P_RMS2: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                    8'h87, 8'h00,
                                    {32'b0, slice_width, 8'd1,
                                     VEC_RMSNORM});
            P_SWIGLU: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                      8'h88, 8'h00,
                                      {48'b0, 8'd0, VEC_SWIGLU});
            P_RES2: desc_r = mkdesc(OP_VEC, mask_r, 16'b0, 64'b0,
                                    8'h89, 8'h00,
                                    {48'b0, 8'd1, VEC_RESIDUAL});
            P_REDUCE: desc_r = mkdesc(OP_REDUCE, mask_r, 16'b0, 64'b0,
                                      8'h98, 8'h00, 64'b0);
            P_BARRIER: desc_r = mkdesc(OP_BARRIER, mask_r, 16'b0, 64'b0,
                                       8'h99, 8'h00, 64'b0);
            default: desc_r = 256'b0;
        endcase
    end
    assign desc = desc_r;

    always @* begin
        case (phase)
            P_RMS1, P_RMS2: stage_id = VEC_RMSNORM;
            P_ROPE:         stage_id = VEC_ROPE;
            P_KV:           stage_id = VEC_KV_APPEND;
            P_ATTN:         stage_id = VEC_ATTENTION;
            P_RES1, P_RES2: stage_id = VEC_RESIDUAL;
            P_SWIGLU:       stage_id = VEC_SWIGLU;
            P_PROJ_RUN:     stage_id = 8'h10 + {5'b0, proj};
            default:        stage_id = 8'b0;
        endcase
    end

    // phase after a projection RUN completes acceptance
    reg [4:0] after_run;
    reg [2:0] next_proj;
    always @* begin
        case (proj)
            3'd0: begin after_run = P_PROJ_DMA; next_proj = 3'd1; end
            3'd1: begin after_run = P_PROJ_DMA; next_proj = 3'd2; end
            3'd2: begin after_run = P_ROPE;     next_proj = 3'd3; end
            3'd3: begin after_run = P_RES1;     next_proj = 3'd4; end
            3'd4: begin after_run = P_PROJ_DMA; next_proj = 3'd5; end
            3'd5: begin after_run = P_SWIGLU;   next_proj = 3'd6; end
            default: begin after_run = P_RES2;  next_proj = 3'd6; end
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            phase <= P_IDLE; proj <= 3'b0; tile <= 6'b0;
            outstanding <= 16'b0; busy <= 1'b0; done <= 1'b0;
            err_sticky <= 1'b0; step_count <= 16'b0;
            mask_r <= 32'b0; k_chunks_r <= 16'b0; position_r <= 16'b0;
            batch_r <= 8'b0; expert_r <= 8'b0;
            act_src_r <= 64'b0; kv_base_r <= 64'b0; w_ptr_r <= 64'b0;
        end else begin
            done <= 1'b0;
            // outstanding bookkeeping (accept and complete may coincide)
            case ({accept, prog_done})
                2'b10: outstanding <= outstanding + 16'd1;
                2'b01: outstanding <= (outstanding != 16'b0) ?
                                      outstanding - 16'd1 : 16'b0;
                default: outstanding <= outstanding;
            endcase
            if (prog_abort && phase != P_IDLE && phase != P_ERROR) begin
                phase <= P_ERROR;
                busy <= 1'b0;
                err_sticky <= 1'b1;
            end else begin
                case (phase)
                    P_IDLE, P_ERROR: begin
                        busy <= 1'b0;
                        if (start) begin
                            mask_r <= cfg_mask;
                            k_chunks_r <= cfg_k_chunks;
                            batch_r <= cfg_batch;
                            position_r <= cfg_position;
                            expert_r <= cfg_expert;
                            act_src_r <= cfg_act_src;
                            kv_base_r <= cfg_kv_base;
                            w_ptr_r <= cfg_w_src;
                            proj <= 3'b0; tile <= 6'b0;
                            outstanding <= 16'b0;
                            step_count <= 16'b0;
                            err_sticky <= 1'b0;
                            busy <= 1'b1;
                            phase <= P_CFG;
                        end
                    end
                    P_WAIT_DONE: begin
                        if (prog_done && outstanding == 16'd1) begin
                            busy <= 1'b0;
                            done <= 1'b1;
                            phase <= P_IDLE;
                        end
                    end
                    P_PROJ_DMA: begin
                        if (!tile_in_mask) begin
                            // sparse mask: skip tile, still step the
                            // weight pointer past its slot
                            w_ptr_r <= w_ptr_r + {45'b0, k_chunks_r, 3'b0};
                            if (tile + 6'd1 >= NTILE[5:0]) begin
                                tile <= 6'b0;
                                phase <= P_PROJ_RUN;
                            end else tile <= tile + 6'd1;
                        end else if (accept) begin
                            step_count <= step_count + 16'd1;
                            w_ptr_r <= w_ptr_r + {45'b0, k_chunks_r, 3'b0};
                            if (tile + 6'd1 >= NTILE[5:0]) begin
                                tile <= 6'b0;
                                phase <= P_PROJ_RUN;
                            end else tile <= tile + 6'd1;
                        end
                    end
                    default: begin
                        if (accept) begin
                            step_count <= step_count + 16'd1;
                            case (phase)
                                P_CFG:   phase <= P_RMS1;
                                P_RMS1:  phase <= P_DMA_A;
                                P_DMA_A: begin
                                    proj <= 3'd0; tile <= 6'b0;
                                    phase <= P_PROJ_DMA;
                                end
                                P_PROJ_RUN: begin
                                    proj <= next_proj; tile <= 6'b0;
                                    phase <= after_run;
                                end
                                P_ROPE:  phase <= P_KV;
                                P_KV:    phase <= P_ATTN;
                                P_ATTN: begin
                                    proj <= 3'd3; tile <= 6'b0;
                                    phase <= P_PROJ_DMA;
                                end
                                P_RES1:  phase <= P_RMS2;
                                P_RMS2: begin
                                    proj <= 3'd4; tile <= 6'b0;
                                    phase <= P_PROJ_DMA;
                                end
                                P_SWIGLU: begin
                                    proj <= 3'd6; tile <= 6'b0;
                                    phase <= P_PROJ_DMA;
                                end
                                P_RES2:    phase <= P_REDUCE;
                                P_REDUCE:  phase <= P_BARRIER;
                                P_BARRIER: phase <= P_WAIT_DONE;
                                default:   phase <= P_IDLE;
                            endcase
                        end
                    end
                endcase
            end
        end
    end
endmodule
