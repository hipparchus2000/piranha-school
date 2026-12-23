// Piranha tile (FPGA prototype slice, synthesizable Verilog-2001).
//
// One tile = LANES-wide dot-product MAC array + private weight BRAM +
// private activation BRAM + lane sequencer (FSM, NOT a CPU). The cluster
// controller (one F00-class CPU per cluster, stubbed in this slice)
// issues descriptors; the sequencer executes bounded loops only.
//
// Arithmetic, labelled honestly: FP4 E2M1 weights x FP8 E4M3 activations
// decoded to fixed-point integers (weight x2, activation x32, truncation
// on subnormal shift, NaN code -> 0), int32 accumulation, group scales
// applied outside the tile (controller/host). This is fixed-point
// emulation of the FP4/FP8 datapath for the FPGA slice, not IEEE FP.
// Precision mode 1: FP8 weights (8 lanes of the 16) x FP8 activations.
//
// Batching / weight-stationary: chunk-outer, batch-inner loop. A weight
// chunk is fetched once and applied to cfg_batch activation vectors
// (accumulators per sequence), so weight BRAM traffic is amortised over
// the batch exactly as HBM traffic is in the datacentre design.
`timescale 1ns/1ps
module piranha_tile #(
    parameter LANES  = 16,
    parameter WDEPTH = 512,          // 64-bit words: LANES x FP4
    parameter ADEPTH = 128,          // 128-bit words: LANES x FP8
    parameter BMAX   = 8
) (
    input  wire        clk,
    input  wire        rst,
    // defect tolerance: disabled tile completes instantly, acc = 0
    input  wire        disable_tile,
    // configuration (from cluster controller / descriptor engine)
    input  wire        cfg_valid,
    input  wire [15:0] cfg_w_base,
    input  wire [15:0] cfg_a_base,
    input  wire [15:0] cfg_k_chunks, // ceil(K / LANES)
    input  wire [3:0]  cfg_batch,    // 1..BMAX
    input  wire        cfg_precision,// 0 = FP4xFP8, 1 = FP8xFP8 (8 lanes)
    input  wire [4:0]  cfg_scale_shift,
    input  wire        cfg_wait_event,
    input  wire        event_in,
    input  wire        start,
    output reg         busy,
    output reg         done,         // 1-cycle pulse
    // accumulator readback
    input  wire [2:0]  acc_sel,
    output wire signed [31:0] acc_out,
    // DMA write ports (weight BRAM, activation BRAM halves)
    input  wire        w_wr_en,
    input  wire [15:0] w_wr_addr,
    input  wire [63:0] w_wr_data,
    input  wire        a_wr_en,
    input  wire [15:0] a_wr_addr,
    input  wire        a_wr_half,    // 0 = low 64 bits, 1 = high 64 bits
    input  wire [63:0] a_wr_data
);
    // ---- BRAMs (synchronous read, power-of-two depths, split halves:
    // inference-friendly for Yosys/Gowin BSRAM) ----
    localparam WAW = (WDEPTH > 512) ? 10 : (WDEPTH > 256) ? 9 : 8;
    localparam AAW = (ADEPTH > 128) ? 8 : (ADEPTH > 64) ? 7 : 6;
    // word widths scale with LANES: weights LANESxFP4, act halves LANES/2xFP8
    reg [LANES*4-1:0] w_mem [0:WDEPTH-1];
    reg [LANES*4-1:0] a_mem_lo [0:ADEPTH-1];
    reg [LANES*4-1:0] a_mem_hi [0:ADEPTH-1];
    reg [LANES*4-1:0] w_word;
    reg [LANES*8-1:0] a_word;
    reg [15:0]  w_rd_addr;
    reg [15:0]  a_rd_addr;

    always @(posedge clk) begin
        if (w_wr_en) w_mem[w_wr_addr[WAW-1:0]] <= w_wr_data[LANES*4-1:0];
        w_word <= w_mem[w_rd_addr[WAW-1:0]];
    end
    always @(posedge clk) begin
        if (a_wr_en && !a_wr_half) a_mem_lo[a_wr_addr[AAW-1:0]] <= a_wr_data[LANES*4-1:0];
        a_word[LANES*4-1:0] <= a_mem_lo[a_rd_addr[AAW-1:0]];
    end
    always @(posedge clk) begin
        if (a_wr_en && a_wr_half) a_mem_hi[a_wr_addr[AAW-1:0]] <= a_wr_data[LANES*4-1:0];
        a_word[LANES*8-1:LANES*4] <= a_mem_hi[a_rd_addr[AAW-1:0]];
    end

    // ---- FP decode to fixed-point integers ----
    function signed [4:0] dec_fp4;    // E2M1, returns value * 2
        input [3:0] c;
        reg [4:0] mag;
        begin
            case (c[2:1])
                2'd0: mag = {4'b0, c[0]};          // 0, 0.5
                2'd1: mag = 5'd2 + {4'b0, c[0]};   // 1, 1.5
                2'd2: mag = 5'd4 + {3'b0, c[0], 1'b0}; // 2, 3
                default: mag = 5'd8 + {2'b0, c[0], 2'b0}; // 4, 6
            endcase
            dec_fp4 = c[3] ? -$signed({1'b0, mag[3:0]}) : $signed({1'b0, mag[3:0]});
        end
    endfunction

    function signed [9:0] dec_fp8;    // E4M3, value * 32, saturates at +/-511
        input [7:0] c;
        reg [15:0] mag;
        reg [3:0] e;
        begin
            e = c[6:3];
            if (e == 4'd15 && c[2:0] == 3'd7)
                mag = 16'd0;                       // NaN code -> 0 (flagged in DESIGN)
            else if (e == 4'd0)
                mag = {13'b0, c[2:0]} >> 3;        // subnormal truncates
            else if (e >= 4'd5)
                mag = ({12'b0, 1'b1, c[2:0]}) << (e - 4'd5);
            else
                mag = ({12'b0, 1'b1, c[2:0]}) >> (4'd5 - e);
            if (mag > 16'd511) mag = 16'd511;    // saturation, see DESIGN
            dec_fp8 = c[7] ? -$signed({1'b0, mag[8:0]})
                           :  $signed({1'b0, mag[8:0]});
        end
    endfunction

    // ---- dot product over LANES ----
    // FP4 mode is multiplier-free: weight magnitude (x2 scale) is one of
    // {0,1,2,3,4,6,8,12}, so the product is shift/add of the activation.
    // FP8-weight mode uses LANES/2 small multipliers (DSP/fabric).
    function signed [14:0] prod_fp4;
        input [3:0] wc;
        input signed [9:0] a;
        reg signed [14:0] m;
        begin
            case (wc[2:0])
                3'd0: m = 15'sd0;
                3'd1: m = a;
                3'd2: m = a <<< 1;
                3'd3: m = (a <<< 1) + a;
                3'd4: m = a <<< 2;
                3'd5: m = (a <<< 2) + (a <<< 1);
                3'd6: m = a <<< 3;
                default: m = (a <<< 3) + (a <<< 2);
            endcase
            prod_fp4 = wc[3] ? -m : m;
        end
    endfunction

    reg signed [31:0] dot;
    integer i;
    reg signed [14:0] prod;
    always @* begin
        dot = 32'sd0;
        for (i = 0; i < LANES; i = i + 1) begin
            if (!precision_r) begin
                prod = prod_fp4(w_word[i*4 +: 4],
                                dec_fp8(a_word[i*8 +: 8]));
                dot = dot + prod;
            end else if (i < LANES/2) begin
                prod = dec_fp8(w_word[i*8 +: 8]) * dec_fp8(a_word[i*8 +: 8]);
                dot = dot + prod;
            end
        end
    end

    // ---- sequencer ----
    localparam S_IDLE = 3'd0, S_WAIT = 3'd1, S_PRIME = 3'd2,
               S_RUN = 3'd3, S_DONE = 3'd4;
    reg [2:0] state;
    reg [15:0] w_base_r, a_base_r, k_chunks_r;
    reg [3:0]  batch_r;
    reg        precision_r, wait_event_r;
    reg [4:0]  scale_shift_r;
    reg [15:0] chunk, total, idx;
    reg [3:0]  bidx;
    reg [15:0] fetch_chunk;   // prefetch pointer, one chunk ahead of MAC
    reg [3:0]  fetch_b;
    reg [BMAX*32-1:0] acc_packed;
    integer j;

    wire signed [31:0] acc_sel_val = acc_packed[acc_sel*32 +: 32];
    assign acc_out = acc_sel_val >>> scale_shift_r;

    // Fetch addresses are incremental counters (no address multipliers):
    // chunk-outer/batch-inner, so a_addr steps by k_chunks within a chunk
    // and resets to a_base+chunk at chunk boundaries.
    reg [15:0] fetch_w_addr, fetch_a_addr;

    reg [15:0] next_chunk;
    reg [3:0]  next_b;
    always @* begin
        if (bidx + 4'd1 < batch_r) begin
            next_b = bidx + 4'd1; next_chunk = chunk;
        end else begin
            next_b = 4'd0; next_chunk = chunk + 16'd1;
        end
    end
    reg [15:0] fetch_next_chunk;
    reg [3:0]  fetch_next_b;
    always @* begin
        if (fetch_b + 4'd1 < batch_r) begin
            fetch_next_b = fetch_b + 4'd1; fetch_next_chunk = fetch_chunk;
        end else begin
            fetch_next_b = 4'd0; fetch_next_chunk = fetch_chunk + 16'd1;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0;
            chunk <= 0; bidx <= 0; idx <= 0; total <= 0;
            fetch_chunk <= 0; fetch_b <= 0;
            fetch_w_addr <= 0; fetch_a_addr <= 0;
            w_base_r <= 0; a_base_r <= 0; k_chunks_r <= 0;
            batch_r <= 4'd1; precision_r <= 1'b0;
            wait_event_r <= 1'b0; scale_shift_r <= 0;
            w_rd_addr <= 0; a_rd_addr <= 0;
            acc_packed <= {(BMAX*32){1'b0}};
        end else begin
            done <= 1'b0;
            if (cfg_valid && state == S_IDLE) begin
                w_base_r <= cfg_w_base; a_base_r <= cfg_a_base;
                k_chunks_r <= cfg_k_chunks;
                batch_r <= (cfg_batch == 0) ? 4'd1 :
                           (cfg_batch > BMAX) ? BMAX[3:0] : cfg_batch;
                precision_r <= cfg_precision;
                wait_event_r <= cfg_wait_event;
                scale_shift_r <= cfg_scale_shift;
            end
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        acc_packed <= {(BMAX*32){1'b0}};
                        chunk <= 0; bidx <= 0; idx <= 0;
                        if (disable_tile || k_chunks_r == 0) begin
                            state <= S_DONE; busy <= 1'b1;
                        end else if (wait_event_r && !event_in) begin
                            state <= S_WAIT; busy <= 1'b1;
                        end else begin
                            w_rd_addr <= w_base_r;
                            a_rd_addr <= a_base_r;
                            fetch_chunk <= (batch_r > 4'd1) ? 16'd0 : 16'd1;
                            fetch_b <= (batch_r > 4'd1) ? 4'd1 : 4'd0;
                            fetch_w_addr <= w_base_r +
                                ((batch_r > 4'd1) ? 16'd0 : 16'd1);
                            fetch_a_addr <= a_base_r +
                                ((batch_r > 4'd1) ? k_chunks_r : 16'd1);
                            state <= S_PRIME; busy <= 1'b1;
                        end
                    end
                end
                S_WAIT: begin
                    if (event_in) begin
                        w_rd_addr <= w_base_r;
                        a_rd_addr <= a_base_r;
                        fetch_chunk <= (batch_r > 4'd1) ? 16'd0 : 16'd1;
                        fetch_b <= (batch_r > 4'd1) ? 4'd1 : 4'd0;
                        fetch_w_addr <= w_base_r +
                            ((batch_r > 4'd1) ? 16'd0 : 16'd1);
                        fetch_a_addr <= a_base_r +
                            ((batch_r > 4'd1) ? k_chunks_r : 16'd1);
                        state <= S_PRIME;
                    end
                end
                S_PRIME: begin
                    // w_word/a_word load chunk 0 at this edge; prefetch next.
                    w_rd_addr <= fetch_w_addr;
                    a_rd_addr <= fetch_a_addr;
                    fetch_chunk <= fetch_next_chunk;
                    fetch_b <= fetch_next_b;
                    if (fetch_next_b != 4'd0) begin
                        fetch_a_addr <= fetch_a_addr + k_chunks_r;
                    end else begin
                        fetch_w_addr <= fetch_w_addr + 16'd1;
                        fetch_a_addr <= a_base_r + fetch_next_chunk;
                    end
                    state <= S_RUN;
                end
                S_RUN: begin
                    // One MAC chunk per cycle; BRAM prefetches ahead.
                    acc_packed[bidx*32 +: 32] <=
                        $signed(acc_packed[bidx*32 +: 32]) + dot;
                    if (chunk + 16'd1 >= k_chunks_r &&
                        bidx + 4'd1 >= batch_r) begin
                        state <= S_DONE;
                    end else begin
                        idx <= idx + 16'd1;
                        chunk <= next_chunk; bidx <= next_b;
                        w_rd_addr <= fetch_w_addr;
                        a_rd_addr <= fetch_a_addr;
                        fetch_chunk <= fetch_next_chunk;
                        fetch_b <= fetch_next_b;
                        if (fetch_next_b != 4'd0) begin
                            fetch_a_addr <= fetch_a_addr + k_chunks_r;
                        end else begin
                            fetch_w_addr <= fetch_w_addr + 16'd1;
                            fetch_a_addr <= a_base_r + fetch_next_chunk;
                        end
                    end
                end
                S_DONE: begin
                    done <= 1'b1; busy <= 1'b0; state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
