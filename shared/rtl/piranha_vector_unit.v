// Piranha vector unit (synthesizable Verilog-2001).
//
// Fixed-point transformer vector ops on a small scratch. Area-first
// datapath (Gowin stage-1 is timing/area sensitive): ONE shared
// 33x33 signed multiplier, elements processed serially within a
// LANES-wide scratch word, exp/sigmoid LUTs are sync-read ROMs
// (BRAM) read T[i] then T[i+1] serially. Vector ops are not the
// throughput bottleneck next to the MAC array; a 256-element op
// takes a few cycles/element depending on op (multiplier
// micro-steps are 3 cycles, see below). Elements are signed
// 16-bit Q6.10 (range +-32, LSB 1/1024). Golden mirror:
// shared/golden.py vec_* (bit-exact); float-reference tolerances
// stated there (RMSNorm <=16 LSB, softmax/SiLU <=4, SwiGLU/RoPE
// <=12, residual/KV-address exact, for |x|<=8 etc.).
//
// Scratch banks A/B/C, DEPTH elements each (default 256), word =
// LANES elements. Results land in A. Operand roles per op:
//   1 RMSNORM   A = A / sqrt(mean(A^2)+eps) * B   (B = weights)
//   2 ROPE      rotate-half pairs (i, i+n/2) of A by B=cos, C=sin
//               (Q6.10, host/config trig table; n multiple of
//               2*LANES). Position/theta live in the table.
//   3 KV_APPEND stream A[0..n) to kv_wr beats at the row address
//               base + ((layer*kv_heads+head)*max_ctx+pos)*head_dim*2
//               (int16 elements, layout [layer][head][pos][dim]);
//               A unchanged. Range-checked before any beat.
//   4 SOFTMAX   A = softmax(A[0..n))  (attention weights step;
//               QK^T / weighted-V MACs are tile work, not here)
//   5 RESIDUAL  A = saturate(A + B)
//   6 SWIGLU    A = silu(A) * B       (A = gate, B = up)
//   7 SILU      A = silu(A)
// eps for RMSNorm is 2^-20 (Qwen rms_norm_eps=1e-6). exp(-x) and
// sigmoid use 257-entry Q0.16 LUTs + linear interpolation
// (piranha_vec_lut.v, generated from golden.py). Reciprocals and
// the RMSNorm mean use one shared restoring divider; sqrt is a
// bit-trial integer sqrt through the shared multiplier. No
// floating point, no vendor IP.
//
// Host scratch port (word granularity) is only honoured while
// !busy; read data is valid three cycles after scr_rd_en. A start
// with a bad op/shape/range pulses done with err_sticky/err_code
// (1 op, 2 n, 3 rope shape, 4 kv range) and writes nothing.
//
// out_checksum fold is pipelined (Gowin stage-1 faster-PnR worst
// path was mem_a DO -> out_checksum, 31.907 ns / 27 logic levels:
// BRAM out -> result/mask mux -> two serial 32-bit adds). The fold
// recurrence itself is unchanged and bit-identical,
//   out_checksum <= rotl5(out_checksum) + w[31:0] + w[63:32],
// but it is split over three registered stages, one 32-bit add
// per stage at most: (1) capture the fold word, (2) partial =
// w[31:0] + w[63:32], (3) out_checksum = rotl5(out_checksum) +
// partial. Throughput is still one fold/cycle (stage 3 is the
// only recurrence step, so back-to-back folds stay in order);
// checksum latency per fold is +2 cycles vs the combinational
// fold. S_DONE holds busy until the pipeline drains, so done
// still means out_checksum is final; a successful op's done
// pulse is therefore 2 cycles later than before this pipeline.
// Golden mirror: golden.py vec_out_checksum_update /
// VEC_CKSUM_PIPE_LATENCY.
//
// The shared multiplier is pipelined the same way (next Gowin
// stage-1 faster-PnR worst path was mem_b DO[15] -> work_word,
// Fmax 36.592 MHz, worst slack -7.328 ns at 50 MHz: BRAM out ->
// lane/operand mux -> 33x33 multiply -> rounding/saturate ->
// work_word lane insert, all in one cycle). A multiplier
// micro-step now takes three cycles: (1) capture the selected
// operands into mul_a_r/mul_b_r, (2) capture the product into
// mul_prod_r, (3) the original FSM step consumes mul_prod_r
// (rounding/saturate/accumulate/write unchanged). The FSM
// stalls during the capture cycles with state/sub/lane held,
// so operands are stable and arithmetic is bit-identical: same
// selection, same signed product, same downstream rounding.
// Latency is +2 cycles per multiplier micro-step (golden
// VEC_MUL_PIPE_LATENCY / vec_mul_pipe_extra_cycles: e.g.
// SwiGLU n=4 +16, RoPE n=8 +32, RMSNorm n=4 +68 including the
// 22 isqrt trials); multiplier throughput is one micro-step
// per 3 cycles, not preserved -- the serial micro-steps are
// dependent (tmp_r, silu_r, accumulator, isqrt trial) and this
// unit is not the throughput bottleneck. Residual, KV, max,
// exp-sum and LUT micro-steps are unchanged.
`timescale 1ns/1ps
module piranha_vector_unit #(
    parameter LANES = 4,
    parameter DEPTH = 256,             // elements per bank
    parameter WAW   = 6                // word addr bits: DEPTH=LANES<<WAW
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [3:0]  op,
    input  wire [15:0] n,              // elements, 1..DEPTH
    input  wire [63:0] kv_base,
    input  wire [7:0]  kv_layer,
    input  wire [7:0]  kv_head,
    input  wire [15:0] kv_position,
    input  wire [15:0] kv_head_dim,
    input  wire [15:0] kv_heads,
    input  wire [15:0] kv_max_ctx,
    output reg         busy,
    output reg         done,           // pulse: op finished (or faulted)
    output reg         err_sticky,
    output reg  [7:0]  err_code,
    output reg  [3:0]  last_op,
    output reg  [15:0] op_count,       // successful ops
    output reg  [31:0] out_checksum,   // folds written A words / KV data
    output reg  [63:0] last_kv_addr,   // row address of last KV append
    output reg  [15:0] kv_beat_count,
    input  wire        scr_wr_en,
    input  wire [1:0]  scr_bank,       // 0=A 1=B 2=C
    input  wire [WAW-1:0] scr_addr,
    input  wire [LANES*16-1:0] scr_wr_data,
    input  wire        scr_rd_en,
    output reg  [LANES*16-1:0] scr_rd_data,
    output reg         kv_wr_valid,
    input  wire        kv_wr_ready,
    output reg  [63:0] kv_wr_addr,
    output reg  [LANES*16-1:0] kv_wr_data,
    output reg  [LANES*2-1:0]  kv_wr_strb
);
    localparam WORDS = DEPTH / LANES;
    localparam OP_RMSNORM = 4'd1, OP_ROPE = 4'd2, OP_KV = 4'd3,
               OP_SOFTMAX = 4'd4, OP_RESIDUAL = 4'd5,
               OP_SWIGLU = 4'd6, OP_SILU = 4'd7;
    localparam ERR_OP = 8'd1, ERR_N = 8'd2, ERR_ROPE = 8'd3,
               ERR_KV = 8'd4;

    // ---- scratch banks (sync read, BRAM) ----
    reg [LANES*16-1:0] mem_a [0:WORDS-1];
    reg [LANES*16-1:0] mem_b [0:WORDS-1];
    reg [LANES*16-1:0] mem_c [0:WORDS-1];
    reg [WAW-1:0] rd_addr_a, rd_addr_b, rd_addr_c;
    reg [LANES*16-1:0] rd_a, rd_b, rd_c;
    reg        fsm_wr_en;
    reg [WAW-1:0] fsm_wr_addr;
    reg [LANES*16-1:0] fsm_wr_data;
    wire host_wr = scr_wr_en && !busy;
    always @(posedge clk) begin
        if (fsm_wr_en) mem_a[fsm_wr_addr] <= fsm_wr_data;
        else if (host_wr && scr_bank == 2'd0)
            mem_a[scr_addr] <= scr_wr_data;
        rd_a <= mem_a[rd_addr_a];
    end
    always @(posedge clk) begin
        if (host_wr && scr_bank == 2'd1) mem_b[scr_addr] <= scr_wr_data;
        rd_b <= mem_b[rd_addr_b];
    end
    always @(posedge clk) begin
        if (host_wr && scr_bank == 2'd2) mem_c[scr_addr] <= scr_wr_data;
        rd_c <= mem_c[rd_addr_c];
    end
    reg [2:0] scr_rd_pipe;
    reg [1:0] scr_rd_bank;
    always @(posedge clk) begin
        if (rst) begin scr_rd_pipe <= 3'b0; scr_rd_bank <= 2'b0; end
        else begin
            scr_rd_pipe <= {scr_rd_pipe[1:0], scr_rd_en && !busy};
            if (scr_rd_en && !busy) scr_rd_bank <= scr_bank;
            if (scr_rd_pipe[1])
                scr_rd_data <= (scr_rd_bank == 2'd0) ? rd_a :
                               (scr_rd_bank == 2'd1) ? rd_b : rd_c;
        end
    end

    // ---- FSM ----
    localparam S_IDLE = 4'd0, S_ERR = 4'd1, S_RD = 4'd2,
               S_RD_WAIT = 4'd3, S_EX = 4'd4, S_DIV = 4'd5,
               S_ISQRT = 4'd6, S_ROPE_LATCH = 4'd7,
               S_ROPE_WAIT = 4'd8, S_ROPE_EX = 4'd9,
               S_ROPE_WR = 4'd10, S_KV_WAIT = 4'd11, S_DONE = 4'd12;
    localparam P_SUMSQ = 3'd0, P_RMS_APPLY = 3'd1, P_MAX = 3'd2,
               P_EXP_SUM = 3'd3, P_SM_APPLY = 3'd4, P_ELEM = 3'd5,
               P_ROPE = 3'd6, P_KV = 3'd7;
    reg [3:0]  state;
    reg [2:0]  pass;
    reg [3:0]  op_r;
    reg [15:0] n_r, nwords_r, idx;
    reg [1:0]  lane;
    reg [2:0]  sub;                    // micro-step within element
    reg [63:0] acc64;
    reg signed [15:0] vmax;
    reg [31:0] inv_q16;
    reg [63:0] kv_row_addr;
    reg [LANES*16-1:0] rope_lo, rope_cos, rope_sin;
    reg [LANES*16-1:0] work_word, work_hi;
    reg signed [63:0] tmp_r;
    reg signed [15:0] silu_r, rope_lo_val;
    reg [16:0] val_r, lut_t0;

    wire [15:0] elems_left = n_r - (idx * LANES[15:0]);
    wire [2:0]  lanes_valid = (elems_left >= LANES[15:0]) ? LANES[2:0]
                              : elems_left[2:0];
    wire lane_valid = ({1'b0, lane} < lanes_valid);
    wire last_word = (idx + 16'd1 >= nwords_r);
    wire last_lane = (lane == LANES[1:0] - 2'd1);
    wire signed [15:0] ser_a = rd_a[lane*16 +: 16];
    wire signed [15:0] ser_b = rd_b[lane*16 +: 16];
    wire signed [15:0] rope_a = rope_lo[lane*16 +: 16];
    wire signed [15:0] rope_b = rd_a[lane*16 +: 16];
    wire signed [15:0] rope_c = rope_cos[lane*16 +: 16];
    wire signed [15:0] rope_s = rope_sin[lane*16 +: 16];

    function signed [15:0] sat16;
        input signed [65:0] v;
        begin
            sat16 = (v > 66'sd32767) ? 16'sd32767 :
                    (v < -66'sd32768) ? -16'sd32768 : v[15:0];
        end
    endfunction
    function [LANES*16-1:0] lane_mask;
        input [2:0] valid;
        integer mi;
        begin
            lane_mask = {LANES*16{1'b0}};
            for (mi = 0; mi < LANES; mi = mi + 1)
                if (mi < valid) lane_mask[mi*16 +: 16] = 16'hFFFF;
        end
    endfunction
    function [LANES*2-1:0] strb_mask;
        input [2:0] valid;
        integer mi;
        begin
            strb_mask = {LANES*2{1'b0}};
            for (mi = 0; mi < LANES; mi = mi + 1)
                if (mi < valid) strb_mask[mi*2 +: 2] = 2'b11;
        end
    endfunction
    wire [LANES*16-1:0] valid_mask = lane_mask(lanes_valid);

    // ---- divider (restoring, 40/32) + isqrt state ----
    reg [39:0] div_dividend, div_quotient;
    reg [31:0] div_divisor;
    reg [32:0] div_rem;
    reg [5:0]  div_cnt;
    reg [2:0]  div_next;
    wire [32:0] div_shift = {div_rem[31:0], div_dividend[39]};
    wire div_ge = (div_shift >= {1'b0, div_divisor});
    reg [63:0] sqrt_in;
    reg [21:0] sqrt_res;
    reg [4:0]  sqrt_bit;
    wire [21:0] sqrt_trial = sqrt_res | (22'd1 << sqrt_bit);

    // ---- LUT ROMs (sync read) ----
    wire [16:0] exp_diff = $signed({vmax[15], vmax}) -
                           $signed({ser_a[15], ser_a});
    wire exp_zero = (exp_diff >= 17'd16384);
    wire [8:0] exp_idx = exp_diff[14:6];
    wire signed [15:0] sig_clamped =
        (ser_a < -16'sd16384) ? -16'sd16384 :
        (ser_a > 16'sd16383) ? 16'sd16383 : ser_a;
    wire [15:0] sig_u = sig_clamped + 16'd16384;
    wire [8:0] sig_idx = {1'b0, sig_u[14:7]};
    wire [16:0] exp_lut_data, sig_lut_data;
    piranha_vec_exp_lut u_exp_lut (
        .clk(clk), .addr((sub == 3'd0) ? exp_idx : exp_idx + 9'd1),
        .data(exp_lut_data));
    piranha_vec_sig_lut u_sig_lut (
        .clk(clk), .addr((sub == 3'd0) ? sig_idx : sig_idx + 9'd1),
        .data(sig_lut_data));
    // interpolation at sub=2: lut_t0=T[i], lut_data=T[i+1]
    wire signed [19:0] exp_d = $signed({3'b0, exp_lut_data}) -
                               $signed({3'b0, lut_t0});
    wire signed [19:0] sig_d = $signed({3'b0, sig_lut_data}) -
                               $signed({3'b0, lut_t0});
    wire signed [19:0] exp_interp =
        (exp_d * $signed({2'b0, exp_diff[5:0]}) + 20'sd32) >>> 6;
    wire signed [19:0] sig_interp =
        (sig_d * $signed({2'b0, sig_u[6:0]}) + 20'sd64) >>> 7;
    wire [16:0] exp_val_c = exp_zero ? 17'd0 :
                            lut_t0 + exp_interp[16:0];
    wire [16:0] sig_val_c = lut_t0 + sig_interp[16:0];
    wire use_exp_lut = (pass == P_EXP_SUM) || (pass == P_SM_APPLY);

    // ---- one shared multiplier, 3-cycle pipelined (see header) ----
    // mul_a/mul_b are the combinational operand select; the FSM
    // stalls while mul_phase runs 0 (capture operands) then 1
    // (capture product), and executes the original micro-step in
    // phase 2 consuming mul_prod_r. mul_needed marks exactly the
    // micro-steps that consume the product: isqrt trials, RoPE
    // sub-steps, sum-of-squares, both RMSNorm-apply multiplies,
    // and the final multiply of softmax-apply / SiLU / SwiGLU
    // (sub>=3; LUT sub-steps 0..2 and exp-sum do not multiply
    // through this unit, residual never does).
    reg signed [32:0] mul_a, mul_b;
    reg signed [32:0] mul_a_r, mul_b_r;
    reg signed [65:0] mul_prod_r;
    wire signed [65:0] mul_prod = mul_prod_r;
    reg [1:0] mul_phase;
    wire mul_needed = (state == S_ISQRT) || (state == S_ROPE_EX) ||
        (state == S_EX && ((pass == P_SUMSQ) ||
                           (pass == P_RMS_APPLY) ||
                           (((pass == P_SM_APPLY) ||
                             (pass == P_ELEM)) &&
                            (op_r != OP_RESIDUAL) && (sub >= 3'd3))));
    wire mul_stall = mul_needed && (mul_phase != 2'd2);
    always @* begin
        mul_a = {{17{ser_a[15]}}, ser_a};
        mul_b = {{17{ser_b[15]}}, ser_b};
        if (state == S_ISQRT) begin
            mul_a = {11'b0, sqrt_trial};
            mul_b = {11'b0, sqrt_trial};
        end else if (state == S_ROPE_EX) begin
            case (sub)
                3'd0: begin mul_a = {{17{rope_a[15]}}, rope_a};
                            mul_b = {{17{rope_c[15]}}, rope_c}; end
                3'd1: begin mul_a = {{17{rope_b[15]}}, rope_b};
                            mul_b = {{17{rope_s[15]}}, rope_s}; end
                3'd2: begin mul_a = {{17{rope_b[15]}}, rope_b};
                            mul_b = {{17{rope_c[15]}}, rope_c}; end
                default: begin mul_a = {{17{rope_a[15]}}, rope_a};
                               mul_b = {{17{rope_s[15]}}, rope_s}; end
            endcase
        end else if (pass == P_SUMSQ) begin
            mul_b = {{17{ser_a[15]}}, ser_a};
        end else if (pass == P_RMS_APPLY && sub == 3'd1) begin
            mul_a = {tmp_r[31], tmp_r[31:0]};
            mul_b = {1'b0, inv_q16};
        end else if (pass == P_SM_APPLY && sub == 3'd3) begin
            mul_a = {16'b0, val_r};
            mul_b = {1'b0, inv_q16};
        end else if (pass == P_ELEM && sub == 3'd3) begin
            mul_b = {16'b0, val_r};            // silu: x * sigmoid
        end else if (pass == P_ELEM && sub == 3'd4) begin
            mul_a = {{17{silu_r[15]}}, silu_r}; // swiglu: silu * up
        end
    end
    // element result at the final micro-step of a writing pass
    reg signed [15:0] result_val;
    always @* begin
        if (pass == P_RMS_APPLY)
            result_val = sat16((mul_prod + 66'sd33554432) >>> 26);
        else if (pass == P_SM_APPLY)
            result_val = sat16((mul_prod + 66'sd2097152) >>> 22);
        else if (op_r == OP_RESIDUAL)
            result_val = sat16(ser_a + ser_b);
        else if (op_r == OP_SILU)
            result_val = sat16((mul_prod + 66'sd32768) >>> 16);
        else
            result_val = sat16((mul_prod + 66'sd512) >>> 10);
    end
    reg [LANES*16-1:0] work_next;
    always @* begin
        work_next = work_word;
        work_next[lane*16 +: 16] = result_val;
    end
    wire [LANES*16-1:0] serial_word =
        (work_next & valid_mask) | (rd_a & ~valid_mask);
    wire [63:0] acc_next = acc64 +
        ((pass == P_SUMSQ && lane_valid) ? mul_prod[63:0] :
         (pass == P_EXP_SUM && lane_valid) ? {47'b0, val_r} : 64'b0);
    wire [31:0] cksum_rot = {out_checksum[26:0], out_checksum[31:27]};
    // checksum pipeline registers (see header): stage 1 word
    // capture, stage 2 low+high partial, stage 3 rotate+add into
    // out_checksum. Advanced at the top of the FSM always block;
    // fold_word (called later in the same block) overrides the
    // stage-1 valid clear, so a fold is accepted every cycle.
    reg [LANES*16-1:0] cksum_word_r;
    reg                cksum_word_valid;
    reg [31:0]         cksum_partial_r;
    reg                cksum_partial_valid;
    wire cksum_busy = cksum_word_valid | cksum_partial_valid;

    task fold_word;
        input [LANES*16-1:0] w;
        begin
            cksum_word_r <= w;
            cksum_word_valid <= 1'b1;
        end
    endtask
    task start_div;
        input [39:0] dividend;
        input [31:0] divisor;
        input [2:0]  next_sel;
        begin
            div_dividend <= dividend;
            div_divisor <= divisor;
            div_quotient <= 40'b0;
            div_rem <= 33'b0;
            div_cnt <= 6'd40;
            div_next <= next_sel;
            state <= S_DIV;
        end
    endtask
    task begin_pass;
        input [2:0] p;
        begin
            pass <= p; idx <= 16'b0; lane <= 2'b0; sub <= 3'b0;
            state <= S_RD;
        end
    endtask

    wire op_known = (op >= OP_RMSNORM) && (op <= OP_SILU);
    wire n_bad = (n == 16'b0) || (n > DEPTH[15:0]);
    wire rope_bad = ((n % (2*LANES)) != 0);
    wire kv_bad = (kv_head_dim == 16'b0) || (kv_heads == 16'b0) ||
                  (kv_max_ctx == 16'b0) ||
                  ({8'b0, kv_head} >= kv_heads) ||
                  (kv_position >= kv_max_ctx) || (n > kv_head_dim);
    wire [63:0] kv_addr_calc = kv_base +
        (((( {56'b0, kv_layer} * {48'b0, kv_heads}) +
           {56'b0, kv_head}) * {48'b0, kv_max_ctx}) +
         {48'b0, kv_position}) * {48'b0, kv_head_dim} * 64'd2;
    wire [WAW-1:0] half_words = (n_r >> 1) / LANES;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; pass <= P_ELEM; busy <= 1'b0; done <= 1'b0;
            err_sticky <= 1'b0; err_code <= 8'b0; last_op <= 4'b0;
            op_count <= 16'b0; out_checksum <= 32'b0;
            last_kv_addr <= 64'b0; kv_beat_count <= 16'b0;
            op_r <= 4'b0; n_r <= 16'b0; nwords_r <= 16'b0; idx <= 16'b0;
            lane <= 2'b0; sub <= 3'b0; acc64 <= 64'b0; vmax <= 16'sd0;
            inv_q16 <= 32'b0; kv_row_addr <= 64'b0;
            rd_addr_a <= {WAW{1'b0}}; rd_addr_b <= {WAW{1'b0}};
            rd_addr_c <= {WAW{1'b0}};
            fsm_wr_en <= 1'b0; fsm_wr_addr <= {WAW{1'b0}};
            fsm_wr_data <= {LANES*16{1'b0}};
            kv_wr_valid <= 1'b0; kv_wr_addr <= 64'b0;
            kv_wr_data <= {LANES*16{1'b0}}; kv_wr_strb <= {LANES*2{1'b0}};
            div_dividend <= 40'b0; div_divisor <= 32'b0;
            div_quotient <= 40'b0; div_rem <= 33'b0; div_cnt <= 6'b0;
            div_next <= 3'b0; sqrt_in <= 64'b0; sqrt_res <= 22'b0;
            sqrt_bit <= 5'b0; tmp_r <= 64'sd0; silu_r <= 16'sd0;
            rope_lo_val <= 16'sd0; val_r <= 17'b0; lut_t0 <= 17'b0;
            rope_lo <= {LANES*16{1'b0}}; rope_cos <= {LANES*16{1'b0}};
            rope_sin <= {LANES*16{1'b0}};
            work_word <= {LANES*16{1'b0}}; work_hi <= {LANES*16{1'b0}};
            cksum_word_r <= {LANES*16{1'b0}}; cksum_word_valid <= 1'b0;
            cksum_partial_r <= 32'b0; cksum_partial_valid <= 1'b0;
            mul_a_r <= 33'sd0; mul_b_r <= 33'sd0;
            mul_prod_r <= 66'sd0; mul_phase <= 2'd0;
        end else begin
            done <= 1'b0;
            fsm_wr_en <= 1'b0;
            // checksum pipeline advance (fold_word below may set
            // cksum_word_valid again this cycle: last write wins)
            cksum_partial_valid <= cksum_word_valid;
            if (cksum_word_valid)
                cksum_partial_r <= cksum_word_r[31:0] +
                                   cksum_word_r[63:32];
            if (cksum_partial_valid)
                out_checksum <= cksum_rot + cksum_partial_r;
            cksum_word_valid <= 1'b0;
            if (mul_stall) begin
                // multiplier pipeline phases 0/1: FSM state, sub
                // and lane are held (busy/kv outputs hold too),
                // so the selected operands stay stable; the
                // checksum pipeline above still drains.
                if (mul_phase == 2'd0) begin
                    mul_a_r <= mul_a; mul_b_r <= mul_b;
                    mul_phase <= 2'd1;
                end else begin
                    mul_prod_r <= mul_a_r * mul_b_r;
                    mul_phase <= 2'd2;
                end
            end else begin
            mul_phase <= 2'd0;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    kv_wr_valid <= 1'b0;
                    if (scr_rd_en) begin
                        rd_addr_a <= scr_addr;
                        rd_addr_b <= scr_addr;
                        rd_addr_c <= scr_addr;
                    end
                    if (start) begin
                        last_op <= op;
                        if (!op_known) begin
                            err_sticky <= 1'b1; err_code <= ERR_OP;
                            state <= S_ERR;
                        end else if (n_bad) begin
                            err_sticky <= 1'b1; err_code <= ERR_N;
                            state <= S_ERR;
                        end else if (op == OP_ROPE && rope_bad) begin
                            err_sticky <= 1'b1; err_code <= ERR_ROPE;
                            state <= S_ERR;
                        end else if (op == OP_KV && kv_bad) begin
                            err_sticky <= 1'b1; err_code <= ERR_KV;
                            state <= S_ERR;
                        end else begin
                            err_sticky <= 1'b0; err_code <= 8'b0;
                            busy <= 1'b1;
                            op_r <= op; n_r <= n;
                            nwords_r <= (n + LANES[15:0] - 16'd1) /
                                        LANES[15:0];
                            acc64 <= 64'b0;
                            vmax <= -16'sd32768;
                            if (op == OP_KV) begin
                                kv_row_addr <= kv_addr_calc;
                                last_kv_addr <= kv_addr_calc;
                                begin_pass(P_KV);
                            end else if (op == OP_RMSNORM)
                                begin_pass(P_SUMSQ);
                            else if (op == OP_SOFTMAX)
                                begin_pass(P_MAX);
                            else if (op == OP_ROPE)
                                begin_pass(P_ROPE);
                            else
                                begin_pass(P_ELEM);
                        end
                    end
                end
                S_ERR: begin done <= 1'b1; state <= S_IDLE; end
                S_RD: begin
                    rd_addr_a <= idx[WAW-1:0];
                    rd_addr_b <= idx[WAW-1:0];
                    rd_addr_c <= idx[WAW-1:0];
                    lane <= 2'b0; sub <= 3'b0;
                    work_word <= {LANES*16{1'b0}};
                    work_hi <= {LANES*16{1'b0}};
                    state <= S_RD_WAIT;
                end
                S_RD_WAIT: state <= (pass == P_ROPE) ? S_ROPE_LATCH : S_EX;
                S_ROPE_LATCH: begin
                    rope_lo <= rd_a; rope_cos <= rd_b; rope_sin <= rd_c;
                    rd_addr_a <= idx[WAW-1:0] + half_words;
                    lane <= 2'b0; sub <= 3'b0;
                    state <= S_ROPE_WAIT;
                end
                S_ROPE_WAIT: state <= S_ROPE_EX;
                S_ROPE_EX: begin
                    case (sub)
                        3'd0: begin tmp_r <= mul_prod; sub <= 3'd1; end
                        3'd1: begin
                            rope_lo_val <= sat16(
                                (tmp_r - mul_prod + 66'sd512) >>> 10);
                            sub <= 3'd2;
                        end
                        3'd2: begin tmp_r <= mul_prod; sub <= 3'd3; end
                        default: begin
                            work_word[lane*16 +: 16] <= rope_lo_val;
                            work_hi[lane*16 +: 16] <= sat16(
                                (tmp_r + mul_prod + 66'sd512) >>> 10);
                            sub <= 3'b0;
                            if (last_lane) begin
                                lane <= 2'b0; state <= S_ROPE_WR;
                            end else lane <= lane + 2'd1;
                        end
                    endcase
                end
                S_ROPE_WR: begin
                    if (sub == 3'b0) begin
                        fsm_wr_en <= 1'b1;
                        fsm_wr_addr <= idx[WAW-1:0];
                        fsm_wr_data <= work_word;
                        sub <= 3'd1;
                    end else begin
                        fsm_wr_en <= 1'b1;
                        fsm_wr_addr <= idx[WAW-1:0] + half_words;
                        fsm_wr_data <= work_hi;
                        fold_word(work_word ^ work_hi);
                        sub <= 3'b0;
                        if (idx + 16'd1 >= (nwords_r >> 1))
                            state <= S_DONE;
                        else begin idx <= idx + 16'd1; state <= S_RD; end
                    end
                end
                S_EX: begin
                    case (pass)
                        P_KV: begin
                            kv_wr_valid <= 1'b1;
                            kv_wr_addr <= kv_row_addr +
                                          {48'b0, idx} * (LANES*2);
                            kv_wr_data <= rd_a & valid_mask;
                            kv_wr_strb <= strb_mask(lanes_valid);
                            state <= S_KV_WAIT;
                        end
                        P_SUMSQ, P_MAX: begin
                            if (pass == P_SUMSQ) acc64 <= acc_next;
                            else if (lane_valid && ser_a > vmax)
                                vmax <= ser_a;
                            if (last_lane && last_word) begin
                                if (pass == P_SUMSQ)
                                    start_div(acc_next[39:0],
                                              {16'b0, n_r}, 3'd0);
                                else begin
                                    acc64 <= 64'b0;
                                    begin_pass(P_EXP_SUM);
                                end
                            end else if (last_lane) begin
                                idx <= idx + 16'd1; state <= S_RD;
                            end else lane <= lane + 2'd1;
                        end
                        P_RMS_APPLY: begin
                            if (sub == 3'b0) begin
                                tmp_r <= mul_prod; sub <= 3'd1;
                            end else begin
                                work_word <= work_next; sub <= 3'b0;
                                if (last_lane) begin
                                    fsm_wr_en <= 1'b1;
                                    fsm_wr_addr <= idx[WAW-1:0];
                                    fsm_wr_data <= serial_word;
                                    fold_word(serial_word);
                                    if (last_word) state <= S_DONE;
                                    else begin
                                        idx <= idx + 16'd1;
                                        state <= S_RD;
                                    end
                                end else lane <= lane + 2'd1;
                            end
                        end
                        default: begin
                            // P_EXP_SUM / P_SM_APPLY / P_ELEM:
                            // sub 0..2 LUT read+interp (not residual),
                            // then final multiply/write micro-step
                            if (op_r == OP_RESIDUAL) begin
                                work_word <= work_next;
                                if (last_lane) begin
                                    fsm_wr_en <= 1'b1;
                                    fsm_wr_addr <= idx[WAW-1:0];
                                    fsm_wr_data <= serial_word;
                                    fold_word(serial_word);
                                    if (last_word) state <= S_DONE;
                                    else begin
                                        idx <= idx + 16'd1;
                                        state <= S_RD;
                                    end
                                end else lane <= lane + 2'd1;
                            end else if (sub == 3'd0) begin
                                sub <= 3'd1;   // LUT addr idx presented
                            end else if (sub == 3'd1) begin
                                lut_t0 <= use_exp_lut ? exp_lut_data
                                                      : sig_lut_data;
                                sub <= 3'd2;   // addr idx+1 presented
                            end else if (sub == 3'd2) begin
                                val_r <= use_exp_lut ? exp_val_c
                                                     : sig_val_c;
                                sub <= 3'd3;
                            end else if (sub == 3'd3 &&
                                         op_r == OP_SWIGLU) begin
                                silu_r <= sat16(
                                    (mul_prod + 66'sd32768) >>> 16);
                                sub <= 3'd4;
                            end else begin
                                // final micro-step for this element
                                sub <= 3'b0;
                                if (pass == P_EXP_SUM)
                                    acc64 <= acc_next;
                                else
                                    work_word <= work_next;
                                if (last_lane && last_word) begin
                                    if (pass == P_EXP_SUM)
                                        start_div(40'h100000000,
                                                  acc_next[31:0], 3'd2);
                                    else begin
                                        fsm_wr_en <= 1'b1;
                                        fsm_wr_addr <= idx[WAW-1:0];
                                        fsm_wr_data <= serial_word;
                                        fold_word(serial_word);
                                        state <= S_DONE;
                                    end
                                end else if (last_lane) begin
                                    if (pass != P_EXP_SUM) begin
                                        fsm_wr_en <= 1'b1;
                                        fsm_wr_addr <= idx[WAW-1:0];
                                        fsm_wr_data <= serial_word;
                                        fold_word(serial_word);
                                    end
                                    idx <= idx + 16'd1; state <= S_RD;
                                end else lane <= lane + 2'd1;
                            end
                        end
                    endcase
                end
                S_KV_WAIT: begin
                    if (kv_wr_valid && kv_wr_ready) begin
                        kv_wr_valid <= 1'b0;
                        kv_beat_count <= kv_beat_count + 16'd1;
                        fold_word(kv_wr_data);
                        if (last_word) state <= S_DONE;
                        else begin idx <= idx + 16'd1; state <= S_RD; end
                    end
                end
                S_DIV: begin
                    if (div_cnt != 6'b0) begin
                        div_cnt <= div_cnt - 6'd1;
                        div_dividend <= {div_dividend[38:0], 1'b0};
                        div_rem <= div_ge ? (div_shift -
                                             {1'b0, div_divisor})
                                          : div_shift;
                        div_quotient <= {div_quotient[38:0], div_ge};
                    end else begin
                        case (div_next)
                            3'd0: begin
                                sqrt_in <= ({32'b0, div_quotient[31:0]} +
                                            64'd1) << 12;
                                sqrt_res <= 22'b0;
                                sqrt_bit <= 5'd21;
                                state <= S_ISQRT;
                            end
                            3'd1: begin
                                inv_q16 <= div_quotient[31:0];
                                begin_pass(P_RMS_APPLY);
                            end
                            default: begin
                                inv_q16 <= div_quotient[31:0];
                                begin_pass(P_SM_APPLY);
                            end
                        endcase
                    end
                end
                S_ISQRT: begin
                    if (mul_prod[63:0] <= sqrt_in)
                        sqrt_res <= sqrt_trial;
                    if (sqrt_bit == 5'b0) begin
                        start_div(40'h100000000,
                                  {10'b0, ((mul_prod[63:0] <= sqrt_in) ?
                                           sqrt_trial : sqrt_res)},
                                  3'd1);
                    end else sqrt_bit <= sqrt_bit - 5'd1;
                end
                S_DONE: begin
                    // hold busy/done until the checksum pipeline
                    // drains (+2 cycles vs the combinational
                    // fold), so done implies out_checksum final
                    if (!cksum_busy) begin
                        busy <= 1'b0; done <= 1'b1;
                        op_count <= op_count + 16'd1;
                        state <= S_IDLE;
                    end
                end
                default: state <= S_IDLE;
            endcase
            end
        end
    end
endmodule
