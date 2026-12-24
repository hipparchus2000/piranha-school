// Self-checking testbench: piranha_tile MAC pipeline.
// Covers the pipelined w_mem -> product -> partial-sum -> dot -> acc
// path: batch=1 back-to-back same-accumulator hazard, batch=2 tag
// interleaving, FP8-weight precision mode, k=0. Expected values are
// hand-computed from the fixed-point decode (weight x2, act x32):
//   FP4 1.0 = code 4'h2 (dec 2), FP8 1.0 = 8'h38 (dec 32),
//   FP8 2.0 = 8'h40 (dec 64) -> per-lane products 64 / 128,
//   16 lanes -> 1024 / 2048 per chunk.
//   FP8-weight 1.0 x act 1.0: 32*32=1024, 8 lanes -> 8192/chunk.
// Run: make sim-tile (iverilog). Simulation only, no hardware claim.
`timescale 1ns/1ps
module tb_tile_pipe;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         cfg_valid = 0;
    reg [15:0]  cfg_w_base = 0, cfg_a_base = 0, cfg_k_chunks = 0;
    reg [3:0]   cfg_batch = 1;
    reg         cfg_precision = 0;
    reg         start = 0;
    wire        busy, done;
    reg [2:0]   acc_sel = 0;
    wire signed [31:0] acc_out;
    reg         w_wr_en = 0;
    reg [15:0]  w_wr_addr = 0;
    reg [63:0]  w_wr_data = 0;
    reg         a_wr_en = 0;
    reg [15:0]  a_wr_addr = 0;
    reg         a_wr_half = 0;
    reg [63:0]  a_wr_data = 0;

    piranha_tile #(.LANES(16), .WDEPTH(512), .ADEPTH(128)) dut (
        .clk(clk), .rst(rst), .disable_tile(1'b0),
        .cfg_valid(cfg_valid), .cfg_w_base(cfg_w_base),
        .cfg_a_base(cfg_a_base), .cfg_k_chunks(cfg_k_chunks),
        .cfg_batch(cfg_batch), .cfg_precision(cfg_precision),
        .cfg_scale_shift(5'd0), .cfg_wait_event(1'b0), .event_in(1'b0),
        .start(start), .busy(busy), .done(done),
        .acc_sel(acc_sel), .acc_out(acc_out),
        .w_wr_en(w_wr_en), .w_wr_addr(w_wr_addr), .w_wr_data(w_wr_data),
        .a_wr_en(a_wr_en), .a_wr_addr(a_wr_addr),
        .a_wr_half(a_wr_half), .a_wr_data(a_wr_data)
    );

    integer errors = 0;
    integer cycles;
    task check32;
        input [8*40-1:0] name;
        input signed [31:0] got;
        input signed [31:0] exp;
        begin
            if (got !== exp) begin
                errors = errors + 1;
                $display("FAIL %0s: got %0d expected %0d", name, got, exp);
            end else $display("ok   %0s = %0d", name, got);
        end
    endtask

    task wr_w; input [15:0] addr; input [63:0] data;
        begin
            @(negedge clk); w_wr_en = 1; w_wr_addr = addr; w_wr_data = data;
            @(negedge clk); w_wr_en = 0;
        end
    endtask
    task wr_a; input [15:0] addr; input half; input [63:0] data;
        begin
            @(negedge clk); a_wr_en = 1; a_wr_addr = addr;
            a_wr_half = half; a_wr_data = data;
            @(negedge clk); a_wr_en = 0;
        end
    endtask

    // cfg + start, count cycles start-pulse -> done pulse
    task run;
        input [15:0] k; input [3:0] batch; input precision;
        begin
            @(negedge clk);
            cfg_k_chunks = k; cfg_batch = batch;
            cfg_precision = precision; cfg_valid = 1;
            @(negedge clk); cfg_valid = 0; start = 1;
            @(posedge clk); cycles = 0;
            @(negedge clk); start = 0;
            while (!done && cycles < 10000) begin
                @(posedge clk); #1; cycles = cycles + 1;
            end
            if (cycles >= 10000) begin
                errors = errors + 1; $display("FAIL run timeout");
            end
        end
    endtask

    integer c;
    initial begin
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 0;

        // weights: 4 chunks of FP4 1.0; activations b0: 1.0, b1: 2.0
        // a layout chunk-outer/batch-inner addressing: batch b chunk c
        // at a_base + b*k_chunks + c (k=4 below -> b1 at +4).
        for (c = 0; c < 4; c = c + 1) begin
            wr_w(c, {16{4'h2}});
            wr_a(c,     0, {8{8'h38}}); wr_a(c,     1, {8{8'h38}});
            wr_a(c + 4, 0, {8{8'h40}}); wr_a(c + 4, 1, {8{8'h40}});
        end

        // batch=1, k=4: same accumulator every cycle (pipeline hazard)
        run(16'd4, 4'd1, 1'b0);
        acc_sel = 0; #1;
        check32("batch1 k4 acc0", acc_out, 32'sd4096);
        $display("batch1 k4 cycles start->done = %0d", cycles);

        // batch=2, k=4: interleaved tags
        run(16'd4, 4'd2, 1'b0);
        acc_sel = 0; #1; check32("batch2 k4 acc0", acc_out, 32'sd4096);
        acc_sel = 1; #1; check32("batch2 k4 acc1", acc_out, 32'sd8192);
        $display("batch2 k4 cycles start->done = %0d", cycles);

        // FP8-weight mode: w word = 8 x FP8 1.0, k=2, batch=1
        wr_w(0, {8{8'h38}}); wr_w(1, {8{8'h38}});
        run(16'd2, 4'd1, 1'b1);
        acc_sel = 0; #1;
        check32("fp8w k2 acc0", acc_out, 32'sd16384);

        // k=0 completes and clears
        run(16'd0, 4'd1, 1'b0);
        acc_sel = 0; #1;
        check32("k0 acc0 cleared", acc_out, 32'sd0);

        if (errors == 0) $display("TB PASS (0 errors)");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
