// Self-checking testbench: 32-bit tile-mask widening.
// NTILE=16 cluster driven by f00_cluster_ctrl ring (legacy masks for
// tiles 0..7, wide encoding for tiles 8..15, broadcast/RUN/REDUCE
// with high masks, MoE expert placement with a wide mask, defect on
// a high tile) + NTILE=32 cluster direct (mask bits 31 and 0).
// Vectors from ../golden.py --emit-wide-vh (K=64 pattern rows).
// Simulation only, no hardware claim.
`timescale 1ns/1ps
module tb_wide_mask;
`include "wide_vectors.vh"
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0;

    function [3:0] wcode;
        input integer row; input integer k;
        begin wcode = (row*31 + k*7 + (k/8)*3 + 5) % 16; end
    endfunction
    function [7:0] acode;
        input integer batch; input integer k;
        begin
            case ((k + batch*3) % 8)
                0: acode = 8'h38; 1: acode = 8'h3C;
                2: acode = 8'h30; 3: acode = 8'hB8;
                4: acode = 8'h00; 5: acode = 8'h44;
                6: acode = 8'h34; default: acode = 8'hBC;
            endcase
        end
    endfunction
    function [255:0] mkdesc;
        input [7:0] op; input [31:0] mask; input [15:0] len;
        input [63:0] src; input [7:0] ev; input [7:0] expert;
        input [7:0] batch; input [7:0] flags; input [63:0] aux;
        reg [7:0] fl;
        begin
            fl = flags | ((mask[31:8] != 24'b0) ? 8'h20 : 8'h00);
            mkdesc = {aux, fl, batch, expert, ev, 8'b0, mask[31:8],
                      src, 32'b0, len, mask[7:0], op};
        end
    endfunction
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

    // ---------- NTILE=16 cluster + controller ----------
    wire        c_desc_valid, c_desc_ready, c_desc_done, c_desc_error;
    wire [255:0] c_desc;
    wire [7:0]  c_desc_event, c_desc_err_code;
    wire        c_mem_req_valid;
    wire [63:0] c_mem_req_addr;
    reg         c_mem_rsp_valid = 0;
    reg  [63:0] c_mem_rsp_data = 0;
    reg  [63:0] host_mem [0:4095];
    reg  [15:0] defect16 = 16'b0;
    wire [15:0] tile_busy16;
    wire [15:0] epoch16;
    wire signed [31:0] reduce16, acc16;
    reg  [4:0]  acc_tile16 = 0;
    reg  [2:0]  acc_batch16 = 0;

    piranha_cluster #(.NTILE(16), .LANES(16), .WDEPTH(128),
                      .ADEPTH(64)) cl16 (
        .clk(clk), .rst(rst),
        .desc_valid(c_desc_valid), .desc_ready(c_desc_ready),
        .desc(c_desc), .desc_done(c_desc_done),
        .desc_event(c_desc_event), .desc_error(c_desc_error),
        .desc_err_code(c_desc_err_code),
        .mem_req_valid(c_mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(c_mem_req_addr),
        .mem_rsp_valid(c_mem_rsp_valid), .mem_rsp_data(c_mem_rsp_data),
        .defect_mask_in(defect16), .tile_busy(tile_busy16),
        .barrier_epoch(epoch16), .barrier_done(),
        .reduce_result(reduce16),
        .acc_tile_sel(acc_tile16), .acc_batch_sel(acc_batch16),
        .acc_out(acc16),
        .mesh_in_valid(1'b0), .mesh_in_ready(), .mesh_in_data(32'b0),
        .mesh_out_valid(), .mesh_out_ready(1'b1), .mesh_out_data(),
        .vec_stage(), .vec_count(), .vec_checksum(),
        .mode_prefill(), .mode_weight_stationary(), .kv_base(),
        .active_expert()
    );
    always @(posedge clk) begin
        c_mem_rsp_valid <= c_mem_req_valid;
        if (c_mem_req_valid)
            c_mem_rsp_data <= host_mem[c_mem_req_addr[14:3] % 4096];
    end

    reg         ctrl_start = 0;
    reg  [15:0] ring_count = 0;
    wire        ctrl_busy, ctrl_irq, ctrl_irq_err;
    wire [15:0] ring_addr, ctrl_issued, ctrl_completed;
    reg  [255:0] ring_mem [0:31];
    wire [7:0]  ctrl_error;
    f00_cluster_ctrl #(.NTILE(16), .RING_DEPTH(32)) ctrl (
        .clk(clk), .rst(rst),
        .start_ring(ctrl_start), .ring_count(ring_count),
        .start_prog(1'b0), .abort_req(1'b0), .clear_error(1'b0),
        .timeout_cfg(32'b0),
        .busy(ctrl_busy), .irq_done(ctrl_irq),
        .irq_error(ctrl_irq_err),
        .ring_addr(ring_addr), .ring_data(ring_mem[ring_addr[4:0]]),
        .prog_valid(1'b0), .prog_ready(), .prog_desc(256'b0),
        .prog_last(1'b0), .prog_done(), .prog_abort(),
        .desc_valid(c_desc_valid), .desc_ready(c_desc_ready),
        .desc(c_desc), .desc_done(c_desc_done),
        .desc_event(c_desc_event), .desc_error(c_desc_error),
        .desc_err_code(c_desc_err_code),
        .status(), .error_code(ctrl_error), .cluster_err(),
        .error_index(), .prog_index(),
        .issued_count(ctrl_issued), .completed_count(ctrl_completed),
        .last_op(), .last_event()
    );
    reg seen_done = 0, seen_err = 0;
    reg signed [31:0] reduce_hi = 0;
    always @(posedge clk) begin
        if (ctrl_irq) seen_done <= 1'b1;
        if (ctrl_irq_err) seen_err <= 1'b1;
        if (c_desc_done && c_desc_event == 8'd4)
            reduce_hi <= reduce16;
    end
    task run_ring;
        input [15:0] count;
        integer t;
        begin
            @(negedge clk);
            seen_done = 0; seen_err = 0;
            ring_count = count; ctrl_start = 1;
            @(negedge clk); ctrl_start = 0;
            t = 0;
            while (!seen_done && !seen_err && t < 100000) begin
                @(posedge clk); #1; t = t + 1;
            end
            if (!seen_done) begin
                errors = errors + 1;
                $display("FAIL ring count=%0d err=%0d", count, ctrl_error);
            end
            repeat (2) @(posedge clk); #1;
        end
    endtask

    // ---------- NTILE=32 cluster, direct descriptors ----------
    reg         d_desc_valid = 0;
    reg  [255:0] d_desc = 0;
    wire        d_desc_ready, d_desc_done;
    wire [7:0]  d_desc_event;
    wire        d_mem_req_valid;
    wire [63:0] d_mem_req_addr;
    reg         d_mem_rsp_valid = 0;
    reg  [63:0] d_mem_rsp_data = 0;
    wire signed [31:0] reduce32, acc32;
    reg  [4:0]  acc_tile32 = 0;
    piranha_cluster #(.NTILE(32), .LANES(16), .WDEPTH(128),
                      .ADEPTH(64)) cl32 (
        .clk(clk), .rst(rst),
        .desc_valid(d_desc_valid), .desc_ready(d_desc_ready),
        .desc(d_desc), .desc_done(d_desc_done),
        .desc_event(d_desc_event), .desc_error(),
        .desc_err_code(),
        .mem_req_valid(d_mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(d_mem_req_addr),
        .mem_rsp_valid(d_mem_rsp_valid), .mem_rsp_data(d_mem_rsp_data),
        .defect_mask_in(32'b0), .tile_busy(),
        .barrier_epoch(), .barrier_done(),
        .reduce_result(reduce32),
        .acc_tile_sel(acc_tile32), .acc_batch_sel(3'b0),
        .acc_out(acc32),
        .mesh_in_valid(1'b0), .mesh_in_ready(), .mesh_in_data(32'b0),
        .mesh_out_valid(), .mesh_out_ready(1'b1), .mesh_out_data(),
        .vec_stage(), .vec_count(), .vec_checksum(),
        .mode_prefill(), .mode_weight_stationary(), .kv_base(),
        .active_expert()
    );
    always @(posedge clk) begin
        d_mem_rsp_valid <= d_mem_req_valid;
        if (d_mem_req_valid)
            d_mem_rsp_data <= host_mem[d_mem_req_addr[14:3] % 4096];
    end
    task send32;
        input [255:0] d;
        integer t;
        begin
            @(negedge clk); d_desc = d; d_desc_valid = 1;
            t = 0;
            while (!d_desc_ready && t < 1000) begin
                @(negedge clk); t = t + 1;
            end
            @(posedge clk);
            @(negedge clk); d_desc_valid = 0;
            t = 0;
            while (!d_desc_done && t < 100000) begin
                @(posedge clk); #1; t = t + 1;
            end
            if (t >= 100000) begin
                errors = errors + 1;
                $display("FAIL NTILE32 desc timeout op=%0d", d[7:0]);
            end
        end
    endtask

    integer r, c, i, b, h, n;
    reg [63:0] word;
    initial begin
        for (r = 0; r < 32; r = r + 1)
            for (c = 0; c < 4; c = c + 1) begin
                word = 0;
                for (i = 0; i < 16; i = i + 1)
                    word[i*4 +: 4] = wcode(r, c*16 + i);
                host_mem[r*4 + c] = word;
            end
        for (b = 0; b < 2; b = b + 1)
            for (c = 0; c < 4; c = c + 1)
                for (h = 0; h < 2; h = h + 1) begin
                    word = 0;
                    for (i = 0; i < 8; i = i + 1)
                        word[i*8 +: 8] = acode(b, c*16 + h*8 + i);
                    host_mem[512 + (b*4 + c)*2 + h] = word;
                end
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 0;

        // ring: per-tile DMA_W 0..15, broadcast DMA_A, RUN all,
        // REDUCE hi, REDUCE lo, BARRIER  (21 descriptors)
        n = 0;
        for (r = 0; r < 16; r = r + 1) begin
            ring_mem[n] = mkdesc(8'd1, (32'd1 << r), 16'd4, r*32,
                                 8'd1, 8'd0, 8'd1, 8'd0, 64'b0);
            n = n + 1;
        end
        ring_mem[n] = mkdesc(8'd2, 32'hFFFF, 16'd16, 64'd4096,
                             8'd2, 8'd0, 8'd2, 8'd0, 64'b0); n = n + 1;
        ring_mem[n] = mkdesc(8'd3, 32'hFFFF, 16'd4, 64'd0,
                             8'd3, 8'd0, 8'd2, 8'd1, 64'b0); n = n + 1;
        ring_mem[n] = mkdesc(8'd5, 32'hFF00, 16'd0, 64'd0,
                             8'd4, 8'd0, 8'd1, 8'd0, 64'b0); n = n + 1;
        ring_mem[n] = mkdesc(8'd5, 32'h00FF, 16'd0, 64'd0,
                             8'd5, 8'd0, 8'd1, 8'd0, 64'b0); n = n + 1;
        ring_mem[n] = mkdesc(8'd4, 32'hFFFF, 16'd0, 64'd0,
                             8'd6, 8'd0, 8'd1, 8'd0, 64'b0); n = n + 1;
        run_ring(n[15:0]);
        acc_batch16 = 0;
        acc_tile16 = 0;  #1; check32("acc16 tile0 b0", acc16, EXP_WIDE_ACC_0_0);
        acc_tile16 = 7;  #1; check32("acc16 tile7 b0", acc16, EXP_WIDE_ACC_7_0);
        acc_tile16 = 8;  #1; check32("acc16 tile8 b0", acc16, EXP_WIDE_ACC_8_0);
        acc_tile16 = 15; #1; check32("acc16 tile15 b0", acc16, EXP_WIDE_ACC_15_0);
        acc_batch16 = 1;
        acc_tile16 = 15; #1; check32("acc16 tile15 b1", acc16, EXP_WIDE_ACC_15_1);
        acc_batch16 = 0;
        check32("reduce hi16 (FF00)", reduce_hi, EXP_WIDE_RED_HI16);
        check32("reduce lo8 (00FF)", reduce16, EXP_WIDE_RED_LO8);
        if (ctrl_issued !== 16'd21 || ctrl_completed !== 16'd21) begin
            errors = errors + 1;
            $display("FAIL ctrl counters %0d/%0d",
                     ctrl_issued, ctrl_completed);
        end else $display("ok   ctrl 21/21 descriptors");

        // RUN high tiles only, batch1 activations (a_base=4):
        // tile15 recomputes, tile0 retains batch0 accumulator
        ring_mem[0] = mkdesc(8'd3, 32'hFF00, 16'd4, 64'd4,
                             8'd7, 8'd0, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        acc_tile16 = 15; #1; check32("acc16 tile15 hi-run", acc16, EXP_WIDE_ACC_15_1);
        acc_tile16 = 0;  #1; check32("acc16 tile0 retained", acc16, EXP_WIDE_ACC_0_0);

        // MoE expert placement with wide mask: expert1 -> FF00.
        // First make low tiles distinctive (batch1), then expert RUN
        // over FFFF with batch0 acts must touch high tiles only.
        ring_mem[0] = mkdesc(8'd3, 32'h00FF, 16'd4, 64'd4,
                             8'd8, 8'd0, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        ring_mem[0] = mkdesc(8'd6, 32'hFF00, 16'd0, 64'd0,
                             8'd9, 8'd1, 8'd1, 8'd0, 64'd2);
        ring_mem[1] = mkdesc(8'd3, 32'hFFFF, 16'd4, 64'd0,
                             8'd10, 8'd1, 8'd1, 8'd1, 64'b0);
        run_ring(16'd2);
        acc_tile16 = 15; #1; check32("acc16 tile15 expert", acc16, EXP_WIDE_ACC_15_0);
        acc_tile16 = 0;  #1; check32("acc16 tile0 expert-excluded", acc16, EXP_WIDE_ACC_0_1);

        // defect on high tile15: RUN all, acc15 clears, reduce
        // excludes it
        defect16 = 16'h8000;
        ring_mem[0] = mkdesc(8'd3, 32'hFFFF, 16'd4, 64'd0,
                             8'd11, 8'd0, 8'd1, 8'd1, 64'b0);
        ring_mem[1] = mkdesc(8'd5, 32'hFFFF, 16'd0, 64'd0,
                             8'd12, 8'd0, 8'd1, 8'd0, 64'b0);
        run_ring(16'd2);
        acc_tile16 = 15; #1; check32("acc16 defect tile15", acc16, 32'sd0);
        check32("reduce defect15", reduce16, EXP_WIDE_RED_DEFECT15);
        defect16 = 16'b0;

        // NTILE=32: mask bits 31 and 0 only
        send32(mkdesc(8'd1, 32'h80000000, 16'd4, 64'd992,
                      8'd1, 8'd0, 8'd1, 8'd0, 64'b0));
        send32(mkdesc(8'd1, 32'h00000001, 16'd4, 64'd0,
                      8'd1, 8'd0, 8'd1, 8'd0, 64'b0));
        send32(mkdesc(8'd2, 32'h80000001, 16'd8, 64'd4096,
                      8'd2, 8'd0, 8'd1, 8'd0, 64'b0));
        send32(mkdesc(8'd3, 32'h80000001, 16'd4, 64'd0,
                      8'd3, 8'd0, 8'd1, 8'd1, 64'b0));
        acc_tile32 = 31; #1; check32("acc32 tile31", acc32, EXP_WIDE_ACC_31_0);
        acc_tile32 = 0;  #1; check32("acc32 tile0", acc32, EXP_WIDE_ACC_0_0);
        send32(mkdesc(8'd5, 32'h80000000, 16'd0, 64'd0,
                      8'd4, 8'd0, 8'd1, 8'd0, 64'b0));
        check32("reduce32 bit31 only", reduce32, EXP_WIDE_ACC_31_0);
        send32(mkdesc(8'd5, 32'h00000001, 16'd0, 64'd0,
                      8'd5, 8'd0, 8'd1, 8'd0, 64'b0));
        check32("reduce32 bit0 only", reduce32, EXP_WIDE_ACC_0_0);

        if (errors == 0) $display("TB PASS (0 errors)");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
