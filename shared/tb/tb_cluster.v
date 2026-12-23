// Self-checking testbench: piranha cluster + F00 controller stub.
// Vectors/expected values from ../golden.py (tb/vectors.vh).
// Run: make sim   (iverilog)   -- simulation only, no hardware claim.
`timescale 1ns/1ps
module tb_cluster;
`include "vectors.vh"
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    // descriptor port mux: TB direct vs controller stub ring walk
    reg         use_stub = 0;
    reg         tb_desc_valid = 0;
    reg [255:0] tb_desc = 0;
    wire        stub_desc_valid;
    wire [255:0] stub_desc;
    wire        desc_valid = use_stub ? stub_desc_valid : tb_desc_valid;
    wire [255:0] desc      = use_stub ? stub_desc : tb_desc;
    wire        desc_ready, desc_done;
    wire [7:0]  desc_event;

    wire        mem_req_valid;
    wire [63:0] mem_req_addr;
    reg         mem_rsp_valid = 0;
    reg [63:0]  mem_rsp_data = 0;
    reg [63:0]  host_mem [0:4095];

    reg [3:0]   defect_mask = 4'b0;
    wire [3:0]  tile_busy;
    wire [15:0] barrier_epoch;
    wire        barrier_done;
    wire signed [31:0] reduce_result;
    reg [2:0]   acc_tile_sel = 0, acc_batch_sel = 0;
    wire signed [31:0] acc_out;

    reg         mesh_in_valid = 0;
    wire        mesh_in_ready;
    reg [31:0]  mesh_in_data = 0;
    wire        mesh_out_valid;
    reg         mesh_out_ready = 0;
    wire [31:0] mesh_out_data;
    wire        mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [7:0]  active_expert;

    piranha_cluster #(.NTILE(4), .LANES(16), .WDEPTH(512), .ADEPTH(128)) dut (
        .clk(clk), .rst(rst),
        .desc_valid(desc_valid), .desc_ready(desc_ready), .desc(desc),
        .desc_done(desc_done), .desc_event(desc_event),
        .mem_req_valid(mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask_in(defect_mask), .tile_busy(tile_busy),
        .barrier_epoch(barrier_epoch), .barrier_done(barrier_done),
        .reduce_result(reduce_result),
        .acc_tile_sel(acc_tile_sel), .acc_batch_sel(acc_batch_sel),
        .acc_out(acc_out),
        .mesh_in_valid(mesh_in_valid), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(mesh_in_data),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(mesh_out_ready),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert)
    );

    // controller stub + ring
    reg         stub_start = 0;
    wire        stub_busy, stub_irq;
    wire [3:0]  ring_addr;
    reg [255:0] ring_mem [0:15];
    f00_cluster_ctrl_stub stub (
        .clk(clk), .rst(rst), .start(stub_start), .ring_count(4'd2),
        .busy(stub_busy), .irq_done(stub_irq),
        .ring_addr(ring_addr), .ring_data(ring_mem[ring_addr]),
        .desc_valid(stub_desc_valid), .desc_ready(desc_ready),
        .desc(stub_desc), .desc_done(desc_done), .desc_event(desc_event)
    );

    // host memory model: 1-cycle read latency
    always @(posedge clk) begin
        mem_rsp_valid <= mem_req_valid;
        if (mem_req_valid)
            mem_rsp_data <= host_mem[mem_req_addr[14:3] % 4096];
    end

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
            end else begin
                $display("ok   %0s = %0d", name, got);
            end
        end
    endtask

    function [255:0] mkdesc;
        input [7:0] op; input [7:0] mask; input [15:0] len;
        input [31:0] dst; input [63:0] src; input [7:0] ev;
        input [7:0] expert; input [7:0] batch; input [7:0] flags;
        input [63:0] aux;
        begin
            mkdesc = {aux, flags, batch, expert, ev, 16'b0, 16'b0,
                      src, dst, len, mask, op};
        end
    endfunction

    task send_desc;
        input [255:0] d;
        integer timeout;
        begin
            @(negedge clk); tb_desc = d; tb_desc_valid = 1;
            timeout = 0;
            // sample ready mid-cycle (negedge, stable); the following
            // posedge accepts, then drop valid at the next negedge.
            while (!desc_ready && timeout < 1000) begin
                @(negedge clk); timeout = timeout + 1;
            end
            @(posedge clk);
            @(negedge clk); tb_desc_valid = 0;
            cycles = 0;
            while (!desc_done && cycles < 100000) begin
                @(posedge clk); #1; cycles = cycles + 1;
            end
            if (cycles >= 100000) begin
                errors = errors + 1;
                $display("FAIL descriptor timeout op=%0d", d[7:0]);
            end
        end
    endtask

    // vector pattern, mirrors golden.py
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

    integer r, c, i, b, h;
    reg [63:0] word;
    initial begin
        // preload host memory: weights at byte 0, activations at byte 4096
        for (r = 0; r < 4; r = r + 1)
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

        // DMA weights per tile (private BRAM, dst 0), broadcast activations
        for (r = 0; r < 4; r = r + 1)
            send_desc(mkdesc(8'd1, (8'd1 << r), 16'd4, 32'd0, r*32,
                             8'd1, 8'd0, 8'd1, 8'd0, 64'b0));
        send_desc(mkdesc(8'd2, 8'h0F, 16'd16, 32'd0, 64'd4096,
                         8'd2, 8'd0, 8'd2, 8'd1, 64'b0));
        $display("DMA load done, epoch=%0d", barrier_epoch);

        // RUN GEMV batch=2, weight-stationary flag
        send_desc(mkdesc(8'd3, 8'h0F, 16'd4, 32'd0, 64'd0,
                         8'd3, 8'd0, 8'd2, 8'd1, 64'b0));
        $display("RUN descriptor cycles (accept->done) = %0d, tile model = %0d",
                 cycles, EXP_RUN_CYCLES);
        if (cycles != EXP_CLUSTER_RUN_CYCLES) begin
            errors = errors + 1;
            $display("FAIL RUN cycle count out of modelled range");
        end

        acc_batch_sel = 0;
        acc_tile_sel = 0; #1; check32("acc tile0 batch0", acc_out, EXP_ACC_0_0);
        acc_tile_sel = 1; #1; check32("acc tile1 batch0", acc_out, EXP_ACC_1_0);
        acc_tile_sel = 2; #1; check32("acc tile2 batch0", acc_out, EXP_ACC_2_0);
        acc_tile_sel = 3; #1; check32("acc tile3 batch0", acc_out, EXP_ACC_3_0);
        acc_batch_sel = 1;
        acc_tile_sel = 0; #1; check32("acc tile0 batch1", acc_out, EXP_ACC_0_1);
        acc_tile_sel = 3; #1; check32("acc tile3 batch1", acc_out, EXP_ACC_3_1);

        // reduction sum/max, batch0 then batch1
        acc_batch_sel = 0;
        send_desc(mkdesc(8'd5, 8'h0F, 16'd0, 32'd0, 64'd0,
                         8'd4, 8'd0, 8'd1, 8'd0, 64'b0));
        check32("reduce sum batch0", reduce_result, EXP_RED_SUM_0);
        send_desc(mkdesc(8'd5, 8'h0F, 16'd0, 32'd0, 64'd0,
                         8'd4, 8'd0, 8'd1, 8'd16, 64'b0));
        check32("reduce max batch0", reduce_result, EXP_RED_MAX_0);
        acc_batch_sel = 1;
        send_desc(mkdesc(8'd5, 8'h0F, 16'd0, 32'd0, 64'd0,
                         8'd4, 8'd0, 8'd1, 8'd0, 64'b0));
        check32("reduce sum batch1", reduce_result, EXP_RED_SUM_1);
        acc_batch_sel = 0;

        // defect tolerance: disable tile 2, re-run, barrier must complete
        defect_mask = 4'b0100;
        send_desc(mkdesc(8'd3, 8'h0F, 16'd4, 32'd0, 64'd0,
                         8'd5, 8'd0, 8'd2, 8'd1, 64'b0));
        acc_tile_sel = 2; #1; check32("acc defect tile2", acc_out, 32'sd0);
        send_desc(mkdesc(8'd5, 8'h0F, 16'd0, 32'd0, 64'd0,
                         8'd6, 8'd0, 8'd1, 8'd0, 64'b0));
        check32("reduce sum defect", reduce_result, EXP_RED_SUM_DEFECT);
        defect_mask = 4'b0;

        // event wait: set event via CFG, RUN with wait_event flag
        send_desc(mkdesc(8'd6, 8'h0F, 16'd0, 32'd0, 64'd0,
                         8'd7, 8'd0, 8'd1, 8'd0, 64'd3)); // CFG set event
        send_desc(mkdesc(8'd3, 8'h0F, 16'd4, 32'd0, 64'd0,
                         8'd8, 8'd0, 8'd2, 8'd5, 64'b0)); // ws + wait_event
        acc_tile_sel = 0; #1; check32("acc after event-wait run", acc_out, EXP_ACC_0_0);

        // MoE placement: expert 1 -> tiles 0,1 only
        send_desc(mkdesc(8'd6, 8'h03, 16'd0, 32'd0, 64'd0,
                         8'd9, 8'd1, 8'd1, 8'd0, 64'd2)); // CFG place expert1
        send_desc(mkdesc(8'd3, 8'h0F, 16'd4, 32'd0, 64'd0,
                         8'd10, 8'd1, 8'd2, 8'd1, 64'b0));
        acc_tile_sel = 1; #1; check32("acc MoE expert tile1", acc_out, EXP_ACC_1_0);
        if (active_expert !== 8'd1) begin
            errors = errors + 1; $display("FAIL active_expert");
        end

        // KV base / prefill mode registers via CFG
        send_desc(mkdesc(8'd6, 8'h0F, 16'd0, 32'd0, 64'h0000_0001_0000_0000,
                         8'd11, 8'd0, 8'd1, 8'd2, 64'd1)); // CFG kv_base, prefill
        if (kv_base !== 64'h0000_0001_0000_0000 || !mode_prefill) begin
            errors = errors + 1; $display("FAIL kv_base/prefill mode");
        end else $display("ok   kv_base + prefill mode");

        // mesh neighbour pass-through
        @(negedge clk); mesh_in_data = 32'hDEAD_BEEF; mesh_in_valid = 1;
        @(posedge clk); #1;
        @(negedge clk); mesh_in_valid = 0; mesh_out_ready = 1;
        @(posedge clk); #1;
        if (mesh_out_data !== 32'hDEAD_BEEF) begin
            errors = errors + 1; $display("FAIL mesh data %h", mesh_out_data);
        end else $display("ok   mesh pass-through");
        @(negedge clk); mesh_out_ready = 0;

        // controller stub ring walk: BARRIER then REDUCE sum
        ring_mem[0] = mkdesc(8'd4, 8'h0F, 16'd0, 32'd0, 64'd0,
                             8'd20, 8'd0, 8'd1, 8'd0, 64'b0);
        ring_mem[1] = mkdesc(8'd5, 8'h0F, 16'd0, 32'd0, 64'd0,
                             8'd21, 8'd0, 8'd1, 8'd0, 64'b0);
        @(negedge clk); use_stub = 1; stub_start = 1;
        @(negedge clk); stub_start = 0;
        cycles = 0;
        while (!stub_irq && cycles < 10000) begin
            @(posedge clk); #1; cycles = cycles + 1;
        end
        if (cycles >= 10000) begin
            errors = errors + 1; $display("FAIL stub ring timeout");
        end else begin
            $display("ok   stub ring walk in %0d cycles, epoch=%0d",
                     cycles, barrier_epoch);
            check32("reduce via stub", reduce_result, EXP_RED_SUM_0);
        end
        use_stub = 0;

        if (errors == 0) $display("TB PASS (0 errors)");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
