// Self-checking testbench: f00_cluster_ctrl vs a fake cluster.
// Directed + boundary + seeded-randomised ring/program tests:
// validation, local micro-ops, timeouts (issue/wait/source),
// event mismatch, cluster error, abort, wide masks, counters.
// Simulation only, no hardware claim.
`timescale 1ns/1ps
module tb_controller;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         start_ring = 0, start_prog = 0, abort_req = 0;
    reg         clear_error = 0;
    reg  [15:0] ring_count = 0;
    reg  [31:0] timeout_cfg = 0;
    wire        busy, irq_done, irq_error;
    wire [15:0] ring_addr;
    reg  [255:0] ring_mem [0:63];
    reg         prog_valid = 0, prog_last = 0;
    wire        prog_ready, prog_done, prog_abort;
    reg  [255:0] prog_desc = 0;
    wire        desc_valid;
    wire [255:0] desc;
    wire [15:0] status, error_index, prog_index;
    wire [15:0] issued_count, completed_count;
    wire [7:0]  error_code, cluster_err, last_op, last_event;

    // ---- fake cluster ----
    reg         fake_rst = 0, never_ready = 0, never_done = 0;
    reg         wrong_event = 0, inject_err = 0, random_delays = 0;
    integer     ready_delay = 0, done_delay = 0;
    reg         fake_ready = 0, fake_done = 0, fake_err = 0;
    reg  [7:0]  fake_event = 0, fake_errcode = 0;
    reg  [1:0]  fstate = 0;
    integer     fcnt = 0, ready_delay_r = 0, done_delay_r = 0;
    reg  [255:0] cap_desc = 0;
    reg  [255:0] issued_mem [0:255];
    integer     issued_n = 0;
    reg         ext_done = 0;
    reg  [7:0]  ext_event = 0;
    reg  [31:0] seed = 32'hC0FFEE01;

    wire desc_done_in  = fake_done | ext_done;
    wire [7:0] desc_event_in = ext_done ? ext_event : fake_event;

    f00_cluster_ctrl #(.NTILE(16), .RING_DEPTH(64),
                       .TIMEOUT_CYCLES(100000)) dut (
        .clk(clk), .rst(rst),
        .start_ring(start_ring), .ring_count(ring_count),
        .start_prog(start_prog), .abort_req(abort_req),
        .clear_error(clear_error), .timeout_cfg(timeout_cfg),
        .busy(busy), .irq_done(irq_done), .irq_error(irq_error),
        .ring_addr(ring_addr), .ring_data(ring_mem[ring_addr[5:0]]),
        .prog_valid(prog_valid), .prog_ready(prog_ready),
        .prog_desc(prog_desc), .prog_last(prog_last),
        .prog_done(prog_done), .prog_abort(prog_abort),
        .desc_valid(desc_valid), .desc_ready(fake_ready), .desc(desc),
        .desc_done(desc_done_in), .desc_event(desc_event_in),
        .desc_error(fake_err), .desc_err_code(fake_errcode),
        .status(status), .error_code(error_code),
        .cluster_err(cluster_err), .error_index(error_index),
        .prog_index(prog_index), .issued_count(issued_count),
        .completed_count(completed_count),
        .last_op(last_op), .last_event(last_event)
    );

    always @(posedge clk) begin
        fake_done <= 1'b0;
        fake_err <= 1'b0;
        if (fake_rst) begin
            fstate <= 0; fake_ready <= 1'b0;
        end else begin
            case (fstate)
                0: begin
                    fake_ready <= 1'b0;
                    if (desc_valid) begin fcnt <= 0; fstate <= 1; end
                end
                1: begin
                    if (!desc_valid) fstate <= 0;
                    else if (!never_ready && fcnt >= ready_delay_r) begin
                        fake_ready <= 1'b1; fstate <= 2;
                    end else fcnt <= fcnt + 1;
                end
                2: begin  // accept edge: desc_valid && fake_ready
                    cap_desc <= desc;
                    issued_mem[issued_n] <= desc;
                    issued_n <= issued_n + 1;
                    fake_ready <= 1'b0;
                    fcnt <= 0;
                    if (random_delays) begin
                        ready_delay_r <= {$random(seed)} % 4;
                        done_delay_r  <= {$random(seed)} % 5;
                    end else begin
                        ready_delay_r <= ready_delay;
                        done_delay_r  <= done_delay;
                    end
                    fstate <= 3;
                end
                3: begin
                    if (!never_done && fcnt >= done_delay_r) begin
                        fake_done <= 1'b1;
                        fake_event <= wrong_event ?
                            (cap_desc[167:160] ^ 8'hFF) :
                            cap_desc[167:160];
                        if (inject_err) begin
                            fake_err <= 1'b1;
                            fake_errcode <= 8'd3;
                        end
                        fstate <= 0;
                    end else fcnt <= fcnt + 1;
                end
            endcase
        end
    end

    // irq / prog monitors
    reg seen_done = 0, seen_err = 0, seen_prog_abort = 0;
    integer prog_done_n = 0;
    always @(posedge clk) begin
        if (irq_done) seen_done <= 1'b1;
        if (irq_error) seen_err <= 1'b1;
        if (prog_abort) seen_prog_abort <= 1'b1;
        if (prog_done) prog_done_n <= prog_done_n + 1;
    end

    integer errors = 0;
    task check;
        input [8*48-1:0] name;
        input cond;
        begin
            if (!cond) begin
                errors = errors + 1;
                $display("FAIL %0s (err=%0d idx=%0d issued=%0d/%0d)",
                         name, error_code, error_index,
                         issued_count, issued_n);
            end else $display("ok   %0s", name);
        end
    endtask

    function [255:0] mkdesc;
        input [7:0] op; input [31:0] mask; input [15:0] len;
        input [7:0] ev; input [7:0] batch; input [63:0] aux;
        reg [7:0] flags;
        begin
            flags = (mask[31:8] != 24'b0) ? 8'h20 : 8'h00;
            mkdesc = {aux, flags, batch, 8'b0, ev, 8'b0, mask[31:8],
                      64'b0, 32'b0, len, mask[7:0], op};
        end
    endfunction

    task reset_fake;
        begin
            @(negedge clk);
            fake_rst = 1; issued_n = 0;
            never_ready = 0; never_done = 0; wrong_event = 0;
            inject_err = 0; random_delays = 0;
            ready_delay = 0; done_delay = 0;
            ready_delay_r = 0; done_delay_r = 0;
            timeout_cfg = 0; abort_req = 0;
            @(negedge clk); fake_rst = 0;
        end
    endtask

    task wait_irq;
        integer t;
        begin
            t = 0;
            while (!seen_done && !seen_err && t < 200000) begin
                @(posedge clk); #1; t = t + 1;
            end
            if (t >= 200000) begin
                errors = errors + 1;
                $display("FAIL wait_irq timeout state=%0d", status[7:4]);
            end
            repeat (2) @(posedge clk); #1;
        end
    endtask

    task run_ring;
        input [15:0] count;
        begin
            @(negedge clk);
            seen_done = 0; seen_err = 0; seen_prog_abort = 0;
            prog_done_n = 0;
            ring_count = count; start_ring = 1;
            @(negedge clk); start_ring = 0;
            wait_irq;
        end
    endtask

    integer i;
    reg [7:0] rop;
    reg [31:0] rmask;
    initial begin
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 0;

        // boundary: empty ring completes, nothing issued
        reset_fake; run_ring(16'd0);
        check("ring count 0 done, issued 0",
              seen_done && !seen_err && issued_n == 0 && !busy);

        // boundary: ring_count = depth+1 faults before issue
        reset_fake; run_ring(16'd65);
        check("ring count 65 ERR_RING",
              seen_err && error_code == 8'd10 && issued_n == 0);

        // basic ops incl. wide masks (NTILE=16) and batch boundaries
        reset_fake;
        ring_mem[0] = mkdesc(8'd1, 32'h0000FFFF, 16'd4, 8'd1, 8'd1, 64'b0);
        ring_mem[1] = mkdesc(8'd3, 32'h00008000, 16'd4, 8'd2, 8'd8, 64'b0);
        ring_mem[2] = mkdesc(8'd4, 32'h0000FFFF, 16'd0, 8'd3, 8'd1, 64'b0);
        ring_mem[3] = mkdesc(8'd5, 32'h0000FF00, 16'd0, 8'd4, 8'd1, 64'b0);
        ring_mem[4] = mkdesc(8'd7, 32'h00000001, 16'd0, 8'd5, 8'd1, 64'd1);
        ring_mem[5] = mkdesc(8'd6, 32'h0000FFFF, 16'd0, 8'd6, 8'd1, 64'd1);
        run_ring(16'd6);
        check("basic 6 ops wide mask done",
              seen_done && issued_n == 6 && issued_count == 6 &&
              completed_count == 6 && error_code == 0);
        check("basic issued order preserved",
              issued_mem[0] == ring_mem[0] &&
              issued_mem[5] == ring_mem[5] && last_op == 8'd6 &&
              last_event == 8'd6);

        // local micro-ops: NOP, SET_TIMEOUT, BARRIER, END, (skipped)
        reset_fake;
        ring_mem[0] = mkdesc(8'hF0, 32'b0, 16'b0, 8'd0, 8'd1, 64'b0);
        ring_mem[1] = mkdesc(8'hF2, 32'b0, 16'b0, 8'd0, 8'd1, 64'd500);
        ring_mem[2] = mkdesc(8'd4, 32'hFFFF, 16'b0, 8'd7, 8'd1, 64'b0);
        ring_mem[3] = mkdesc(8'hF1, 32'b0, 16'b0, 8'd0, 8'd1, 64'b0);
        ring_mem[4] = mkdesc(8'd4, 32'hFFFF, 16'b0, 8'd8, 8'd1, 64'b0);
        run_ring(16'd5);
        check("local NOP/SET_TIMEOUT/END",
              seen_done && issued_n == 1 && completed_count == 1);

        // WAIT_EVENT satisfied by external completion
        reset_fake;
        ring_mem[0] = mkdesc(8'hF3, 32'b0, 16'b0, 8'd42, 8'd1, 64'b0);
        ring_mem[1] = mkdesc(8'd4, 32'hFFFF, 16'b0, 8'd43, 8'd1, 64'b0);
        fork
            run_ring(16'd2);
            begin
                repeat (12) @(posedge clk);
                @(negedge clk); ext_event = 8'd42; ext_done = 1;
                @(negedge clk); ext_done = 0;
            end
        join
        check("WAIT_EVENT external", seen_done && issued_n == 1);

        // WAIT_EVENT timeout via SET_TIMEOUT
        reset_fake;
        ring_mem[0] = mkdesc(8'hF2, 32'b0, 16'b0, 8'd0, 8'd1, 64'd20);
        ring_mem[1] = mkdesc(8'hF3, 32'b0, 16'b0, 8'd42, 8'd1, 64'b0);
        run_ring(16'd2);
        check("WAIT_EVENT timeout ERR_TO_WAIT idx1",
              seen_err && error_code == 8'd6 && error_index == 1);

        // validation faults: nothing issued, index latched
        reset_fake;
        ring_mem[0] = mkdesc(8'h40, 32'hFFFF, 16'b0, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        check("unknown op ERR_OP", seen_err && error_code == 8'd1 &&
              issued_n == 0);
        reset_fake;
        ring_mem[0] = mkdesc(8'd3, 32'b0, 16'd4, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        check("RUN mask 0 ERR_MASK", seen_err && error_code == 8'd2 &&
              issued_n == 0);
        reset_fake;
        ring_mem[0] = mkdesc(8'd3, 32'h00010000, 16'd4, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        check("mask bit16 >= NTILE ERR_MASK",
              seen_err && error_code == 8'd2 && issued_n == 0);
        reset_fake;
        ring_mem[0] = mkdesc(8'd3, 32'h00000100, 16'd4, 8'd1, 8'd1, 64'b0)
                      | (256'd1 << 152);
        run_ring(16'd1);
        check("wide reserved bits ERR_WIDE",
              seen_err && error_code == 8'd4 && issued_n == 0);
        reset_fake;
        ring_mem[0] = mkdesc(8'd3, 32'hFFFF, 16'd4, 8'd1, 8'd0, 64'b0);
        run_ring(16'd1);
        check("RUN batch 0 ERR_BATCH",
              seen_err && error_code == 8'd3 && issued_n == 0);
        reset_fake;
        ring_mem[0] = mkdesc(8'd3, 32'hFFFF, 16'd4, 8'd1, 8'd9, 64'b0);
        run_ring(16'd1);
        check("RUN batch 9 ERR_BATCH",
              seen_err && error_code == 8'd3 && issued_n == 0);

        // timeout in issue phase (cluster never ready)
        reset_fake; never_ready = 1; timeout_cfg = 32'd20;
        ring_mem[0] = mkdesc(8'd4, 32'hFFFF, 16'b0, 8'd1, 8'd1, 64'b0);
        run_ring(16'd1);
        check("timeout issue ERR_TO_ISSUE, valid dropped",
              seen_err && error_code == 8'd5 && issued_n == 0 &&
              !desc_valid && !busy);

        // timeout in wait phase (accepted, never completes)
        reset_fake; never_done = 1; timeout_cfg = 32'd20;
        run_ring(16'd1);
        check("timeout wait ERR_TO_WAIT issued1 completed0",
              seen_err && error_code == 8'd6 && issued_n == 1 &&
              completed_count == 0);

        // event mismatch and cluster error
        reset_fake; wrong_event = 1;
        run_ring(16'd1);
        check("event mismatch ERR_EVENT",
              seen_err && error_code == 8'd7);
        reset_fake; inject_err = 1;
        run_ring(16'd1);
        check("cluster error ERR_CLUSTER code3",
              seen_err && error_code == 8'd8 && cluster_err == 8'd3);

        // abort during wait
        reset_fake; never_done = 1;
        ring_mem[0] = mkdesc(8'd3, 32'hFFFF, 16'd4, 8'd1, 8'd1, 64'b0);
        fork
            run_ring(16'd1);
            begin
                repeat (15) @(posedge clk);
                @(negedge clk); abort_req = 1;
                @(negedge clk); abort_req = 0;
            end
        join
        check("abort ERR_ABORT", seen_err && error_code == 8'd9);

        // clear_error clears sticky status in idle
        @(negedge clk); clear_error = 1;
        @(negedge clk); clear_error = 0;
        repeat (2) @(posedge clk); #1;
        check("clear_error", error_code == 0 && status[2] == 1'b0);

        // program stream: 3 descriptors, last on third
        reset_fake;
        @(negedge clk);
        seen_done = 0; seen_err = 0; prog_done_n = 0;
        start_prog = 1;
        @(negedge clk); start_prog = 0;
        for (i = 0; i < 3; i = i + 1) begin
            @(negedge clk);
            prog_desc = mkdesc(8'd4, 32'hFFFF, 16'b0, 8'd10 + i[7:0],
                               8'd1, 64'b0);
            prog_last = (i == 2);
            prog_valid = 1;
            while (!prog_ready) @(negedge clk);
            @(posedge clk);
            @(negedge clk); prog_valid = 0; prog_last = 0;
        end
        wait_irq;
        check("prog stream 3 done, prog_done x3",
              seen_done && issued_n == 3 && prog_done_n == 3);

        // program stream invalid op -> error + prog_abort
        reset_fake;
        @(negedge clk);
        seen_done = 0; seen_err = 0; seen_prog_abort = 0;
        start_prog = 1;
        @(negedge clk); start_prog = 0;
        @(negedge clk);
        prog_desc = mkdesc(8'h40, 32'hFFFF, 16'b0, 8'd1, 8'd1, 64'b0);
        prog_last = 1; prog_valid = 1;
        while (!prog_ready) @(negedge clk);
        @(posedge clk);
        @(negedge clk); prog_valid = 0; prog_last = 0;
        wait_irq;
        check("prog invalid ERR_OP + prog_abort",
              seen_err && error_code == 8'd1 && seen_prog_abort &&
              issued_n == 0);

        // seeded-random ring: 64 valid descriptors, random delays,
        // scoreboard = issued order identical to ring order
        reset_fake; random_delays = 1;
        for (i = 0; i < 64; i = i + 1) begin
            rop = 8'd1 + ({$random(seed)} % 7);
            rmask = {$random(seed)} & 32'hFFFF;
            if (rmask == 0) rmask = 32'h1;
            ring_mem[i] = mkdesc(rop, rmask, 16'd4, i[7:0],
                                 8'd1 + ({$random(seed)} % 8), 64'b0);
        end
        run_ring(16'd64);
        begin : rand_check
            integer j, bad;
            bad = 0;
            for (j = 0; j < 64; j = j + 1)
                if (issued_mem[j] !== ring_mem[j]) bad = bad + 1;
            check("random 64 ring scoreboard",
                  seen_done && issued_n == 64 && bad == 0 &&
                  completed_count == 64);
        end

        // random ring with invalid injected at index 5
        reset_fake;
        for (i = 0; i < 8; i = i + 1)
            ring_mem[i] = mkdesc(8'd4, 32'hFFFF, 16'b0, i[7:0],
                                 8'd1, 64'b0);
        ring_mem[5] = mkdesc(8'd3, 32'b0, 16'd4, 8'd5, 8'd1, 64'b0);
        run_ring(16'd8);
        check("invalid at idx5 stops program",
              seen_err && error_index == 5 && issued_n == 5 &&
              completed_count == 5);

        if (errors == 0) $display("TB PASS (0 errors)");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
