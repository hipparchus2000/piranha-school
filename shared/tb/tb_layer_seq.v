// Self-checking testbench: end-to-end layer slice.
// piranha_layer_seq -> f00_cluster_ctrl (prog stream) ->
// piranha_cluster NTILE=4: RMSNorm -> QKV -> RoPE -> KV -> attention
// -> O -> residual -> RMSNorm -> gate/up -> SwiGLU -> down ->
// residual -> REDUCE -> BARRIER. MAC accumulators per projection,
// VEC stage order/checksum, descriptor count and final reduction
// checked against ../golden.py --emit-layer-vh. Plus standalone
// sequence capture at NTILE=16 (wide mask, sparse mask) and the
// mask=0 fault path. Simulation only, no hardware claim; VEC stages
// sequence vector ops, they do not execute vector math (see
// piranha_layer_seq.v header).
`timescale 1ns/1ps
module tb_layer_seq;
`include "layer_vectors.vh"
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

    // ---------- integrated NTILE=4 ----------
    reg  [63:0] host_mem [0:4095];
    wire        mem_req_valid;
    wire [63:0] mem_req_addr;
    reg         mem_rsp_valid = 0;
    reg  [63:0] mem_rsp_data = 0;
    always @(posedge clk) begin
        mem_rsp_valid <= mem_req_valid;
        if (mem_req_valid)
            mem_rsp_data <= host_mem[mem_req_addr[14:3] % 4096];
    end

    reg         layer_start = 0, ctrl_start_prog = 0;
    reg  [31:0] cfg_mask = 32'hF;
    wire        layer_busy, layer_done, layer_err;
    wire [15:0] layer_steps;
    wire [7:0]  layer_stage;
    wire        prog_valid, prog_ready, prog_last;
    wire [255:0] prog_desc;
    wire        prog_done, prog_abort;
    piranha_layer_seq #(.NTILE(4), .LANES(16)) layer (
        .clk(clk), .rst(rst), .start(layer_start),
        .cfg_mask(cfg_mask), .cfg_k_chunks(16'd4), .cfg_batch(8'd1),
        .cfg_position(16'd3), .cfg_w_src(64'd0),
        .cfg_act_src(64'd8192), .cfg_kv_base(64'h1_0000_0000),
        .cfg_expert(8'd0),
        .busy(layer_busy), .done(layer_done), .err_sticky(layer_err),
        .step_count(layer_steps), .stage_id(layer_stage),
        .desc_valid(prog_valid), .desc_ready(prog_ready),
        .desc(prog_desc), .desc_last(prog_last),
        .prog_done(prog_done), .prog_abort(prog_abort)
    );

    wire        desc_valid, desc_ready, desc_done, desc_error;
    wire [255:0] desc;
    wire [7:0]  desc_event, desc_err_code;
    wire        ctrl_busy, ctrl_irq, ctrl_irq_err;
    wire [15:0] ctrl_issued, ctrl_completed, epoch;
    wire [7:0]  ctrl_error, vec_stage;
    wire [15:0] vec_count;
    wire [31:0] vec_checksum;
    wire signed [31:0] reduce_result, acc_out;
    wire [63:0] kv_base;
    reg  [4:0]  acc_tile = 0;
    f00_cluster_ctrl #(.NTILE(4), .RING_DEPTH(16)) ctrl (
        .clk(clk), .rst(rst),
        .start_ring(1'b0), .ring_count(16'b0),
        .start_prog(ctrl_start_prog), .abort_req(1'b0),
        .clear_error(1'b0), .timeout_cfg(32'b0),
        .busy(ctrl_busy), .irq_done(ctrl_irq),
        .irq_error(ctrl_irq_err),
        .ring_addr(), .ring_data(256'b0),
        .prog_valid(prog_valid), .prog_ready(prog_ready),
        .prog_desc(prog_desc), .prog_last(prog_last),
        .prog_done(prog_done), .prog_abort(prog_abort),
        .desc_valid(desc_valid), .desc_ready(desc_ready),
        .desc(desc), .desc_done(desc_done), .desc_event(desc_event),
        .desc_error(desc_error), .desc_err_code(desc_err_code),
        .status(), .error_code(ctrl_error), .cluster_err(),
        .error_index(), .prog_index(),
        .issued_count(ctrl_issued), .completed_count(ctrl_completed),
        .last_op(), .last_event()
    );
    piranha_cluster #(.NTILE(4), .LANES(16), .WDEPTH(512),
                      .ADEPTH(128)) cl (
        .clk(clk), .rst(rst),
        .desc_valid(desc_valid), .desc_ready(desc_ready), .desc(desc),
        .desc_done(desc_done), .desc_event(desc_event),
        .desc_error(desc_error), .desc_err_code(desc_err_code),
        .mem_req_valid(mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask_in(4'b0), .tile_busy(),
        .barrier_epoch(epoch), .barrier_done(),
        .reduce_result(reduce_result),
        .acc_tile_sel(acc_tile), .acc_batch_sel(3'b0),
        .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(), .mesh_in_data(32'b0),
        .mesh_out_valid(), .mesh_out_ready(1'b1), .mesh_out_data(),
        .vec_stage(vec_stage), .vec_count(vec_count),
        .vec_checksum(vec_checksum),
        .mode_prefill(), .mode_weight_stationary(), .kv_base(kv_base),
        .active_expert()
    );

    // monitors: issued descriptor stream + per-RUN accumulator capture
    integer issued_n = 0, vec_n = 0, run_n = 0;
    reg [7:0] vec_stages [0:15];
    reg [7:0] run_events [0:15];
    reg signed [31:0] cap_acc [0:27];
    reg seen_layer_done = 0, seen_ctrl_err = 0;
    integer mi;
    always @(posedge clk) begin
        if (layer_done) seen_layer_done <= 1'b1;
        if (ctrl_irq_err) seen_ctrl_err <= 1'b1;
        if (desc_valid && desc_ready) begin
            issued_n <= issued_n + 1;
            if (desc[7:0] == 8'd7) begin
                vec_stages[vec_n] <= desc[199:192];
                vec_n <= vec_n + 1;
            end
            if (desc[7:0] == 8'd3) begin
                run_events[run_n] <= desc[167:160];
                run_n <= run_n + 1;
            end
        end
    end
    // capture tile accumulators after each RUN completion; the next
    // RUN cannot clear them for tens of cycles (DMA_Ws in between)
    integer ct;
    reg [7:0] cev;
    always @(posedge clk) begin
        if (desc_done && desc_event >= 8'h91 && desc_event <= 8'h97) begin
            cev = desc_event;
            repeat (2) @(posedge clk);
            for (ct = 0; ct < 4; ct = ct + 1) begin
                acc_tile = ct[4:0];
                #1;
                cap_acc[(cev - 8'h91) * 4 + ct] = acc_out;
            end
        end
    end

    // ---------- standalone NTILE=16 sequence capture ----------
    reg         s_start = 0;
    reg  [31:0] s_mask = 32'hFFFF;
    wire        s_busy, s_done, s_err, s_valid, s_last;
    wire [15:0] s_steps;
    wire [255:0] s_desc;
    reg         s_prog_done = 0;
    integer     s_dma_w = 0, s_wide_run = 0, s_hi_dma = 0;
    reg         seen_s_done = 0;
    piranha_layer_seq #(.NTILE(16), .LANES(16)) layer16 (
        .clk(clk), .rst(rst), .start(s_start),
        .cfg_mask(s_mask), .cfg_k_chunks(16'd4), .cfg_batch(8'd1),
        .cfg_position(16'd0), .cfg_w_src(64'd0),
        .cfg_act_src(64'd8192), .cfg_kv_base(64'h1_0000_0000),
        .cfg_expert(8'd0),
        .busy(s_busy), .done(s_done), .err_sticky(s_err),
        .step_count(s_steps), .stage_id(),
        .desc_valid(s_valid), .desc_ready(1'b1),
        .desc(s_desc), .desc_last(s_last),
        .prog_done(s_prog_done), .prog_abort(1'b0)
    );
    always @(posedge clk) begin
        s_prog_done <= s_valid;  // complete 1 cycle after accept
        if (s_done) seen_s_done <= 1'b1;
        if (s_valid) begin
            if (s_desc[7:0] == 8'd1) s_dma_w <= s_dma_w + 1;
            if (s_desc[7:0] == 8'd1 && s_desc[189] &&
                s_desc[151:128] == 24'h000080)
                s_hi_dma <= s_hi_dma + 1;
            if (s_desc[7:0] == 8'd3 && s_desc[189] &&
                s_desc[151:128] == 24'h0000FF)
                s_wide_run <= s_wide_run + 1;
        end
    end
    task run_standalone;
        input [31:0] mask;
        integer t;
        begin
            @(negedge clk);
            s_mask = mask; s_dma_w = 0; s_wide_run = 0; s_hi_dma = 0;
            seen_s_done = 0; s_start = 1;
            @(negedge clk); s_start = 0;
            t = 0;
            while (!seen_s_done && t < 10000) begin
                @(posedge clk); #1; t = t + 1;
            end
            if (!seen_s_done) begin
                errors = errors + 1;
                $display("FAIL standalone mask=%h timeout", mask);
            end
            repeat (2) @(posedge clk); #1;
        end
    endtask

    // standalone boundary configs NTILE=1 / NTILE=32
    reg         b_start = 0;
    wire        b1_done, b32_done, b1_valid, b32_valid;
    wire [15:0] b1_steps, b32_steps;
    wire [255:0] b32_desc;
    reg         b_prog_done = 0, seen_b1 = 0, seen_b32 = 0;
    integer     b32_wide_run = 0;
    piranha_layer_seq #(.NTILE(1), .LANES(16)) layer1 (
        .clk(clk), .rst(rst), .start(b_start),
        .cfg_mask(32'h1), .cfg_k_chunks(16'd4), .cfg_batch(8'd1),
        .cfg_position(16'd0), .cfg_w_src(64'd0),
        .cfg_act_src(64'd8192), .cfg_kv_base(64'd0),
        .cfg_expert(8'd0), .busy(), .done(b1_done), .err_sticky(),
        .step_count(b1_steps), .stage_id(),
        .desc_valid(b1_valid), .desc_ready(1'b1), .desc(),
        .desc_last(), .prog_done(b_prog_done), .prog_abort(1'b0));
    piranha_layer_seq #(.NTILE(32), .LANES(16)) layer32 (
        .clk(clk), .rst(rst), .start(b_start),
        .cfg_mask(32'hFFFFFFFF), .cfg_k_chunks(16'd4),
        .cfg_batch(8'd1), .cfg_position(16'd0), .cfg_w_src(64'd0),
        .cfg_act_src(64'd8192), .cfg_kv_base(64'd0),
        .cfg_expert(8'd0), .busy(), .done(b32_done), .err_sticky(),
        .step_count(b32_steps), .stage_id(),
        .desc_valid(b32_valid), .desc_ready(1'b1), .desc(b32_desc),
        .desc_last(), .prog_done(b_prog_done), .prog_abort(1'b0));
    always @(posedge clk) begin
        b_prog_done <= b1_valid | b32_valid;
        if (b1_done) seen_b1 <= 1'b1;
        if (b32_done) seen_b32 <= 1'b1;
        if (b32_valid && b32_desc[7:0] == 8'd3 && b32_desc[189] &&
            b32_desc[151:128] == 24'hFFFFFF)
            b32_wide_run <= b32_wide_run + 1;
    end

    integer p, t, c, i, h, tmo;
    reg [63:0] word;
    reg signed [31:0] exp_acc [0:27];
    reg [7:0] exp_stages [0:7];
    initial begin
        exp_acc[0]=EXP_LAYER_Q_0;    exp_acc[1]=EXP_LAYER_Q_1;
        exp_acc[2]=EXP_LAYER_Q_2;    exp_acc[3]=EXP_LAYER_Q_3;
        exp_acc[4]=EXP_LAYER_K_0;    exp_acc[5]=EXP_LAYER_K_1;
        exp_acc[6]=EXP_LAYER_K_2;    exp_acc[7]=EXP_LAYER_K_3;
        exp_acc[8]=EXP_LAYER_V_0;    exp_acc[9]=EXP_LAYER_V_1;
        exp_acc[10]=EXP_LAYER_V_2;   exp_acc[11]=EXP_LAYER_V_3;
        exp_acc[12]=EXP_LAYER_O_0;   exp_acc[13]=EXP_LAYER_O_1;
        exp_acc[14]=EXP_LAYER_O_2;   exp_acc[15]=EXP_LAYER_O_3;
        exp_acc[16]=EXP_LAYER_GATE_0; exp_acc[17]=EXP_LAYER_GATE_1;
        exp_acc[18]=EXP_LAYER_GATE_2; exp_acc[19]=EXP_LAYER_GATE_3;
        exp_acc[20]=EXP_LAYER_UP_0;  exp_acc[21]=EXP_LAYER_UP_1;
        exp_acc[22]=EXP_LAYER_UP_2;  exp_acc[23]=EXP_LAYER_UP_3;
        exp_acc[24]=EXP_LAYER_DOWN_0; exp_acc[25]=EXP_LAYER_DOWN_1;
        exp_acc[26]=EXP_LAYER_DOWN_2; exp_acc[27]=EXP_LAYER_DOWN_3;
        exp_stages[0]=1; exp_stages[1]=2; exp_stages[2]=3;
        exp_stages[3]=4; exp_stages[4]=5; exp_stages[5]=1;
        exp_stages[6]=6; exp_stages[7]=5;
        for (i = 0; i < 28; i = i + 1) cap_acc[i] = 32'sh7FFFFFFF;

        // weights: slot p*4+t, pattern seed row p*11+t
        for (p = 0; p < 7; p = p + 1)
            for (t = 0; t < 4; t = t + 1)
                for (c = 0; c < 4; c = c + 1) begin
                    word = 0;
                    for (i = 0; i < 16; i = i + 1)
                        word[i*4 +: 4] = wcode(p*11 + t, c*16 + i);
                    host_mem[(p*4 + t)*4 + c] = word;
                end
        for (c = 0; c < 4; c = c + 1)
            for (h = 0; h < 2; h = h + 1) begin
                word = 0;
                for (i = 0; i < 8; i = i + 1)
                    word[i*8 +: 8] = acode(0, c*16 + h*8 + i);
                host_mem[1024 + c*2 + h] = word;
            end
        repeat (4) @(posedge clk);
        @(negedge clk); rst = 0;

        // ---- integrated layer slice ----
        @(negedge clk);
        layer_start = 1; ctrl_start_prog = 1;
        @(negedge clk);
        layer_start = 0; ctrl_start_prog = 0;
        tmo = 0;
        while (!seen_layer_done && tmo < 100000) begin
            @(posedge clk); #1; tmo = tmo + 1;
        end
        repeat (4) @(posedge clk); #1;
        if (!seen_layer_done || layer_err || ctrl_error != 0) begin
            errors = errors + 1;
            $display("FAIL layer done=%0d err=%0d ctrl_err=%0d",
                     seen_layer_done, layer_err, ctrl_error);
        end else $display("ok   layer slice completed in %0d cycles", tmo);
        check32("descriptor count", issued_n, EXP_LAYER_NDESC);
        check32("layer step_count", layer_steps, EXP_LAYER_NDESC);
        check32("ctrl issued", ctrl_issued, EXP_LAYER_NDESC);
        check32("ctrl completed", ctrl_completed, EXP_LAYER_NDESC);
        check32("vec_count", vec_count, 32'sd8);
        if (vec_checksum !== EXP_LAYER_VEC_CKSUM) begin
            errors = errors + 1;
            $display("FAIL vec checksum %h expected %h",
                     vec_checksum, EXP_LAYER_VEC_CKSUM);
        end else $display("ok   vec checksum = %h", vec_checksum);
        begin : stage_check
            integer j, bad;
            bad = 0;
            if (vec_n != 8) bad = bad + 1;
            for (j = 0; j < 8; j = j + 1)
                if (vec_stages[j] !== exp_stages[j]) bad = bad + 1;
            if (run_n != 7) bad = bad + 1;
            for (j = 0; j < 7; j = j + 1)
                if (run_events[j] !== (8'h91 + j[7:0])) bad = bad + 1;
            if (bad != 0) begin
                errors = errors + 1;
                $display("FAIL stage/run order vec_n=%0d run_n=%0d",
                         vec_n, run_n);
            end else
                $display("ok   VEC order RMS,RoPE,KV,ATTN,RES,RMS,SwiGLU,RES; RUN Q,K,V,O,GATE,UP,DOWN");
        end
        begin : acc_check
            integer j, bad;
            bad = 0;
            for (j = 0; j < 28; j = j + 1) begin
                if (cap_acc[j] !== exp_acc[j]) begin
                    bad = bad + 1;
                    $display("FAIL acc proj%0d tile%0d got %0d exp %0d",
                             j/4, j%4, cap_acc[j], exp_acc[j]);
                end
            end
            if (bad == 0)
                $display("ok   all 28 projection accumulators golden");
            else errors = errors + bad;
        end
        check32("final reduce (down sum)", reduce_result,
                EXP_LAYER_RED_DOWN);
        check32("barrier epoch 7RUN+8VEC+1BAR", epoch, 32'sd16);
        if (kv_base !== 64'h1_0000_0000) begin
            errors = errors + 1; $display("FAIL kv_base %h", kv_base);
        end else $display("ok   kv_base set by CFG");

        // ---- fault path: mask=0 -> ERR_MASK at first VEC, abort ----
        @(negedge clk);
        cfg_mask = 32'b0; seen_ctrl_err = 0; seen_layer_done = 0;
        layer_start = 1; ctrl_start_prog = 1;
        @(negedge clk);
        layer_start = 0; ctrl_start_prog = 0;
        tmo = 0;
        while (!seen_ctrl_err && tmo < 10000) begin
            @(posedge clk); #1; tmo = tmo + 1;
        end
        repeat (4) @(posedge clk); #1;
        if (!seen_ctrl_err || ctrl_error !== 8'd2 || !layer_err) begin
            errors = errors + 1;
            $display("FAIL mask0 fault err=%0d layer_err=%0d",
                     ctrl_error, layer_err);
        end else $display("ok   mask=0 ERR_MASK, layer aborted");
        cfg_mask = 32'hF;

        // ---- standalone NTILE=16 wide + sparse sequence ----
        run_standalone(32'h0000FFFF);
        check32("standalone16 steps", s_steps, 32'sd131);
        check32("standalone16 DMA_W count", s_dma_w, 32'sd112);
        check32("standalone16 wide RUNs", s_wide_run, 32'sd7);
        check32("standalone16 tile15 DMA_Ws", s_hi_dma, 32'sd7);
        run_standalone(32'h00000101);
        check32("standalone sparse steps", s_steps, 32'sd33);
        check32("standalone sparse DMA_W", s_dma_w, 32'sd14);

        // boundary standalone NTILE=1 (26 steps) / NTILE=32 (243)
        @(negedge clk); b_start = 1;
        @(negedge clk); b_start = 0;
        tmo = 0;
        while (!(seen_b1 && seen_b32) && tmo < 10000) begin
            @(posedge clk); #1; tmo = tmo + 1;
        end
        repeat (2) @(posedge clk); #1;
        if (!seen_b1 || !seen_b32) begin
            errors = errors + 1;
            $display("FAIL boundary standalone done b1=%0d b32=%0d",
                     seen_b1, seen_b32);
        end
        check32("standalone NTILE=1 steps", b1_steps, 32'sd26);
        check32("standalone NTILE=32 steps", b32_steps, 32'sd243);
        check32("standalone NTILE=32 wide RUNs", b32_wide_run, 32'sd7);

        if (errors == 0) $display("TB PASS (0 errors)");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
