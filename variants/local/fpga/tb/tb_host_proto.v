// Self-checking TB: host_proto + board_ctrl + desc_queue with stub
// DDR-load sink / SD / cluster status. Directed + boundary + error
// paths: garbage resync, bad CRC (no side effect), bad version,
// oversize length, unknown op, bad lengths, queue full, address
// bounds, RUN timeout, then drain + DECODE token.
`timescale 1ns/1ps
module tb_host_proto;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0, i, seed;
    task check; input cond; input [319:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    // byte streams
    reg rx_valid = 0; wire rx_ready; reg [7:0] rx_data = 0;
    wire tx_valid; reg tx_ready = 1; wire [7:0] tx_data;
    wire frm_valid, frm_ack; wire [7:0] frm_op; wire [15:0] frm_len;
    wire [15:0] pl_rd_addr; wire [7:0] pl_rd_data;
    wire rsp_valid, rsp_ready, rsp_byte_valid, rsp_byte_ready, rsp_done;
    wire [7:0] rsp_op, rsp_byte_data; wire [15:0] rsp_len;
    wire [15:0] proto_err, proto_frames;
    host_proto #(.MAX_PAYLOAD(64)) u_proto (
        .clk(clk), .rst(rst),
        .rx_valid(rx_valid), .rx_ready(rx_ready), .rx_data(rx_data),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_data(tx_data),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready), .rsp_op(rsp_op),
        .rsp_len(rsp_len), .rsp_byte_valid(rsp_byte_valid),
        .rsp_byte_ready(rsp_byte_ready), .rsp_byte_data(rsp_byte_data),
        .rsp_done(rsp_done), .err_count(proto_err), .frame_count(proto_frames));

    wire desc_push_valid, desc_push_ready, cl_desc_valid;
    reg cl_desc_ready = 0, cl_desc_done = 0;
    wire [255:0] desc_push_data, cl_desc;
    wire [31:0] desc_level, desc_pushed, desc_done_count;
    wire desc_empty;
    desc_queue #(.DEPTH(4)) u_dq (
        .clk(clk), .rst(rst), .push_valid(desc_push_valid),
        .push_ready(desc_push_ready), .push_desc(desc_push_data),
        .cl_desc_valid(cl_desc_valid), .cl_desc_ready(cl_desc_ready),
        .cl_desc(cl_desc), .cl_desc_done(cl_desc_done),
        .level(desc_level), .empty(desc_empty),
        .pushed_count(desc_pushed), .done_count(desc_done_count));

    wire ld_valid, ld_last; reg ld_ready_r = 1;
    wire [31:0] ld_addr; wire [7:0] ld_data;
    integer ld_count = 0; reg [7:0] ld_log [0:255]; reg [31:0] ld_addr_log [0:255];
    always @(posedge clk) if (ld_valid && ld_ready_r) begin
        ld_log[ld_count] = ld_data; ld_addr_log[ld_count] = ld_addr;
        ld_count = ld_count + 1;
    end
    wire sd_init_start, sd_read_start;
    wire [31:0] sd_lba, sd_ddr_base; wire [15:0] sd_count;
    reg sd_done_r = 0;
    always @(posedge clk) begin
        sd_done_r <= sd_read_start || sd_init_start;
    end
    wire ctrl_busy; wire [15:0] ctrl_err; wire [31:0] load_total;
    board_ctrl #(.NTILE(4), .LANES(16), .WDEPTH(512), .ADEPTH(128),
                 .MAX_PAYLOAD(64), .DDR_BYTES(4096),
                 .WAIT_TIMEOUT(3000)) u_ctrl (
        .clk(clk), .rst(rst),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready), .rsp_op(rsp_op),
        .rsp_len(rsp_len), .rsp_byte_valid(rsp_byte_valid),
        .rsp_byte_ready(rsp_byte_ready), .rsp_byte_data(rsp_byte_data),
        .rsp_done(rsp_done),
        .desc_push_valid(desc_push_valid), .desc_push_ready(desc_push_ready),
        .desc_push_data(desc_push_data), .desc_level(desc_level),
        .desc_pushed(desc_pushed), .desc_done_count(desc_done_count),
        .tile_busy_mask(8'b0), .barrier_epoch(16'd7),
        .reduce_result(32'sd1234), .defect_mask(8'h02),
        .ld_valid(ld_valid), .ld_ready(ld_ready_r), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(1'b1),
        .sd_init_start(sd_init_start), .sd_read_start(sd_read_start),
        .sd_lba(sd_lba), .sd_count(sd_count), .sd_ddr_base(sd_ddr_base),
        .sd_busy(1'b0), .sd_ready(1'b1), .sd_done(sd_done_r),
        .sd_err(1'b0), .sd_err_code(8'b0), .sd_ccs(1'b1), .sdw_idle(1'b1),
        .layer_start(), .layer_mask(), .layer_k_chunks(),
        .layer_batch(), .layer_position(), .layer_expert(),
        .layer_w_src(), .layer_act_src(), .layer_kv_base(),
        .layer_busy(1'b0), .layer_err(1'b0), .layer_stage(8'b0),
        .layer_steps(16'b0), .ctrl_err_code(8'b0),
        .ctrl_issued(16'b0), .ctrl_completed(16'b0),
        .vec_busy(1'b0), .vec_err(1'b0), .vec_last_op(4'b0),
        .vec_op_count(16'b0), .vec_checksum(32'b0),
        .vec_scr_wr_en(), .vec_scr_bank(), .vec_scr_addr(),
        .vec_scr_wr_data(), .vec_scr_rd_en(),
        .vec_scr_rd_data(64'b0),
        .ddr_busy(1'b0), .ddr_err_count(16'd0),
        .proto_err_count(proto_err),
        .ctrl_busy(ctrl_busy), .ctrl_err_count(ctrl_err),
        .load_total_bytes(load_total));

    // ---- frame helpers ----
    function [31:0] crc32_step;
        input [31:0] c0; input [7:0] d;
        integer k; reg [31:0] c;
        begin
            c = c0 ^ {24'b0, d};
            for (k = 0; k < 8; k = k + 1)
                c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            crc32_step = c;
        end
    endfunction
    reg [7:0] pay [0:255];
    reg rx_accepted = 0;
    always @(posedge clk) if (rx_valid && rx_ready) rx_accepted <= 1;
    task send_raw; input [7:0] b;
        begin
            @(negedge clk); rx_data = b; rx_valid = 1; rx_accepted = 0;
            while (!rx_accepted) @(negedge clk);
            rx_valid = 0;
        end
    endtask
    // send frame from pay[0..len-1]; corrupt=1 flips CRC, ver overrides
    task send_frame; input [7:0] op; input integer len;
                     input [7:0] ver; input corrupt;
        integer k; reg [31:0] c;
        begin
            c = 32'hFFFFFFFF;
            send_raw(8'hA5);
            send_raw(ver);          c = crc32_step(c, ver);
            send_raw(op);           c = crc32_step(c, op);
            send_raw(len[7:0]);     c = crc32_step(c, len[7:0]);
            send_raw(len[15:8]);    c = crc32_step(c, len[15:8]);
            for (k = 0; k < len; k = k + 1) begin
                send_raw(pay[k]); c = crc32_step(c, pay[k]);
            end
            c = ~c; if (corrupt) c = c ^ 32'h1;
            send_raw(c[7:0]); send_raw(c[15:8]);
            send_raw(c[23:16]); send_raw(c[31:24]);
        end
    endtask
    // receive one frame into r_op/r_len/r_pay, verify sync+CRC
    reg [7:0] r_op; integer r_len; reg [7:0] r_pay [0:255];
    task recv_frame;
        integer k, t; reg [31:0] c, crc_rx; reg [7:0] b;
        begin
            t = 0;
            // sync
            b = 0;
            while (b != 8'hA5 && t < 20000) begin
                @(posedge clk); t = t + 1;
                if (tx_valid && tx_ready) b = tx_data;
            end
            check(b == 8'hA5, "rsp sync timeout");
            c = 32'hFFFFFFFF;
            recv_byte(b); check(b == 8'd1, "rsp version"); c = crc32_step(c, b);
            recv_byte(r_op); c = crc32_step(c, r_op);
            recv_byte(b); r_len = b; c = crc32_step(c, b);
            recv_byte(b); r_len = r_len + (b << 8); c = crc32_step(c, b);
            for (k = 0; k < r_len; k = k + 1) begin
                recv_byte(r_pay[k]); c = crc32_step(c, r_pay[k]);
            end
            crc_rx = 0;
            for (k = 0; k < 4; k = k + 1) begin
                recv_byte(b); crc_rx[k*8 +: 8] = b;
            end
            check(crc_rx == ~c, "rsp crc ok");
        end
    endtask
    task recv_byte; output [7:0] b;
        integer t;
        begin
            t = 0; b = 8'hxx;
            while (t < 20000) begin
                @(posedge clk); t = t + 1;
                if (tx_valid && tx_ready) begin b = tx_data; t = 20000; end
            end
        end
    endtask
    task expect_err; input [7:0] orig; input [7:0] code; input [319:0] name;
        begin
            recv_frame;
            check(r_op == 8'hFF && r_len == 2 && r_pay[0] == orig &&
                  r_pay[1] == code, name);
        end
    endtask

    initial begin
        seed = 7;
        for (i = 0; i < 256; i = i + 1) pay[i] = 0;
        repeat (5) @(posedge clk); rst = 0; repeat (5) @(posedge clk);

        // garbage prefix resync + HELLO
        send_raw(8'h00); send_raw(8'hFF); send_raw(8'h13); send_raw(8'h7E);
        pay[0] = 1; pay[1] = 0; pay[2] = 0;
        send_frame(8'h01, 3, 8'd1, 0);
        recv_frame;
        check(r_op == 8'h81 && r_len == 16, "HELLO_ACK shape");
        check(r_pay[1] == 4 && r_pay[2] == 16, "HELLO_ACK tiles/lanes");
        check(r_pay[9] == 8'h02, "HELLO_ACK defect mask");

        // STATUS
        send_frame(8'h02, 0, 8'd1, 0); recv_frame;
        check(r_op == 8'h82 && r_len == 40, "STATUS shape");
        check(r_pay[8] == 7 && r_pay[10] == (1234 & 255), "STATUS epoch/reduce");

        // bad CRC LOAD: error, zero side effects
        pay[0]=0; pay[1]=0; pay[2]=0; pay[3]=0;
        for (i = 0; i < 16; i = i + 1) pay[4+i] = i;
        send_frame(8'h03, 20, 8'd1, 1);
        expect_err(8'h03, 8'd1, "bad crc error frame");
        check(ld_count == 0, "bad crc load had no side effect");

        // bad version
        send_frame(8'h02, 0, 8'd9, 0);
        expect_err(8'h02, 8'd2, "bad version error frame");
        // oversize length (MAX_PAYLOAD=64): header only, then resync
        send_raw(8'hA5); send_raw(8'd1); send_raw(8'h03);
        send_raw(8'd65); send_raw(8'd0);
        for (i = 0; i < 69; i = i + 1) send_raw(8'hA5); // skipped payload+crc
        expect_err(8'h03, 8'd3, "oversize len error frame");
        send_frame(8'h02, 0, 8'd1, 0); recv_frame;
        check(r_op == 8'h82, "resync after oversize");

        // unknown op / bad lengths
        send_frame(8'h7E, 0, 8'd1, 0); expect_err(8'h7E, 8'd4, "unknown op");
        send_frame(8'h06, 3, 8'd1, 0); expect_err(8'h06, 8'd5, "set_params bad len");
        send_frame(8'h04, 31, 8'd1, 0); expect_err(8'h04, 8'd5, "desc bad len");

        // SET_PARAMS echo, PROMPT
        for (i = 0; i < 8; i = i + 1) pay[i] = i + 1;
        send_frame(8'h06, 8, 8'd1, 0); recv_frame;
        check(r_op == 8'h86 && r_pay[0] == 1 && r_pay[7] == 8, "set_params echo");
        pay[0]=3; pay[1]=8'h34; pay[2]=8'h12; pay[3]=0; pay[4]=0;
        pay[5]=8'h78; pay[6]=8'h56; pay[7]=8'h02; pay[8]=0; // 0x25678=153208
        send_frame(8'h07, 9, 8'd1, 0); recv_frame;
        check(r_op == 8'h87 && r_len == 7 && r_pay[0] == 3 && r_pay[1] == 2 &&
              r_pay[3] == 8'h78 && r_pay[4] == 8'h56 && r_pay[5] == 8'h02,
              "prompt count/last32");
        send_frame(8'h07, 4, 8'd1, 0); expect_err(8'h07, 8'd5, "prompt bad len");

        // LOAD good (addr 100, 16 bytes) + bounds
        pay[0]=100; pay[1]=0; pay[2]=0; pay[3]=0;
        for (i = 0; i < 16; i = i + 1) pay[4+i] = 8'hA0 + i;
        send_frame(8'h03, 20, 8'd1, 0); recv_frame;
        check(r_op == 8'h83 && r_pay[0] == 16 && r_pay[4] == 16, "load ack");
        check(ld_count == 16 && ld_log[0] == 8'hA0 && ld_log[15] == 8'hAF &&
              ld_addr_log[0] == 100 && ld_addr_log[15] == 115, "load stream bytes/addrs");
        // addr at limit (4096) and straddling limit
        pay[0]=0; pay[1]=16; pay[2]=0; pay[3]=0; pay[4]=1;
        send_frame(8'h03, 5, 8'd1, 0); expect_err(8'h03, 8'd7, "load addr == limit");
        pay[0]=8'hFF; pay[1]=8'h0F; pay[2]=0; pay[3]=0; pay[4]=1; pay[5]=2;
        send_frame(8'h03, 6, 8'd1, 0); expect_err(8'h03, 8'd7, "load straddles limit");
        check(ld_count == 16, "bounds-rejected loads wrote nothing");
        // zero-data load at limit-1 ok
        pay[0]=8'hFF; pay[1]=8'h0F; pay[2]=0; pay[3]=0;
        send_frame(8'h03, 4, 8'd1, 0); recv_frame;
        check(r_op == 8'h83 && r_pay[0] == 0, "zero-data load ack");

        // DESC: bad op, then fill queue (depth 4, cluster not ready)
        for (i = 0; i < 32; i = i + 1) pay[i] = 0;
        pay[0] = 9;
        send_frame(8'h04, 32, 8'd1, 0); expect_err(8'h04, 8'd9, "desc bad op");
        pay[0] = 4; pay[1] = 8'h0F;   // BARRIER mask
        for (i = 0; i < 4; i = i + 1) begin
            pay[20] = i;              // event id byte offset 160/8
            send_frame(8'h04, 32, 8'd1, 0); recv_frame;
            check(r_op == 8'h84, "desc ack");
        end
        check(desc_level == 4 && cl_desc[7:0] == 4, "queue holds descriptors");
        send_frame(8'h04, 32, 8'd1, 0); expect_err(8'h04, 8'd6, "queue full");

        // RUN with undrained queue -> bounded timeout error
        pay[0]=3; pay[1]=1; pay[2]=0; pay[3]=0;
        send_frame(8'h05, 4, 8'd1, 0); expect_err(8'h05, 8'd8, "run timeout");

        // drain queue with done pulses, then DECODE -> TOKEN
        fork
            begin : drain
                integer k;
                for (k = 0; k < 4; k = k + 1) begin
                    @(posedge clk); while (!cl_desc_valid) @(posedge clk);
                    @(negedge clk); cl_desc_ready = 1;
                    @(posedge clk); @(negedge clk); cl_desc_ready = 0;
                    cl_desc_done = 1; @(posedge clk);
                    @(negedge clk); cl_desc_done = 0;
                end
            end
        join
        repeat (10) @(posedge clk);
        check(desc_level == 0 && desc_done_count == 4, "queue drained");
        pay[0]=3; pay[1]=1; pay[2]=0; pay[3]=0;
        send_frame(8'h08, 4, 8'd1, 0); recv_frame;
        check(r_op == 8'h85 && r_len == 12 && r_pay[0] == 3 &&
              r_pay[5] == 1, "token frame");
        check({r_pay[11],r_pay[10],r_pay[9],r_pay[8]} == 1234, "token reduce field");

        // SD_LOAD via stub (ready, done pulse, idle) + bounds
        pay[0]=5; pay[1]=0; pay[2]=0; pay[3]=0;   // lba 5
        pay[4]=2; pay[5]=0;                        // 2 blocks
        pay[6]=0; pay[7]=8; pay[8]=0; pay[9]=0;    // ddr 2048
        send_frame(8'h0A, 10, 8'd1, 0); recv_frame;
        check(r_op == 8'h8A && r_pay[0] == 0 && r_pay[1] == 4,
              "sd_load ack bytes=1024");
        check(sd_lba == 5 && sd_count == 2 && sd_ddr_base == 2048,
              "sd_load params latched");
        pay[4]=0; pay[5]=0;
        send_frame(8'h0A, 10, 8'd1, 0); expect_err(8'h0A, 8'd5, "sd_load zero blocks");

        // RESET_SESSION
        pay[0] = 3;
        send_frame(8'h09, 1, 8'd1, 0); recv_frame;
        check(r_op == 8'h89 && r_pay[0] == 3, "reset session ack");

        check(proto_err >= 3, "proto error counter");
        if (errors == 0) $display("PASS tb_host_proto");
        else $display("FAIL tb_host_proto errors=%0d", errors);
        $finish;
    end
    initial begin #5000000; $display("FAIL tb_host_proto global timeout"); $finish; end
endmodule
