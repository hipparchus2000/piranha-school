// Self-checking top smoke TB: tang_mega_board_top (NTILE=2 fallback
// config) over bit-banged UART with a behavioural DDR model.
// HELLO -> LOAD weights+activations -> DESC DMA_W/DMA_A/RUN/REDUCE
// -> DECODE token (reduce checked against hand-computed dot
// product) -> STATUS -> SD_INIT with no card (bounded error).
// UART: CLK 1 MHz / BAUD 100 kHz in TB (DIV=10); board default is
// 50 MHz / 115200.
`timescale 1ns/1ps
module tb_board_top;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    integer errors = 0, i;
    task check; input cond; input [319:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    reg uart_rx = 1; wire uart_tx; wire [7:0] led;
    wire ddr_req_valid, ddr_req_write, ddr_wvalid, ddr_wlast, ddr_rready;
    reg ddr_req_ready = 0, ddr_wready = 0, ddr_rvalid = 0, ddr_rsp_valid = 0;
    wire [31:0] ddr_req_addr, ddr_wstrb; wire [7:0] ddr_req_beats;
    wire [255:0] ddr_wdata; reg [255:0] ddr_rdata = 0; reg ddr_rlast = 0;
    wire sd_sclk, sd_mosi, sd_cs_n;
    wire [15:0] desc_done_count, err_total, barrier_epoch;
    wire [7:0] tile_busy; wire signed [31:0] reduce_result;
    tang_mega_board_top #(.NTILE(2), .LANES(8), .WDEPTH(256), .ADEPTH(64),
        .CLK_HZ(1000000), .BAUD(100000), .MAX_PAYLOAD(128),
        .DESC_DEPTH(8), .DDR_BYTES(65536), .WAIT_TIMEOUT(500000)) dut (
        .clk50(clk), .rst_n(rst_n), .uart_rx(uart_rx), .uart_tx(uart_tx),
        .led(led), .defect_mask(8'b0),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(ddr_req_ready),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(ddr_wready),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb), .ddr_wlast(ddr_wlast),
        .ddr_rvalid(ddr_rvalid), .ddr_rready(ddr_rready),
        .ddr_rdata(ddr_rdata), .ddr_rlast(ddr_rlast), .ddr_rerr(1'b0),
        .ddr_rsp_valid(ddr_rsp_valid), .ddr_rsp_err(1'b0),
        .sd_sclk(sd_sclk), .sd_mosi(sd_mosi), .sd_miso(1'b1),
        .sd_cs_n(sd_cs_n),
        .desc_done_count(desc_done_count), .err_total(err_total),
        .tile_busy(tile_busy), .reduce_result(reduce_result),
        .barrier_epoch(barrier_epoch));

    // ---- DDR model (fixed small latency) ----
    reg [7:0] mem [0:65535];
    localparam M_IDLE=0, M_WR=1, M_RD=2, M_RSP=3;
    integer mstate = M_IDLE, m_beats = 0, m_idx = 0, m_delay = 0;
    reg [31:0] m_addr = 0;
    integer b;
    always @(posedge clk) begin
        if (!rst_n) begin
            mstate <= M_IDLE; ddr_req_ready <= 0; ddr_wready <= 0;
            ddr_rvalid <= 0; ddr_rsp_valid <= 0;
        end else begin
            ddr_rsp_valid <= 0;
            case (mstate)
                M_IDLE: begin
                    ddr_wready <= 0; ddr_rvalid <= 0; ddr_req_ready <= 1;
                    if (ddr_req_valid && ddr_req_ready) begin
                        ddr_req_ready <= 0; m_addr <= ddr_req_addr;
                        m_beats <= ddr_req_beats; m_idx <= 0; m_delay <= 3;
                        mstate <= ddr_req_write ? M_WR : M_RD;
                    end
                end
                M_WR: begin
                    ddr_wready <= 1;
                    if (ddr_wvalid && ddr_wready) begin
                        for (b = 0; b < 32; b = b + 1)
                            if (ddr_wstrb[b])
                                mem[m_addr + m_idx*32 + b] <= ddr_wdata[b*8 +: 8];
                        if (m_idx + 1 >= m_beats) begin
                            ddr_wready <= 0; mstate <= M_RSP;
                        end else m_idx <= m_idx + 1;
                    end
                end
                M_RD: begin
                    if (m_delay > 0) m_delay <= m_delay - 1;
                    else if (!ddr_rvalid) begin
                        for (b = 0; b < 32; b = b + 1)
                            ddr_rdata[b*8 +: 8] <= mem[m_addr + m_idx*32 + b];
                        ddr_rlast <= (m_idx + 1 >= m_beats);
                        ddr_rvalid <= 1;
                    end else if (ddr_rready) begin
                        ddr_rvalid <= 0;
                        if (m_idx + 1 >= m_beats) mstate <= M_RSP;
                        else begin m_idx <= m_idx + 1; m_delay <= 2; end
                    end
                end
                M_RSP: begin ddr_rsp_valid <= 1; mstate <= M_IDLE; end
                default: mstate <= M_IDLE;
            endcase
        end
    end

    // ---- UART bit-bang (10 clk/bit) ----
    task uart_send; input [7:0] d; integer k;
        begin
            uart_rx = 0; repeat (10) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                uart_rx = d[k]; repeat (10) @(posedge clk);
            end
            uart_rx = 1; repeat (10) @(posedge clk);
        end
    endtask
    task uart_recv; output [7:0] d; integer k, t;
        begin
            t = 0;
            while (uart_tx !== 1'b0 && t < 200000) begin
                @(posedge clk); t = t + 1; end
            check(uart_tx === 1'b0, "uart rx timeout");
            repeat (15) @(posedge clk);   // mid bit0
            for (k = 0; k < 8; k = k + 1) begin
                d[k] = uart_tx; repeat (10) @(posedge clk);
            end
            check(uart_tx === 1'b1, "uart stop bit");
        end
    endtask

    function [31:0] crc32_step;
        input [31:0] c0; input [7:0] d; integer k; reg [31:0] c;
        begin c = c0 ^ {24'b0, d};
            for (k = 0; k < 8; k = k + 1)
                c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            crc32_step = c; end
    endfunction
    reg [7:0] pay [0:255];
    task send_frame; input [7:0] op; input integer len;
        integer k; reg [31:0] c;
        begin
            c = 32'hFFFFFFFF;
            uart_send(8'hA5);
            uart_send(8'd1); c = crc32_step(c, 8'd1);
            uart_send(op); c = crc32_step(c, op);
            uart_send(len[7:0]); c = crc32_step(c, len[7:0]);
            uart_send(len[15:8]); c = crc32_step(c, len[15:8]);
            for (k = 0; k < len; k = k + 1) begin
                uart_send(pay[k]); c = crc32_step(c, pay[k]);
            end
            c = ~c;
            uart_send(c[7:0]); uart_send(c[15:8]);
            uart_send(c[23:16]); uart_send(c[31:24]);
        end
    endtask
    reg [7:0] r_op; integer r_len; reg [7:0] r_pay [0:255];
    task recv_frame;
        integer k; reg [31:0] c, crc_rx; reg [7:0] d;
        begin
            uart_recv(d); check(d == 8'hA5, "rsp sync");
            c = 32'hFFFFFFFF;
            uart_recv(d); check(d == 1, "rsp ver"); c = crc32_step(c, d);
            uart_recv(r_op); c = crc32_step(c, r_op);
            uart_recv(d); r_len = d; c = crc32_step(c, d);
            uart_recv(d); r_len = r_len + (d << 8); c = crc32_step(c, d);
            for (k = 0; k < r_len; k = k + 1) begin
                uart_recv(r_pay[k]); c = crc32_step(c, r_pay[k]);
            end
            crc_rx = 0;
            for (k = 0; k < 4; k = k + 1) begin
                uart_recv(d); crc_rx[k*8 +: 8] = d;
            end
            check(crc_rx == ~c, "rsp crc");
        end
    endtask
    // descriptor into pay[0..31]
    task set_desc; input [7:0] op; input [7:0] mask; input [15:0] len;
                   input [31:0] dst; input [63:0] src; input [7:0] ev;
                   input [7:0] batch; input [7:0] flags;
        integer k;
        begin
            for (k = 0; k < 32; k = k + 1) pay[k] = 0;
            pay[0] = op; pay[1] = mask;
            pay[2] = len[7:0]; pay[3] = len[15:8];
            pay[4] = dst[7:0]; pay[5] = dst[15:8];
            pay[6] = dst[23:16]; pay[7] = dst[31:24];
            for (k = 0; k < 8; k = k + 1) pay[8+k] = src[k*8 +: 8];
            pay[20] = ev; pay[23] = batch; pay[24] = flags;
        end
    endtask

    initial begin
        for (i = 0; i < 65536; i = i + 1) mem[i] = 0;
        for (i = 0; i < 256; i = i + 1) pay[i] = 0;
        repeat (10) @(posedge clk); rst_n = 1; repeat (10) @(posedge clk);

        // HELLO
        pay[0] = 1; pay[1] = 0; pay[2] = 0;
        send_frame(8'h01, 3); recv_frame;
        check(r_op == 8'h81 && r_pay[1] == 2 && r_pay[2] == 8,
              "HELLO_ACK ntile2 lanes8");

        // LOAD weights at DDR 0: 8 FP4 nibbles value 2 (=1.0) in low
        // 32 bits, rest zero. 64 bytes.
        pay[0]=0; pay[1]=0; pay[2]=0; pay[3]=0;
        for (i = 0; i < 64; i = i + 1) pay[4+i] = 0;
        pay[4]=8'h22; pay[5]=8'h22; pay[6]=8'h22; pay[7]=8'h22;
        send_frame(8'h03, 68); recv_frame;
        check(r_op == 8'h83 && r_pay[0] == 64, "load weights ack");
        check(mem[0] == 8'h22 && mem[3] == 8'h22, "weights in DDR model");

        // LOAD activations at DDR 4096: 8 FP8 bytes 0x38 (=1.0)
        pay[0]=0; pay[1]=16; pay[2]=0; pay[3]=0;
        for (i = 0; i < 16; i = i + 1) pay[4+i] = 8'h38;
        send_frame(8'h03, 20); recv_frame;
        check(r_op == 8'h83 && r_pay[0] == 16, "load activations ack");

        // DESC DMA_W: 1 beat, src 0, dst 0, mask tile0
        set_desc(8'd1, 8'h01, 16'd1, 32'd0, 64'd0, 8'd1, 8'd0, 8'd0);
        send_frame(8'h04, 32); recv_frame;
        check(r_op == 8'h84, "desc dma_w ack");
        // DESC DMA_A: 2 beats (lo/hi halves), src 4096, dst 0
        set_desc(8'd2, 8'h01, 16'd2, 32'd0, 64'd4096, 8'd2, 8'd0, 8'd0);
        send_frame(8'h04, 32); recv_frame;
        check(r_op == 8'h84, "desc dma_a ack");
        // DESC RUN: k_chunks=1, w_base=0 (dst), a_base=0 (src[79:64]),
        // batch=1
        set_desc(8'd3, 8'h01, 16'd1, 32'd0, 64'd0, 8'd3, 8'd1, 8'd0);
        send_frame(8'h04, 32); recv_frame;
        check(r_op == 8'h84, "desc run ack");
        // DESC REDUCE sum
        set_desc(8'd5, 8'h01, 16'd0, 32'd0, 64'd0, 8'd4, 8'd0, 8'd0);
        send_frame(8'h04, 32); recv_frame;
        check(r_op == 8'h84, "desc reduce ack");

        // PROMPT + DECODE: waits drain, token carries reduce.
        // Expected dot: 8 lanes * (fp4 2 -> 2) * (fp8 0x38 -> 32) = 512
        pay[0]=1; pay[1]=8'h05; pay[2]=0; pay[3]=0; pay[4]=0;
        send_frame(8'h07, 5); recv_frame;
        check(r_op == 8'h87, "prompt ack");
        pay[0]=1; pay[1]=1; pay[2]=0; pay[3]=0;
        send_frame(8'h08, 4); recv_frame;
        check(r_op == 8'h85 && r_len == 12, "token frame");
        check({r_pay[11],r_pay[10],r_pay[9],r_pay[8]} == 512,
              "reduce == 512 hand-computed");
        check(desc_done_count == 4, "4 descriptors completed");
        check(reduce_result == 512, "reduce_result output");

        // STATUS
        send_frame(8'h02, 0); recv_frame;
        check(r_op == 8'h82 && r_len == 40, "status frame 40B");
        check(r_pay[4] == 4, "status desc_done=4");
        check(led[1] == 0, "sd_ready LED off (no card)");

        // SD_INIT with MISO tied high: bounded error, not a hang
        send_frame(8'h0B, 0); recv_frame;
        check(r_op == 8'hFF && r_pay[0] == 8'h0B && r_pay[1] == 10,
              "sd_init no-card error frame");
        check(err_total >= 1, "error counter nonzero");

        if (errors == 0) $display("PASS tb_board_top");
        else $display("FAIL tb_board_top errors=%0d", errors);
        $finish;
    end
    initial begin #200000000; $display("FAIL tb_board_top global timeout"); $finish; end
endmodule
