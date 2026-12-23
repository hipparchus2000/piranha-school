// Self-checking TB: CRC32 known-answer + random, UART loopback
// directed/random with backpressure, framing error, overrun.
`timescale 1ns/1ps
module tb_uart_crc;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0, i, seed;
    task check; input cond; input [255:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    // ---- CRC32 ----
    reg [31:0] crc_in; reg [7:0] crc_data; wire [31:0] crc_out;
    crc32_byte u_crc (.crc_in(crc_in), .data_in(crc_data), .crc_out(crc_out));
    function [31:0] crc32_ref;   // independent bit-serial reference
        input [31:0] c0; input [7:0] d;
        integer k; reg [31:0] c;
        begin
            c = c0;
            for (k = 0; k < 8; k = k + 1)
                c = (c[0] ^ d[k]) ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            crc32_ref = c;
        end
    endfunction
    reg [31:0] crc_acc, crc_ref_acc;
    reg [7:0] msg [0:8];
    task crc_feed; input [7:0] b;
        begin
            crc_in = crc_acc; crc_data = b; #1;
            crc_acc = crc_out;
            crc_ref_acc = crc32_ref(crc_ref_acc, b);
        end
    endtask

    // ---- UART loopback: CLK 1 MHz, BAUD 100 kHz (DIV=10) ----
    reg tx_valid = 0; wire tx_ready, tx_pin, tx_busy;
    reg [7:0] tx_data = 0;
    wire rx_valid; reg rx_ready = 1; wire [7:0] rx_data;
    wire framing_err, overrun_err;
    uart_tx #(.CLK_HZ(1000000), .BAUD(100000)) u_tx (
        .clk(clk), .rst(rst), .tx_valid(tx_valid), .tx_ready(tx_ready),
        .tx_data(tx_data), .tx_pin(tx_pin), .tx_busy(tx_busy));
    uart_rx #(.CLK_HZ(1000000), .BAUD(100000)) u_rx (
        .clk(clk), .rst(rst), .rx_pin(tx_pin),
        .rx_valid(rx_valid), .rx_ready(rx_ready), .rx_data(rx_data),
        .framing_err(framing_err), .overrun_err(overrun_err));
    integer rx_count = 0;
    reg [7:0] rx_log [0:255];
    always @(posedge clk) if (rx_valid && rx_ready) begin
        rx_log[rx_count] = rx_data; rx_count = rx_count + 1;
    end
    integer frame_errs = 0, overrun_errs = 0;
    always @(posedge clk) begin
        if (framing_err) frame_errs = frame_errs + 1;
        if (overrun_err) overrun_errs = overrun_errs + 1;
    end
    // proper handshake sender
    task send_hs; input [7:0] b;
        begin
            @(negedge clk); tx_data = b; tx_valid = 1;
            @(posedge clk); while (!tx_ready) @(posedge clk);
            @(negedge clk); tx_valid = 0;
        end
    endtask
    task wait_rx; input integer n;
        integer t;
        begin
            t = 0;
            while (rx_count < n && t < 200000) begin @(posedge clk); t = t + 1; end
            check(rx_count >= n, "rx timeout");
        end
    endtask

    // ---- second RX for framing/overrun bit-bang ----
    reg rx2_pin = 1;
    wire rx2_valid; reg rx2_ready = 1; wire [7:0] rx2_data;
    wire fe2, oe2;
    uart_rx #(.CLK_HZ(1000000), .BAUD(100000)) u_rx2 (
        .clk(clk), .rst(rst), .rx_pin(rx2_pin),
        .rx_valid(rx2_valid), .rx_ready(rx2_ready), .rx_data(rx2_data),
        .framing_err(fe2), .overrun_err(oe2));
    integer fe2_count = 0, oe2_count = 0, rx2_count = 0;
    reg [7:0] rx2_log [0:15];
    always @(posedge clk) begin
        if (fe2) fe2_count = fe2_count + 1;
        if (oe2) oe2_count = oe2_count + 1;
        if (rx2_valid && rx2_ready) begin
            rx2_log[rx2_count] = rx2_data; rx2_count = rx2_count + 1;
        end
    end
    task bb_byte; input [7:0] b; input stop_bit;
        integer k;
        begin
            rx2_pin = 0; repeat (10) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                rx2_pin = b[k]; repeat (10) @(posedge clk);
            end
            rx2_pin = stop_bit; repeat (10) @(posedge clk);
            rx2_pin = 1; repeat (5) @(posedge clk);
        end
    endtask

    reg [7:0] expect [0:255];
    integer n_expect;
    initial begin
        seed = 32'hC0FFEE;
        // CRC known answer "123456789" -> CBF43926
        msg[0]="1"; msg[1]="2"; msg[2]="3"; msg[3]="4"; msg[4]="5";
        msg[5]="6"; msg[6]="7"; msg[7]="8"; msg[8]="9";
        crc_acc = 32'hFFFFFFFF; crc_ref_acc = 32'hFFFFFFFF;
        for (i = 0; i < 9; i = i + 1) crc_feed(msg[i]);
        check(~crc_acc == 32'hCBF43926, "crc32 known answer");
        check(crc_acc == crc_ref_acc, "crc32 vs reference");
        // CRC random vs reference
        crc_acc = 32'hFFFFFFFF; crc_ref_acc = 32'hFFFFFFFF;
        for (i = 0; i < 500; i = i + 1) crc_feed($random(seed));
        check(crc_acc == crc_ref_acc, "crc32 random vs reference");
        // CRC empty
        check(~32'hFFFFFFFF == 32'h00000000, "crc32 empty");

        repeat (5) @(posedge clk); rst = 0; repeat (5) @(posedge clk);
        // directed bytes incl boundaries
        n_expect = 0;
        expect[0]=8'h00; expect[1]=8'hFF; expect[2]=8'hA5; expect[3]=8'h5A;
        expect[4]=8'h01; expect[5]=8'h80; expect[6]=8'h7F; expect[7]=8'h55;
        for (i = 0; i < 8; i = i + 1) begin send_hs(expect[i]); n_expect = n_expect + 1; end
        wait_rx(8);
        for (i = 0; i < 8; i = i + 1)
            check(rx_log[i] == expect[i], "uart directed byte");
        // random bytes with rx backpressure toggling
        fork
            begin : bp
                integer k;
                for (k = 0; k < 4000; k = k + 1) begin
                    @(posedge clk); rx_ready <= ($random(seed) % 3 != 0);
                end
                rx_ready <= 1;
            end
            begin : snd
                integer k;
                for (k = 0; k < 64; k = k + 1) begin
                    expect[8+k] = $random(seed);
                    send_hs(expect[8+k]);
                end
            end
        join
        rx_ready = 1;
        wait_rx(72);
        for (i = 0; i < 72; i = i + 1)
            check(rx_log[i] == expect[i], "uart random/backpressure byte");
        check(frame_errs == 0, "no framing errors in loopback");
        check(overrun_errs == 0, "no overrun with ready toggling");

        // framing error: bad stop bit, then a good byte still received
        bb_byte(8'h3C, 1'b0);
        repeat (20) @(posedge clk);
        check(fe2_count == 1, "framing error flagged once");
        check(!rx2_valid, "framing-error byte not delivered");
        bb_byte(8'h96, 1'b1);
        repeat (20) @(posedge clk);
        check(rx2_count == 1 && rx2_log[0] == 8'h96, "good byte after framing error");
        // overrun: hold ready low, send two bytes
        rx2_ready = 0;
        bb_byte(8'h11, 1'b1);
        bb_byte(8'h22, 1'b1);
        repeat (20) @(posedge clk);
        check(oe2_count >= 1, "overrun flagged");
        check(rx2_valid && rx2_data == 8'h11, "first byte retained");
        rx2_ready = 1;

        if (errors == 0) $display("PASS tb_uart_crc");
        else $display("FAIL tb_uart_crc errors=%0d", errors);
        $finish;
    end
    initial begin #20000000; $display("FAIL tb_uart_crc global timeout"); $finish; end
endmodule
