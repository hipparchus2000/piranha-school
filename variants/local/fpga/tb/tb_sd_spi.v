// Self-checking TB: sd_spi_host against a behavioural SD card model
// (SPI mode). Model verifies command CRC7, answers CMD0/8/55/41
// (busy twice)/58, streams CMD17/CMD18 data blocks with CRC16,
// CMD12 stuff byte + busy. Tests: read-before-init error, init,
// single + multi block read with backpressure, bad CRC16 block,
// zero-count error.
`timescale 1ns/1ps
module tb_sd_spi;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0, i, seed;
    task check; input cond; input [319:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    reg init_start = 0, read_start = 0;
    reg [31:0] read_lba = 0; reg [15:0] read_count = 0;
    wire busy, ready, done, err, ccs;
    wire [7:0] err_code;
    wire rd_valid; reg rd_ready = 1; wire [7:0] rd_data;
    wire rd_block_done;
    wire sclk, mosi, cs_n; reg miso = 1;
    sd_spi_host #(.CLK_HZ(1000000), .INIT_HZ(250000), .FAST_HZ(500000),
                  .RESP_TIMEOUT(64), .TOKEN_TIMEOUT(256),
                  .INIT_RETRIES(50), .BUSY_TIMEOUT(256)) dut (
        .clk(clk), .rst(rst), .init_start(init_start),
        .read_start(read_start), .read_lba(read_lba),
        .read_count(read_count), .busy(busy), .ready(ready),
        .done(done), .err(err), .err_code(err_code), .ccs(ccs),
        .rd_valid(rd_valid), .rd_ready(rd_ready), .rd_data(rd_data),
        .rd_block_done(rd_block_done),
        .spi_sclk(sclk), .spi_mosi(mosi), .spi_miso(miso),
        .spi_cs_n(cs_n));

    integer done_count = 0, err_count = 0, block_done_count = 0;
    reg [7:0] last_err = 0;
    always @(posedge clk) begin
        if (done) done_count = done_count + 1;
        if (err) begin err_count = err_count + 1; last_err = err_code; end
        if (rd_block_done) block_done_count = block_done_count + 1;
    end
    integer rx_count = 0; reg [7:0] rx_log [0:4095];
    always @(posedge clk) if (rd_valid && rd_ready) begin
        rx_log[rx_count] = rd_data; rx_count = rx_count + 1;
    end

    // ---------- SD card model ----------
    function [6:0] crc7_40;
        input [39:0] d; integer k; reg [6:0] c; reg fb;
        begin c = 0;
            for (k = 39; k >= 0; k = k - 1) begin
                fb = d[k] ^ c[6]; c = {c[5:0], 1'b0};
                if (fb) c = c ^ 7'h09;
            end crc7_40 = c; end
    endfunction
    function [15:0] crc16_byte;
        input [15:0] c_in; input [7:0] d; integer k; reg [15:0] c;
        begin c = c_in ^ {d, 8'b0};
            for (k = 0; k < 8; k = k + 1)
                c = c[15] ? ((c << 1) ^ 16'h1021) : (c << 1);
            crc16_byte = c; end
    endfunction
    function [7:0] card_byte; input [31:0] lba; input integer idx;
        begin card_byte = (lba * 31 + idx * 7 + 8'h3C) & 8'hFF; end
    endfunction

    reg [7:0] resp [0:8191];
    integer resp_head = 0, resp_tail = 0;
    task resp_push; input [7:0] b;
        begin resp[resp_tail] = b; resp_tail = resp_tail + 1; end
    endtask
    reg bad_crc_next = 0;
    integer acmd41_busy_left = 2;
    integer cmd_crc_errors = 0;
    reg [7:0] last_cmd = 0; reg [31:0] last_arg = 0;
    task queue_block; input [31:0] lba;
        integer k; reg [15:0] c; reg [7:0] b;
        begin
            resp_push(8'hFF); resp_push(8'hFF); resp_push(8'hFE);
            c = 0;
            for (k = 0; k < 512; k = k + 1) begin
                b = card_byte(lba, k); resp_push(b);
                c = crc16_byte(c, b);
            end
            if (bad_crc_next) begin c = c ^ 16'h1; bad_crc_next = 0; end
            resp_push(c[15:8]); resp_push(c[7:0]);
        end
    endtask
    task handle_cmd; input [47:0] cmd;
        integer k; reg [5:0] idx; reg [31:0] arg;
        begin
            idx = cmd[45:40]; arg = cmd[39:8];
            last_cmd = idx; last_arg = arg;
            if (cmd[7:1] != crc7_40(cmd[47:8]) || cmd[0] != 1'b1)
                cmd_crc_errors = cmd_crc_errors + 1;
            case (idx)
                0:  begin resp_push(8'hFF); resp_push(8'h01); end
                8:  begin resp_push(8'h01); resp_push(8'h00);
                          resp_push(8'h00); resp_push(8'h01); resp_push(8'hAA); end
                55: resp_push(8'h01);
                41: begin
                        if (acmd41_busy_left > 0) begin
                            acmd41_busy_left = acmd41_busy_left - 1;
                            resp_push(8'h01);
                        end else resp_push(8'h00);
                    end
                58: begin resp_push(8'h00); resp_push(8'hC0);
                          resp_push(8'hFF); resp_push(8'h80); resp_push(8'h00); end
                17: begin resp_push(8'h00); queue_block(arg); end
                18: begin resp_push(8'h00);
                          // blocks queued by TB via expect_blocks
                          for (k = 0; k < expect_blocks; k = k + 1)
                              queue_block(arg + k);
                    end
                12: begin resp_push(8'h00); resp_push(8'h00);
                          resp_push(8'h00); resp_push(8'h00);
                          resp_push(8'hFF); end
                default: resp_push(8'h04);
            endcase
        end
    endtask
    integer expect_blocks = 1;

    // SPI slave: sample MOSI on rising SCLK, drive MISO on falling.
    reg [7:0] in_sh = 0, out_sh = 8'hFF;
    integer bit_cnt = 0;
    reg [47:0] cmd_sh = 0;
    integer cmd_bytes = 0;
    reg responding = 0;
    always @(posedge cs_n) begin
        bit_cnt = 0; cmd_bytes = 0; miso = 1; out_sh = 8'hFF;
    end
    always @(posedge sclk) begin
        if (!cs_n) begin
            in_sh = {in_sh[6:0], mosi};
            if (bit_cnt == 7) begin
                bit_cnt = 0;
                if (responding) begin
                    // response phase ends when the last queued byte
                    // has been fully clocked out
                    if (resp_head >= resp_tail) responding = 0;
                end else begin
                    cmd_sh = {cmd_sh[39:0], in_sh};
                    cmd_bytes = cmd_bytes + 1;
                    if (cmd_bytes == 6) begin
                        cmd_bytes = 0;
                        handle_cmd(cmd_sh);
                        responding = 1;
                    end
                end
            end else bit_cnt = bit_cnt + 1;
        end
    end
    always @(negedge sclk) begin
        if (!cs_n) begin
            if (bit_cnt == 0) begin
                // byte boundary: load next response byte
                if (resp_head < resp_tail) begin
                    out_sh = resp[resp_head]; resp_head = resp_head + 1;
                end else out_sh = 8'hFF;
                miso = out_sh[7];
            end else begin
                out_sh = {out_sh[6:0], 1'b1};
                miso = out_sh[7];
            end
        end
    end

    task pulse_init; begin
        @(negedge clk); init_start = 1; @(negedge clk); init_start = 0;
    end endtask
    task pulse_read; input [31:0] lba; input [15:0] cnt;
        begin
            @(negedge clk); read_lba = lba; read_count = cnt;
            read_start = 1; @(negedge clk); read_start = 0;
        end
    endtask
    task wait_done; input integer target; integer t;
        begin t = 0;
            while (done_count < target && t < 2000000) begin
                @(posedge clk); t = t + 1; end
            check(done_count >= target, "sd done timeout"); end
    endtask
    task wait_err; input integer target; integer t;
        begin t = 0;
            while (err_count < target && t < 2000000) begin
                @(posedge clk); t = t + 1; end
            check(err_count >= target, "sd err timeout"); end
    endtask

    integer base;
    initial begin
        seed = 3;
        repeat (5) @(posedge clk); rst = 0; repeat (5) @(posedge clk);

        // read before init -> err 9
        pulse_read(0, 1); wait_err(1);
        check(last_err == 9, "read before init err9");
        check(!ready, "not ready before init");

        // init (ACMD41 busy twice)
        pulse_init; wait_done(1);
        check(ready && ccs, "init ready + CCS");
        check(cmd_crc_errors == 0, "command CRC7 all valid");

        // zero count -> err 7
        pulse_read(0, 0); wait_err(2);
        check(last_err == 7, "zero count err7");

        // single block read lba=3 with backpressure toggling
        base = rx_count;
        fork
            begin : bp integer k;
                for (k = 0; k < 20000; k = k + 1) begin
                    @(posedge clk); rd_ready <= (($random(seed) % 3) != 0);
                end
                rd_ready <= 1;
            end
            begin pulse_read(3, 1); wait_done(2); end
        join
        rd_ready = 1;
        check(rx_count - base == 512, "single block byte count");
        for (i = 0; i < 512; i = i + 1)
            check(rx_log[base+i] == card_byte(3, i), "single block data");
        check(last_cmd == 17 && last_arg == 3, "CMD17 block addressing");

        // multi-block read lba=5 count=3 (CMD18 + CMD12)
        expect_blocks = 3; base = rx_count;
        pulse_read(5, 3); wait_done(3);
        check(rx_count - base == 1536, "multi block byte count");
        for (i = 0; i < 1536; i = i + 1)
            check(rx_log[base+i] == card_byte(5 + i/512, i % 512),
                  "multi block data");
        check(last_cmd == 12, "CMD12 issued after multi read");
        check(block_done_count == 4, "block_done pulses");

        // bad CRC16 block -> err 6, stream still delivered (discard contract)
        bad_crc_next = 1; base = rx_count;
        pulse_read(9, 1); wait_err(3);
        check(last_err == 6, "bad crc16 err6");
        check(rx_count - base == 512, "bad-crc block was streamed");
        check(ready, "still ready after crc error");

        // recovery: good read after error
        base = rx_count;
        pulse_read(10, 1); wait_done(4);
        for (i = 0; i < 512; i = i + 1)
            check(rx_log[base+i] == card_byte(10, i), "read after error");
        check(cmd_crc_errors == 0, "command CRC7 still all valid");

        if (errors == 0) $display("PASS tb_sd_spi");
        else $display("FAIL tb_sd_spi errors=%0d", errors);
        $finish;
    end
    initial begin #100000000; $display("FAIL tb_sd_spi global timeout"); $finish; end
endmodule
