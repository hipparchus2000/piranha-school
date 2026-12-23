// SD card SPI-mode host controller: init + block read (single CMD17 /
// multi CMD18+CMD12), 512-byte blocks, CRC7 on commands, CRC16
// (XMODEM poly 0x1021) checked per data block. Abstract SPI ports
// only -- no board pins claimed; card slot wiring is bring-up work.
//
// Bounded everywhere: response polling, ACMD41 retries, data-token
// wait and busy wait all have parameterised limits and report an
// error code instead of hanging. SDHC/SDXC (CCS=1, block addressing)
// and SDSC (byte addressing) both handled; CMD8 failure (pre-v2
// card) is reported as an error, not silently fallen back from.
// Data is streamed byte-by-byte with backpressure; the CRC16 verdict
// arrives at block end, so on err_code=6 the consumer must discard
// that block (documented contract, standard for streaming readers).
//
// err_code: 1 resp_timeout 2 bad_r1 3 cmd8_echo 4 init_retries
//           5 data_token 6 crc16 7 bad_arg 8 busy_timeout 9 not_ready
`timescale 1ns/1ps
module sd_spi_host #(
    parameter CLK_HZ       = 50000000,
    parameter INIT_HZ      = 400000,     // <=400 kHz during init
    parameter FAST_HZ      = 12500000,   // after init
    parameter RESP_TIMEOUT = 256,        // bytes polled for R1
    parameter TOKEN_TIMEOUT= 8192,       // bytes polled for 0xFE
    parameter INIT_RETRIES = 1000,       // ACMD41 attempts
    parameter BUSY_TIMEOUT = 8192        // bytes polled after CMD12
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        init_start,
    input  wire        read_start,
    input  wire [31:0] read_lba,
    input  wire [15:0] read_count,       // blocks, >=1
    output reg         busy,
    output reg         ready,            // initialised
    output reg         done,             // pulse: init or read complete
    output reg         err,              // pulse
    output reg  [7:0]  err_code,
    output reg         ccs,              // 1 = block addressing
    output reg         rd_valid,
    input  wire        rd_ready,
    output reg  [7:0]  rd_data,
    output reg         rd_block_done,    // pulse after each good block
    output reg         spi_sclk,
    output reg         spi_mosi,
    input  wire        spi_miso,
    output reg         spi_cs_n
);
    localparam INIT_DIV = (CLK_HZ / (2*INIT_HZ)) < 1 ? 1 : CLK_HZ / (2*INIT_HZ);
    localparam FAST_DIV = (CLK_HZ / (2*FAST_HZ)) < 1 ? 1 : CLK_HZ / (2*FAST_HZ);

    function [6:0] crc7_40;
        input [39:0] d;
        integer i; reg [6:0] c; reg fb;
        begin
            c = 7'b0;
            for (i = 39; i >= 0; i = i - 1) begin
                fb = d[i] ^ c[6];
                c = {c[5:0], 1'b0};
                if (fb) c = c ^ 7'h09;
            end
            crc7_40 = c;
        end
    endfunction
    function [15:0] crc16_byte;
        input [15:0] c_in; input [7:0] d;
        integer i; reg [15:0] c;
        begin
            c = c_in ^ {d, 8'b0};
            for (i = 0; i < 8; i = i + 1)
                c = c[15] ? ((c << 1) ^ 16'h1021) : (c << 1);
            crc16_byte = c;
        end
    endfunction

    // ---- SPI byte engine (mode 0) ----
    reg        spi_start;
    reg  [7:0] spi_tx;
    reg        spi_done;
    reg  [7:0] spi_rx;
    reg        spi_active;
    reg  [31:0] div_cnt;
    reg  [3:0]  bit_cnt;
    reg  [7:0]  tx_sh, rx_sh;
    reg         phase;
    wire [31:0] div_now = ready ? FAST_DIV : INIT_DIV;
    always @(posedge clk) begin
        if (rst) begin
            spi_sclk <= 1'b0; spi_mosi <= 1'b1; spi_active <= 1'b0;
            spi_done <= 1'b0; spi_rx <= 0; div_cnt <= 0; bit_cnt <= 0;
            tx_sh <= 8'hFF; rx_sh <= 0; phase <= 1'b0;
        end else begin
            spi_done <= 1'b0;
            if (!spi_active) begin
                spi_sclk <= 1'b0;
                if (spi_start) begin
                    spi_active <= 1'b1; tx_sh <= spi_tx; rx_sh <= 0;
                    bit_cnt <= 0; div_cnt <= 0; phase <= 1'b0;
                    spi_mosi <= spi_tx[7];
                end else spi_mosi <= 1'b1;
            end else if (div_cnt + 1'b1 >= div_now) begin
                div_cnt <= 0;
                if (!phase) begin
                    phase <= 1'b1; spi_sclk <= 1'b1;
                    rx_sh <= {rx_sh[6:0], spi_miso};
                end else begin
                    phase <= 1'b0; spi_sclk <= 1'b0;
                    if (bit_cnt == 4'd7) begin
                        spi_active <= 1'b0; spi_done <= 1'b1;
                        spi_rx <= rx_sh; spi_mosi <= 1'b1;
                    end else begin
                        bit_cnt <= bit_cnt + 1'b1;
                        tx_sh <= {tx_sh[6:0], 1'b1};
                        spi_mosi <= tx_sh[6];
                    end
                end
            end else div_cnt <= div_cnt + 1'b1;
        end
    end

    // ---- command sequencer ----
    // cmd_ret: state after a command (+extra bytes) completes.
    // gap_next: state after the CS-high gap byte; commands are loaded
    // into cmd_idx/cmd_arg/extra_left/cmd_ret before entering S_GAP,
    // and S_GAP then enters S_CMD_SEND with CS asserted.
    localparam S_IDLE=5'd0, S_INIT_CLK=5'd1, S_CMD_SEND=5'd2,
               S_CMD_RESP=5'd3, S_CMD_EXTRA=5'd4, S_GAP=5'd5,
               S_AFTER_CMD0=5'd6, S_AFTER_CMD8=5'd7, S_ACMD_LOOP=5'd8,
               S_AFTER_CMD55=5'd9, S_AFTER_ACMD41=5'd10,
               S_AFTER_CMD58=5'd11, S_AFTER_READ_CMD=5'd12,
               S_WAIT_TOKEN=5'd13, S_DATA=5'd14, S_DATA_HOLD=5'd15,
               S_CRC_HI=5'd16, S_CRC_LO=5'd17, S_AFTER_CMD12=5'd18,
               S_BUSY_WAIT=5'd19, S_FAIL=5'd20, S_CMD12_SKIP=5'd21;
    reg [4:0] state, cmd_ret;
    reg [5:0] cmd_idx;
    reg [31:0] cmd_arg;
    reg [7:0] r1;
    reg [31:0] extra_r;
    reg [2:0] extra_left;
    reg [15:0] byte_idx;
    reg [31:0] poll_cnt;
    reg [15:0] retries;
    reg [15:0] blocks_left;
    reg        multi_r;
    reg [15:0] crc16_r, crc16_rx;
    reg [7:0]  fail_code;
    reg        spi_issued;
    reg        skip_resp;   // CMD12 stuff byte

    wire [39:0] cmd_word = {2'b01, cmd_idx, cmd_arg};
    wire [7:0]  cmd_crc_byte = {crc7_40(cmd_word), 1'b1};
    reg  [7:0]  cmd_byte_mux;
    always @* begin
        case (byte_idx[2:0])
            3'd0: cmd_byte_mux = {2'b01, cmd_idx};
            3'd1: cmd_byte_mux = cmd_arg[31:24];
            3'd2: cmd_byte_mux = cmd_arg[23:16];
            3'd3: cmd_byte_mux = cmd_arg[15:8];
            3'd4: cmd_byte_mux = cmd_arg[7:0];
            default: cmd_byte_mux = cmd_crc_byte;
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; cmd_ret <= S_IDLE; busy <= 1'b0;
            ready <= 1'b0; done <= 1'b0; err <= 1'b0; err_code <= 0;
            ccs <= 1'b0; rd_valid <= 1'b0; rd_data <= 0;
            rd_block_done <= 1'b0; spi_cs_n <= 1'b1;
            cmd_idx <= 0; cmd_arg <= 0; r1 <= 0; extra_r <= 0;
            extra_left <= 0; byte_idx <= 0; poll_cnt <= 0; retries <= 0;
            blocks_left <= 0; multi_r <= 1'b0;
            crc16_r <= 0; crc16_rx <= 0; fail_code <= 0;
            spi_start <= 1'b0; spi_tx <= 8'hFF; spi_issued <= 1'b0;
            skip_resp <= 1'b0;
        end else begin
            done <= 1'b0; err <= 1'b0; rd_block_done <= 1'b0;
            spi_start <= 1'b0;
            if (spi_done) spi_issued <= 1'b0;
            case (state)
                S_IDLE: begin
                    spi_cs_n <= 1'b1; busy <= 1'b0; rd_valid <= 1'b0;
                    if (init_start) begin
                        busy <= 1'b1; ready <= 1'b0; byte_idx <= 0;
                        spi_issued <= 1'b0; state <= S_INIT_CLK;
                    end else if (read_start) begin
                        if (!ready) begin err <= 1'b1; err_code <= 8'd9; end
                        else if (read_count == 0 ||
                                 (!ccs && read_lba >= 32'h00800000)) begin
                            err <= 1'b1; err_code <= 8'd7;
                        end else begin
                            busy <= 1'b1; blocks_left <= read_count;
                            multi_r <= (read_count > 1);
                            cmd_idx <= (read_count > 1) ? 6'd18 : 6'd17;
                            cmd_arg <= ccs ? read_lba : (read_lba << 9);
                            extra_left <= 0; cmd_ret <= S_AFTER_READ_CMD;
                            byte_idx <= 0; spi_issued <= 1'b0;
                            state <= S_GAP;
                        end
                    end
                end
                S_INIT_CLK: begin   // 80 clocks, CS high
                    spi_cs_n <= 1'b1;
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if (byte_idx >= 16'd9) begin
                            cmd_idx <= 6'd0; cmd_arg <= 32'b0;
                            extra_left <= 0; cmd_ret <= S_AFTER_CMD0;
                            byte_idx <= 0; state <= S_GAP;
                        end else byte_idx <= byte_idx + 1'b1;
                    end
                end
                S_GAP: begin        // CS high + 8 clocks, then send cmd
                    spi_cs_n <= 1'b1;
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        spi_cs_n <= 1'b0; byte_idx <= 0; state <= S_CMD_SEND;
                    end
                end
                S_CMD_SEND: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= cmd_byte_mux; spi_start <= 1'b1;
                        spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if (byte_idx >= 16'd5) begin
                            poll_cnt <= 0; state <= S_CMD_RESP;
                        end else byte_idx <= byte_idx + 1'b1;
                    end
                end
                S_CMD_RESP: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if (skip_resp) begin
                            skip_resp <= 1'b0;   // discard stuff byte
                        end else if (spi_rx != 8'hFF) begin
                            r1 <= spi_rx;
                            state <= (extra_left != 0) ? S_CMD_EXTRA : cmd_ret;
                        end else if (poll_cnt + 1'b1 >= RESP_TIMEOUT) begin
                            fail_code <= 8'd1; state <= S_FAIL;
                        end else poll_cnt <= poll_cnt + 1'b1;
                    end
                end
                S_CMD_EXTRA: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        extra_r <= {extra_r[23:0], spi_rx};
                        if (extra_left <= 3'd1) state <= cmd_ret;
                        else extra_left <= extra_left - 1'b1;
                    end
                end
                S_AFTER_CMD0: begin
                    if (r1 != 8'h01) begin fail_code <= 8'd2; state <= S_FAIL; end
                    else begin
                        cmd_idx <= 6'd8; cmd_arg <= 32'h000001AA;
                        extra_left <= 3'd4; cmd_ret <= S_AFTER_CMD8;
                        state <= S_GAP;
                    end
                end
                S_AFTER_CMD8: begin
                    if (r1 != 8'h01) begin fail_code <= 8'd2; state <= S_FAIL; end
                    else if (extra_r[11:0] != 12'h1AA) begin
                        fail_code <= 8'd3; state <= S_FAIL;
                    end else begin retries <= 0; state <= S_ACMD_LOOP; end
                end
                S_ACMD_LOOP: begin
                    cmd_idx <= 6'd55; cmd_arg <= 32'b0;
                    extra_left <= 0; cmd_ret <= S_AFTER_CMD55;
                    state <= S_GAP;
                end
                S_AFTER_CMD55: begin
                    if (r1 > 8'h01) begin fail_code <= 8'd2; state <= S_FAIL; end
                    else begin
                        cmd_idx <= 6'd41; cmd_arg <= 32'h40000000; // HCS
                        extra_left <= 0; cmd_ret <= S_AFTER_ACMD41;
                        state <= S_GAP;
                    end
                end
                S_AFTER_ACMD41: begin
                    if (r1 == 8'h00) begin
                        cmd_idx <= 6'd58; cmd_arg <= 32'b0;
                        extra_left <= 3'd4; cmd_ret <= S_AFTER_CMD58;
                        state <= S_GAP;
                    end else if (r1 == 8'h01) begin
                        if (retries + 1'b1 >= INIT_RETRIES) begin
                            fail_code <= 8'd4; state <= S_FAIL;
                        end else begin
                            retries <= retries + 1'b1; state <= S_ACMD_LOOP;
                        end
                    end else begin fail_code <= 8'd2; state <= S_FAIL; end
                end
                S_AFTER_CMD58: begin
                    if (r1 != 8'h00) begin fail_code <= 8'd2; state <= S_FAIL; end
                    else begin
                        ccs <= extra_r[30];
                        ready <= 1'b1; busy <= 1'b0; done <= 1'b1;
                        spi_cs_n <= 1'b1; state <= S_IDLE;
                    end
                end
                S_AFTER_READ_CMD: begin
                    if (r1 != 8'h00) begin fail_code <= 8'd2; state <= S_FAIL; end
                    else begin poll_cnt <= 0; state <= S_WAIT_TOKEN; end
                end
                S_WAIT_TOKEN: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if (spi_rx == 8'hFE) begin
                            byte_idx <= 0; crc16_r <= 16'b0; state <= S_DATA;
                        end else if (spi_rx != 8'hFF) begin
                            fail_code <= 8'd5; state <= S_FAIL;
                        end else if (poll_cnt + 1'b1 >= TOKEN_TIMEOUT) begin
                            fail_code <= 8'd5; state <= S_FAIL;
                        end else poll_cnt <= poll_cnt + 1'b1;
                    end
                end
                S_DATA: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        rd_data <= spi_rx; rd_valid <= 1'b1;
                        crc16_r <= crc16_byte(crc16_r, spi_rx);
                        state <= S_DATA_HOLD;
                    end
                end
                S_DATA_HOLD: begin
                    if (rd_ready) begin
                        rd_valid <= 1'b0;
                        if (byte_idx >= 16'd511) state <= S_CRC_HI;
                        else begin byte_idx <= byte_idx + 1'b1; state <= S_DATA; end
                    end
                end
                S_CRC_HI: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        crc16_rx[15:8] <= spi_rx; state <= S_CRC_LO;
                    end
                end
                S_CRC_LO: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if ({crc16_rx[15:8], spi_rx} != crc16_r) begin
                            fail_code <= 8'd6; state <= S_FAIL;
                        end else begin
                            rd_block_done <= 1'b1;
                            if (blocks_left <= 16'd1) begin
                                if (multi_r) begin
                                    cmd_idx <= 6'd12; cmd_arg <= 32'b0;
                                    extra_left <= 0; cmd_ret <= S_AFTER_CMD12;
                                    state <= S_CMD12_SKIP;
                                end else begin
                                    busy <= 1'b0; done <= 1'b1;
                                    spi_cs_n <= 1'b1; state <= S_IDLE;
                                end
                            end else begin
                                blocks_left <= blocks_left - 1'b1;
                                poll_cnt <= 0; state <= S_WAIT_TOKEN;
                            end
                        end
                    end
                end
                S_CMD12_SKIP: begin
                    // CMD12 sent with CS still low; one stuff byte is
                    // skipped before R1 (handled by generic resp poll
                    // only if stuff byte is 0xFF, so send cmd here and
                    // let S_AFTER_CMD12 poll out busy).
                    byte_idx <= 0; skip_resp <= 1'b1; state <= S_CMD_SEND;
                end
                S_AFTER_CMD12: begin poll_cnt <= 0; state <= S_BUSY_WAIT; end
                S_BUSY_WAIT: begin
                    if (!spi_issued && !spi_active) begin
                        spi_tx <= 8'hFF; spi_start <= 1'b1; spi_issued <= 1'b1;
                    end else if (spi_done) begin
                        if (spi_rx == 8'hFF) begin
                            busy <= 1'b0; done <= 1'b1;
                            spi_cs_n <= 1'b1; state <= S_IDLE;
                        end else if (poll_cnt + 1'b1 >= BUSY_TIMEOUT) begin
                            fail_code <= 8'd8; state <= S_FAIL;
                        end else poll_cnt <= poll_cnt + 1'b1;
                    end
                end
                S_FAIL: begin
                    err <= 1'b1; err_code <= fail_code;
                    busy <= 1'b0; rd_valid <= 1'b0; spi_cs_n <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
