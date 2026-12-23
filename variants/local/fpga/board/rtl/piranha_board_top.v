// Piranha Tang Mega 138K board bring-up top (slice A, pre-Gowin).
//
// Board ports only: clk50 / rst_n / uart_rx / uart_tx / led[3:0].
// Pin balls live in ../constraints/tang_mega_138k.cst; evidence and
// conflicts are recorded in docs/TANG-MEGA-BOARD.md (repo root).
//
// This is a bring-up design, NOT the inference/host design: it proves
// clock, reset key, debugger UART and the PMOD LEDs on real hardware
// before the cluster/host-protocol top is swapped in behind the same
// ports and constraints. No DDR3, SD, PCIe or cluster logic here.
//
// Behaviour (115200 8N1 on the onboard debugger UART):
//   - after reset release, transmits "PIRANHA MEGA138K BRINGUP\r\n"
//   - echoes every received byte; '?' re-sends the banner
//   - led[0] heartbeat toggle, led[1] RX activity, led[2] TX activity,
//     led[3] on once the banner has been sent
//   - PMOD LEDs are active-low (official examples drive ~status), so
//     the pins are inverted here: logical "on" = pin low.
//
// Verilog-2001, single 50 MHz clock domain, no vendor primitives/IP,
// so the same file simulates anywhere and synthesises for either
// GW5AST-138B or GW5AST-138C (device choice is a project setting,
// not an RTL difference).
`timescale 1ns/1ps
module piranha_board_top #(
    parameter CLK_HZ           = 50000000,
    parameter BAUD             = 115200,
    parameter HEARTBEAT_CYCLES = 25000000   // 0.5 s at 50 MHz
) (
    input  wire       clk50,
    input  wire       rst_n,     // user key, active-low, pull-up in .cst
    input  wire       uart_rx,   // from onboard debugger (FPGA input)
    output wire       uart_tx,   // to onboard debugger (FPGA output)
    output wire [3:0] led        // PMOD LED module, active-low pins
);
    localparam DIV = (CLK_HZ + BAUD/2) / BAUD;  // 434 at 50 MHz/115200

    // ---- reset: asynchronous assert, synchronous deassert ----------
    reg [1:0] rst_sync;
    always @(posedge clk50 or negedge rst_n) begin
        if (!rst_n) rst_sync <= 2'b11;
        else        rst_sync <= {rst_sync[0], 1'b0};
    end
    wire rst = rst_sync[1];

    // ---- UART RX: 2-flop sync, mid-bit sample, 8N1 -----------------
    reg [1:0]  rx_sync;
    reg        rx_busy;
    reg [15:0] rx_cnt;
    reg [3:0]  rx_bit;           // 0=start, 1..8=data, 9=stop
    reg [7:0]  rx_shift;
    reg        rx_done;          // 1-cycle pulse, rx_byte valid
    reg [7:0]  rx_byte;
    reg        rx_frame_err;     // 1-cycle pulse on bad stop bit

    always @(posedge clk50) begin
        if (rst) begin
            rx_sync <= 2'b11; rx_busy <= 1'b0; rx_cnt <= 16'd0;
            rx_bit <= 4'd0; rx_shift <= 8'd0;
            rx_done <= 1'b0; rx_byte <= 8'd0; rx_frame_err <= 1'b0;
        end else begin
            rx_sync <= {rx_sync[0], uart_rx};
            rx_done <= 1'b0;
            rx_frame_err <= 1'b0;
            if (!rx_busy) begin
                rx_cnt <= 16'd0;
                rx_bit <= 4'd0;
                if (!rx_sync[1]) begin          // start-bit edge seen
                    rx_busy <= 1'b1;
                    rx_cnt  <= DIV/2;           // sample mid-start-bit
                end
            end else if (rx_cnt != 16'd0) begin
                rx_cnt <= rx_cnt - 16'd1;
            end else begin
                rx_cnt <= DIV - 1;
                if (rx_bit == 4'd0) begin
                    if (rx_sync[1]) rx_busy <= 1'b0;  // false start
                    else rx_bit <= 4'd1;
                end else if (rx_bit <= 4'd8) begin
                    rx_shift <= {rx_sync[1], rx_shift[7:1]};
                    rx_bit   <= rx_bit + 4'd1;
                end else begin                  // stop bit
                    rx_busy <= 1'b0;
                    if (rx_sync[1]) begin
                        rx_done <= 1'b1;
                        rx_byte <= rx_shift;
                    end else begin
                        rx_frame_err <= 1'b1;
                    end
                end
            end
        end
    end

    // ---- UART TX: 8N1, valid/ready ---------------------------------
    reg        tx_busy;
    reg [15:0] tx_cnt;
    reg [3:0]  tx_bits;          // bits remaining incl. start/stop
    reg [9:0]  tx_shift;         // {stop, data[7:0], start}
    reg        tx_pin;
    reg        tx_valid;
    reg [7:0]  tx_data;
    wire       tx_ready = !tx_busy;

    assign uart_tx = tx_pin;

    always @(posedge clk50) begin
        if (rst) begin
            tx_busy <= 1'b0; tx_cnt <= 16'd0; tx_bits <= 4'd0;
            tx_shift <= 10'h3FF; tx_pin <= 1'b1;
        end else if (!tx_busy) begin
            tx_pin <= 1'b1;
            tx_cnt <= 16'd0;
            if (tx_valid) begin
                tx_shift <= {1'b1, tx_data, 1'b0};
                tx_bits  <= 4'd10;
                tx_busy  <= 1'b1;
                tx_pin   <= 1'b0;               // start bit
                tx_cnt   <= DIV - 1;
            end
        end else if (tx_cnt != 16'd0) begin
            tx_cnt <= tx_cnt - 16'd1;
        end else begin
            tx_cnt   <= DIV - 1;
            tx_shift <= {1'b1, tx_shift[9:1]};
            tx_bits  <= tx_bits - 4'd1;
            if (tx_bits == 4'd1) begin
                tx_busy <= 1'b0;
                tx_pin  <= 1'b1;                // idle
            end else begin
                tx_pin <= tx_shift[1];
            end
        end
    end

    // ---- banner + echo sequencer -----------------------------------
    // "PIRANHA MEGA138K BRINGUP\r\n" = 26 bytes, index 0..25.
    localparam BANNER_LEN = 26;
    reg [4:0] banner_idx;
    reg       banner_active;
    reg       banner_done;
    reg       echo_pending;
    reg [7:0] echo_byte;

    function [7:0] banner_char;
        input [4:0] idx;
        begin
            case (idx)
                5'd0:  banner_char = "P";
                5'd1:  banner_char = "I";
                5'd2:  banner_char = "R";
                5'd3:  banner_char = "A";
                5'd4:  banner_char = "N";
                5'd5:  banner_char = "H";
                5'd6:  banner_char = "A";
                5'd7:  banner_char = " ";
                5'd8:  banner_char = "M";
                5'd9:  banner_char = "E";
                5'd10: banner_char = "G";
                5'd11: banner_char = "A";
                5'd12: banner_char = "1";
                5'd13: banner_char = "3";
                5'd14: banner_char = "8";
                5'd15: banner_char = "K";
                5'd16: banner_char = " ";
                5'd17: banner_char = "B";
                5'd18: banner_char = "R";
                5'd19: banner_char = "I";
                5'd20: banner_char = "N";
                5'd21: banner_char = "G";
                5'd22: banner_char = "U";
                5'd23: banner_char = "P";
                5'd24: banner_char = 8'h0D;    // CR
                default: banner_char = 8'h0A;  // LF
            endcase
        end
    endfunction

    always @(posedge clk50) begin
        if (rst) begin
            banner_idx    <= 5'd0;
            banner_active <= 1'b1;      // banner on every reset release
            banner_done   <= 1'b0;
            echo_pending  <= 1'b0;
            echo_byte     <= 8'd0;
            tx_valid      <= 1'b0;
            tx_data       <= 8'd0;
        end else begin
            tx_valid <= 1'b0;
            if (rx_done) begin
                if (rx_byte == "?") begin
                    banner_idx    <= 5'd0;
                    banner_active <= 1'b1;
                end else if (!echo_pending) begin
                    echo_pending <= 1'b1;   // 1-deep; faster input drops
                    echo_byte    <= rx_byte;
                end
            end
            if (tx_ready && !tx_valid) begin
                if (banner_active) begin
                    tx_valid <= 1'b1;
                    tx_data  <= banner_char(banner_idx);
                    if (banner_idx == BANNER_LEN - 1) begin
                        banner_active <= 1'b0;
                        banner_done   <= 1'b1;
                        banner_idx    <= 5'd0;
                    end else begin
                        banner_idx <= banner_idx + 5'd1;
                    end
                end else if (echo_pending) begin
                    tx_valid     <= 1'b1;
                    tx_data      <= echo_byte;
                    echo_pending <= 1'b0;
                end
            end
        end
    end

    // ---- LEDs (logical on, inverted onto active-low pins) ----------
    reg [31:0] hb_cnt;
    reg        heartbeat;
    reg [23:0] rx_led_cnt;       // activity stretch, ~0.33 s at 50 MHz
    reg [23:0] tx_led_cnt;

    always @(posedge clk50) begin
        if (rst) begin
            hb_cnt <= 32'd0; heartbeat <= 1'b0;
            rx_led_cnt <= 24'd0; tx_led_cnt <= 24'd0;
        end else begin
            if (hb_cnt >= HEARTBEAT_CYCLES - 1) begin
                hb_cnt    <= 32'd0;
                heartbeat <= ~heartbeat;
            end else begin
                hb_cnt <= hb_cnt + 32'd1;
            end
            if (rx_done || rx_frame_err) rx_led_cnt <= 24'hFFFFFF;
            else if (rx_led_cnt != 24'd0) rx_led_cnt <= rx_led_cnt - 24'd1;
            if (tx_busy) tx_led_cnt <= 24'hFFFFFF;
            else if (tx_led_cnt != 24'd0) tx_led_cnt <= tx_led_cnt - 24'd1;
        end
    end

    wire [3:0] led_on = {banner_done,
                         (tx_led_cnt != 24'd0),
                         (rx_led_cnt != 24'd0),
                         heartbeat};
    assign led = ~led_on;
endmodule
