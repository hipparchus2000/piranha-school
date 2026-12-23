// UART 8N1, parameterized baud (default 115200 at 50 MHz).
// RX: 2-flop synchronizer, mid-bit sampling, framing-error pulse,
//     byte held under rx_valid until rx_ready (overrun flagged if a
//     new byte completes while the previous is unconsumed; the new
//     byte is dropped, never silently merged).
// TX: valid/ready byte input, tx_busy while shifting.
`timescale 1ns/1ps
module uart_rx #(
    parameter CLK_HZ = 50000000,
    parameter BAUD   = 115200
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx_pin,
    output reg        rx_valid,
    input  wire       rx_ready,
    output reg  [7:0] rx_data,
    output reg        framing_err,   // 1-cycle pulse
    output reg        overrun_err    // 1-cycle pulse
);
    localparam DIV = (CLK_HZ + BAUD/2) / BAUD;   // clocks per bit
    localparam DW  = (DIV > 65535) ? 24 : 16;
    reg [1:0] sync;
    always @(posedge clk) begin
        if (rst) sync <= 2'b11; else sync <= {sync[0], rx_pin};
    end
    wire rx = sync[1];

    localparam S_IDLE=2'd0, S_START=2'd1, S_DATA=2'd2, S_STOP=2'd3;
    reg [1:0] state;
    reg [DW-1:0] cnt;
    reg [2:0] bit_idx;
    reg [7:0] shreg;
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; cnt <= 0; bit_idx <= 0; shreg <= 0;
            rx_valid <= 1'b0; rx_data <= 0;
            framing_err <= 1'b0; overrun_err <= 1'b0;
        end else begin
            framing_err <= 1'b0; overrun_err <= 1'b0;
            if (rx_valid && rx_ready) rx_valid <= 1'b0;
            case (state)
                S_IDLE: if (!rx) begin cnt <= 0; state <= S_START; end
                S_START: begin
                    if (cnt == (DIV/2 - 1)) begin
                        cnt <= 0;
                        if (!rx) begin bit_idx <= 0; state <= S_DATA; end
                        else state <= S_IDLE;      // false start / glitch
                    end else cnt <= cnt + 1'b1;
                end
                S_DATA: begin
                    if (cnt == DIV-1) begin
                        cnt <= 0;
                        shreg[bit_idx] <= rx;
                        if (bit_idx == 3'd7) state <= S_STOP;
                        else bit_idx <= bit_idx + 1'b1;
                    end else cnt <= cnt + 1'b1;
                end
                S_STOP: begin
                    if (cnt == DIV-1) begin
                        cnt <= 0; state <= S_IDLE;
                        if (!rx) framing_err <= 1'b1;
                        else if (rx_valid && !rx_ready) overrun_err <= 1'b1;
                        else begin rx_data <= shreg; rx_valid <= 1'b1; end
                    end else cnt <= cnt + 1'b1;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

module uart_tx #(
    parameter CLK_HZ = 50000000,
    parameter BAUD   = 115200
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       tx_valid,
    output wire       tx_ready,
    input  wire [7:0] tx_data,
    output reg        tx_pin,
    output wire       tx_busy
);
    localparam DIV = (CLK_HZ + BAUD/2) / BAUD;
    localparam DW  = (DIV > 65535) ? 24 : 16;
    reg [9:0] shreg;            // stop, data[7:0], start
    reg [3:0] bits_left;
    reg [DW-1:0] cnt;
    assign tx_busy  = (bits_left != 0);
    assign tx_ready = !tx_busy;
    always @(posedge clk) begin
        if (rst) begin
            shreg <= 10'h3FF; bits_left <= 0; cnt <= 0; tx_pin <= 1'b1;
        end else if (!tx_busy) begin
            tx_pin <= 1'b1; cnt <= 0;
            if (tx_valid) begin
                shreg <= {1'b1, tx_data, 1'b0};
                bits_left <= 4'd10;
                tx_pin <= 1'b0;
            end
        end else if (cnt == DIV-1) begin
            cnt <= 0;
            shreg <= {1'b1, shreg[9:1]};
            tx_pin <= shreg[1];
            bits_left <= bits_left - 1'b1;
            if (bits_left == 4'd1) tx_pin <= 1'b1;
        end else cnt <= cnt + 1'b1;
    end
endmodule
