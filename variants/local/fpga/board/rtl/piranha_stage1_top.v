// Stage-1 physical top: full host/cluster design behind the same
// evidenced Tang Mega pins as the bring-up top. DDR and SD are tied
// off in this stage (no Gowin DDR3 IP, no SD CS pin evidence yet):
// HELLO/STATUS/DESC/RUN/PROMPT work over UART; LOAD_MODEL/SD ops
// time out honestly rather than pretending memory exists.
// NTILE fallback ladder 1/2/4/8 (descriptor tile mask is 8-bit).
`timescale 1ns/1ps
module piranha_stage1_top #(
    parameter NTILE = 8,
    parameter LANES = 16
) (
    input  wire       clk50,
    input  wire       rst_n,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire [3:0] led
);
    wire [7:0] led8;
    wire [15:0] desc_done_count, err_total, barrier_epoch;
    wire [7:0] tile_busy;
    wire signed [31:0] reduce_result;
    wire ddr_req_valid, ddr_req_write, ddr_wvalid, ddr_wlast, ddr_rready;
    wire [31:0] ddr_req_addr, ddr_wstrb;
    wire [7:0] ddr_req_beats;
    wire [255:0] ddr_wdata;
    wire sd_sclk, sd_mosi, sd_cs_n;

    tang_mega_board_top #(
        .NTILE(NTILE), .LANES(LANES),
        .WAIT_TIMEOUT(5000000)  // 0.1 s at 50 MHz: tied-off ops fail fast
    ) u_board (
        .clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx),
        .led(led8), .defect_mask(8'b0),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(1'b0),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(1'b0),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb),
        .ddr_wlast(ddr_wlast),
        .ddr_rvalid(1'b0), .ddr_rready(ddr_rready),
        .ddr_rdata(256'b0), .ddr_rlast(1'b0), .ddr_rerr(1'b0),
        .ddr_rsp_valid(1'b0), .ddr_rsp_err(1'b0),
        .sd_sclk(sd_sclk), .sd_mosi(sd_mosi), .sd_miso(1'b1),
        .sd_cs_n(sd_cs_n),
        .desc_done_count(desc_done_count), .err_total(err_total),
        .tile_busy(tile_busy), .reduce_result(reduce_result),
        .barrier_epoch(barrier_epoch));

    // PMOD LEDs are active-low; board top led[0]=heartbeat,
    // led[1]=sd_ready (never in stage 1), led[2]=ddr_busy,
    // led[3]=ctrl_busy. Show heartbeat/error/tile/ctrl instead.
    assign led = ~{led8[3], led8[5], led8[6], led8[0]};
endmodule

// Fallback-ladder tops for Gowin top-module selection (no parameter
// override syntax assumed): pick NTILE by top module name.
module piranha_stage1_ntile1_top (
    input wire clk50, input wire rst_n, input wire uart_rx,
    output wire uart_tx, output wire [3:0] led);
    piranha_stage1_top #(.NTILE(1)) u (.clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led));
endmodule
module piranha_stage1_ntile2_top (
    input wire clk50, input wire rst_n, input wire uart_rx,
    output wire uart_tx, output wire [3:0] led);
    piranha_stage1_top #(.NTILE(2)) u (.clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led));
endmodule
module piranha_stage1_ntile4_top (
    input wire clk50, input wire rst_n, input wire uart_rx,
    output wire uart_tx, output wire [3:0] led);
    piranha_stage1_top #(.NTILE(4)) u (.clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led));
endmodule
