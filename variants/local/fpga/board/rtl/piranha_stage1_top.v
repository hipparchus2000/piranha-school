// Stage-1 physical top: full host/cluster/layer/vector design
// behind the same evidenced Tang Mega pins as the bring-up top.
//
// Memory: no Gowin DDR3 IP yet, so the DDR user interface binds to
// on-chip SRAM (ddr_sram, DDR_SRAM_BYTES, default 32 KiB) -- enough
// for host-loaded layer slices (LOAD_MODEL + LAYER end to end),
// not a full model. DDR_SRAM_BYTES=0 ties the interface off (the
// old behaviour: LOAD/LAYER memory ops time out honestly). SD is
// tied off (no SD CS pin evidence yet): SD ops error/time out.
// NTILE fallback ladder 1/2/4/8: board defect/busy ports are
// 8-bit, so this top is NTILE<=8; the descriptor/controller/
// cluster path itself carries a 32-bit wide tile mask for
// NTILE<=32 variants (docs/DESCRIPTOR-ISA.md).
`timescale 1ns/1ps
module piranha_stage1_top #(
    parameter NTILE = 8,
    parameter LANES = 16,
    parameter CLK_HZ = 50000000,
    parameter BAUD = 115200,
    parameter WAIT_TIMEOUT = 5000000,  // 0.1 s at 50 MHz
    parameter DDR_SRAM_BYTES = 32768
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
    wire ddr_req_ready, ddr_wready, ddr_rvalid, ddr_rlast, ddr_rerr;
    wire [255:0] ddr_rdata;
    wire ddr_rsp_valid, ddr_rsp_err;
    wire sd_sclk, sd_mosi, sd_cs_n;
    wire [7:0] desc_err_code, vec_stage, layer_stage, ctrl_err_code;
    wire [15:0] vec_count, layer_steps, ctrl_status, ctrl_issued;
    wire [15:0] ctrl_completed, vec_op_count, kv_beat_count;
    wire [31:0] vec_checksum, vec_unit_checksum;
    wire [63:0] last_kv_addr;
    wire layer_busy, layer_err, vec_busy, vec_err;
    wire [3:0] vec_last_op;

    tang_mega_board_top #(
        .NTILE(NTILE), .LANES(LANES), .CLK_HZ(CLK_HZ), .BAUD(BAUD),
        .DDR_BYTES(DDR_SRAM_BYTES ? DDR_SRAM_BYTES : 32'h10000000),
        .WAIT_TIMEOUT(WAIT_TIMEOUT)
    ) u_board (
        .clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx),
        .led(led8), .defect_mask(8'b0),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(ddr_req_ready),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(ddr_wready),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb),
        .ddr_wlast(ddr_wlast),
        .ddr_rvalid(ddr_rvalid), .ddr_rready(ddr_rready),
        .ddr_rdata(ddr_rdata), .ddr_rlast(ddr_rlast),
        .ddr_rerr(ddr_rerr),
        .ddr_rsp_valid(ddr_rsp_valid), .ddr_rsp_err(ddr_rsp_err),
        .sd_sclk(sd_sclk), .sd_mosi(sd_mosi), .sd_miso(1'b1),
        .sd_cs_n(sd_cs_n),
        .desc_done_count(desc_done_count), .err_total(err_total),
        .tile_busy(tile_busy), .reduce_result(reduce_result),
        .barrier_epoch(barrier_epoch),
        .desc_err_code(desc_err_code), .vec_stage(vec_stage),
        .vec_count(vec_count), .vec_checksum(vec_checksum),
        .layer_busy(layer_busy), .layer_err(layer_err),
        .layer_stage(layer_stage), .layer_steps(layer_steps),
        .ctrl_status(ctrl_status), .ctrl_err_code(ctrl_err_code),
        .ctrl_issued(ctrl_issued), .ctrl_completed(ctrl_completed),
        .vec_busy(vec_busy), .vec_err(vec_err),
        .vec_last_op(vec_last_op), .vec_op_count(vec_op_count),
        .vec_unit_checksum(vec_unit_checksum),
        .kv_beat_count(kv_beat_count), .last_kv_addr(last_kv_addr));

    generate
        if (DDR_SRAM_BYTES != 0) begin : g_sram
            // WAW for 32 KiB; keep in step with DDR_SRAM_BYTES
            ddr_sram #(.BYTES(DDR_SRAM_BYTES),
                       .WAW(DDR_SRAM_BYTES == 32768 ? 10 :
                            DDR_SRAM_BYTES == 16384 ? 9 :
                            DDR_SRAM_BYTES == 65536 ? 11 : 10)) u_sram (
                .clk(clk50), .rst(!rst_n),
                .req_valid(ddr_req_valid), .req_ready(ddr_req_ready),
                .req_write(ddr_req_write), .req_addr(ddr_req_addr),
                .req_beats(ddr_req_beats),
                .wvalid(ddr_wvalid), .wready(ddr_wready),
                .wdata(ddr_wdata), .wstrb(ddr_wstrb),
                .wlast(ddr_wlast),
                .rvalid(ddr_rvalid), .rready(ddr_rready),
                .rdata(ddr_rdata), .rlast(ddr_rlast), .rerr(ddr_rerr),
                .rsp_valid(ddr_rsp_valid), .rsp_err(ddr_rsp_err));
        end else begin : g_tieoff
            assign ddr_req_ready = 1'b0;
            assign ddr_wready = 1'b0;
            assign ddr_rvalid = 1'b0;
            assign ddr_rdata = 256'b0;
            assign ddr_rlast = 1'b0;
            assign ddr_rerr = 1'b0;
            assign ddr_rsp_valid = 1'b0;
            assign ddr_rsp_err = 1'b0;
        end
    endgenerate

    // PMOD LEDs are active-low; board top led[0]=heartbeat,
    // led[3]=board/layer busy, led[5]=error, led[6]=tile/vec busy.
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
