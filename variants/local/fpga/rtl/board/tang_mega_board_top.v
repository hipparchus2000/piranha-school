// Tang Mega 138K board top (pre-Gowin slice): reset synchronizer,
// UART host link (115200 default), framed host protocol + controller,
// descriptor queue, piranha_cluster, DDR adapter (abstract user IF),
// SD SPI host streaming into DDR, status LEDs/counters.
//
// NO pin assignments, NO DDR PHY, NO clock generation claimed: clk50,
// uart, led, defect_mask, DDR and SD ports are abstract board-facing
// signals to be bound at Gowin bring-up with the board in hand.
// Tile-count fallback: NTILE is a parameter (1/2/4/8; descriptor
// tile_mask is 8-bit in this slice, so NTILE<=8). Default 8x16 is
// the Mega design point; smaller values are the fallback ladder if
// fit/timing at PnR says so. No LUT/Fmax claim is made here.
`timescale 1ns/1ps
module tang_mega_board_top #(
    parameter NTILE        = 8,
    parameter LANES        = 16,
    parameter WDEPTH       = 1024,
    parameter ADEPTH       = 256,
    parameter CLK_HZ       = 50000000,
    parameter BAUD         = 115200,
    parameter MAX_PAYLOAD  = 512,
    parameter DESC_DEPTH   = 16,
    parameter DDR_BYTES    = 32'h10000000,
    parameter WAIT_TIMEOUT = 50000000
) (
    input  wire        clk50,
    input  wire        rst_n,
    input  wire        uart_rx,
    output wire        uart_tx,
    output wire [7:0]  led,
    input  wire [7:0]  defect_mask,
    // abstract DDR user interface (see ddr_adapter.v contract)
    output wire        ddr_req_valid,
    input  wire        ddr_req_ready,
    output wire        ddr_req_write,
    output wire [31:0] ddr_req_addr,
    output wire [7:0]  ddr_req_beats,
    output wire        ddr_wvalid,
    input  wire        ddr_wready,
    output wire [255:0] ddr_wdata,
    output wire [31:0] ddr_wstrb,
    output wire        ddr_wlast,
    input  wire        ddr_rvalid,
    output wire        ddr_rready,
    input  wire [255:0] ddr_rdata,
    input  wire        ddr_rlast,
    input  wire        ddr_rerr,
    input  wire        ddr_rsp_valid,
    input  wire        ddr_rsp_err,
    // abstract SD SPI pins
    output wire        sd_sclk,
    output wire        sd_mosi,
    input  wire        sd_miso,
    output wire        sd_cs_n,
    // status counters / observability
    output wire [15:0] desc_done_count,
    output wire [15:0] err_total,
    output wire [7:0]  tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch
);
    wire clk = clk50;
    wire rst;
    reset_sync #(.STAGES(2)) u_rst (.clk(clk), .rst_n_in(rst_n), .rst_out(rst));

    // ---- UART ----
    wire       urx_valid, urx_ready, framing_err, overrun_err;
    wire [7:0] urx_data;
    wire       utx_valid, utx_ready, utx_busy;
    wire [7:0] utx_data;
    uart_rx #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_urx (
        .clk(clk), .rst(rst), .rx_pin(uart_rx),
        .rx_valid(urx_valid), .rx_ready(urx_ready), .rx_data(urx_data),
        .framing_err(framing_err), .overrun_err(overrun_err));
    uart_tx #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_utx (
        .clk(clk), .rst(rst), .tx_valid(utx_valid), .tx_ready(utx_ready),
        .tx_data(utx_data), .tx_pin(uart_tx), .tx_busy(utx_busy));

    // ---- host protocol ----
    wire        frm_valid, frm_ack;
    wire [7:0]  frm_op;
    wire [15:0] frm_len, pl_rd_addr;
    wire [7:0]  pl_rd_data;
    wire        rsp_valid, rsp_ready, rsp_byte_valid, rsp_byte_ready, rsp_done;
    wire [7:0]  rsp_op, rsp_byte_data;
    wire [15:0] rsp_len, proto_err_count, proto_frame_count;
    host_proto #(.MAX_PAYLOAD(MAX_PAYLOAD)) u_proto (
        .clk(clk), .rst(rst),
        .rx_valid(urx_valid), .rx_ready(urx_ready), .rx_data(urx_data),
        .tx_valid(utx_valid), .tx_ready(utx_ready), .tx_data(utx_data),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready),
        .rsp_op(rsp_op), .rsp_len(rsp_len),
        .rsp_byte_valid(rsp_byte_valid), .rsp_byte_ready(rsp_byte_ready),
        .rsp_byte_data(rsp_byte_data), .rsp_done(rsp_done),
        .err_count(proto_err_count), .frame_count(proto_frame_count));

    // ---- descriptor queue + cluster ----
    wire        desc_push_valid, desc_push_ready, cl_desc_valid, cl_desc_ready;
    wire [255:0] desc_push_data, cl_desc;
    wire        cl_desc_done;
    wire [7:0]  cl_desc_event;
    wire [31:0] desc_level, desc_pushed, desc_done32;
    wire        desc_empty;
    desc_queue #(.DEPTH(DESC_DEPTH)) u_dq (
        .clk(clk), .rst(rst),
        .push_valid(desc_push_valid), .push_ready(desc_push_ready),
        .push_desc(desc_push_data),
        .cl_desc_valid(cl_desc_valid), .cl_desc_ready(cl_desc_ready),
        .cl_desc(cl_desc), .cl_desc_done(cl_desc_done),
        .level(desc_level), .empty(desc_empty),
        .pushed_count(desc_pushed), .done_count(desc_done32));
    assign desc_done_count = desc_done32[15:0];

    wire        cl_mem_req_valid, cl_mem_req_ready, cl_mem_rsp_valid;
    wire [63:0] cl_mem_req_addr, cl_mem_rsp_data;
    wire [NTILE-1:0] tile_busy_i;
    wire        barrier_done, mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [7:0]  active_expert;
    wire signed [31:0] acc_out;
    wire        mesh_in_ready, mesh_out_valid;
    wire [31:0] mesh_out_data;
    piranha_cluster #(.NTILE(NTILE), .LANES(LANES),
                      .WDEPTH(WDEPTH), .ADEPTH(ADEPTH)) u_cluster (
        .clk(clk), .rst(rst),
        .desc_valid(cl_desc_valid), .desc_ready(cl_desc_ready),
        .desc(cl_desc), .desc_done(cl_desc_done), .desc_event(cl_desc_event),
        .mem_req_valid(cl_mem_req_valid), .mem_req_ready(cl_mem_req_ready),
        .mem_req_addr(cl_mem_req_addr),
        .mem_rsp_valid(cl_mem_rsp_valid), .mem_rsp_data(cl_mem_rsp_data),
        .defect_mask_in(defect_mask[NTILE-1:0]), .tile_busy(tile_busy_i),
        .barrier_epoch(barrier_epoch), .barrier_done(barrier_done),
        .reduce_result(reduce_result),
        .acc_tile_sel(3'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert));
    assign tile_busy = tile_busy_i;  // zero-extends when NTILE<8

    // ---- SD host + SD->DDR address counter ----
    wire        sd_init_start, sd_read_start, sd_busy, sd_ready, sd_done;
    wire        sd_err, sd_ccs, sd_rd_valid, sd_rd_ready, sd_block_done;
    wire [7:0]  sd_err_code, sd_rd_data;
    wire [31:0] sd_lba, sd_ddr_base;
    wire [15:0] sd_count;
    sd_spi_host #(.CLK_HZ(CLK_HZ)) u_sd (
        .clk(clk), .rst(rst),
        .init_start(sd_init_start), .read_start(sd_read_start),
        .read_lba(sd_lba), .read_count(sd_count),
        .busy(sd_busy), .ready(sd_ready), .done(sd_done),
        .err(sd_err), .err_code(sd_err_code), .ccs(sd_ccs),
        .rd_valid(sd_rd_valid), .rd_ready(sd_rd_ready), .rd_data(sd_rd_data),
        .rd_block_done(sd_block_done),
        .spi_sclk(sd_sclk), .spi_mosi(sd_mosi), .spi_miso(sd_miso),
        .spi_cs_n(sd_cs_n));

    reg [31:0] sdw_base_r, sdw_cnt, sdw_total;
    wire       sdw_valid, sdw_ready, sdw_idle, sdw_err;
    always @(posedge clk) begin
        if (rst) begin sdw_base_r <= 0; sdw_cnt <= 0; sdw_total <= 0; end
        else if (sd_read_start) begin
            sdw_base_r <= sd_ddr_base; sdw_cnt <= 0;
            sdw_total <= {sd_count, 9'b0};
        end else if (sdw_valid && sdw_ready) sdw_cnt <= sdw_cnt + 1'b1;
    end
    assign sdw_valid  = sd_rd_valid;
    assign sd_rd_ready = sdw_ready;
    wire [31:0] sdw_addr = sdw_base_r + sdw_cnt;
    wire        sdw_last = (sdw_cnt + 1'b1 >= sdw_total);

    // ---- DDR adapter ----
    wire        ld_valid, ld_ready, ld_last, ld_idle, ld_err;
    wire [31:0] ld_addr;
    wire [7:0]  ld_data;
    wire        ddr_busy;
    wire [31:0] stage_level;
    wire [15:0] ddr_err_count;
    ddr_adapter #(.DDR_BYTES(DDR_BYTES)) u_ddr (
        .clk(clk), .rst(rst),
        .cl_req_valid(cl_mem_req_valid), .cl_req_ready(cl_mem_req_ready),
        .cl_req_addr(cl_mem_req_addr),
        .cl_rsp_valid(cl_mem_rsp_valid), .cl_rsp_data(cl_mem_rsp_data),
        .ld_valid(ld_valid), .ld_ready(ld_ready), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(ld_idle),
        .ld_err(ld_err),
        .sdw_valid(sdw_valid), .sdw_ready(sdw_ready), .sdw_addr(sdw_addr),
        .sdw_data(sd_rd_data), .sdw_last(sdw_last), .sdw_idle(sdw_idle),
        .sdw_err(sdw_err),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(ddr_req_ready),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(ddr_wready),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb), .ddr_wlast(ddr_wlast),
        .ddr_rvalid(ddr_rvalid), .ddr_rready(ddr_rready),
        .ddr_rdata(ddr_rdata), .ddr_rlast(ddr_rlast), .ddr_rerr(ddr_rerr),
        .ddr_rsp_valid(ddr_rsp_valid), .ddr_rsp_err(ddr_rsp_err),
        .busy(ddr_busy), .stage_level(stage_level),
        .err_count(ddr_err_count));

    // ---- board controller ----
    wire        ctrl_busy;
    wire [15:0] ctrl_err_count;
    wire [31:0] load_total_bytes;
    board_ctrl #(.NTILE(NTILE), .LANES(LANES), .WDEPTH(WDEPTH),
                 .ADEPTH(ADEPTH), .MAX_PAYLOAD(MAX_PAYLOAD),
                 .DDR_BYTES(DDR_BYTES), .WAIT_TIMEOUT(WAIT_TIMEOUT)) u_ctrl (
        .clk(clk), .rst(rst),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready),
        .rsp_op(rsp_op), .rsp_len(rsp_len),
        .rsp_byte_valid(rsp_byte_valid), .rsp_byte_ready(rsp_byte_ready),
        .rsp_byte_data(rsp_byte_data), .rsp_done(rsp_done),
        .desc_push_valid(desc_push_valid), .desc_push_ready(desc_push_ready),
        .desc_push_data(desc_push_data), .desc_level(desc_level),
        .desc_pushed(desc_pushed), .desc_done_count(desc_done32),
        .tile_busy_mask(tile_busy), .barrier_epoch(barrier_epoch),
        .reduce_result(reduce_result), .defect_mask(defect_mask),
        .ld_valid(ld_valid), .ld_ready(ld_ready), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(ld_idle),
        .sd_init_start(sd_init_start), .sd_read_start(sd_read_start),
        .sd_lba(sd_lba), .sd_count(sd_count), .sd_ddr_base(sd_ddr_base),
        .sd_busy(sd_busy), .sd_ready(sd_ready), .sd_done(sd_done),
        .sd_err(sd_err), .sd_err_code(sd_err_code), .sd_ccs(sd_ccs),
        .sdw_idle(sdw_idle),
        .ddr_busy(ddr_busy), .ddr_err_count(ddr_err_count),
        .proto_err_count(proto_err_count),
        .ctrl_busy(ctrl_busy), .ctrl_err_count(ctrl_err_count),
        .load_total_bytes(load_total_bytes));

    // ---- LEDs / counters ----
    reg [25:0] heartbeat;
    always @(posedge clk) begin
        if (rst) heartbeat <= 0; else heartbeat <= heartbeat + 1'b1;
    end
    assign err_total = proto_err_count + ctrl_err_count + ddr_err_count;
    assign led = {utx_busy, (err_total != 0), (|tile_busy), !desc_empty,
                  ctrl_busy, ddr_busy, sd_ready, heartbeat[25]};
endmodule
