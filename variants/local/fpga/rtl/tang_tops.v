// Tang Nano 9K top (GW1NR-9) — optional tile smoke test only.
// Demoted 23 Dec 2026; Nano-fit optimisation stopped, top preserved.
// 2 tiles x 8 MAC (Nano-sized; 4x16 does not fit 8,640 LUT, see README),
// one cluster. Host interface is
// abstract pins (descriptor + memory ports) for synthesis sizing; board
// pinout / UART / DDR integration is a later slice and needs the board
// in hand. No hardware claim: this file has not run on a board.
`timescale 1ns/1ps
module tang_nano_top (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        desc_valid,
    output wire        desc_ready,
    input  wire [255:0] desc,
    output wire        desc_done,
    output wire        mem_req_valid,
    output wire [63:0] mem_req_addr,
    input  wire        mem_rsp_valid,
    input  wire [63:0] mem_rsp_data,
    input  wire [1:0]  defect_mask,
    output wire [1:0]  tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch
);
    wire [7:0] desc_event;
    wire barrier_done, mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [7:0] active_expert;
    wire signed [31:0] acc_out;
    wire mesh_in_ready, mesh_out_valid;
    wire [31:0] mesh_out_data;

    piranha_cluster #(.NTILE(2), .LANES(8), .WDEPTH(256), .ADEPTH(64)) cluster (
        .clk(clk), .rst(~rst_n),
        .desc_valid(desc_valid), .desc_ready(desc_ready), .desc(desc),
        .desc_done(desc_done), .desc_event(desc_event),
        .mem_req_valid(mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask_in(defect_mask), .tile_busy(tile_busy),
        .barrier_epoch(barrier_epoch), .barrier_done(barrier_done),
        .reduce_result(reduce_result),
        .acc_tile_sel(3'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert)
    );
endmodule

// Tang Mega 138K primary local target: 8 tiles in this slice
// (descriptor mask is 8-bit; wider masks are a later slice).
// Synthesis sizing only; no board/Fmax/tok/s claim without Gowin PnR
// and hardware measurement.
module tang_mega_top (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        desc_valid,
    output wire        desc_ready,
    input  wire [255:0] desc,
    output wire        desc_done,
    output wire        mem_req_valid,
    output wire [63:0] mem_req_addr,
    input  wire        mem_rsp_valid,
    input  wire [63:0] mem_rsp_data,
    input  wire [7:0]  defect_mask,
    output wire [7:0]  tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch
);
    wire [7:0] desc_event;
    wire barrier_done, mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [7:0] active_expert;
    wire signed [31:0] acc_out;
    wire mesh_in_ready, mesh_out_valid;
    wire [31:0] mesh_out_data;

    piranha_cluster #(.NTILE(8), .LANES(16), .WDEPTH(1024), .ADEPTH(256)) cluster (
        .clk(clk), .rst(~rst_n),
        .desc_valid(desc_valid), .desc_ready(desc_ready), .desc(desc),
        .desc_done(desc_done), .desc_event(desc_event),
        .mem_req_valid(mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask_in(defect_mask), .tile_busy(tile_busy),
        .barrier_epoch(barrier_epoch), .barrier_done(barrier_done),
        .reduce_result(reduce_result),
        .acc_tile_sel(3'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert)
    );
endmodule
