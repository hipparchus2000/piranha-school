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
        .acc_tile_sel(5'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert)
    );
endmodule

// Tang Mega 138K primary local target: 8 tiles in this slice
// (board ports 8-bit; cluster/controller descriptor mask is
// 32-bit wide-mask for NTILE<=32 variants). The full board path
// with controller/layer/vector is tang_mega_board_top.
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
        .acc_tile_sel(5'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert)
    );
endmodule

// Cluster scaling tops for Gowin/Yosys resource trials at NTILE
// 16/32 (abstract descriptor/memory ports, wide 32-bit mask;
// NOT board tops -- board defect/busy ports are 8-bit, NTILE<=8).
// NTILE=64 is two 32-tile clusters (descriptor mask is 32-bit),
// not a single cluster parameter. Synthesis sizing only.
module piranha_cluster_scale_top #(
    parameter NTILE = 16
) (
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
    input  wire [NTILE-1:0] defect_mask,
    output wire [NTILE-1:0] tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch
);
    wire [7:0] desc_event, desc_err_code, vec_stage, active_expert;
    wire desc_error, barrier_done, mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [15:0] vec_count;
    wire [31:0] vec_checksum;
    wire signed [31:0] acc_out;
    wire mesh_in_ready, mesh_out_valid;
    wire [31:0] mesh_out_data;
    piranha_cluster #(.NTILE(NTILE), .LANES(16),
                      .WDEPTH(1024), .ADEPTH(256)) cluster (
        .clk(clk), .rst(~rst_n),
        .desc_valid(desc_valid), .desc_ready(desc_ready), .desc(desc),
        .desc_done(desc_done), .desc_event(desc_event),
        .desc_error(desc_error), .desc_err_code(desc_err_code),
        .mem_req_valid(mem_req_valid), .mem_req_ready(1'b1),
        .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask_in(defect_mask), .tile_busy(tile_busy),
        .barrier_epoch(barrier_epoch), .barrier_done(barrier_done),
        .reduce_result(reduce_result),
        .acc_tile_sel(5'b0), .acc_batch_sel(3'b0), .acc_out(acc_out),
        .mesh_in_valid(1'b0), .mesh_in_ready(mesh_in_ready),
        .mesh_in_data(32'b0),
        .mesh_out_valid(mesh_out_valid), .mesh_out_ready(1'b1),
        .mesh_out_data(mesh_out_data),
        .vec_stage(vec_stage), .vec_count(vec_count),
        .vec_checksum(vec_checksum),
        .mode_prefill(mode_prefill), .mode_weight_stationary(mode_ws),
        .kv_base(kv_base), .active_expert(active_expert));
endmodule
module piranha_cluster_ntile16_top (
    input wire clk, input wire rst_n, input wire desc_valid,
    output wire desc_ready, input wire [255:0] desc,
    output wire desc_done, output wire mem_req_valid,
    output wire [63:0] mem_req_addr, input wire mem_rsp_valid,
    input wire [63:0] mem_rsp_data, input wire [15:0] defect_mask,
    output wire [15:0] tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch);
    piranha_cluster_scale_top #(.NTILE(16)) u (
        .clk(clk), .rst_n(rst_n), .desc_valid(desc_valid),
        .desc_ready(desc_ready), .desc(desc), .desc_done(desc_done),
        .mem_req_valid(mem_req_valid), .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask(defect_mask), .tile_busy(tile_busy),
        .reduce_result(reduce_result), .barrier_epoch(barrier_epoch));
endmodule
module piranha_cluster_ntile32_top (
    input wire clk, input wire rst_n, input wire desc_valid,
    output wire desc_ready, input wire [255:0] desc,
    output wire desc_done, output wire mem_req_valid,
    output wire [63:0] mem_req_addr, input wire mem_rsp_valid,
    input wire [63:0] mem_rsp_data, input wire [31:0] defect_mask,
    output wire [31:0] tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch);
    piranha_cluster_scale_top #(.NTILE(32)) u (
        .clk(clk), .rst_n(rst_n), .desc_valid(desc_valid),
        .desc_ready(desc_ready), .desc(desc), .desc_done(desc_done),
        .mem_req_valid(mem_req_valid), .mem_req_addr(mem_req_addr),
        .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
        .defect_mask(defect_mask), .tile_busy(tile_busy),
        .reduce_result(reduce_result), .barrier_epoch(barrier_epoch));
endmodule
