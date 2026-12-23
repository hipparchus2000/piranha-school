// Descriptor FIFO/queue between host controller and piranha_cluster.
// Push side: 256-bit descriptors from DESC frames. Pop side drives the
// cluster's desc_valid/desc_ready port; desc_done pulses from the
// cluster are counted. Queue-full is reported to the host (error 6),
// never silently dropped.
`timescale 1ns/1ps
module desc_queue #(
    parameter DEPTH = 16           // power of two
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         push_valid,
    output wire         push_ready,
    input  wire [255:0] push_desc,
    output wire         cl_desc_valid,
    input  wire         cl_desc_ready,
    output wire [255:0] cl_desc,
    input  wire         cl_desc_done,
    output wire [31:0]  level,
    output wire         empty,
    output reg  [31:0]  pushed_count,
    output reg  [31:0]  done_count
);
    wire full;
    sync_fifo #(.WIDTH(256), .DEPTH(DEPTH)) fifo (
        .clk(clk), .rst(rst),
        .wr_en(push_valid && push_ready), .wr_data(push_desc), .full(full),
        .rd_en(cl_desc_valid && cl_desc_ready), .rd_data(cl_desc),
        .empty(empty), .level(level)
    );
    assign push_ready    = !full;
    assign cl_desc_valid = !empty;
    always @(posedge clk) begin
        if (rst) begin pushed_count <= 0; done_count <= 0; end
        else begin
            if (push_valid && push_ready) pushed_count <= pushed_count + 1'b1;
            if (cl_desc_done) done_count <= done_count + 1'b1;
        end
    end
endmodule
