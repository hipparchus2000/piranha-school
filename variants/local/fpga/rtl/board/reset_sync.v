// Reset synchronizer: asynchronous assert, synchronous deassert.
// rst_n_in is the (abstract) board reset pin; rst_out is active-high
// for the rest of the design. No pin assignment is claimed here.
`timescale 1ns/1ps
module reset_sync #(
    parameter STAGES = 2
) (
    input  wire clk,
    input  wire rst_n_in,
    output wire rst_out
);
    reg [STAGES-1:0] sh;
    always @(posedge clk or negedge rst_n_in) begin
        if (!rst_n_in) sh <= {STAGES{1'b1}};
        else           sh <= {sh[STAGES-2:0], 1'b0};
    end
    assign rst_out = sh[STAGES-1];
endmodule
