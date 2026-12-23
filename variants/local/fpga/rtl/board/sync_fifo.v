// Synchronous FIFO, power-of-two depth, first-word fall-through read
// (rd_data valid whenever !empty). Simultaneous push/pop supported.
`timescale 1ns/1ps
module sync_fifo #(
    parameter WIDTH = 8,
    parameter DEPTH = 16           // must be a power of two >= 2
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             wr_en,
    input  wire [WIDTH-1:0] wr_data,
    output wire             full,
    input  wire             rd_en,
    output wire [WIDTH-1:0] rd_data,
    output wire             empty,
    output reg  [31:0]      level
);
    localparam AW = (DEPTH > 32768) ? 16 : (DEPTH > 16384) ? 15 :
                    (DEPTH > 8192)  ? 14 : (DEPTH > 4096)  ? 13 :
                    (DEPTH > 2048)  ? 12 : (DEPTH > 1024)  ? 11 :
                    (DEPTH > 512)   ? 10 : (DEPTH > 256)   ? 9  :
                    (DEPTH > 128)   ? 8  : (DEPTH > 64)    ? 7  :
                    (DEPTH > 32)    ? 6  : (DEPTH > 16)    ? 5  :
                    (DEPTH > 8)     ? 4  : (DEPTH > 4)     ? 3  :
                    (DEPTH > 2)     ? 2  : 1;
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [AW-1:0] wptr, rptr;
    assign full    = (level == DEPTH);
    assign empty   = (level == 0);
    assign rd_data = mem[rptr];
    wire do_wr = wr_en && (!full || rd_en);
    wire do_rd = rd_en && !empty;
    always @(posedge clk) begin
        if (rst) begin
            wptr <= {AW{1'b0}}; rptr <= {AW{1'b0}}; level <= 32'b0;
        end else begin
            if (do_wr) begin mem[wptr] <= wr_data; wptr <= wptr + 1'b1; end
            if (do_rd) rptr <= rptr + 1'b1;
            case ({do_wr, do_rd})
                2'b10: level <= level + 32'd1;
                2'b01: level <= level - 32'd1;
                default: level <= level;
            endcase
        end
    end
endmodule
