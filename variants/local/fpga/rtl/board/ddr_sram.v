// On-chip SRAM behind the abstract DDR user interface (stage-1
// board top): lets the full host/cluster/layer design run on the
// Tang Mega before Gowin DDR3 IP exists. Same contract as
// ddr_adapter's DDR port: req valid/ready (32B-aligned byte addr,
// beats), write beats with byte strobes, read beats in order,
// rsp_valid pulse (+rsp_err) after the last beat. Out-of-range
// transactions complete with rsp_err and zero read data (never
// hang). Capacity is small (default 32 KiB): model slices and
// host-loaded weights/activations, not a full model -- that is
// what stage-2 DDR3 is for. No pin/timing claim.
`timescale 1ns/1ps
module ddr_sram #(
    parameter BYTES = 32768,           // power of two, multiple of 32
    parameter WAW   = 10               // word addr bits: BYTES=32<<WAW
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        req_valid,
    output wire        req_ready,
    input  wire        req_write,
    input  wire [31:0] req_addr,
    input  wire [7:0]  req_beats,
    input  wire        wvalid,
    output wire        wready,
    input  wire [255:0] wdata,
    input  wire [31:0] wstrb,
    input  wire        wlast,
    output reg         rvalid,
    input  wire        rready,
    output reg  [255:0] rdata,
    output reg         rlast,
    output reg         rerr,
    output reg         rsp_valid,
    output reg         rsp_err
);
    localparam WORDS = BYTES / 32;
    reg [255:0] mem [0:WORDS-1];
    localparam S_IDLE = 2'd0, S_WR = 2'd1, S_RD = 2'd2, S_RSP = 2'd3;
    reg [1:0]  state;
    reg [31:0] addr_r;
    reg [7:0]  beats_r, beat_idx;
    reg        err_r;
    reg [WAW-1:0] rd_addr;
    reg        rd_wait;
    reg [255:0] rd_data_r;
    integer b;

    assign req_ready = (state == S_IDLE);
    assign wready = (state == S_WR);
    wire [31:0] beat_addr = addr_r + {19'b0, beat_idx, 5'b0};
    wire beat_in_range = (beat_addr < BYTES[31:0]);

    always @(posedge clk) begin
        rd_data_r <= mem[rd_addr];
        if (state == S_WR && wvalid && beat_in_range) begin
            for (b = 0; b < 32; b = b + 1)
                if (wstrb[b])
                    mem[beat_addr[WAW+4:5]][b*8 +: 8] <= wdata[b*8 +: 8];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; addr_r <= 32'b0; beats_r <= 8'b0;
            beat_idx <= 8'b0; err_r <= 1'b0; rd_addr <= {WAW{1'b0}};
            rd_wait <= 1'b0;
            rvalid <= 1'b0; rdata <= 256'b0; rlast <= 1'b0;
            rerr <= 1'b0; rsp_valid <= 1'b0; rsp_err <= 1'b0;
        end else begin
            rsp_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    rvalid <= 1'b0; rlast <= 1'b0; rerr <= 1'b0;
                    if (req_valid) begin
                        addr_r <= req_addr;
                        beats_r <= (req_beats == 8'b0) ? 8'd1 : req_beats;
                        beat_idx <= 8'b0;
                        err_r <= (req_addr >= BYTES[31:0]);
                        rd_addr <= req_addr[WAW+4:5];
                        rd_wait <= 1'b1;
                        state <= req_write ? S_WR : S_RD;
                    end
                end
                S_WR: begin
                    if (wvalid) begin
                        if (!beat_in_range) err_r <= 1'b1;
                        if (wlast || beat_idx + 8'd1 >= beats_r)
                            state <= S_RSP;
                        else beat_idx <= beat_idx + 8'd1;
                    end
                end
                S_RD: begin
                    if (rd_wait) begin
                        rd_wait <= 1'b0;   // sync SRAM read lands
                    end else if (!rvalid) begin
                        // rd_data_r landed from rd_addr set last cycle
                        rdata <= beat_in_range ? rd_data_r : 256'b0;
                        rerr <= !beat_in_range;
                        if (!beat_in_range) err_r <= 1'b1;
                        rlast <= (beat_idx + 8'd1 >= beats_r);
                        rvalid <= 1'b1;
                    end else if (rready) begin
                        rvalid <= 1'b0;
                        if (beat_idx + 8'd1 >= beats_r) begin
                            state <= S_RSP;
                        end else begin
                            beat_idx <= beat_idx + 8'd1;
                            rd_addr <= beat_addr[WAW+4:5] + 1'b1;
                            rd_wait <= 1'b1;
                        end
                    end
                end
                S_RSP: begin
                    rsp_valid <= 1'b1;
                    rsp_err <= err_r;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
