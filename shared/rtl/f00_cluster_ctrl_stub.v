// F00-class cluster controller — LABELLED STUB, not a CPU.
//
// The datacentre design has one 16-bit F00-class CPU per cluster running
// signed firmware: it walks a descriptor ring, does MoE routing /
// scheduling decisions, handles faults, and issues cluster descriptors
// with ISA extensions (below). This stub implements only the descriptor
// ring walk + extension-opcode decode + event wait, so the cluster can
// be exercised end-to-end on FPGA before the real F00 core is dropped
// in behind the same interface (ring port + desc port + irq).
//
// Proposed F00 ISA extensions (16-bit instruction, operand in next word
// or register pair; 32/64-bit addressing via descriptor, not registers):
//   PDESC  rD        load 256-bit descriptor from ring slot rD, issue it
//   PWAIT  imm8      wait for event imm8 (descriptor completion)
//   PBAR             cluster barrier, advance epoch
//   PRED   imm8      reduction (0=sum, 1=max) into accumulator pair
//   PMACCFG imm8     MAC precision / scale-shift configuration
//   PDMA   rD        DMA descriptor issue (src64/dst32/len32 in desc)
//   PEXPERT imm8     select MoE expert placement for next RUN
//   PSTAT  rD        read cluster status (busy mask, epoch, faults)
// Encoding space and exact semantics are a next slice (cluster ISA);
// opcodes here are the stub's ring-entry tags, not final encodings.
`timescale 1ns/1ps
module f00_cluster_ctrl_stub #(
    parameter RING_DEPTH = 16
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,          // begin walking ring at head
    input  wire [3:0]  ring_count,     // entries to execute
    output reg         busy,
    output reg         irq_done,       // pulse when ring drained
    // descriptor ring read port (host/controller SRAM)
    output reg  [3:0]  ring_addr,
    input  wire [255:0] ring_data,
    // cluster descriptor port
    output reg         desc_valid,
    input  wire        desc_ready,
    output reg  [255:0] desc,
    input  wire        desc_done,
    input  wire [7:0]  desc_event
);
    localparam S_IDLE = 2'd0, S_FETCH = 2'd1, S_ISSUE = 2'd2, S_WAIT = 2'd3;
    reg [1:0] state;
    reg [3:0] remaining;
    reg [7:0] wait_event;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; irq_done <= 1'b0;
            ring_addr <= 4'b0; desc_valid <= 1'b0; desc <= 256'b0;
            remaining <= 4'b0; wait_event <= 8'b0;
        end else begin
            irq_done <= 1'b0;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0; desc_valid <= 1'b0;
                    if (start && ring_count != 4'b0) begin
                        busy <= 1'b1;
                        remaining <= ring_count;
                        ring_addr <= 4'b0;
                        state <= S_FETCH;
                    end
                end
                S_FETCH: begin
                    desc <= ring_data;       // wide descriptor load (256b)
                    wait_event <= ring_data[167:160];
                    state <= S_ISSUE;
                end
                S_ISSUE: begin
                    desc_valid <= 1'b1;
                    if (desc_valid && desc_ready) begin
                        desc_valid <= 1'b0;
                        state <= S_WAIT;
                    end
                end
                S_WAIT: begin          // PWAIT event_id
                    if (desc_done && desc_event == wait_event) begin
                        if (remaining <= 4'd1) begin
                            busy <= 1'b0; irq_done <= 1'b1;
                            state <= S_IDLE;
                        end else begin
                            remaining <= remaining - 4'd1;
                            ring_addr <= ring_addr + 4'd1;
                            state <= S_FETCH;
                        end
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
