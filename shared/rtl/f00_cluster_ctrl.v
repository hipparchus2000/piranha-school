// F00-class cluster controller (synthesizable Verilog-2001).
//
// HONEST LABEL: this is a 16-bit F00-CLASS microcoded descriptor
// sequencer, not a full F00 CPU. It has no general-purpose ISA
// fetch/decode, no register file for arbitrary firmware, and no
// branches over code. What it does, for real, in RTL:
//   * walks a descriptor ring in SRAM (PDESC: wide 256-bit load),
//     or takes a descriptor program stream (prog_*; the layer
//     sequencer in piranha_layer_seq.v drives this port);
//   * validates each descriptor before issue (op, 32-bit tile mask
//     vs NTILE, wide-mask reserved bits, RUN batch 1..8);
//   * issues RUN / DMA_W / DMA_A / BARRIER / REDUCE / CFG / VEC to
//     the cluster and waits for the matching completion event
//     (PWAIT), with a programmable watchdog timeout on both the
//     issue (desc_ready) and wait (desc_done) phases;
//   * executes controller-local micro-ops in the ring (below);
//   * reports status/error (PSTAT): sticky error code + program
//     index, issued/completed counters, last op/event, irq pulses.
// A future full F00 core drops in behind the same ring + descriptor
// + irq interface; the descriptor format does not change.
//
// Ring micro-ops (op byte; never issued to the cluster):
//   F0 NOP            advance
//   F1 END            stop ring early, irq_done
//   F2 SET_TIMEOUT    aux[31:0] = watchdog cycles (0 = parameter
//                     default); applies to following descriptors
//   F3 WAIT_EVENT     wait for an external desc_done with
//                     event_id == desc[167:160] (timeout applies)
// Cluster ops are 1..7 (see piranha_cluster.v / DESCRIPTOR-ISA.md).
// Anything else faults with ERR_OP before issue.
//
// Error codes (error_code / status[15:8]):
//   1 ERR_OP        unknown op
//   2 ERR_MASK      mask zero (DMA/RUN/REDUCE/VEC) or bits >= NTILE
//   3 ERR_BATCH     RUN batch outside 1..8
//   4 ERR_WIDE      wide-mask reserved bits [159:152] nonzero
//   5 ERR_TIMEOUT_ISSUE  desc_ready not seen within watchdog
//   6 ERR_TIMEOUT_WAIT   desc_done not seen within watchdog
//   7 ERR_EVENT     desc_done with unexpected event_id
//   8 ERR_CLUSTER   cluster reported desc_error (code in cluster_err)
//   9 ERR_ABORT     abort_req input while busy
//  10 ERR_RING      ring_count > RING_DEPTH at start
// On error: busy drops, irq_error pulses, error/index latch sticky
// until the next start or clear_error. If the descriptor was
// already accepted by the cluster (timeout/abort_req in wait phase),
// the cluster still completes it; the controller does not issue
// further descriptors. That is the documented fault model.
`timescale 1ns/1ps
module f00_cluster_ctrl #(
    parameter NTILE          = 8,      // 1..32 (32-bit tile mask)
    parameter RING_DEPTH     = 16,     // descriptor ring entries
    parameter TIMEOUT_CYCLES = 100000  // default watchdog, cycles
) (
    input  wire        clk,
    input  wire        rst,
    // program control
    input  wire        start_ring,     // walk ring_count ring entries
    input  wire [15:0] ring_count,
    input  wire        start_prog,     // take prog_* stream until last
    input  wire        abort_req,
    input  wire        clear_error,
    input  wire [31:0] timeout_cfg,    // 0 = TIMEOUT_CYCLES parameter
    output reg         busy,
    output reg         irq_done,       // pulse: program completed
    output reg         irq_error,      // pulse: program faulted
    // descriptor ring read port (combinational-read SRAM)
    output reg  [15:0] ring_addr,
    input  wire [255:0] ring_data,
    // descriptor program stream in (e.g. piranha_layer_seq)
    input  wire        prog_valid,
    output wire        prog_ready,
    input  wire [255:0] prog_desc,
    input  wire        prog_last,
    output reg         prog_done,      // pulse per completed descriptor
    output reg         prog_abort,     // pulse: program faulted, stop
    // cluster descriptor port
    output reg         desc_valid,
    input  wire        desc_ready,
    output reg  [255:0] desc,
    input  wire        desc_done,
    input  wire [7:0]  desc_event,
    input  wire        desc_error,
    input  wire [7:0]  desc_err_code,
    // status (PSTAT)
    output wire [15:0] status,         // [0]busy [1]done [2]error
                                       // [3]prog_mode [7:4]state
                                       // [15:8]error_code
    output reg  [7:0]  error_code,
    output reg  [7:0]  cluster_err,    // cluster code when ERR_CLUSTER
    output reg  [15:0] error_index,    // program index of fault
    output reg  [15:0] prog_index,     // current descriptor index
    output reg  [15:0] issued_count,
    output reg  [15:0] completed_count,
    output reg  [7:0]  last_op,
    output reg  [7:0]  last_event
);
    // cluster ops 1..7: DMA_W DMA_A RUN BARRIER REDUCE CFG VEC
    localparam OP_DMA_W = 8'd1, OP_DMA_A = 8'd2, OP_RUN = 8'd3,
               OP_REDUCE = 8'd5, OP_VEC = 8'd7;
    localparam LOC_NOP = 8'hF0, LOC_END = 8'hF1,
               LOC_SET_TIMEOUT = 8'hF2, LOC_WAIT_EVENT = 8'hF3;
    localparam ERR_OP = 8'd1, ERR_MASK = 8'd2, ERR_BATCH = 8'd3,
               ERR_WIDE = 8'd4, ERR_TO_ISSUE = 8'd5,
               ERR_TO_WAIT = 8'd6, ERR_EVENT = 8'd7,
               ERR_CLUSTER = 8'd8, ERR_ABORT = 8'd9, ERR_RING = 8'd10;

    localparam S_IDLE = 4'd0, S_FETCH = 4'd1, S_PROG_WAIT = 4'd2,
               S_VALIDATE = 4'd3, S_ISSUE = 4'd4, S_WAIT = 4'd5,
               S_WAIT_EXT = 4'd6, S_NEXT = 4'd7, S_DONE = 4'd8,
               S_ERROR = 4'd9;
    reg [3:0]  state;
    reg        prog_mode;
    reg        done_sticky;
    reg [15:0] remaining;        // ring entries left (incl. current)
    reg [255:0] cur_desc;
    reg        cur_last;
    reg [31:0] watchdog;         // cycles left in issue/wait phase
    reg [31:0] timeout_r;        // active timeout (0 = default)

    wire [31:0] timeout_eff = (timeout_r != 32'b0) ? timeout_r :
                              (timeout_cfg != 32'b0) ? timeout_cfg :
                              TIMEOUT_CYCLES[31:0];
    wire [7:0]  c_op    = cur_desc[7:0];
    wire [31:0] c_mask  = cur_desc[189] ? {cur_desc[151:128],
                                           cur_desc[15:8]}
                                        : {24'b0, cur_desc[15:8]};
    wire        c_wide_bad = cur_desc[189] &&
                             (cur_desc[159:152] != 8'b0);
    // mask bits at or above NTILE (NTILE=32: none)
    wire [31:0] mask_above = (NTILE >= 32) ? 32'b0 :
                             (c_mask >> NTILE);
    wire        c_is_cluster_op = (c_op >= OP_DMA_W) && (c_op <= OP_VEC);
    wire        c_needs_mask = (c_op == OP_DMA_W) || (c_op == OP_DMA_A) ||
                               (c_op == OP_RUN) || (c_op == OP_REDUCE) ||
                               (c_op == OP_VEC);

    assign prog_ready = (state == S_PROG_WAIT);
    assign status = {error_code, state, prog_mode,
                     (error_code != 8'b0), done_sticky, busy};

    // validation result for cur_desc (cluster ops only)
    reg [7:0] validate_err;
    always @* begin
        if (c_wide_bad)                        validate_err = ERR_WIDE;
        else if (mask_above != 32'b0)          validate_err = ERR_MASK;
        else if (c_needs_mask && c_mask == 0)  validate_err = ERR_MASK;
        else if (c_op == OP_RUN &&
                 (cur_desc[183:176] == 8'b0 ||
                  cur_desc[183:176] > 8'd8))   validate_err = ERR_BATCH;
        else                                   validate_err = 8'b0;
    end

    task raise_error;
        input [7:0] code;
        begin
            error_code <= code;
            error_index <= prog_index;
            desc_valid <= 1'b0;
            state <= S_ERROR;
        end
    endtask

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0;
            irq_done <= 1'b0; irq_error <= 1'b0;
            ring_addr <= 16'b0; desc_valid <= 1'b0; desc <= 256'b0;
            prog_done <= 1'b0; prog_abort <= 1'b0;
            prog_mode <= 1'b0; done_sticky <= 1'b0;
            remaining <= 16'b0; cur_desc <= 256'b0; cur_last <= 1'b0;
            watchdog <= 32'b0; timeout_r <= 32'b0;
            error_code <= 8'b0; cluster_err <= 8'b0;
            error_index <= 16'b0; prog_index <= 16'b0;
            issued_count <= 16'b0; completed_count <= 16'b0;
            last_op <= 8'b0; last_event <= 8'b0;
        end else begin
            irq_done <= 1'b0;
            irq_error <= 1'b0;
            prog_done <= 1'b0;
            prog_abort <= 1'b0;
            if (clear_error && state == S_IDLE) begin
                error_code <= 8'b0;
                cluster_err <= 8'b0;
                done_sticky <= 1'b0;
            end
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    desc_valid <= 1'b0;
                    if (start_ring) begin
                        error_code <= 8'b0; cluster_err <= 8'b0;
                        done_sticky <= 1'b0; prog_mode <= 1'b0;
                        prog_index <= 16'b0;
                        issued_count <= 16'b0; completed_count <= 16'b0;
                        timeout_r <= 32'b0;
                        if (ring_count > RING_DEPTH[15:0]) begin
                            error_code <= ERR_RING;
                            error_index <= 16'b0;
                            state <= S_ERROR;
                        end else if (ring_count == 16'b0) begin
                            state <= S_DONE;
                        end else begin
                            busy <= 1'b1;
                            remaining <= ring_count;
                            ring_addr <= 16'b0;
                            state <= S_FETCH;
                        end
                    end else if (start_prog) begin
                        error_code <= 8'b0; cluster_err <= 8'b0;
                        done_sticky <= 1'b0; prog_mode <= 1'b1;
                        prog_index <= 16'b0;
                        issued_count <= 16'b0; completed_count <= 16'b0;
                        timeout_r <= 32'b0;
                        busy <= 1'b1;
                        // timeout_r is being cleared this cycle, so
                        // load the watchdog from cfg/parameter only
                        watchdog <= (timeout_cfg != 32'b0) ? timeout_cfg
                                    : TIMEOUT_CYCLES[31:0];
                        state <= S_PROG_WAIT;
                    end
                end
                S_FETCH: begin
                    if (abort_req) raise_error(ERR_ABORT);
                    else begin
                        cur_desc <= ring_data;
                        cur_last <= (remaining <= 16'd1);
                        state <= S_VALIDATE;
                    end
                end
                S_PROG_WAIT: begin
                    // watchdog bounds a stalled program source too
                    if (abort_req) raise_error(ERR_ABORT);
                    else if (prog_valid) begin
                        cur_desc <= prog_desc;
                        cur_last <= prog_last;
                        state <= S_VALIDATE;
                    end else if (watchdog <= 32'd1)
                        raise_error(ERR_TO_WAIT);
                    else watchdog <= watchdog - 32'd1;
                end
                S_VALIDATE: begin
                    last_op <= c_op;
                    if (abort_req) raise_error(ERR_ABORT);
                    else if (c_is_cluster_op) begin
                        if (validate_err != 8'b0)
                            raise_error(validate_err);
                        else begin
                            desc <= cur_desc;
                            desc_valid <= 1'b1;
                            watchdog <= timeout_eff;
                            state <= S_ISSUE;
                        end
                    end else if (!prog_mode) begin
                        // controller-local micro-ops (ring only)
                        case (c_op)
                            LOC_NOP: state <= S_NEXT;
                            LOC_END: state <= S_DONE;
                            LOC_SET_TIMEOUT: begin
                                timeout_r <= cur_desc[223:192];
                                state <= S_NEXT;
                            end
                            LOC_WAIT_EVENT: begin
                                watchdog <= timeout_eff;
                                state <= S_WAIT_EXT;
                            end
                            default: raise_error(ERR_OP);
                        endcase
                    end else raise_error(ERR_OP);
                end
                S_ISSUE: begin
                    if (abort_req) raise_error(ERR_ABORT);
                    else if (desc_ready) begin
                        desc_valid <= 1'b0;
                        issued_count <= issued_count + 16'd1;
                        watchdog <= timeout_eff;
                        state <= S_WAIT;
                    end else if (watchdog <= 32'd1)
                        raise_error(ERR_TO_ISSUE);
                    else watchdog <= watchdog - 32'd1;
                end
                S_WAIT: begin
                    if (abort_req) raise_error(ERR_ABORT);
                    else if (desc_done) begin
                        last_event <= desc_event;
                        if (desc_event != cur_desc[167:160])
                            raise_error(ERR_EVENT);
                        else if (desc_error) begin
                            cluster_err <= desc_err_code;
                            raise_error(ERR_CLUSTER);
                        end else begin
                            completed_count <= completed_count + 16'd1;
                            prog_done <= 1'b1;
                            state <= S_NEXT;
                        end
                    end else if (watchdog <= 32'd1)
                        raise_error(ERR_TO_WAIT);
                    else watchdog <= watchdog - 32'd1;
                end
                S_WAIT_EXT: begin
                    if (abort_req) raise_error(ERR_ABORT);
                    else if (desc_done &&
                             desc_event == cur_desc[167:160]) begin
                        last_event <= desc_event;
                        state <= S_NEXT;
                    end else if (watchdog <= 32'd1)
                        raise_error(ERR_TO_WAIT);
                    else watchdog <= watchdog - 32'd1;
                end
                S_NEXT: begin
                    prog_index <= prog_index + 16'd1;
                    if (cur_last) state <= S_DONE;
                    else if (prog_mode) begin
                        watchdog <= timeout_eff;
                        state <= S_PROG_WAIT;
                    end else begin
                        remaining <= remaining - 16'd1;
                        ring_addr <= ring_addr + 16'd1;
                        state <= S_FETCH;
                    end
                end
                S_DONE: begin
                    busy <= 1'b0;
                    done_sticky <= 1'b1;
                    irq_done <= 1'b1;
                    state <= S_IDLE;
                end
                S_ERROR: begin
                    busy <= 1'b0;
                    irq_error <= 1'b1;
                    if (prog_mode) prog_abort <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
