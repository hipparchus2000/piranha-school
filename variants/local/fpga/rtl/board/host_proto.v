// Framed host protocol over a byte stream (UART now; the framing is
// the HOST-INTERFACE.md message set simplified to one frame format).
//
// Frame: [0xA5 sync][version=1][op][len_lo][len_hi][payload len bytes]
//        [crc32 LE]   CRC-32/IEEE over version..payload (sync excluded),
//        little-endian fields throughout.
//
// Host->device ops: 01 HELLO  02 STATUS  03 LOAD_MODEL chunk
//   04 DESC (32-byte cluster descriptor)  05 RUN  06 SET_PARAMS
//   07 PROMPT  08 DECODE  09 RESET_SESSION  0A SD_LOAD
// Device->host ops: 81 HELLO_ACK 82 STATUS 83 LOAD_ACK 84 DESC_ACK
//   85 TOKEN (RUN/DECODE) 86/87/89/8A ACKs  FF ERROR [orig_op, code]
// Error codes: 1 bad_crc 2 bad_version 3 len_too_big 4 unknown_op
//   5 bad_len 6 queue_full 7 addr_range 8 timeout 9 bad_desc_op
//   10 sd_error 11 ddr_error
//
// Safety property: a frame is only presented (frm_valid) after its
// CRC checks out, and the payload is buffered, so LOAD/DESC have no
// side effects from corrupt frames. One frame at a time: rx_ready
// drops while frm_valid is held awaiting frm_ack (host must pace,
// or bytes overrun at the UART and are flagged there).
// Parser errors generate an ERROR frame internally (priority over a
// pending controller response when the transmitter is idle) and the
// parser resynchronises by hunting for the next sync byte.
`timescale 1ns/1ps
module host_proto #(
    parameter MAX_PAYLOAD = 512,
    parameter PROTO_VER   = 8'd1
) (
    input  wire        clk,
    input  wire        rst,
    // byte stream in (UART RX)
    input  wire        rx_valid,
    output wire        rx_ready,
    input  wire [7:0]  rx_data,
    // byte stream out (UART TX)
    output reg         tx_valid,
    input  wire        tx_ready,
    output reg  [7:0]  tx_data,
    // validated frame to controller (held until frm_ack)
    output wire        frm_valid,
    output reg  [7:0]  frm_op,
    output reg  [15:0] frm_len,
    input  wire [15:0] pl_rd_addr,
    output wire [7:0]  pl_rd_data,
    input  wire        frm_ack,
    // response from controller: header handshake, then byte stream
    input  wire        rsp_valid,
    output wire        rsp_ready,
    input  wire [7:0]  rsp_op,
    input  wire [15:0] rsp_len,
    input  wire        rsp_byte_valid,
    output wire        rsp_byte_ready,
    input  wire [7:0]  rsp_byte_data,
    output reg         rsp_done,      // pulse: response fully sent
    // status
    output reg  [15:0] err_count,
    output reg  [15:0] frame_count
);
    localparam OP_ERROR = 8'hFF;
    localparam ERR_CRC = 8'd1, ERR_VER = 8'd2, ERR_LEN = 8'd3;

    reg frm_valid_r;
    // gated with ack so the controller cannot re-trigger on the
    // same frame in the cycle it returns to idle
    assign frm_valid = frm_valid_r && !frm_ack;
    reg [7:0] payload_mem [0:MAX_PAYLOAD-1];
    // Registered payload-read address stage. Gowin otherwise merges
    // board_ctrl's pl_rd_addr with its idx counter and puts the
    // idx+1 adder/mux combinationally on the payload BRAM address
    // pins (42.705 MHz run: u_ctrl idx -> u_proto payload_mem ADB,
    // 23.450 ns, worst path). This stage breaks that path: ADB is
    // driven only by pl_addr_pipe. Cost: board_ctrl inserts one
    // pl_wait cycle per payload byte (two cycles/byte; the host
    // link is UART-paced and LOAD chunks are <=512 B, so this is
    // not a throughput limit). Byte stream/protocol unchanged,
    // and the wait cycle makes the stage safe under ld_ready
    // backpressure (address/data simply hold).
    reg [15:0] pl_addr_pipe;
    always @(posedge clk) begin
        if (rst) pl_addr_pipe <= 16'b0;
        else     pl_addr_pipe <= pl_rd_addr;
    end
    assign pl_rd_data = payload_mem[pl_addr_pipe % MAX_PAYLOAD];

    // ---------------- parser ----------------
    localparam P_HUNT=3'd0, P_VER=3'd1, P_OP=3'd2, P_LENLO=3'd3,
               P_LENHI=3'd4, P_PAY=3'd5, P_CRC=3'd6, P_SKIP=3'd7;
    reg [2:0] pstate;
    reg [7:0] p_op;
    reg [15:0] p_len, p_idx;
    reg [31:0] p_crc, p_crc_rx;
    reg [1:0] p_crc_idx;
    reg p_ver_bad;
    reg [16:0] p_skip;   // oversize payload+crc bytes left to skip
    wire [31:0] crc_next;
    crc32_byte u_crc_rx (.crc_in(p_crc), .data_in(rx_data), .crc_out(crc_next));

    assign rx_ready = !frm_valid_r;
    wire rx_fire = rx_valid && rx_ready;

    reg        err_pending;
    reg [7:0]  err_op_r, err_code_r;
    wire       err_taken;   // from TX FSM below

    always @(posedge clk) begin
        if (rst) begin
            pstate <= P_HUNT; p_op <= 0; p_len <= 0; p_idx <= 0;
            p_crc <= 32'hFFFFFFFF; p_crc_rx <= 0; p_crc_idx <= 0;
            p_ver_bad <= 1'b0; p_skip <= 0;
            frm_valid_r <= 1'b0; frm_op <= 0; frm_len <= 0;
            err_pending <= 1'b0; err_op_r <= 0; err_code_r <= 0;
            err_count <= 0; frame_count <= 0;
        end else begin
            if (frm_valid_r && frm_ack) frm_valid_r <= 1'b0;
            if (err_taken) err_pending <= 1'b0;
            if (rx_fire) begin
                case (pstate)
                    P_HUNT: if (rx_data == 8'hA5) begin
                        p_crc <= 32'hFFFFFFFF; pstate <= P_VER;
                    end
                    P_VER: begin
                        // defer verdict to frame end: parsing the
                        // structure avoids false-sync on payload/CRC
                        p_crc <= crc_next;
                        p_ver_bad <= (rx_data != PROTO_VER);
                        pstate <= P_OP;
                    end
                    P_OP: begin p_crc <= crc_next; p_op <= rx_data; pstate <= P_LENLO; end
                    P_LENLO: begin
                        p_crc <= crc_next; p_len[7:0] <= rx_data; pstate <= P_LENHI;
                    end
                    P_LENHI: begin
                        p_crc <= crc_next; p_len[15:8] <= rx_data; p_idx <= 0;
                        if ({rx_data, p_len[7:0]} > MAX_PAYLOAD) begin
                            if (p_ver_bad) begin
                                // garbage sync: do not skip a huge
                                // bogus length, resync immediately
                                if (!err_pending) begin
                                    err_pending <= 1'b1;
                                    err_op_r <= p_op; err_code_r <= ERR_VER;
                                end
                                err_count <= err_count + 1'b1;
                                pstate <= P_HUNT;
                            end else begin
                                p_skip <= {1'b0, rx_data, p_len[7:0]} + 17'd4;
                                pstate <= P_SKIP;
                            end
                        end else if ({rx_data, p_len[7:0]} == 0) begin
                            p_crc_idx <= 0; p_crc_rx <= 0; pstate <= P_CRC;
                        end else pstate <= P_PAY;
                    end
                    P_PAY: begin
                        p_crc <= crc_next;
                        payload_mem[p_idx % MAX_PAYLOAD] <= rx_data;
                        if (p_idx + 1'b1 >= p_len) begin
                            p_crc_idx <= 0; p_crc_rx <= 0; pstate <= P_CRC;
                        end else p_idx <= p_idx + 1'b1;
                    end
                    P_CRC: begin
                        p_crc_rx[p_crc_idx*8 +: 8] <= rx_data;
                        if (p_crc_idx == 2'd3) begin
                            pstate <= P_HUNT;
                            if (p_ver_bad) begin
                                if (!err_pending) begin
                                    err_pending <= 1'b1;
                                    err_op_r <= p_op; err_code_r <= ERR_VER;
                                end
                                err_count <= err_count + 1'b1;
                            end else if ({rx_data, p_crc_rx[23:0]} == ~p_crc) begin
                                frm_valid_r <= 1'b1;
                                frm_op <= p_op; frm_len <= p_len;
                                frame_count <= frame_count + 1'b1;
                            end else begin
                                if (!err_pending) begin
                                    err_pending <= 1'b1;
                                    err_op_r <= p_op; err_code_r <= ERR_CRC;
                                end
                                err_count <= err_count + 1'b1;
                            end
                        end else p_crc_idx <= p_crc_idx + 1'b1;
                    end
                    P_SKIP: begin
                        if (p_skip <= 17'd1) begin
                            if (!err_pending) begin
                                err_pending <= 1'b1;
                                err_op_r <= p_op; err_code_r <= ERR_LEN;
                            end
                            err_count <= err_count + 1'b1;
                            pstate <= P_HUNT;
                        end else p_skip <= p_skip - 1'b1;
                    end
                    default: pstate <= P_HUNT;
                endcase
            end
        end
    end

    // ---------------- transmitter / framer ----------------
    localparam T_IDLE=3'd0, T_SYNC=3'd1, T_HDR=3'd2, T_PAY=3'd3, T_CRC=3'd4;
    reg [2:0] tstate;
    reg [7:0] t_op;
    reg [15:0] t_len, t_idx;
    reg [31:0] t_crc;
    reg [1:0] t_crc_idx, t_hdr_idx;
    reg t_internal;                 // payload is [err_op, err_code]
    reg [7:0] t_err_op, t_err_code;
    wire [31:0] t_crc_next;
    crc32_byte u_crc_tx (.crc_in(t_crc), .data_in(tx_data), .crc_out(t_crc_next));

    assign rsp_ready = (tstate == T_IDLE) && !err_pending;
    assign err_taken = (tstate == T_IDLE) && err_pending;
    wire rsp_fire = rsp_valid && rsp_ready;
    assign rsp_byte_ready = (tstate == T_PAY) && !t_internal && tx_ready;

    // tx byte mux
    always @* begin
        case (tstate)
            T_SYNC: begin tx_valid = 1'b1; tx_data = 8'hA5; end
            T_HDR: begin
                tx_valid = 1'b1;
                case (t_hdr_idx)
                    2'd0: tx_data = PROTO_VER;
                    2'd1: tx_data = t_op;
                    2'd2: tx_data = t_len[7:0];
                    default: tx_data = t_len[15:8];
                endcase
            end
            T_PAY: begin
                if (t_internal) begin
                    tx_valid = 1'b1;
                    tx_data = (t_idx == 0) ? t_err_op : t_err_code;
                end else begin
                    tx_valid = rsp_byte_valid;
                    tx_data = rsp_byte_data;
                end
            end
            T_CRC: begin
                tx_valid = 1'b1;
                tx_data = (~t_crc) >> (t_crc_idx*8);
            end
            default: begin tx_valid = 1'b0; tx_data = 8'b0; end
        endcase
    end
    wire tx_fire = tx_valid && tx_ready;

    always @(posedge clk) begin
        if (rst) begin
            tstate <= T_IDLE; t_op <= 0; t_len <= 0; t_idx <= 0;
            t_crc <= 32'hFFFFFFFF; t_crc_idx <= 0; t_hdr_idx <= 0;
            t_internal <= 1'b0; t_err_op <= 0; t_err_code <= 0;
            rsp_done <= 1'b0;
        end else begin
            rsp_done <= 1'b0;
            case (tstate)
                T_IDLE: begin
                    if (err_pending) begin
                        t_op <= OP_ERROR; t_len <= 16'd2; t_internal <= 1'b1;
                        t_err_op <= err_op_r; t_err_code <= err_code_r;
                        t_crc <= 32'hFFFFFFFF; tstate <= T_SYNC;
                    end else if (rsp_fire) begin
                        t_op <= rsp_op; t_len <= rsp_len; t_internal <= 1'b0;
                        t_crc <= 32'hFFFFFFFF; tstate <= T_SYNC;
                    end
                end
                T_SYNC: if (tx_fire) begin t_hdr_idx <= 0; tstate <= T_HDR; end
                T_HDR: if (tx_fire) begin
                    t_crc <= t_crc_next;
                    if (t_hdr_idx == 2'd3) begin
                        t_idx <= 0;
                        t_crc_idx <= 0;
                        tstate <= (t_len == 0) ? T_CRC : T_PAY;
                    end else t_hdr_idx <= t_hdr_idx + 1'b1;
                end
                T_PAY: if (tx_fire) begin
                    t_crc <= t_crc_next;
                    if (t_idx + 1'b1 >= t_len) begin
                        t_crc_idx <= 0; tstate <= T_CRC;
                    end else t_idx <= t_idx + 1'b1;
                end
                T_CRC: if (tx_fire) begin
                    if (t_crc_idx == 2'd3) begin
                        tstate <= T_IDLE;
                        if (!t_internal) rsp_done <= 1'b1;
                    end else t_crc_idx <= t_crc_idx + 1'b1;
                end
                default: tstate <= T_IDLE;
            endcase
        end
    end
endmodule
