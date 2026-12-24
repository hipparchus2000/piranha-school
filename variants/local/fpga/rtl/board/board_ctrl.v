// Board controller: executes validated host frames (host_proto) --
// HELLO / STATUS / LOAD_MODEL chunk / DESC / RUN / SET_PARAMS /
// PROMPT / DECODE / RESET_SESSION / SD_LOAD / SD_INIT / LAYER /
// VEC_LOAD / VEC_READ -- driving the descriptor queue, DDR load
// stream, SD host, layer sequencer + F00-class controller and the
// vector-unit scratch. All payload lengths
// and address ranges are bounds-checked before any side effect;
// failures return ERROR [orig_op, code] (codes in host_proto.v).
//
// Payload layouts (little-endian):
//   HELLO       [ver][caps16] (0..8 bytes accepted)
//   HELLO_ACK   [ver][ntiles][lanes][wdepth16][adepth16]
//               [max_payload16][defect_mask][fw_id16][ddr_mib16]  (16B)
//   STATUS      [] -> [flags][defect][desc_level16][desc_done32]
//               [epoch16][reduce32][load_total32][proto_err16]
//               [ddr_err16][ctrl_err16]                            (24B)
//               flags: [0]ctrl_busy [1]sd_ready [2]ddr_busy [3]queue_empty
//   LOAD_MODEL  [ddr_addr32][data...] -> LOAD_ACK [bytes32][total32]
//   DESC        [32-byte cluster descriptor] -> [level16][pushed32]
//               (op 1..7 incl. VEC; 256-bit descriptor passes
//               through unchanged, wide tile mask included)
//   RUN/DECODE  [session][max_tokens16][flags] (0 or 4B) -> TOKEN
//               [session][token32][flags][epoch16][reduce32]     (12B)
//               Waits for the descriptor queue to drain (bounded).
//               TOKEN id here is a deterministic placeholder derived
//               from reduce_result/prompt -- NOT sampling, NOT a
//               model output; real decode arrives with layer slices.
//   SET_PARAMS  [ctx16][kv_prec][temp16][top_p16][flags] -> echo  (8B)
//   PROMPT      [session][token32...] -> [session][count16][last32]
//               (32-bit ids: Qwen2.5 ids reach 151664, > 16 bits)
//   RESET_SESSION [session] -> [session]  (clears prompt/params state;
//               KV scrub descriptors are a later slice, not claimed)
//   SD_LOAD     [lba32][blocks16][ddr_addr32] -> [bytes32][lba32]
//               Auto-inits the card first if needed; streams SD->DDR.
//   SD_INIT     [] -> [ready][ccs][err_code]
//   LAYER       [mask32][k_chunks16][batch][position16][expert]
//               [w_src32][act_src32][kv_base32]          (22B)
//               -> [status][ctrl_err][steps16][vec_ops16]
//                  [reduce32][epoch16][vec_checksum32]   (16B)
//               Runs one layer slice via piranha_layer_seq +
//               f00_cluster_ctrl (descriptor source mux in the
//               board top); status 0=ok 1=layer/controller error.
//               Board NTILE<=8: mask bits >=NTILE rejected (the
//               32-bit wide mask is a cluster/controller feature
//               for NTILE<=32 variants). k_chunks*LANES<=256
//               (vector-unit scratch depth) in this slice.
//   VEC_LOAD    [bank][word_off16][64-bit words...] -> [bank]
//               [word_off16][words16]; bank 0=A 1=B 2=C, word =
//               4x int16 Q6.10 elements. Idle only (ERR_BUSY).
//   VEC_READ    [bank][word_off16][count8<=3] -> [bank]
//               [word_off16][words...]
//   STATUS is 40B: first 24B as before, then [flags2][ctrl_err]
//               [layer_stage][vec_last_op][steps16][issued16]
//               [completed16][vec_ops16][vec_checksum32];
//               flags2: [0]layer_busy [1]vec_busy [2]layer_err
//               [3]vec_err. HELLO_ACK[14]=caps (bit0 LAYER, bit1
//               VEC scratch), [15]=vector scratch words.
`timescale 1ns/1ps
module board_ctrl #(
    parameter NTILE       = 8,
    parameter LANES       = 16,
    parameter WDEPTH      = 1024,
    parameter ADEPTH      = 256,
    parameter MAX_PAYLOAD = 512,
    parameter DDR_BYTES   = 32'h10000000,
    parameter FW_ID       = 16'h0001,
    parameter WAIT_TIMEOUT= 50000000   // cycles for RUN/SD/LOAD waits
) (
    input  wire        clk,
    input  wire        rst,
    // host_proto frame/response
    input  wire        frm_valid,
    input  wire [7:0]  frm_op,
    input  wire [15:0] frm_len,
    output reg  [15:0] pl_rd_addr,
    input  wire [7:0]  pl_rd_data,
    output reg         frm_ack,
    output reg         rsp_valid,
    input  wire        rsp_ready,
    output reg  [7:0]  rsp_op,
    output reg  [15:0] rsp_len,
    output wire        rsp_byte_valid,
    input  wire        rsp_byte_ready,
    output wire [7:0]  rsp_byte_data,
    input  wire        rsp_done,
    // descriptor queue
    output reg         desc_push_valid,
    input  wire        desc_push_ready,
    output reg  [255:0] desc_push_data,
    input  wire [31:0] desc_level,
    input  wire [31:0] desc_pushed,
    input  wire [31:0] desc_done_count,
    // cluster status
    input  wire [7:0]  tile_busy_mask,
    input  wire [15:0] barrier_epoch,
    input  wire signed [31:0] reduce_result,
    input  wire [7:0]  defect_mask,
    // DDR load stream (host -> DDR)
    output wire        ld_valid,
    input  wire        ld_ready,
    output wire [31:0] ld_addr,
    output wire [7:0]  ld_data,
    output wire        ld_last,
    input  wire        ld_idle,
    // SD host
    output reg         sd_init_start,
    output reg         sd_read_start,
    output reg  [31:0] sd_lba,
    output reg  [15:0] sd_count,
    output reg  [31:0] sd_ddr_base,
    input  wire        sd_busy,
    input  wire        sd_ready,
    input  wire        sd_done,
    input  wire        sd_err,
    input  wire [7:0]  sd_err_code,
    input  wire        sd_ccs,
    input  wire        sdw_idle,
    // layer sequencer + controller + vector unit (board top)
    output reg         layer_start,
    output reg  [31:0] layer_mask,
    output reg  [15:0] layer_k_chunks,
    output reg  [7:0]  layer_batch,
    output reg  [15:0] layer_position,
    output reg  [7:0]  layer_expert,
    output reg  [31:0] layer_w_src,
    output reg  [31:0] layer_act_src,
    output reg  [31:0] layer_kv_base,
    input  wire        layer_busy,
    input  wire        layer_err,
    input  wire [7:0]  layer_stage,
    input  wire [15:0] layer_steps,
    input  wire [7:0]  ctrl_err_code,
    input  wire [15:0] ctrl_issued,
    input  wire [15:0] ctrl_completed,
    input  wire        vec_busy,
    input  wire        vec_err,
    input  wire [3:0]  vec_last_op,
    input  wire [15:0] vec_op_count,
    input  wire [31:0] vec_checksum,
    output reg         vec_scr_wr_en,
    output reg  [1:0]  vec_scr_bank,
    output reg  [5:0]  vec_scr_addr,
    output reg  [63:0] vec_scr_wr_data,
    output reg         vec_scr_rd_en,
    input  wire [63:0] vec_scr_rd_data,
    // misc status in / out
    input  wire        ddr_busy,
    input  wire [15:0] ddr_err_count,
    input  wire [15:0] proto_err_count,
    output wire        ctrl_busy,
    output reg  [15:0] ctrl_err_count,
    output reg  [31:0] load_total_bytes
);
    localparam OP_HELLO=8'h01, OP_STATUS=8'h02, OP_LOAD=8'h03,
               OP_DESC=8'h04, OP_RUN=8'h05, OP_SET_PARAMS=8'h06,
               OP_PROMPT=8'h07, OP_DECODE=8'h08, OP_RESET=8'h09,
               OP_SD_LOAD=8'h0A, OP_SD_INIT=8'h0B, OP_LAYER=8'h0C,
               OP_VEC_LOAD=8'h0D, OP_VEC_READ=8'h0E;
    localparam ERR_UNKNOWN=8'd4, ERR_BADLEN=8'd5, ERR_QFULL=8'd6,
               ERR_ADDR=8'd7, ERR_TIMEOUT=8'd8, ERR_BADDESC=8'd9,
               ERR_SD=8'd10, ERR_BUSY=8'd13;

    localparam S_IDLE=4'd0, S_READ=4'd1, S_LOAD_STREAM=4'd2,
               S_LOAD_WAIT=4'd3, S_DESC_PUSH=4'd4, S_RUN_WAIT=4'd5,
               S_SD_INIT_WAIT=4'd6, S_SD_READ_WAIT=4'd7,
               S_RSP_HDR=4'd8, S_RSP_STREAM=4'd9, S_RSP_WAIT=4'd10,
               S_ACK=4'd11, S_DISPATCH=4'd12, S_LAYER_WAIT=4'd13,
               S_VEC_LOAD=4'd14, S_VEC_READ=4'd15;
    reg [3:0] state;
    assign ctrl_busy = (state != S_IDLE);

    reg [7:0]  op_r;
    reg [15:0] len_r;
    reg [15:0] idx;               // payload read / rsp stream index
    reg [7:0]  hdr [0:31];        // first <=32 payload bytes
    reg [7:0]  rsp_mem [0:63];
    reg [31:0] wait_cnt;
    reg [31:0] load_base, load_bytes;
    reg [7:0]  session_r;
    reg [15:0] ctx_len_r, temp_r, topp_r, prompt_count_r;
    reg [31:0] last_token_r;
    reg [7:0]  kv_prec_r, param_flags_r;
    reg        sd_for_load;       // SD init was for a following SD_LOAD
    reg        layer_seen_busy;
    reg [1:0]  vec_bank_r;
    reg [15:0] vec_woff_r, vec_words_r;
    reg [63:0] vec_word_r;
    reg [2:0]  vec_rd_wait;
    reg        pl_wait;   // 1-cycle priming for host_proto's
                          // registered payload-read address stage

    wire [31:0] hdr32_0 = {hdr[3], hdr[2], hdr[1], hdr[0]};
    wire [31:0] hdr32_4 = {hdr[7], hdr[6], hdr[5], hdr[4]};
    wire [31:0] hdr32_6 = {hdr[9], hdr[8], hdr[7], hdr[6]};
    wire [31:0] hdr32_10 = {hdr[13], hdr[12], hdr[11], hdr[10]};
    wire [31:0] hdr32_14 = {hdr[17], hdr[16], hdr[15], hdr[14]};
    wire [31:0] hdr32_18 = {hdr[21], hdr[20], hdr[19], hdr[18]};
    // LAYER range checks (33-bit, no wrap)
    wire [32:0] layer_w_end = {1'b0, hdr32_10} +
        (33'd7 * NTILE * {17'b0, hdr[5], hdr[4]} * 33'd8);
    wire [32:0] layer_a_end = {1'b0, hdr32_14} +
        ({17'b0, hdr[5], hdr[4]} * {25'b0, hdr[6]} * 33'd16);

    // load streaming is combinational from the payload buffer
    assign ld_valid = (state == S_LOAD_STREAM) && !pl_wait;
    assign ld_addr  = load_base + (idx - 16'd4);
    assign ld_data  = pl_rd_data;
    assign ld_last  = (idx + 1'b1 >= len_r);

    assign rsp_byte_valid = (state == S_RSP_STREAM);
    assign rsp_byte_data  = rsp_mem[idx[5:0]];

    integer i;
    task set_error;
        input [7:0] code;
        begin
            rsp_op <= 8'hFF; rsp_len <= 16'd2;
            rsp_mem[0] <= op_r; rsp_mem[1] <= code;
            ctrl_err_count <= ctrl_err_count + 1'b1;
            state <= S_RSP_HDR;
        end
    endtask
    task set_rsp;
        input [7:0] op; input [15:0] len;
        begin rsp_op <= op; rsp_len <= len; state <= S_RSP_HDR; end
    endtask

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; op_r <= 0; len_r <= 0; idx <= 0;
            pl_rd_addr <= 0; frm_ack <= 1'b0;
            rsp_valid <= 1'b0; rsp_op <= 0; rsp_len <= 0;
            desc_push_valid <= 1'b0; desc_push_data <= 0;
            sd_init_start <= 1'b0; sd_read_start <= 1'b0;
            sd_lba <= 0; sd_count <= 0; sd_ddr_base <= 0;
            wait_cnt <= 0; load_base <= 0; load_bytes <= 0;
            session_r <= 0; ctx_len_r <= 0; temp_r <= 0; topp_r <= 0;
            prompt_count_r <= 0; last_token_r <= 0;
            kv_prec_r <= 0; param_flags_r <= 0; sd_for_load <= 1'b0;
            ctrl_err_count <= 0; load_total_bytes <= 0;
            layer_start <= 1'b0; layer_mask <= 0; layer_k_chunks <= 0;
            layer_batch <= 0; layer_position <= 0; layer_expert <= 0;
            layer_w_src <= 0; layer_act_src <= 0; layer_kv_base <= 0;
            layer_seen_busy <= 1'b0;
            vec_scr_wr_en <= 1'b0; vec_scr_rd_en <= 1'b0;
            vec_scr_bank <= 0; vec_scr_addr <= 0; vec_scr_wr_data <= 0;
            vec_bank_r <= 0; vec_woff_r <= 0; vec_words_r <= 0;
            vec_word_r <= 0; vec_rd_wait <= 0; pl_wait <= 1'b0;
            for (i = 0; i < 32; i = i + 1) hdr[i] <= 0;
            for (i = 0; i < 64; i = i + 1) rsp_mem[i] <= 0;
        end else begin
            frm_ack <= 1'b0;
            sd_init_start <= 1'b0; sd_read_start <= 1'b0;
            layer_start <= 1'b0;
            vec_scr_wr_en <= 1'b0; vec_scr_rd_en <= 1'b0;
            case (state)
                S_IDLE: begin
                    rsp_valid <= 1'b0; desc_push_valid <= 1'b0;
                    if (frm_valid) begin
                        op_r <= frm_op; len_r <= frm_len;
                        idx <= 0; pl_rd_addr <= 0; wait_cnt <= 0;
                        pl_wait <= 1'b1;
                        state <= S_READ;
                    end
                end
                // read up to 32 header bytes (whole payload if short);
                // PROMPT is scanned fully for count/last token. Dispatch
                // is a separate state so the last captured byte is in hdr.
                S_READ: begin
                  if (pl_wait) begin
                    pl_wait <= 1'b0;   // address stage priming
                  end else begin
                    if (idx < len_r && idx < 32) hdr[idx[4:0]] <= pl_rd_data;
                    if (op_r == OP_PROMPT && idx >= 1 && idx < len_r) begin
                        // token32 LE: assemble last token byte by byte
                        case ((idx - 16'd1) & 16'd3)
                            16'd0: hdr[1] <= pl_rd_data;
                            16'd1: hdr[2] <= pl_rd_data;
                            16'd2: hdr[3] <= pl_rd_data;
                            default: last_token_r <=
                                {pl_rd_data, hdr[3], hdr[2], hdr[1]};
                        endcase
                    end
                    if (len_r == 0 ||
                        idx + 1'b1 >= ((op_r == OP_PROMPT) ? len_r :
                                       (len_r < 32) ? len_r : 16'd32))
                        state <= S_DISPATCH;
                    else begin
                        idx <= idx + 1'b1; pl_rd_addr <= idx + 1'b1;
                        pl_wait <= 1'b1;
                    end
                  end
                end
                S_DISPATCH: begin
                    idx <= 0;
                        case (op_r)
                            OP_HELLO: begin
                                if (len_r > 8) set_error(ERR_BADLEN);
                                else begin
                                    rsp_mem[0] <= 8'd1;
                                    rsp_mem[1] <= NTILE[7:0];
                                    rsp_mem[2] <= LANES[7:0];
                                    rsp_mem[3] <= WDEPTH[7:0];
                                    rsp_mem[4] <= WDEPTH[15:8];
                                    rsp_mem[5] <= ADEPTH[7:0];
                                    rsp_mem[6] <= ADEPTH[15:8];
                                    rsp_mem[7] <= MAX_PAYLOAD[7:0];
                                    rsp_mem[8] <= MAX_PAYLOAD[15:8];
                                    rsp_mem[9] <= defect_mask;
                                    rsp_mem[10] <= FW_ID[7:0];
                                    rsp_mem[11] <= FW_ID[15:8];
                                    rsp_mem[12] <= (DDR_BYTES >> 20);
                                    rsp_mem[13] <= (DDR_BYTES >> 28);
                                    rsp_mem[14] <= 8'h03; // LAYER+VEC
                                    rsp_mem[15] <= 8'd64; // vec words
                                    set_rsp(8'h81, 16'd16);
                                end
                            end
                            OP_STATUS: begin
                                if (len_r != 0) set_error(ERR_BADLEN);
                                else begin
                                    rsp_mem[0] <= {4'b0, (desc_level == 0),
                                                   ddr_busy, sd_ready, 1'b1};
                                    rsp_mem[1] <= defect_mask;
                                    rsp_mem[2] <= desc_level[7:0];
                                    rsp_mem[3] <= desc_level[15:8];
                                    rsp_mem[4] <= desc_done_count[7:0];
                                    rsp_mem[5] <= desc_done_count[15:8];
                                    rsp_mem[6] <= desc_done_count[23:16];
                                    rsp_mem[7] <= desc_done_count[31:24];
                                    rsp_mem[8] <= barrier_epoch[7:0];
                                    rsp_mem[9] <= barrier_epoch[15:8];
                                    rsp_mem[10] <= reduce_result[7:0];
                                    rsp_mem[11] <= reduce_result[15:8];
                                    rsp_mem[12] <= reduce_result[23:16];
                                    rsp_mem[13] <= reduce_result[31:24];
                                    rsp_mem[14] <= load_total_bytes[7:0];
                                    rsp_mem[15] <= load_total_bytes[15:8];
                                    rsp_mem[16] <= load_total_bytes[23:16];
                                    rsp_mem[17] <= load_total_bytes[31:24];
                                    rsp_mem[18] <= proto_err_count[7:0];
                                    rsp_mem[19] <= proto_err_count[15:8];
                                    rsp_mem[20] <= ddr_err_count[7:0];
                                    rsp_mem[21] <= ddr_err_count[15:8];
                                    rsp_mem[22] <= ctrl_err_count[7:0];
                                    rsp_mem[23] <= ctrl_err_count[15:8];
                                    rsp_mem[24] <= {4'b0, vec_err,
                                                    layer_err, vec_busy,
                                                    layer_busy};
                                    rsp_mem[25] <= ctrl_err_code;
                                    rsp_mem[26] <= layer_stage;
                                    rsp_mem[27] <= {4'b0, vec_last_op};
                                    rsp_mem[28] <= layer_steps[7:0];
                                    rsp_mem[29] <= layer_steps[15:8];
                                    rsp_mem[30] <= ctrl_issued[7:0];
                                    rsp_mem[31] <= ctrl_issued[15:8];
                                    rsp_mem[32] <= ctrl_completed[7:0];
                                    rsp_mem[33] <= ctrl_completed[15:8];
                                    rsp_mem[34] <= vec_op_count[7:0];
                                    rsp_mem[35] <= vec_op_count[15:8];
                                    rsp_mem[36] <= vec_checksum[7:0];
                                    rsp_mem[37] <= vec_checksum[15:8];
                                    rsp_mem[38] <= vec_checksum[23:16];
                                    rsp_mem[39] <= vec_checksum[31:24];
                                    set_rsp(8'h82, 16'd40);
                                end
                            end
                            OP_LOAD: begin
                                if (len_r < 4) set_error(ERR_BADLEN);
                                else if (hdr32_0 >= DDR_BYTES ||
                                         (len_r - 16'd4) >
                                         (DDR_BYTES - hdr32_0))
                                    set_error(ERR_ADDR);
                                else begin
                                    load_base <= hdr32_0;
                                    load_bytes <= len_r - 16'd4;
                                    if (len_r == 4) begin
                                        rsp_mem[0] <= 0; rsp_mem[1] <= 0;
                                        rsp_mem[2] <= 0; rsp_mem[3] <= 0;
                                        rsp_mem[4] <= load_total_bytes[7:0];
                                        rsp_mem[5] <= load_total_bytes[15:8];
                                        rsp_mem[6] <= load_total_bytes[23:16];
                                        rsp_mem[7] <= load_total_bytes[31:24];
                                        set_rsp(8'h83, 16'd8);
                                    end else begin
                                        idx <= 16'd4; pl_rd_addr <= 16'd4;
                                        pl_wait <= 1'b1;
                                        state <= S_LOAD_STREAM;
                                    end
                                end
                            end
                            OP_DESC: begin
                                if (len_r != 32) set_error(ERR_BADLEN);
                                else if (hdr[0] < 1 || hdr[0] > 7)
                                    set_error(ERR_BADDESC);
                                else if (layer_busy)
                                    set_error(ERR_BUSY);
                                else if (!desc_push_ready)
                                    set_error(ERR_QFULL);
                                else begin
                                    for (i = 0; i < 32; i = i + 1)
                                        desc_push_data[i*8 +: 8] <= hdr[i];
                                    desc_push_valid <= 1'b1;
                                    state <= S_DESC_PUSH;
                                end
                            end
                            OP_RUN, OP_DECODE: begin
                                if (len_r != 0 && len_r != 4)
                                    set_error(ERR_BADLEN);
                                else begin
                                    if (len_r == 4) session_r <= hdr[0];
                                    wait_cnt <= 0; state <= S_RUN_WAIT;
                                end
                            end
                            OP_SET_PARAMS: begin
                                if (len_r != 8) set_error(ERR_BADLEN);
                                else begin
                                    ctx_len_r <= {hdr[1], hdr[0]};
                                    kv_prec_r <= hdr[2];
                                    temp_r <= {hdr[4], hdr[3]};
                                    topp_r <= {hdr[6], hdr[5]};
                                    param_flags_r <= hdr[7];
                                    for (i = 0; i < 8; i = i + 1)
                                        rsp_mem[i] <= hdr[i];
                                    set_rsp(8'h86, 16'd8);
                                end
                            end
                            OP_PROMPT: begin
                                if (len_r < 5 || ((len_r - 1) & 3) != 0)
                                    set_error(ERR_BADLEN);
                                else begin
                                    session_r <= hdr[0];
                                    prompt_count_r <= (len_r - 1) >> 2;
                                    rsp_mem[0] <= hdr[0];
                                    rsp_mem[1] <= ((len_r - 1) >> 2);
                                    rsp_mem[2] <= ((len_r - 1) >> 2) >> 8;
                                    rsp_mem[3] <= last_token_r[7:0];
                                    rsp_mem[4] <= last_token_r[15:8];
                                    rsp_mem[5] <= last_token_r[23:16];
                                    rsp_mem[6] <= last_token_r[31:24];
                                    set_rsp(8'h87, 16'd7);
                                end
                            end
                            OP_RESET: begin
                                if (len_r != 1) set_error(ERR_BADLEN);
                                else begin
                                    session_r <= hdr[0];
                                    prompt_count_r <= 0; last_token_r <= 0;
                                    ctx_len_r <= 0; temp_r <= 0; topp_r <= 0;
                                    rsp_mem[0] <= hdr[0];
                                    set_rsp(8'h89, 16'd1);
                                end
                            end
                            OP_SD_LOAD: begin
                                if (len_r != 10) set_error(ERR_BADLEN);
                                else if ({hdr[5], hdr[4]} == 0)
                                    set_error(ERR_BADLEN);
                                else if (hdr32_6 >= DDR_BYTES ||
                                         ({hdr[5], hdr[4]} << 9) >
                                         (DDR_BYTES - hdr32_6))
                                    set_error(ERR_ADDR);
                                else begin
                                    sd_lba <= hdr32_0;
                                    sd_count <= {hdr[5], hdr[4]};
                                    sd_ddr_base <= hdr32_6;
                                    load_bytes <= {hdr[5], hdr[4]} << 9;
                                    wait_cnt <= 0;
                                    if (!sd_ready) begin
                                        sd_for_load <= 1'b1;
                                        sd_init_start <= 1'b1;
                                        state <= S_SD_INIT_WAIT;
                                    end else begin
                                        sd_read_start <= 1'b1;
                                        state <= S_SD_READ_WAIT;
                                    end
                                end
                            end
                            OP_SD_INIT: begin
                                if (len_r != 0) set_error(ERR_BADLEN);
                                else begin
                                    sd_for_load <= 1'b0; wait_cnt <= 0;
                                    sd_init_start <= 1'b1;
                                    state <= S_SD_INIT_WAIT;
                                end
                            end
                            OP_LAYER: begin
                                if (len_r != 22) set_error(ERR_BADLEN);
                                else if (layer_busy || vec_busy ||
                                         desc_level != 0 ||
                                         desc_done_count != desc_pushed ||
                                         tile_busy_mask != 8'b0)
                                    set_error(ERR_BUSY);
                                else if (hdr32_0 == 0 ||
                                         (hdr32_0 >> NTILE) != 0 ||
                                         {hdr[5], hdr[4]} == 0 ||
                                         {hdr[5], hdr[4]} >
                                             (16'd256 / LANES[15:0]) ||
                                         hdr[6] == 0 || hdr[6] > 8)
                                    set_error(ERR_BADDESC);
                                else if (layer_w_end > DDR_BYTES ||
                                         layer_a_end > DDR_BYTES ||
                                         hdr32_18 >= DDR_BYTES)
                                    set_error(ERR_ADDR);
                                else begin
                                    layer_mask <= hdr32_0;
                                    layer_k_chunks <= {hdr[5], hdr[4]};
                                    layer_batch <= hdr[6];
                                    layer_position <= {hdr[8], hdr[7]};
                                    layer_expert <= hdr[9];
                                    layer_w_src <= hdr32_10;
                                    layer_act_src <= hdr32_14;
                                    layer_kv_base <= hdr32_18;
                                    layer_start <= 1'b1;
                                    layer_seen_busy <= 1'b0;
                                    wait_cnt <= 0;
                                    state <= S_LAYER_WAIT;
                                end
                            end
                            OP_VEC_LOAD: begin
                                if (len_r < 11 || ((len_r - 16'd3) & 16'd7) != 0)
                                    set_error(ERR_BADLEN);
                                else if (layer_busy || vec_busy ||
                                         desc_level != 0 ||
                                         desc_done_count != desc_pushed)
                                    set_error(ERR_BUSY);
                                else if (hdr[0] > 2 ||
                                         ({hdr[2], hdr[1]} +
                                          ((len_r - 16'd3) >> 3)) > 64)
                                    set_error(ERR_BADDESC);
                                else begin
                                    vec_bank_r <= hdr[0][1:0];
                                    vec_woff_r <= {hdr[2], hdr[1]};
                                    vec_words_r <= (len_r - 16'd3) >> 3;
                                    vec_word_r <= 64'b0;
                                    idx <= 16'd3; pl_rd_addr <= 16'd3;
                                    pl_wait <= 1'b1;
                                    state <= S_VEC_LOAD;
                                end
                            end
                            OP_VEC_READ: begin
                                if (len_r != 4) set_error(ERR_BADLEN);
                                else if (layer_busy || vec_busy ||
                                         desc_level != 0 ||
                                         desc_done_count != desc_pushed)
                                    set_error(ERR_BUSY);
                                else if (hdr[0] > 2 || hdr[3] == 0 ||
                                         hdr[3] > 3 ||
                                         ({hdr[2], hdr[1]} + hdr[3]) > 64)
                                    set_error(ERR_BADDESC);
                                else begin
                                    vec_bank_r <= hdr[0][1:0];
                                    vec_woff_r <= {hdr[2], hdr[1]};
                                    vec_words_r <= {8'b0, hdr[3]};
                                    idx <= 16'b0;
                                    vec_rd_wait <= 3'b0;
                                    rsp_mem[0] <= hdr[0];
                                    rsp_mem[1] <= hdr[1];
                                    rsp_mem[2] <= hdr[2];
                                    state <= S_VEC_READ;
                                end
                            end
                            default: set_error(ERR_UNKNOWN);
                        endcase
                end
                S_LOAD_STREAM: begin
                    if (pl_wait) pl_wait <= 1'b0;
                    else if (ld_ready) begin
                        if (idx + 1'b1 >= len_r) begin
                            wait_cnt <= 0; state <= S_LOAD_WAIT;
                        end else begin
                            idx <= idx + 1'b1; pl_rd_addr <= idx + 1'b1;
                            pl_wait <= 1'b1;
                        end
                    end
                end
                S_LOAD_WAIT: begin
                    if (ld_idle) begin
                        load_total_bytes <= load_total_bytes + load_bytes;
                        rsp_mem[0] <= load_bytes[7:0];
                        rsp_mem[1] <= load_bytes[15:8];
                        rsp_mem[2] <= load_bytes[23:16];
                        rsp_mem[3] <= load_bytes[31:24];
                        rsp_mem[4] <= (load_total_bytes + load_bytes);
                        rsp_mem[5] <= (load_total_bytes + load_bytes) >> 8;
                        rsp_mem[6] <= (load_total_bytes + load_bytes) >> 16;
                        rsp_mem[7] <= (load_total_bytes + load_bytes) >> 24;
                        set_rsp(8'h83, 16'd8);
                    end else if (wait_cnt >= WAIT_TIMEOUT)
                        set_error(ERR_TIMEOUT);
                    else wait_cnt <= wait_cnt + 1'b1;
                end
                S_DESC_PUSH: begin
                    desc_push_valid <= 1'b0;
                    rsp_mem[0] <= (desc_level + 32'd1);
                    rsp_mem[1] <= (desc_level + 32'd1) >> 8;
                    rsp_mem[2] <= (desc_pushed + 32'd1);
                    rsp_mem[3] <= (desc_pushed + 32'd1) >> 8;
                    rsp_mem[4] <= (desc_pushed + 32'd1) >> 16;
                    rsp_mem[5] <= (desc_pushed + 32'd1) >> 24;
                    set_rsp(8'h84, 16'd6);
                end
                S_RUN_WAIT: begin
                    if (desc_level == 0 && desc_done_count == desc_pushed &&
                        tile_busy_mask == 8'b0 && !layer_busy &&
                        !vec_busy) begin
                        rsp_mem[0] <= session_r;
                        rsp_mem[1] <= reduce_result[7:0] ^ last_token_r[7:0];
                        rsp_mem[2] <= reduce_result[15:8] ^ last_token_r[15:8]
                                      ^ session_r;
                        rsp_mem[3] <= reduce_result[23:16]
                                      ^ last_token_r[23:16];
                        rsp_mem[4] <= last_token_r[31:24];
                        rsp_mem[5] <= 8'h01;   // final flag
                        rsp_mem[6] <= barrier_epoch[7:0];
                        rsp_mem[7] <= barrier_epoch[15:8];
                        rsp_mem[8] <= reduce_result[7:0];
                        rsp_mem[9] <= reduce_result[15:8];
                        rsp_mem[10] <= reduce_result[23:16];
                        rsp_mem[11] <= reduce_result[31:24];
                        set_rsp(8'h85, 16'd12);
                    end else if (wait_cnt >= WAIT_TIMEOUT)
                        set_error(ERR_TIMEOUT);
                    else wait_cnt <= wait_cnt + 1'b1;
                end
                S_SD_INIT_WAIT: begin
                    if (sd_err) set_error(ERR_SD);
                    else if (sd_done) begin
                        if (sd_for_load) begin
                            sd_read_start <= 1'b1; wait_cnt <= 0;
                            state <= S_SD_READ_WAIT;
                        end else begin
                            rsp_mem[0] <= {7'b0, sd_ready};
                            rsp_mem[1] <= {7'b0, sd_ccs};
                            rsp_mem[2] <= sd_err_code;
                            set_rsp(8'h8B, 16'd3);
                        end
                    end else if (wait_cnt >= WAIT_TIMEOUT)
                        set_error(ERR_TIMEOUT);
                    else wait_cnt <= wait_cnt + 1'b1;
                end
                S_SD_READ_WAIT: begin
                    if (sd_err) set_error(ERR_SD);
                    else if (sd_done && sdw_idle) begin
                        load_total_bytes <= load_total_bytes + load_bytes;
                        rsp_mem[0] <= load_bytes[7:0];
                        rsp_mem[1] <= load_bytes[15:8];
                        rsp_mem[2] <= load_bytes[23:16];
                        rsp_mem[3] <= load_bytes[31:24];
                        rsp_mem[4] <= sd_lba[7:0];
                        rsp_mem[5] <= sd_lba[15:8];
                        rsp_mem[6] <= sd_lba[23:16];
                        rsp_mem[7] <= sd_lba[31:24];
                        set_rsp(8'h8A, 16'd8);
                    end else if (wait_cnt >= WAIT_TIMEOUT)
                        set_error(ERR_TIMEOUT);
                    else wait_cnt <= wait_cnt + 1'b1;
                end
                S_LAYER_WAIT: begin
                    if (layer_busy) layer_seen_busy <= 1'b1;
                    if (layer_seen_busy && !layer_busy && !vec_busy) begin
                        rsp_mem[0] <= {7'b0, layer_err};
                        rsp_mem[1] <= ctrl_err_code;
                        rsp_mem[2] <= layer_steps[7:0];
                        rsp_mem[3] <= layer_steps[15:8];
                        rsp_mem[4] <= vec_op_count[7:0];
                        rsp_mem[5] <= vec_op_count[15:8];
                        rsp_mem[6] <= reduce_result[7:0];
                        rsp_mem[7] <= reduce_result[15:8];
                        rsp_mem[8] <= reduce_result[23:16];
                        rsp_mem[9] <= reduce_result[31:24];
                        rsp_mem[10] <= barrier_epoch[7:0];
                        rsp_mem[11] <= barrier_epoch[15:8];
                        rsp_mem[12] <= vec_checksum[7:0];
                        rsp_mem[13] <= vec_checksum[15:8];
                        rsp_mem[14] <= vec_checksum[23:16];
                        rsp_mem[15] <= vec_checksum[31:24];
                        set_rsp(8'h8C, 16'd16);
                    end else if (wait_cnt >= WAIT_TIMEOUT)
                        set_error(ERR_TIMEOUT);
                    else wait_cnt <= wait_cnt + 1'b1;
                end
                S_VEC_LOAD: begin
                  if (pl_wait) begin
                    pl_wait <= 1'b0;
                  end else begin
                    // stream payload bytes into 64-bit scratch words
                    vec_word_r[((idx - 16'd3) & 16'd7) * 8 +: 8] <=
                        pl_rd_data;
                    if (((idx - 16'd3) & 16'd7) == 16'd7) begin
                        vec_scr_wr_en <= 1'b1;
                        vec_scr_bank <= vec_bank_r;
                        vec_scr_addr <= vec_woff_r[5:0] +
                                        ((idx - 16'd3) >> 3);
                        vec_scr_wr_data <= {pl_rd_data,
                                            vec_word_r[55:0]};
                    end
                    if (idx + 1'b1 >= len_r) begin
                        rsp_mem[0] <= {6'b0, vec_bank_r};
                        rsp_mem[1] <= vec_woff_r[7:0];
                        rsp_mem[2] <= vec_woff_r[15:8];
                        rsp_mem[3] <= vec_words_r[7:0];
                        rsp_mem[4] <= vec_words_r[15:8];
                        set_rsp(8'h8D, 16'd5);
                    end else begin
                        idx <= idx + 1'b1; pl_rd_addr <= idx + 1'b1;
                        pl_wait <= 1'b1;
                    end
                  end
                end
                S_VEC_READ: begin
                    // idx = word index; pulse rd_en, wait 3 cycles
                    // (sync scratch read), capture word into rsp_mem
                    if (vec_rd_wait == 3'd0) begin
                        vec_scr_rd_en <= 1'b1;
                        vec_scr_bank <= vec_bank_r;
                        vec_scr_addr <= vec_woff_r[5:0] + idx[5:0];
                        vec_rd_wait <= 3'd1;
                    end else if (vec_rd_wait < 3'd4) begin
                        vec_rd_wait <= vec_rd_wait + 3'd1;
                    end else begin
                        for (i = 0; i < 8; i = i + 1)
                            rsp_mem[3 + idx*8 + i] <=
                                vec_scr_rd_data[i*8 +: 8];
                        vec_rd_wait <= 3'b0;
                        if (idx + 1'b1 >= vec_words_r) begin
                            idx <= 16'b0;
                            set_rsp(8'h8E, 16'd3 + (vec_words_r << 3));
                        end else idx <= idx + 1'b1;
                    end
                end
                S_RSP_HDR: begin
                    rsp_valid <= 1'b1; idx <= 0;
                    if (rsp_valid && rsp_ready) begin
                        rsp_valid <= 1'b0;
                        state <= (rsp_len == 0) ? S_RSP_WAIT : S_RSP_STREAM;
                    end
                end
                S_RSP_STREAM: begin
                    if (rsp_byte_ready) begin
                        if (idx + 1'b1 >= rsp_len) state <= S_RSP_WAIT;
                        else idx <= idx + 1'b1;
                    end
                end
                S_RSP_WAIT: if (rsp_done) state <= S_ACK;
                S_ACK: begin frm_ack <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
