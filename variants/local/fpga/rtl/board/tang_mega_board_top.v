// Tang Mega 138K board top (pre-Gowin slice): reset synchronizer,
// UART host link (115200 default), framed host protocol + controller,
// descriptor queue, piranha_cluster, DDR adapter (abstract user IF),
// SD SPI host streaming into DDR, status LEDs/counters.
//
// Descriptor sources, muxed into the cluster (one at a time):
//   - host DESC frames via desc_queue (legacy path, unchanged);
//   - LAYER command: piranha_layer_seq program stream through
//     f00_cluster_ctrl (validation, event wait, watchdog), which
//     owns the cluster while layer_active; DESC is rejected busy
//     and LAYER is rejected unless the queue has drained.
// OP_VEC descriptors from either source also start the vector unit
// (piranha_vector_unit) on its scratch; the descriptor completion
// to the source is held until both cluster and vector unit finish,
// and no further descriptor is accepted meanwhile, so VEC stages
// execute in program order. Stage mapping: 1 RMSNorm (n=param,
// latched as slice width), 2 RoPE (n=slice width, cos/sin in
// scratch B/C), 3 KV append (n=slice width, base=desc src,
// position=param; beats counted/sunk here -- DDR binding is the
// stage-2 DDR-IP slice), 4 attention->softmax (n=param=ctx),
// 5 residual, 6 SwiGLU (n=slice width). Vector fault completes
// the descriptor with desc_error code 5. Scratch is host-loaded/
// read via VEC_LOAD/VEC_READ when idle; tile accumulators are not
// yet routed into scratch (activations cross via host/DMA_A).
//
// NO pin assignments, NO DDR PHY, NO clock generation claimed: clk50,
// uart, led, defect_mask, DDR and SD ports are abstract board-facing
// signals to be bound at Gowin bring-up with the board in hand.
// Tile-count fallback: NTILE is a parameter (1/2/4/8 on this board
// top: defect_mask/tile_busy board ports are 8-bit, so NTILE<=8
// here; the cluster/controller/descriptor path itself carries a
// 32-bit tile mask for NTILE<=32). Default 8x16 is
// the Mega design point; smaller values are the fallback ladder if
// fit/timing at PnR says so. No LUT/Fmax claim is made here.
`timescale 1ns/1ps
module tang_mega_board_top #(
    parameter NTILE        = 8,
    parameter LANES        = 16,
    parameter WDEPTH       = 1024,
    parameter ADEPTH       = 256,
    parameter CLK_HZ       = 50000000,
    parameter BAUD         = 115200,
    parameter MAX_PAYLOAD  = 512,
    parameter DESC_DEPTH   = 16,
    parameter DDR_BYTES    = 32'h10000000,
    parameter WAIT_TIMEOUT = 50000000,
    parameter CTRL_TIMEOUT = 100000
) (
    input  wire        clk50,
    input  wire        rst_n,
    input  wire        uart_rx,
    output wire        uart_tx,
    output wire [7:0]  led,
    input  wire [7:0]  defect_mask,
    // abstract DDR user interface (see ddr_adapter.v contract)
    output wire        ddr_req_valid,
    input  wire        ddr_req_ready,
    output wire        ddr_req_write,
    output wire [31:0] ddr_req_addr,
    output wire [7:0]  ddr_req_beats,
    output wire        ddr_wvalid,
    input  wire        ddr_wready,
    output wire [255:0] ddr_wdata,
    output wire [31:0] ddr_wstrb,
    output wire        ddr_wlast,
    input  wire        ddr_rvalid,
    output wire        ddr_rready,
    input  wire [255:0] ddr_rdata,
    input  wire        ddr_rlast,
    input  wire        ddr_rerr,
    input  wire        ddr_rsp_valid,
    input  wire        ddr_rsp_err,
    // abstract SD SPI pins
    output wire        sd_sclk,
    output wire        sd_mosi,
    input  wire        sd_miso,
    output wire        sd_cs_n,
    // status counters / observability
    output wire [15:0] desc_done_count,
    output wire [15:0] err_total,
    output wire [7:0]  tile_busy,
    output wire signed [31:0] reduce_result,
    output wire [15:0] barrier_epoch,
    // cluster descriptor fault + VEC stage observability
    output wire [7:0]  desc_err_code,
    output wire [7:0]  vec_stage,
    output wire [15:0] vec_count,
    output wire [31:0] vec_checksum,
    // layer/controller/vector observability
    output wire        layer_busy,
    output wire        layer_err,
    output wire [7:0]  layer_stage,
    output wire [15:0] layer_steps,
    output wire [15:0] ctrl_status,
    output wire [7:0]  ctrl_err_code,
    output wire [15:0] ctrl_issued,
    output wire [15:0] ctrl_completed,
    output wire        vec_busy,
    output wire        vec_err,
    output wire [3:0]  vec_last_op,
    output wire [15:0] vec_op_count,
    output wire [31:0] vec_unit_checksum,
    output wire [15:0] kv_beat_count,
    output wire [63:0] last_kv_addr
);
    wire clk = clk50;
    wire rst;
    reset_sync #(.STAGES(2)) u_rst (.clk(clk), .rst_n_in(rst_n), .rst_out(rst));

    // ---- UART ----
    wire       urx_valid, urx_ready, framing_err, overrun_err;
    wire [7:0] urx_data;
    wire       utx_valid, utx_ready, utx_busy;
    wire [7:0] utx_data;
    uart_rx #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_urx (
        .clk(clk), .rst(rst), .rx_pin(uart_rx),
        .rx_valid(urx_valid), .rx_ready(urx_ready), .rx_data(urx_data),
        .framing_err(framing_err), .overrun_err(overrun_err));
    uart_tx #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_utx (
        .clk(clk), .rst(rst), .tx_valid(utx_valid), .tx_ready(utx_ready),
        .tx_data(utx_data), .tx_pin(uart_tx), .tx_busy(utx_busy));

    // ---- host protocol ----
    wire        frm_valid, frm_ack;
    wire [7:0]  frm_op;
    wire [15:0] frm_len, pl_rd_addr;
    wire [7:0]  pl_rd_data;
    wire        rsp_valid, rsp_ready, rsp_byte_valid, rsp_byte_ready, rsp_done;
    wire [7:0]  rsp_op, rsp_byte_data;
    wire [15:0] rsp_len, proto_err_count, proto_frame_count;
    host_proto #(.MAX_PAYLOAD(MAX_PAYLOAD)) u_proto (
        .clk(clk), .rst(rst),
        .rx_valid(urx_valid), .rx_ready(urx_ready), .rx_data(urx_data),
        .tx_valid(utx_valid), .tx_ready(utx_ready), .tx_data(utx_data),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready),
        .rsp_op(rsp_op), .rsp_len(rsp_len),
        .rsp_byte_valid(rsp_byte_valid), .rsp_byte_ready(rsp_byte_ready),
        .rsp_byte_data(rsp_byte_data), .rsp_done(rsp_done),
        .err_count(proto_err_count), .frame_count(proto_frame_count));

    // ---- descriptor sources: host queue | layer program ----
    wire        desc_push_valid, desc_push_ready;
    wire [255:0] desc_push_data;
    wire        q_desc_valid, q_desc_ready;
    wire [255:0] q_desc;
    wire [31:0] desc_level, desc_pushed, desc_done32;
    wire        desc_empty;
    reg         layer_active;
    wire        src_done;              // muxed completion to source
    wire [7:0]  src_event, src_err_code;
    wire        src_error;
    desc_queue #(.DEPTH(DESC_DEPTH)) u_dq (
        .clk(clk), .rst(rst),
        .push_valid(desc_push_valid), .push_ready(desc_push_ready),
        .push_desc(desc_push_data),
        .cl_desc_valid(q_desc_valid), .cl_desc_ready(q_desc_ready),
        .cl_desc(q_desc),
        .cl_desc_done(src_done && !layer_active),
        .level(desc_level), .empty(desc_empty),
        .pushed_count(desc_pushed), .done_count(desc_done32));

    // layer sequencer + F00-class controller (LAYER command path;
    // cfg/start/status wires to board_ctrl declared below)
    wire        layer_start_w;
    wire [31:0] layer_mask_w;
    wire [15:0] layer_k_chunks_w, layer_position_w;
    wire [7:0]  layer_batch_w, layer_expert_w;
    wire [31:0] layer_w_src_w, layer_act_src_w, layer_kv_base_w;
    wire        seq_busy, seq_done, seq_err;
    wire [15:0] seq_steps;
    wire [7:0]  seq_stage;
    wire        seq_desc_valid, seq_desc_ready, seq_desc_last;
    wire [255:0] seq_desc;
    wire        prog_done_w, prog_abort_w;
    piranha_layer_seq #(.NTILE(NTILE), .LANES(LANES)) u_layer_seq (
        .clk(clk), .rst(rst),
        .start(layer_start_w && !layer_active),
        .cfg_mask(layer_mask_w), .cfg_k_chunks(layer_k_chunks_w),
        .cfg_batch(layer_batch_w), .cfg_position(layer_position_w),
        .cfg_w_src({32'b0, layer_w_src_w}),
        .cfg_act_src({32'b0, layer_act_src_w}),
        .cfg_kv_base({32'b0, layer_kv_base_w}),
        .cfg_expert(layer_expert_w),
        .busy(seq_busy), .done(seq_done), .err_sticky(seq_err),
        .step_count(seq_steps), .stage_id(seq_stage),
        .desc_valid(seq_desc_valid), .desc_ready(seq_desc_ready),
        .desc(seq_desc), .desc_last(seq_desc_last),
        .prog_done(prog_done_w), .prog_abort(prog_abort_w));
    wire        ctrl_busy_w, ctrl_irq_done, ctrl_irq_error;
    wire        ctrl_desc_valid, ctrl_desc_ready;
    wire [255:0] ctrl_desc;
    wire [7:0]  ctrl_cluster_err, ctrl_last_op, ctrl_last_event;
    wire [15:0] ctrl_error_index, ctrl_prog_index;
    f00_cluster_ctrl #(.NTILE(NTILE), .RING_DEPTH(16),
                       .TIMEOUT_CYCLES(CTRL_TIMEOUT)) u_f00 (
        .clk(clk), .rst(rst),
        .start_ring(1'b0), .ring_count(16'b0),
        .start_prog(layer_start_w && !layer_active),
        .abort_req(1'b0), .clear_error(1'b0), .timeout_cfg(32'b0),
        .busy(ctrl_busy_w), .irq_done(ctrl_irq_done),
        .irq_error(ctrl_irq_error),
        .ring_addr(), .ring_data(256'b0),
        .prog_valid(seq_desc_valid), .prog_ready(seq_desc_ready),
        .prog_desc(seq_desc), .prog_last(seq_desc_last),
        .prog_done(prog_done_w), .prog_abort(prog_abort_w),
        .desc_valid(ctrl_desc_valid), .desc_ready(ctrl_desc_ready),
        .desc(ctrl_desc), .desc_done(src_done && layer_active),
        .desc_event(src_event), .desc_error(src_error),
        .desc_err_code(src_err_code),
        .status(ctrl_status), .error_code(ctrl_err_code),
        .cluster_err(ctrl_cluster_err), .error_index(ctrl_error_index),
        .prog_index(ctrl_prog_index), .issued_count(ctrl_issued),
        .completed_count(ctrl_completed), .last_op(ctrl_last_op),
        .last_event(ctrl_last_event));
    assign layer_busy = layer_active || seq_busy || ctrl_busy_w;
    assign layer_err = seq_err || (ctrl_err_code != 8'b0);
    assign layer_stage = seq_stage;
    assign layer_steps = seq_steps;
    always @(posedge clk) begin
        if (rst) layer_active <= 1'b0;
        else if (layer_start_w && !layer_active) layer_active <= 1'b1;
        else if (ctrl_irq_done || ctrl_irq_error) layer_active <= 1'b0;
    end

    // ---- vector unit + OP_VEC intercept ----
    wire        vec_done_w, vec_err_w;
    wire [7:0]  vec_err_code_w;
    wire        vec_scr_wr_en_w, vec_scr_rd_en_w;
    wire [1:0]  vec_scr_bank_w;
    wire [5:0]  vec_scr_addr_w;
    wire [63:0] vec_scr_wr_data_w, vec_scr_rd_data_w;
    reg         vec_start_r;
    reg [3:0]   vec_op_r;
    reg [15:0]  vec_n_r, slice_width_r;
    reg [63:0]  vec_kv_base_r;
    reg [15:0]  vec_kv_pos_r;
    wire        kv_wr_valid_w;
    wire [63:0] kv_wr_addr_w, kv_wr_data_w;
    wire [7:0]  kv_wr_strb_w;
    piranha_vector_unit #(.LANES(4), .DEPTH(256), .WAW(6)) u_vec (
        .clk(clk), .rst(rst), .start(vec_start_r), .op(vec_op_r),
        .n(vec_n_r),
        .kv_base(vec_kv_base_r), .kv_layer(8'b0), .kv_head(8'b0),
        .kv_position(vec_kv_pos_r), .kv_head_dim(slice_width_r),
        .kv_heads(16'd1), .kv_max_ctx(16'hFFFF),
        .busy(vec_busy), .done(vec_done_w),
        .err_sticky(vec_err_w), .err_code(vec_err_code_w),
        .last_op(vec_last_op), .op_count(vec_op_count),
        .out_checksum(vec_unit_checksum),
        .last_kv_addr(last_kv_addr), .kv_beat_count(kv_beat_count),
        .scr_wr_en(vec_scr_wr_en_w), .scr_bank(vec_scr_bank_w),
        .scr_addr(vec_scr_addr_w), .scr_wr_data(vec_scr_wr_data_w),
        .scr_rd_en(vec_scr_rd_en_w), .scr_rd_data(vec_scr_rd_data_w),
        .kv_wr_valid(kv_wr_valid_w), .kv_wr_ready(1'b1),
        .kv_wr_addr(kv_wr_addr_w), .kv_wr_data(kv_wr_data_w),
        .kv_wr_strb(kv_wr_strb_w));
    assign vec_err = vec_err_w;

    // descriptor mux into cluster, held while a VEC stage executes
    wire        sel_valid = layer_active ? ctrl_desc_valid
                                         : q_desc_valid;
    wire [255:0] sel_desc = layer_active ? ctrl_desc : q_desc;
    reg         vec_hold, vec_cluster_done, vec_done_seen;
    reg [31:0]  vec_hold_cnt;   // watchdog: never wedge the mux
    reg [7:0]   held_event, held_err_code;
    reg         held_error;
    wire        cl_desc_valid = sel_valid && !vec_hold;
    wire        cl_desc_ready;
    wire [255:0] cl_desc = sel_desc;
    wire        cl_desc_done, cl_desc_error;
    wire [7:0]  cl_desc_event, cl_desc_err_code;
    assign q_desc_ready = !layer_active && cl_desc_ready && !vec_hold;
    assign ctrl_desc_ready = layer_active && cl_desc_ready && !vec_hold;
    wire cl_accept = cl_desc_valid && cl_desc_ready;
    wire sel_is_vec = (sel_desc[7:0] == 8'd7) &&
                      (sel_desc[199:192] >= 8'd1) &&
                      (sel_desc[199:192] <= 8'd6);
    // completion to source: immediate unless VEC hold is active
    assign src_done = vec_hold ? (vec_cluster_done && vec_done_seen)
                               : cl_desc_done;
    assign src_event = vec_hold ? held_event : cl_desc_event;
    assign src_error = vec_hold ? held_error : cl_desc_error;
    assign src_err_code = vec_hold ? held_err_code : cl_desc_err_code;
    assign desc_done_count = desc_done32[15:0] + ctrl_completed;

    always @(posedge clk) begin
        if (rst) begin
            vec_hold <= 1'b0; vec_cluster_done <= 1'b0;
            vec_done_seen <= 1'b0; vec_hold_cnt <= 32'b0;
            held_event <= 8'b0;
            held_err_code <= 8'b0; held_error <= 1'b0;
            vec_start_r <= 1'b0; vec_op_r <= 4'b0; vec_n_r <= 16'b0;
            slice_width_r <= 16'b0; vec_kv_base_r <= 64'b0;
            vec_kv_pos_r <= 16'b0;
        end else begin
            vec_start_r <= 1'b0;
            if (cl_accept && sel_is_vec && !vec_hold) begin
                vec_hold <= 1'b1;
                vec_cluster_done <= 1'b0;
                vec_done_seen <= 1'b0;
                vec_start_r <= 1'b1;
                // stage -> op (attention stage runs softmax step)
                vec_op_r <= sel_desc[195:192];
                vec_kv_base_r <= sel_desc[127:64];
                vec_kv_pos_r <= sel_desc[223:208];
                case (sel_desc[199:192])
                    8'd1: begin          // RMSNorm: n=param=slice width
                        vec_n_r <= sel_desc[223:208];
                        slice_width_r <= sel_desc[223:208];
                    end
                    8'd4: vec_n_r <= sel_desc[223:208]; // softmax ctx
                    default: vec_n_r <= slice_width_r;
                endcase
            end
            if (vec_hold && cl_desc_done && !vec_cluster_done) begin
                vec_cluster_done <= 1'b1;
                held_event <= cl_desc_event;
                // keep a vector fault already latched (vec may
                // finish before the cluster); cluster code wins
                held_error <= cl_desc_error || held_error;
                if (cl_desc_error) held_err_code <= cl_desc_err_code;
            end
            if (vec_hold && vec_done_w) begin
                vec_done_seen <= 1'b1;
                if (vec_err_w && !held_error) begin
                    held_error <= 1'b1;
                    held_err_code <= 8'd5;   // vector-unit fault
                end
            end
            if (vec_hold && vec_cluster_done && vec_done_seen) begin
                vec_hold <= 1'b0;
                vec_cluster_done <= 1'b0;
                vec_done_seen <= 1'b0;
                vec_hold_cnt <= 32'b0;
            end else if (vec_hold) begin
                // vector unit should finish in << CTRL_TIMEOUT;
                // if it ever wedges, complete with a fault rather
                // than blocking the descriptor path forever
                if (vec_hold_cnt >= CTRL_TIMEOUT[31:0]) begin
                    vec_done_seen <= 1'b1;
                    vec_cluster_done <= 1'b1;
                    held_error <= 1'b1;
                    held_err_code <= 8'd5;
                    vec_hold_cnt <= 32'b0;
                end else vec_hold_cnt <= vec_hold_cnt + 32'd1;
            end
        end
    end

    // ---- cluster ----
    wire        cl_mem_req_valid, cl_mem_req_ready, cl_mem_rsp_valid;
    wire [63:0] cl_mem_req_addr, cl_mem_rsp_data;
    wire [NTILE-1:0] tile_busy_i;
    wire        barrier_done, mode_prefill, mode_ws;
    wire [63:0] kv_base;
    wire [7:0]  active_expert;
    wire signed [31:0] acc_out;
    wire        mesh_in_ready, mesh_out_valid;
    wire [31:0] mesh_out_data;
    piranha_cluster #(.NTILE(NTILE), .LANES(LANES),
                      .WDEPTH(WDEPTH), .ADEPTH(ADEPTH)) u_cluster (
        .clk(clk), .rst(rst),
        .desc_valid(cl_desc_valid), .desc_ready(cl_desc_ready),
        .desc(cl_desc), .desc_done(cl_desc_done),
        .desc_event(cl_desc_event),
        .desc_error(cl_desc_error), .desc_err_code(cl_desc_err_code),
        .mem_req_valid(cl_mem_req_valid), .mem_req_ready(cl_mem_req_ready),
        .mem_req_addr(cl_mem_req_addr),
        .mem_rsp_valid(cl_mem_rsp_valid), .mem_rsp_data(cl_mem_rsp_data),
        .defect_mask_in(defect_mask[NTILE-1:0]), .tile_busy(tile_busy_i),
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
    assign tile_busy = tile_busy_i;  // zero-extends when NTILE<8
    assign desc_err_code = cl_desc_err_code;

    // ---- SD host + SD->DDR address counter ----
    wire        sd_init_start, sd_read_start, sd_busy, sd_ready, sd_done;
    wire        sd_err, sd_ccs, sd_rd_valid, sd_rd_ready, sd_block_done;
    wire [7:0]  sd_err_code, sd_rd_data;
    wire [31:0] sd_lba, sd_ddr_base;
    wire [15:0] sd_count;
    sd_spi_host #(.CLK_HZ(CLK_HZ)) u_sd (
        .clk(clk), .rst(rst),
        .init_start(sd_init_start), .read_start(sd_read_start),
        .read_lba(sd_lba), .read_count(sd_count),
        .busy(sd_busy), .ready(sd_ready), .done(sd_done),
        .err(sd_err), .err_code(sd_err_code), .ccs(sd_ccs),
        .rd_valid(sd_rd_valid), .rd_ready(sd_rd_ready), .rd_data(sd_rd_data),
        .rd_block_done(sd_block_done),
        .spi_sclk(sd_sclk), .spi_mosi(sd_mosi), .spi_miso(sd_miso),
        .spi_cs_n(sd_cs_n));

    reg [31:0] sdw_base_r, sdw_cnt, sdw_total;
    wire       sdw_valid, sdw_ready, sdw_idle, sdw_err;
    always @(posedge clk) begin
        if (rst) begin sdw_base_r <= 0; sdw_cnt <= 0; sdw_total <= 0; end
        else if (sd_read_start) begin
            sdw_base_r <= sd_ddr_base; sdw_cnt <= 0;
            sdw_total <= {sd_count, 9'b0};
        end else if (sdw_valid && sdw_ready) sdw_cnt <= sdw_cnt + 1'b1;
    end
    assign sdw_valid  = sd_rd_valid;
    assign sd_rd_ready = sdw_ready;
    wire [31:0] sdw_addr = sdw_base_r + sdw_cnt;
    wire        sdw_last = (sdw_cnt + 1'b1 >= sdw_total);

    // ---- DDR adapter ----
    wire        ld_valid, ld_ready, ld_last, ld_idle, ld_err;
    wire [31:0] ld_addr;
    wire [7:0]  ld_data;
    wire        ddr_busy;
    wire [31:0] stage_level;
    wire [15:0] ddr_err_count;
    ddr_adapter #(.DDR_BYTES(DDR_BYTES)) u_ddr (
        .clk(clk), .rst(rst),
        .cl_req_valid(cl_mem_req_valid), .cl_req_ready(cl_mem_req_ready),
        .cl_req_addr(cl_mem_req_addr),
        .cl_rsp_valid(cl_mem_rsp_valid), .cl_rsp_data(cl_mem_rsp_data),
        .ld_valid(ld_valid), .ld_ready(ld_ready), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(ld_idle),
        .ld_err(ld_err),
        .sdw_valid(sdw_valid), .sdw_ready(sdw_ready), .sdw_addr(sdw_addr),
        .sdw_data(sd_rd_data), .sdw_last(sdw_last), .sdw_idle(sdw_idle),
        .sdw_err(sdw_err),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(ddr_req_ready),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(ddr_wready),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb), .ddr_wlast(ddr_wlast),
        .ddr_rvalid(ddr_rvalid), .ddr_rready(ddr_rready),
        .ddr_rdata(ddr_rdata), .ddr_rlast(ddr_rlast), .ddr_rerr(ddr_rerr),
        .ddr_rsp_valid(ddr_rsp_valid), .ddr_rsp_err(ddr_rsp_err),
        .busy(ddr_busy), .stage_level(stage_level),
        .err_count(ddr_err_count));

    // ---- board controller ----
    wire        ctrl_busy;
    wire [15:0] ctrl_err_count;
    wire [31:0] load_total_bytes;
    board_ctrl #(.NTILE(NTILE), .LANES(LANES), .WDEPTH(WDEPTH),
                 .ADEPTH(ADEPTH), .MAX_PAYLOAD(MAX_PAYLOAD),
                 .DDR_BYTES(DDR_BYTES), .WAIT_TIMEOUT(WAIT_TIMEOUT)) u_ctrl (
        .clk(clk), .rst(rst),
        .frm_valid(frm_valid), .frm_op(frm_op), .frm_len(frm_len),
        .pl_rd_addr(pl_rd_addr), .pl_rd_data(pl_rd_data), .frm_ack(frm_ack),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready),
        .rsp_op(rsp_op), .rsp_len(rsp_len),
        .rsp_byte_valid(rsp_byte_valid), .rsp_byte_ready(rsp_byte_ready),
        .rsp_byte_data(rsp_byte_data), .rsp_done(rsp_done),
        .desc_push_valid(desc_push_valid), .desc_push_ready(desc_push_ready),
        .desc_push_data(desc_push_data), .desc_level(desc_level),
        .desc_pushed(desc_pushed), .desc_done_count(desc_done32),
        .tile_busy_mask(tile_busy), .barrier_epoch(barrier_epoch),
        .reduce_result(reduce_result), .defect_mask(defect_mask),
        .ld_valid(ld_valid), .ld_ready(ld_ready), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(ld_idle),
        .sd_init_start(sd_init_start), .sd_read_start(sd_read_start),
        .sd_lba(sd_lba), .sd_count(sd_count), .sd_ddr_base(sd_ddr_base),
        .sd_busy(sd_busy), .sd_ready(sd_ready), .sd_done(sd_done),
        .sd_err(sd_err), .sd_err_code(sd_err_code), .sd_ccs(sd_ccs),
        .sdw_idle(sdw_idle),
        .layer_start(layer_start_w), .layer_mask(layer_mask_w),
        .layer_k_chunks(layer_k_chunks_w), .layer_batch(layer_batch_w),
        .layer_position(layer_position_w),
        .layer_expert(layer_expert_w), .layer_w_src(layer_w_src_w),
        .layer_act_src(layer_act_src_w),
        .layer_kv_base(layer_kv_base_w),
        .layer_busy(layer_busy), .layer_err(layer_err),
        .layer_stage(layer_stage), .layer_steps(layer_steps),
        .ctrl_err_code(ctrl_err_code), .ctrl_issued(ctrl_issued),
        .ctrl_completed(ctrl_completed),
        .vec_busy(vec_busy), .vec_err(vec_err),
        .vec_last_op(vec_last_op), .vec_op_count(vec_op_count),
        .vec_checksum(vec_unit_checksum),
        .vec_scr_wr_en(vec_scr_wr_en_w), .vec_scr_bank(vec_scr_bank_w),
        .vec_scr_addr(vec_scr_addr_w),
        .vec_scr_wr_data(vec_scr_wr_data_w),
        .vec_scr_rd_en(vec_scr_rd_en_w),
        .vec_scr_rd_data(vec_scr_rd_data_w),
        .ddr_busy(ddr_busy), .ddr_err_count(ddr_err_count),
        .proto_err_count(proto_err_count),
        .ctrl_busy(ctrl_busy), .ctrl_err_count(ctrl_err_count),
        .load_total_bytes(load_total_bytes));

    // ---- LEDs / counters ----
    reg [25:0] heartbeat;
    always @(posedge clk) begin
        if (rst) heartbeat <= 0; else heartbeat <= heartbeat + 1'b1;
    end
    reg [15:0] desc_err_count;
    always @(posedge clk) begin
        if (rst) desc_err_count <= 16'b0;
        else if (cl_desc_error) desc_err_count <= desc_err_count + 16'd1;
    end
    reg [15:0] layer_err_count;
    always @(posedge clk) begin
        if (rst) layer_err_count <= 16'b0;
        else if (ctrl_irq_error) layer_err_count <= layer_err_count + 16'd1;
    end
    assign err_total = proto_err_count + ctrl_err_count + ddr_err_count
                       + desc_err_count + layer_err_count;
    assign led = {utx_busy, (err_total != 0),
                  (|tile_busy) || vec_busy, !desc_empty,
                  ctrl_busy || layer_busy, ddr_busy, sd_ready,
                  heartbeat[25]};
endmodule
