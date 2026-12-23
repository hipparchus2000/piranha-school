// Memory arbiter/adapter between board clients and an abstract DDR
// user interface (256-bit beats, burst read/write). This is NOT a DDR
// PHY/controller: at Gowin bring-up the abstract port binds to the
// vendor DDR3 IP user interface (or a shim); no pins/timing claimed.
//
// Clients (round-robin arbitrated at transaction granularity):
//   A. cluster DMA read: 64-bit req addr -> 64-bit rsp (one
//      outstanding; extracted lane of one 256-bit beat).
//   B. host model-load byte stream -> assembled 256-bit beats.
//   C. SD-card byte stream -> assembled 256-bit beats.
// B/C beats pass through a staging FIFO; consecutive beats are
// grouped into bursts of up to BURST_BEATS. Partial final beats use
// byte strobes. Backpressure everywhere; arbitrary DDR latency is
// tolerated (valid/ready), with an optional per-transaction timeout
// (TIMEOUT=0 disables) that reports an error instead of hanging.
// Out-of-range cluster reads return zero + error count (the cluster
// must never hang); load/SD ranges are bounds-checked by the host
// controller before streaming, and re-checked here (dropped+counted).
//
// Abstract DDR port contract:
//   req: valid/ready, write, byte addr (32B aligned), beats (1..BURST)
//   write data: wvalid/wready/wdata/wstrb/wlast, beats in order
//   read data:  rvalid/rready/rdata/rlast/rerr, beats in order
//   completion: rsp_valid pulse (+rsp_err) after the last beat of
//               every transaction, read or write.
`timescale 1ns/1ps
module ddr_adapter #(
    parameter DDR_BYTES   = 32'h10000000,  // 256 MiB default window
    parameter BURST_BEATS = 8,
    parameter STAGE_DEPTH = 16,            // staging FIFO beats (pow2)
    parameter TIMEOUT     = 0              // cycles; 0 = wait forever
) (
    input  wire         clk,
    input  wire         rst,
    // A: cluster read
    input  wire         cl_req_valid,
    output wire         cl_req_ready,
    input  wire [63:0]  cl_req_addr,
    output reg          cl_rsp_valid,
    output reg  [63:0]  cl_rsp_data,
    // B: host load byte stream
    input  wire         ld_valid,
    output wire         ld_ready,
    input  wire [31:0]  ld_addr,
    input  wire [7:0]   ld_data,
    input  wire         ld_last,
    output wire         ld_idle,       // assembler+staging+DDR drained
    output reg          ld_err,        // pulse
    // C: SD byte stream
    input  wire         sdw_valid,
    output wire         sdw_ready,
    input  wire [31:0]  sdw_addr,
    input  wire [7:0]   sdw_data,
    input  wire         sdw_last,
    output wire         sdw_idle,
    output reg          sdw_err,       // pulse
    // abstract DDR user interface
    output reg          ddr_req_valid,
    input  wire         ddr_req_ready,
    output reg          ddr_req_write,
    output reg  [31:0]  ddr_req_addr,
    output reg  [7:0]   ddr_req_beats,
    output reg          ddr_wvalid,
    input  wire         ddr_wready,
    output reg  [255:0] ddr_wdata,
    output reg  [31:0]  ddr_wstrb,
    output reg          ddr_wlast,
    input  wire         ddr_rvalid,
    output wire         ddr_rready,
    input  wire [255:0] ddr_rdata,
    input  wire         ddr_rlast,
    input  wire         ddr_rerr,
    input  wire         ddr_rsp_valid,
    input  wire         ddr_rsp_err,
    // status
    output wire         busy,
    output wire [31:0]  stage_level,
    output reg  [15:0]  err_count
);
    // ---------- byte assemblers (B=0, C=1) ----------
    reg [255:0] asm_data [0:1];
    reg [31:0]  asm_strb [0:1];
    reg [31:0]  asm_addr [0:1];      // aligned beat address
    reg         asm_active [0:1];     // collecting a beat
    reg         asm_pending [0:1];    // beat complete, awaiting staging
    reg [15:0]  outstanding [0:1];    // staged/in-flight beats per src

    wire        in_valid [0:1];
    wire [31:0] in_addr  [0:1];
    wire [7:0]  in_data  [0:1];
    wire        in_last  [0:1];
    assign in_valid[0] = ld_valid;  assign in_addr[0] = ld_addr;
    assign in_data[0]  = ld_data;   assign in_last[0] = ld_last;
    assign in_valid[1] = sdw_valid; assign in_addr[1] = sdw_addr;
    assign in_data[1]  = sdw_data;  assign in_last[1] = sdw_last;

    wire in_range0 = (ld_addr  < DDR_BYTES);
    wire in_range1 = (sdw_addr < DDR_BYTES);
    // Accept when no completed beat is waiting and the byte belongs to
    // the beat being collected (or starts a fresh one). Out-of-range
    // bytes are accepted-and-dropped so a bad stream cannot wedge.
    wire fits0 = !asm_active[0] || ((ld_addr & ~32'd31) == asm_addr[0]);
    wire fits1 = !asm_active[1] || ((sdw_addr & ~32'd31) == asm_addr[1]);
    assign ld_ready  = !asm_pending[0] && (fits0 || !in_range0);
    assign sdw_ready = !asm_pending[1] && (fits1 || !in_range1);
    wire fire0 = ld_valid && ld_ready;
    wire fire1 = sdw_valid && sdw_ready;
    // A non-fitting in-range byte first flushes the current beat.
    wire flush0 = ld_valid && asm_active[0] && !asm_pending[0] && !fits0 && in_range0;
    wire flush1 = sdw_valid && asm_active[1] && !asm_pending[1] && !fits1 && in_range1;

    assign ld_idle  = !asm_active[0] && !asm_pending[0] && (outstanding[0] == 0);
    assign sdw_idle = !asm_active[1] && !asm_pending[1] && (outstanding[1] == 0);

    // ---------- staging FIFO ----------
    // entry: {src, addr[31:0], strb[31:0], data[255:0]}
    wire        stage_full, stage_empty;
    wire [320:0] stage_rd;
    reg         stage_wr;
    reg  [320:0] stage_wr_data;
    wire        stage_rd_en;
    sync_fifo #(.WIDTH(321), .DEPTH(STAGE_DEPTH)) stage_fifo (
        .clk(clk), .rst(rst), .wr_en(stage_wr), .wr_data(stage_wr_data),
        .full(stage_full), .rd_en(stage_rd_en), .rd_data(stage_rd),
        .empty(stage_empty), .level(stage_level)
    );
    // push arbitration between assemblers: alternate
    reg push_turn;
    wire push0 = asm_pending[0] && !stage_full && (!asm_pending[1] || !push_turn);
    wire push1 = asm_pending[1] && !stage_full && (!asm_pending[0] ||  push_turn);
    always @* begin
        stage_wr = push0 || push1;
        stage_wr_data = push0 ? {1'b0, asm_addr[0], asm_strb[0], asm_data[0]}
                              : {1'b1, asm_addr[1], asm_strb[1], asm_data[1]};
    end

    integer ai;
    always @(posedge clk) begin
        if (rst) begin
            for (ai = 0; ai < 2; ai = ai + 1) begin
                asm_data[ai] <= 0; asm_strb[ai] <= 0; asm_addr[ai] <= 0;
                asm_active[ai] <= 1'b0; asm_pending[ai] <= 1'b0;
                outstanding[ai] <= 0;
            end
            push_turn <= 1'b0; ld_err <= 1'b0; sdw_err <= 1'b0;
        end else begin
            ld_err <= 1'b0; sdw_err <= 1'b0;
            if (push0) begin
                asm_pending[0] <= 1'b0; asm_active[0] <= 1'b0;
                outstanding[0] <= outstanding[0] + 1'b1 - dec0;
                push_turn <= 1'b1;
            end else if (dec0) outstanding[0] <= outstanding[0] - 1'b1;
            if (push1) begin
                asm_pending[1] <= 1'b0; asm_active[1] <= 1'b0;
                outstanding[1] <= outstanding[1] + 1'b1 - dec1;
                push_turn <= 1'b0;
            end else if (dec1) outstanding[1] <= outstanding[1] - 1'b1;

            if (flush0) asm_pending[0] <= 1'b1;
            if (flush1) asm_pending[1] <= 1'b1;

            if (fire0) begin
                if (!in_range0) ld_err <= 1'b1;
                else begin
                    if (!asm_active[0]) begin
                        asm_addr[0] <= ld_addr & ~32'd31;
                        asm_data[0] <= 256'b0; asm_strb[0] <= 32'b0;
                        asm_active[0] <= 1'b1;
                    end
                    asm_data[0][ld_addr[4:0]*8 +: 8] <= ld_data;
                    asm_strb[0][ld_addr[4:0]] <= 1'b1;
                    if (ld_last || (asm_strb[0] | (32'd1 << ld_addr[4:0])) == 32'hFFFFFFFF)
                        asm_pending[0] <= 1'b1;
                end
            end
            if (fire1) begin
                if (!in_range1) sdw_err <= 1'b1;
                else begin
                    if (!asm_active[1]) begin
                        asm_addr[1] <= sdw_addr & ~32'd31;
                        asm_data[1] <= 256'b0; asm_strb[1] <= 32'b0;
                        asm_active[1] <= 1'b1;
                    end
                    asm_data[1][sdw_addr[4:0]*8 +: 8] <= sdw_data;
                    asm_strb[1][sdw_addr[4:0]] <= 1'b1;
                    if (sdw_last || (asm_strb[1] | (32'd1 << sdw_addr[4:0])) == 32'hFFFFFFFF)
                        asm_pending[1] <= 1'b1;
                end
            end
        end
    end

    // ---------- cluster read slot ----------
    reg        rd_pending;
    reg [31:0] rd_addr;
    reg [1:0]  rd_lane;
    assign cl_req_ready = !rd_pending;
    wire cl_fire = cl_req_valid && cl_req_ready;
    wire cl_in_range = (cl_req_addr < DDR_BYTES);

    // ---------- DDR engine ----------
    localparam E_IDLE=3'd0, E_RD_REQ=3'd1, E_RD_DATA=3'd2,
               E_WR_FETCH=3'd3, E_WR_REQ=3'd4, E_WR_DATA=3'd5, E_WR_RSP=3'd6;
    reg [2:0] estate;
    reg last_was_read;
    reg [31:0] timeout_cnt;
    wire timeout_hit = (TIMEOUT != 0) && (timeout_cnt >= TIMEOUT);

    // burst buffer
    reg [255:0] b_data [0:BURST_BEATS-1];
    reg [31:0]  b_strb [0:BURST_BEATS-1];
    reg         b_src  [0:BURST_BEATS-1];
    reg [31:0]  b_addr0;
    reg [7:0]   b_count;      // beats fetched
    reg [7:0]   b_idx;        // beat being written
    reg         rd_got_data, rd_got_rsp, rd_err_r;

    assign busy = (estate != E_IDLE) || rd_pending || !stage_empty;
    assign ddr_rready = (estate == E_RD_DATA);

    // outstanding decrement pulses (beat accepted by DDR / abandoned)
    reg dec0_r, dec1_r;
    wire dec0 = dec0_r;
    wire dec1 = dec1_r;

    wire want_read  = rd_pending;
    wire want_write = !stage_empty;
    wire pick_read  = want_read && (!want_write || !last_was_read);
    wire pick_write = want_write && (!want_read || last_was_read);

    wire fetch_fire = (estate == E_WR_FETCH) && !stage_empty &&
                      (b_count < BURST_BEATS) &&
                      (b_count == 0 ||
                       stage_rd[319:288] == b_addr0 + {b_count, 5'b0});
    assign stage_rd_en = fetch_fire;

    integer bi;
    always @(posedge clk) begin
        if (rst) begin
            estate <= E_IDLE; last_was_read <= 1'b0; timeout_cnt <= 0;
            rd_pending <= 1'b0; rd_addr <= 0; rd_lane <= 0;
            cl_rsp_valid <= 1'b0; cl_rsp_data <= 0;
            ddr_req_valid <= 1'b0; ddr_req_write <= 1'b0;
            ddr_req_addr <= 0; ddr_req_beats <= 0;
            ddr_wvalid <= 1'b0; ddr_wdata <= 0; ddr_wstrb <= 0; ddr_wlast <= 1'b0;
            b_addr0 <= 0; b_count <= 0; b_idx <= 0;
            rd_got_data <= 1'b0; rd_got_rsp <= 1'b0; rd_err_r <= 1'b0;
            err_count <= 0; dec0_r <= 1'b0; dec1_r <= 1'b0;
            for (bi = 0; bi < BURST_BEATS; bi = bi + 1) begin
                b_data[bi] <= 0; b_strb[bi] <= 0; b_src[bi] <= 1'b0;
            end
        end else begin
            cl_rsp_valid <= 1'b0;
            dec0_r <= 1'b0; dec1_r <= 1'b0;
            if (estate == E_IDLE) timeout_cnt <= 0;
            else timeout_cnt <= timeout_cnt + 1'b1;

            if (cl_fire) begin
                if (!cl_in_range) begin
                    cl_rsp_valid <= 1'b1; cl_rsp_data <= 64'b0;
                    err_count <= err_count + 1'b1;
                end else begin
                    rd_pending <= 1'b1;
                    rd_addr <= cl_req_addr[31:0] & ~32'd31;
                    rd_lane <= cl_req_addr[4:3];
                end
            end

            case (estate)
                E_IDLE: begin
                    ddr_req_valid <= 1'b0; ddr_wvalid <= 1'b0;
                    if (pick_read) begin
                        ddr_req_valid <= 1'b1; ddr_req_write <= 1'b0;
                        ddr_req_addr <= rd_addr; ddr_req_beats <= 8'd1;
                        rd_got_data <= 1'b0; rd_got_rsp <= 1'b0; rd_err_r <= 1'b0;
                        estate <= E_RD_REQ;
                    end else if (pick_write) begin
                        b_count <= 0; estate <= E_WR_FETCH;
                    end
                end
                E_RD_REQ: begin
                    if (ddr_req_ready) begin
                        ddr_req_valid <= 1'b0; estate <= E_RD_DATA;
                    end else if (timeout_hit) begin
                        ddr_req_valid <= 1'b0; rd_pending <= 1'b0;
                        cl_rsp_valid <= 1'b1; cl_rsp_data <= 64'b0;
                        err_count <= err_count + 1'b1;
                        last_was_read <= 1'b1; estate <= E_IDLE;
                    end
                end
                E_RD_DATA: begin
                    if (ddr_rvalid) begin
                        cl_rsp_data <= ddr_rdata[rd_lane*64 +: 64];
                        rd_got_data <= 1'b1;
                        if (ddr_rerr) rd_err_r <= 1'b1;
                    end
                    if (ddr_rsp_valid) begin
                        rd_got_rsp <= 1'b1;
                        if (ddr_rsp_err) rd_err_r <= 1'b1;
                    end
                    if ((rd_got_data || ddr_rvalid) &&
                        (rd_got_rsp || ddr_rsp_valid)) begin
                        cl_rsp_valid <= 1'b1;
                        if (rd_err_r || (ddr_rvalid && ddr_rerr) ||
                            (ddr_rsp_valid && ddr_rsp_err))
                            err_count <= err_count + 1'b1;
                        rd_pending <= 1'b0; last_was_read <= 1'b1;
                        estate <= E_IDLE;
                    end else if (timeout_hit) begin
                        cl_rsp_valid <= 1'b1; cl_rsp_data <= 64'b0;
                        err_count <= err_count + 1'b1;
                        rd_pending <= 1'b0; last_was_read <= 1'b1;
                        estate <= E_IDLE;
                    end
                end
                E_WR_FETCH: begin
                    // group consecutive staged beats into one burst
                    if (fetch_fire) begin
                        b_data[b_count % BURST_BEATS] <= stage_rd[255:0];
                        b_strb[b_count % BURST_BEATS] <= stage_rd[287:256];
                        b_src [b_count % BURST_BEATS] <= stage_rd[320];
                        if (b_count == 0) b_addr0 <= stage_rd[319:288];
                        b_count <= b_count + 1'b1;
                    end else if (b_count != 0) begin
                        ddr_req_valid <= 1'b1; ddr_req_write <= 1'b1;
                        ddr_req_addr <= b_addr0; ddr_req_beats <= b_count;
                        b_idx <= 0; estate <= E_WR_REQ;
                    end else estate <= E_IDLE;
                end
                E_WR_REQ: begin
                    if (ddr_req_ready) begin
                        ddr_req_valid <= 1'b0; estate <= E_WR_DATA;
                    end else if (timeout_hit) begin
                        ddr_req_valid <= 1'b0;
                        err_count <= err_count + 1'b1;
                        // abandon: release outstanding beats one per cycle
                        b_idx <= 0; estate <= E_WR_RSP;
                    end
                end
                E_WR_DATA: begin
                    ddr_wvalid <= 1'b1;
                    ddr_wdata  <= b_data[b_idx % BURST_BEATS];
                    ddr_wstrb  <= b_strb[b_idx % BURST_BEATS];
                    ddr_wlast  <= (b_idx + 1'b1 >= b_count);
                    if (ddr_wvalid && ddr_wready) begin
                        if (b_src[b_idx % BURST_BEATS]) dec1_r <= 1'b1;
                        else dec0_r <= 1'b1;
                        if (b_idx + 1'b1 >= b_count) begin
                            ddr_wvalid <= 1'b0; ddr_wlast <= 1'b0;
                            b_idx <= b_count;
                            estate <= E_WR_RSP;
                        end else begin
                            b_idx <= b_idx + 1'b1;
                            ddr_wdata <= b_data[(b_idx + 1'b1) % BURST_BEATS];
                            ddr_wstrb <= b_strb[(b_idx + 1'b1) % BURST_BEATS];
                            ddr_wlast <= (b_idx + 2'd2 >= b_count);
                        end
                    end else if (timeout_hit) begin
                        ddr_wvalid <= 1'b0; ddr_wlast <= 1'b0;
                        err_count <= err_count + 1'b1;
                        estate <= E_WR_RSP;   // b_idx beats remain: released there
                    end
                end
                E_WR_RSP: begin
                    if (ddr_rsp_valid) begin
                        if (ddr_rsp_err) err_count <= err_count + 1'b1;
                        last_was_read <= 1'b0; estate <= E_IDLE;
                    end else if (b_idx < b_count && timeout_hit) begin
                        // timed-out/abandoned burst: drain outstanding
                        if (b_src[b_idx % BURST_BEATS]) dec1_r <= 1'b1;
                        else dec0_r <= 1'b1;
                        b_idx <= b_idx + 1'b1;
                    end else if (timeout_hit) begin
                        err_count <= err_count + 1'b1;
                        last_was_read <= 1'b0; estate <= E_IDLE;
                    end
                end
                default: estate <= E_IDLE;
            endcase
        end
    end
endmodule
