// Self-checking TB: desc_queue ordering/backpressure + ddr_adapter
// against a behavioural DDR model with randomised latency and
// backpressure: cluster 64-bit lane reads, host load write path
// (burst grouping, partial-beat strobes), SD writer arbitration,
// out-of-range read, random load/readback.
`timescale 1ns/1ps
module tb_desc_ddr;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0, i, seed;
    task check; input cond; input [319:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    // ---------- descriptor queue ----------
    reg push_valid = 0; wire push_ready; reg [255:0] push_desc = 0;
    wire cl_valid; reg cl_ready = 0; wire [255:0] cl_desc;
    reg cl_done = 0;
    wire [31:0] dq_level, dq_pushed, dq_done; wire dq_empty;
    desc_queue #(.DEPTH(4)) u_dq (
        .clk(clk), .rst(rst), .push_valid(push_valid),
        .push_ready(push_ready), .push_desc(push_desc),
        .cl_desc_valid(cl_valid), .cl_desc_ready(cl_ready),
        .cl_desc(cl_desc), .cl_desc_done(cl_done),
        .level(dq_level), .empty(dq_empty),
        .pushed_count(dq_pushed), .done_count(dq_done));

    // ---------- DDR adapter ----------
    reg cl_req_valid = 0; wire cl_req_ready; reg [63:0] cl_req_addr = 0;
    wire cl_rsp_valid; wire [63:0] cl_rsp_data;
    reg ld_valid = 0; wire ld_ready; reg [31:0] ld_addr = 0;
    reg [7:0] ld_data = 0; reg ld_last = 0; wire ld_idle, ld_err;
    reg sdw_valid = 0; wire sdw_ready; reg [31:0] sdw_addr = 0;
    reg [7:0] sdw_data = 0; reg sdw_last = 0; wire sdw_idle, sdw_err;
    wire ddr_req_valid, ddr_req_write; reg ddr_req_ready = 0;
    wire [31:0] ddr_req_addr; wire [7:0] ddr_req_beats;
    wire ddr_wvalid, ddr_wlast; reg ddr_wready = 0;
    wire [255:0] ddr_wdata; wire [31:0] ddr_wstrb;
    reg ddr_rvalid = 0; wire ddr_rready; reg [255:0] ddr_rdata = 0;
    reg ddr_rlast = 0, ddr_rsp_valid = 0;
    wire ddr_busy; wire [31:0] stage_level; wire [15:0] ddr_err;
    ddr_adapter #(.DDR_BYTES(65536), .BURST_BEATS(8),
                  .STAGE_DEPTH(16), .TIMEOUT(100000)) u_ddr (
        .clk(clk), .rst(rst),
        .cl_req_valid(cl_req_valid), .cl_req_ready(cl_req_ready),
        .cl_req_addr(cl_req_addr), .cl_rsp_valid(cl_rsp_valid),
        .cl_rsp_data(cl_rsp_data),
        .ld_valid(ld_valid), .ld_ready(ld_ready), .ld_addr(ld_addr),
        .ld_data(ld_data), .ld_last(ld_last), .ld_idle(ld_idle),
        .ld_err(ld_err),
        .sdw_valid(sdw_valid), .sdw_ready(sdw_ready), .sdw_addr(sdw_addr),
        .sdw_data(sdw_data), .sdw_last(sdw_last), .sdw_idle(sdw_idle),
        .sdw_err(sdw_err),
        .ddr_req_valid(ddr_req_valid), .ddr_req_ready(ddr_req_ready),
        .ddr_req_write(ddr_req_write), .ddr_req_addr(ddr_req_addr),
        .ddr_req_beats(ddr_req_beats),
        .ddr_wvalid(ddr_wvalid), .ddr_wready(ddr_wready),
        .ddr_wdata(ddr_wdata), .ddr_wstrb(ddr_wstrb), .ddr_wlast(ddr_wlast),
        .ddr_rvalid(ddr_rvalid), .ddr_rready(ddr_rready),
        .ddr_rdata(ddr_rdata), .ddr_rlast(ddr_rlast), .ddr_rerr(1'b0),
        .ddr_rsp_valid(ddr_rsp_valid), .ddr_rsp_err(1'b0),
        .busy(ddr_busy), .stage_level(stage_level), .err_count(ddr_err));

    // ---------- behavioural DDR model (64 KiB) ----------
    reg [7:0] mem [0:65535];
    integer max_burst = 0, wr_txns = 0, rd_txns = 0;
    localparam M_IDLE=0, M_WR=1, M_RD=2, M_RSP=3;
    integer mstate = M_IDLE, m_beats = 0, m_idx = 0, m_delay = 0;
    reg [31:0] m_addr = 0; reg m_write = 0;
    integer b;
    always @(posedge clk) begin
        if (rst) begin
            mstate <= M_IDLE; ddr_req_ready <= 0; ddr_wready <= 0;
            ddr_rvalid <= 0; ddr_rsp_valid <= 0;
        end else begin
            ddr_rsp_valid <= 0;
            case (mstate)
                M_IDLE: begin
                    ddr_wready <= 0; ddr_rvalid <= 0;
                    // randomised req backpressure
                    ddr_req_ready <= (($random(seed) % 3) != 0);
                    if (ddr_req_valid && ddr_req_ready) begin
                        ddr_req_ready <= 0;
                        m_addr <= ddr_req_addr; m_beats <= ddr_req_beats;
                        m_write <= ddr_req_write; m_idx <= 0;
                        m_delay <= ($random(seed) % 5 + 5) % 5;
                        if (ddr_req_beats > max_burst)
                            max_burst <= ddr_req_beats;
                        if (ddr_req_write) begin wr_txns <= wr_txns + 1; mstate <= M_WR; end
                        else begin rd_txns <= rd_txns + 1; mstate <= M_RD; end
                    end
                end
                M_WR: begin
                    ddr_wready <= (($random(seed) % 3) != 0);
                    if (ddr_wvalid && ddr_wready) begin
                        for (b = 0; b < 32; b = b + 1)
                            if (ddr_wstrb[b])
                                mem[m_addr + m_idx*32 + b] <= ddr_wdata[b*8 +: 8];
                        if (m_idx + 1 >= m_beats) begin
                            ddr_wready <= 0; mstate <= M_RSP;
                        end else m_idx <= m_idx + 1;
                    end
                end
                M_RD: begin
                    if (m_delay > 0) m_delay <= m_delay - 1;
                    else if (!ddr_rvalid) begin
                        for (b = 0; b < 32; b = b + 1)
                            ddr_rdata[b*8 +: 8] <= mem[m_addr + m_idx*32 + b];
                        ddr_rlast <= (m_idx + 1 >= m_beats);
                        ddr_rvalid <= 1;
                    end else if (ddr_rready) begin
                        ddr_rvalid <= 0;
                        if (m_idx + 1 >= m_beats) mstate <= M_RSP;
                        else begin m_idx <= m_idx + 1; m_delay <= 2; end
                    end
                end
                M_RSP: begin ddr_rsp_valid <= 1; mstate <= M_IDLE; end
                default: mstate <= M_IDLE;
            endcase
        end
    end

    // ---------- client tasks ----------
    task cl_read; input [63:0] addr; output [63:0] data;
        integer t;
        begin
            @(negedge clk); cl_req_addr = addr; cl_req_valid = 1;
            @(posedge clk); while (!cl_req_ready) @(posedge clk);
            @(negedge clk); cl_req_valid = 0;
            t = 0; data = 64'hx;
            while (t < 100000) begin
                @(posedge clk); t = t + 1;
                if (cl_rsp_valid) begin data = cl_rsp_data; t = 100000; end
            end
        end
    endtask
    task ld_byte; input [31:0] addr; input [7:0] d; input last;
        begin
            @(negedge clk); ld_addr = addr; ld_data = d;
            ld_last = last; ld_valid = 1;
            @(posedge clk); while (!ld_ready) @(posedge clk);
            @(negedge clk); ld_valid = 0; ld_last = 0;
        end
    endtask
    task sdw_byte; input [31:0] addr; input [7:0] d; input last;
        begin
            @(negedge clk); sdw_addr = addr; sdw_data = d;
            sdw_last = last; sdw_valid = 1;
            @(posedge clk); while (!sdw_ready) @(posedge clk);
            @(negedge clk); sdw_valid = 0; sdw_last = 0;
        end
    endtask
    task wait_idle_ld; integer t;
        begin t = 0;
            while (!ld_idle && t < 200000) begin @(posedge clk); t = t + 1; end
            check(ld_idle, "ld_idle timeout"); end
    endtask
    task wait_idle_sdw; integer t;
        begin t = 0;
            while (!sdw_idle && t < 200000) begin @(posedge clk); t = t + 1; end
            check(sdw_idle, "sdw_idle timeout"); end
    endtask

    reg [63:0] rd;
    reg [7:0] pat [0:1023];
    initial begin
        seed = 32'hBEEF;
        for (i = 0; i < 65536; i = i + 1) mem[i] = 8'hFF;
        repeat (5) @(posedge clk); rst = 0; repeat (5) @(posedge clk);

        // ---- descriptor queue: order, full, drain ----
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge clk); push_desc = i + 1; push_valid = 1;
            @(posedge clk); check(push_ready, "dq push ready");
            @(negedge clk); push_valid = 0;
        end
        check(dq_level == 4 && !push_ready, "dq full at depth");
        for (i = 0; i < 4; i = i + 1) begin
            check(cl_valid && cl_desc == i + 1, "dq order");
            @(negedge clk); cl_ready = 1; @(posedge clk);
            @(negedge clk); cl_ready = 0; cl_done = 1;
            @(posedge clk); @(negedge clk); cl_done = 0;
        end
        check(dq_empty && dq_pushed == 4 && dq_done == 4, "dq counts");

        // ---- load 100 bytes at 0 (burst grouping) ----
        for (i = 0; i < 100; i = i + 1) pat[i] = i * 3 + 1;
        for (i = 0; i < 100; i = i + 1) ld_byte(i, pat[i], i == 99);
        wait_idle_ld;
        for (i = 0; i < 100; i = i + 1)
            check(mem[i] == pat[i], "load bytes in DDR");
        check(max_burst >= 2, "consecutive beats grouped into burst");
        check(mem[100] == 8'hFF, "partial beat strobe respected");

        // ---- cluster lane reads ----
        cl_read(0, rd);
        check(rd == {pat[7],pat[6],pat[5],pat[4],pat[3],pat[2],pat[1],pat[0]},
              "cluster read lane 0");
        cl_read(8, rd);
        check(rd[7:0] == pat[8] && rd[63:56] == pat[15], "cluster read lane 1");
        cl_read(24, rd);
        check(rd[7:0] == pat[24], "cluster read lane 3");
        cl_read(32, rd);
        check(rd[7:0] == pat[32], "cluster read next beat");

        // ---- unaligned partial load crossing a beat boundary ----
        for (i = 0; i < 5; i = i + 1) ld_byte(1000 + 30 + i, 8'h50 + i, i == 4);
        wait_idle_ld;
        check(mem[1029] == 8'hFF && mem[1030] == 8'h50 && mem[1034] == 8'h54 &&
              mem[1035] == 8'hFF, "unaligned crossing partial beats");

        // ---- SD writer concurrent with cluster reads ----
        fork
            begin : sdw_stream
                integer k;
                for (k = 0; k < 512; k = k + 1)
                    sdw_byte(8192 + k, k[7:0] ^ 8'h5A, k == 511);
            end
            begin : cl_reads
                integer k; reg [63:0] d;
                for (k = 0; k < 20; k = k + 1) begin
                    cl_read((k % 4) * 8, d);
                    check(d[7:0] == pat[(k % 4) * 8], "read during sd write");
                end
            end
        join
        wait_idle_sdw;
        for (i = 0; i < 512; i = i + 1)
            check(mem[8192+i] == (i[7:0] ^ 8'h5A), "sd stream in DDR");

        // ---- out-of-range cluster read: zero + error, no hang ----
        i = ddr_err;
        cl_read(65536, rd);
        check(rd == 0 && ddr_err == i + 1, "out-of-range read zero+err");
        cl_read(64'hFFFF_FFFF_FFFF_FFF8, rd);
        check(rd == 0, "huge addr read zero");

        // ---- random load + readback ----
        for (i = 0; i < 300; i = i + 1) pat[i] = $random(seed);
        for (i = 0; i < 300; i = i + 1)
            ld_byte(16384 + i, pat[i], i == 299);
        wait_idle_ld;
        for (i = 0; i < 300; i = i + 8) begin
            cl_read(16384 + i, rd);
            check(rd == {pat[i+7],pat[i+6],pat[i+5],pat[i+4],
                         pat[i+3],pat[i+2],pat[i+1],pat[i]}, "random readback");
        end
        // single-byte load (boundary)
        ld_byte(20000, 8'h77, 1);
        wait_idle_ld;
        check(mem[20000] == 8'h77 && mem[20001] == 8'hFF, "single byte load");

        $display("INFO bursts: max=%0d wr_txns=%0d rd_txns=%0d stage=%0d",
                 max_burst, wr_txns, rd_txns, stage_level);
        if (errors == 0) $display("PASS tb_desc_ddr");
        else $display("FAIL tb_desc_ddr errors=%0d", errors);
        $finish;
    end
    initial begin #100000000; $display("FAIL tb_desc_ddr global timeout"); $finish; end
endmodule
