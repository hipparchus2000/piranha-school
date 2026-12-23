// End-to-end layer slice through piranha_stage1_top (NTILE=2,
// SRAM-backed DDR): HELLO -> LOAD_MODEL weights+activations ->
// VEC_LOAD scratch -> LAYER (layer sequencer + F00 controller +
// cluster MACs + vector unit VEC stages) -> STATUS -> VEC_READ,
// plus error paths (mask beyond NTILE, DESC-queue interlock is
// covered by construction; bad VEC bank). UART bit-banged at
// CLK 1 MHz / BAUD 100 kHz via top parameters (board default
// 50 MHz / 115200, same pins).
//
// Data: every FP4 weight code 2 (=1.0), every FP8 activation
// 0x38 (=1.0), K=64, batch=1 => acc/tile 4096, REDUCE 8192.
// Scratch A=B=[1024]*64 Q6.10, C=0: RMSNorm identity, RoPE
// identity (cos=1,sin=0), KV append, softmax over ctx=4,
// residual, RMSNorm, SwiGLU, residual. Expected final scratch
// from shared/golden.py vec_* mirror: [1451]*4 + [1791]*60.
`timescale 1ns/1ps
module tb_stage1_layer;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    integer errors = 0, i;
    task check; input cond; input [511:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    reg uart_rx = 1;
    wire uart_tx;
    wire [3:0] led;
    piranha_stage1_top #(.NTILE(2), .LANES(16),
        .CLK_HZ(1000000), .BAUD(100000),
        .WAIT_TIMEOUT(2000000), .DDR_SRAM_BYTES(32768)) dut (
        .clk50(clk), .rst_n(rst_n), .uart_rx(uart_rx),
        .uart_tx(uart_tx), .led(led));

    task uart_send; input [7:0] d; integer k;
        begin
            uart_rx = 0; repeat (10) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                uart_rx = d[k]; repeat (10) @(posedge clk);
            end
            uart_rx = 1; repeat (10) @(posedge clk);
        end
    endtask
    task uart_recv; output [7:0] d; integer k, t;
        begin
            t = 0;
            while (uart_tx !== 1'b0 && t < 400000) begin
                @(posedge clk); t = t + 1; end
            check(uart_tx === 1'b0, "uart rx timeout");
            repeat (15) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                d[k] = uart_tx; repeat (10) @(posedge clk);
            end
            check(uart_tx === 1'b1, "uart stop bit");
        end
    endtask
    function [31:0] crc32_step;
        input [31:0] c0; input [7:0] d; integer k; reg [31:0] c;
        begin c = c0 ^ {24'b0, d};
            for (k = 0; k < 8; k = k + 1)
                c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            crc32_step = c; end
    endfunction
    reg [7:0] pay [0:511];
    task send_frame; input [7:0] op; input integer len;
        integer k; reg [31:0] c;
        begin
            c = 32'hFFFFFFFF;
            uart_send(8'hA5);
            uart_send(8'd1); c = crc32_step(c, 8'd1);
            uart_send(op); c = crc32_step(c, op);
            uart_send(len[7:0]); c = crc32_step(c, len[7:0]);
            uart_send(len[15:8]); c = crc32_step(c, len[15:8]);
            for (k = 0; k < len; k = k + 1) begin
                uart_send(pay[k]); c = crc32_step(c, pay[k]);
            end
            c = ~c;
            uart_send(c[7:0]); uart_send(c[15:8]);
            uart_send(c[23:16]); uart_send(c[31:24]);
        end
    endtask
    reg [7:0] r_op; integer r_len; reg [7:0] r_pay [0:511];
    task recv_frame;
        integer k; reg [31:0] c, crc_rx; reg [7:0] d;
        begin
            uart_recv(d); check(d == 8'hA5, "rsp sync");
            c = 32'hFFFFFFFF;
            uart_recv(d); check(d == 1, "rsp ver"); c = crc32_step(c, d);
            uart_recv(r_op); c = crc32_step(c, r_op);
            uart_recv(d); r_len = d; c = crc32_step(c, d);
            uart_recv(d); r_len = r_len + (d << 8); c = crc32_step(c, d);
            for (k = 0; k < r_len; k = k + 1) begin
                uart_recv(r_pay[k]); c = crc32_step(c, r_pay[k]);
            end
            crc_rx = 0;
            for (k = 0; k < 4; k = k + 1) begin
                uart_recv(d); crc_rx[k*8 +: 8] = d;
            end
            check(crc_rx == ~c, "rsp crc");
        end
    endtask
    task put32; input integer off; input [31:0] v;
        begin
            pay[off]=v[7:0]; pay[off+1]=v[15:8];
            pay[off+2]=v[23:16]; pay[off+3]=v[31:24];
        end
    endtask
    function [31:0] get32; input integer off;
        begin get32 = {r_pay[off+3], r_pay[off+2],
                       r_pay[off+1], r_pay[off]}; end
    endfunction
    function [15:0] get16; input integer off;
        begin get16 = {r_pay[off+1], r_pay[off]}; end
    endfunction

    initial begin
        for (i = 0; i < 512; i = i + 1) pay[i] = 0;
        repeat (10) @(posedge clk); rst_n = 1; repeat (10) @(posedge clk);

        // HELLO: NTILE=2, caps LAYER+VEC, vec words 64
        pay[0]=1; pay[1]=0; pay[2]=0;
        send_frame(8'h01, 3); recv_frame;
        check(r_op==8'h81 && r_pay[1]==2 && r_pay[2]==16, "HELLO ntile2");
        check(r_pay[14]==8'h03 && r_pay[15]==64, "HELLO caps layer+vec");

        // LOAD weights at 0: 7 proj * 2 tiles * 32B, code 2 nibbles
        put32(0, 0);
        for (i=0;i<448;i=i+1) pay[4+i]=8'h22;
        send_frame(8'h03, 452); recv_frame;
        check(r_op==8'h83 && get32(0)==448, "load weights ack");
        // LOAD activations at 4096: 64 FP8 0x38
        put32(0, 4096);
        for (i=0;i<64;i=i+1) pay[4+i]=8'h38;
        send_frame(8'h03, 68); recv_frame;
        check(r_op==8'h83 && get32(0)==64, "load acts ack");

        // VEC_LOAD A=[1024]*64, B=[1024]*64, C=[0]*32
        pay[0]=0; pay[1]=0; pay[2]=0;
        for (i=0;i<64;i=i+1) begin
            pay[3+2*i]=8'h00; pay[4+2*i]=8'h04;   // 1024 LE
        end
        send_frame(8'h0D, 131); recv_frame;
        check(r_op==8'h8D && get16(3)==16, "vec_load A 16 words");
        pay[0]=1;
        send_frame(8'h0D, 131); recv_frame;
        check(r_op==8'h8D, "vec_load B ack");
        pay[0]=2;
        for (i=0;i<64;i=i+1) pay[3+i]=0;
        send_frame(8'h0D, 67); recv_frame;
        check(r_op==8'h8D && get16(3)==8, "vec_load C 8 words");
        // bad bank rejected
        pay[0]=3; send_frame(8'h0D, 11); recv_frame;
        check(r_op==8'hFF && r_pay[1]==9, "vec_load bad bank error");

        // LAYER mask=0b11 k=4 batch=1 pos=3 w=0 act=4096 kv=8192
        put32(0, 3); pay[4]=4; pay[5]=0; pay[6]=1;
        pay[7]=3; pay[8]=0; pay[9]=0;
        put32(10, 0); put32(14, 4096); put32(18, 8192);
        send_frame(8'h0C, 22); recv_frame;
        check(r_op==8'h8C && r_len==16, "layer reply shape");
        check(r_pay[0]==0 && r_pay[1]==0, "layer status ok");
        check(get16(2)==33, "layer steps 33 descriptors");
        check(get16(4)==8, "layer vec ops 8");
        check(get32(6)==8192, "layer reduce 8192");
        check(get32(12)!=0, "layer vec checksum nonzero");
        $display("layer epoch=%0d vec_cksum=%h", get16(10), get32(12));

        // STATUS: layer idle, no error, issued=completed=33
        send_frame(8'h02, 0); recv_frame;
        check(r_op==8'h82 && r_len==40, "status 40B");
        check(r_pay[24]==0, "status flags2 idle no err");
        check(get16(28)==33 && get16(30)==33 && get16(32)==33,
              "status steps/issued/completed 33");
        check(get16(34)==8, "status vec_ops 8");

        // VEC_READ A words 0..1: [1451]*4 [1791]*4
        pay[0]=0; pay[1]=0; pay[2]=0; pay[3]=2;
        send_frame(8'h0E, 4); recv_frame;
        check(r_op==8'h8E && r_len==19, "vec_read shape");
        for (i=0;i<4;i=i+1)
            check($signed(get16(3+2*i))==1451, "vec final head 1451");
        for (i=4;i<8;i=i+1)
            check($signed(get16(3+2*i))==1791, "vec final tail 1791");

        // LAYER with mask bit beyond NTILE=2 rejected (wide mask
        // is cluster-level; board top NTILE<=8)
        put32(0, 32'h4); pay[4]=4; pay[5]=0; pay[6]=1;
        pay[7]=0; pay[8]=0; pay[9]=0;
        put32(10, 0); put32(14, 4096); put32(18, 8192);
        send_frame(8'h0C, 22); recv_frame;
        check(r_op==8'hFF && r_pay[0]==8'h0C && r_pay[1]==9,
              "layer mask beyond NTILE rejected");
        // LAYER weights beyond SRAM rejected
        put32(0, 3); put32(10, 32500);
        send_frame(8'h0C, 22); recv_frame;
        check(r_op==8'hFF && r_pay[1]==7, "layer addr range rejected");

        // legacy DESC path still works after LAYER: BARRIER desc
        for (i=0;i<32;i=i+1) pay[i]=0;
        pay[0]=4; pay[1]=8'h03; pay[20]=8'h42;   // BARRIER ev 0x42
        send_frame(8'h04, 32); recv_frame;
        check(r_op==8'h84, "desc barrier ack after layer");
        pay[0]=0; pay[1]=1; pay[2]=0; pay[3]=0;
        send_frame(8'h05, 4); recv_frame;        // RUN drains queue
        check(r_op==8'h85, "run token after layer");

        if (errors==0) $display("PASS tb_stage1_layer");
        else $display("FAIL tb_stage1_layer errors=%0d", errors);
        $finish;
    end
    initial begin #2000000000; $display("FAIL tb_stage1_layer timeout"); $finish; end
endmodule
