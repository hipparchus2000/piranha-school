// Self-checking TB: piranha_vector_unit fixed-point ops.
// Directed cases are bit-exact against shared/golden.py vec_*
// (values embedded below, generated from the mirror). Randomised
// cases (fixed LFSR seed) check against float references computed
// in the TB, within the tolerances stated in golden.py:
//   RMSNorm <=16 LSB, softmax/SiLU <=4, SwiGLU <=12, RoPE <=2 vs
//   dequantised cos/sin (quantised-table error is in the Python
//   tests), residual exact/saturating, KV address exact.
// Q6.10 elements, LSB = 1/1024.
`timescale 1ns/1ps
module tb_vector_unit;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;
    integer errors = 0, i, j, trial;
    task check; input cond; input [511:0] name;
        begin if (!cond) begin errors = errors + 1;
            $display("FAIL: %0s (t=%0t)", name, $time); end end
    endtask

    reg start = 0;
    reg [3:0] op = 0;
    reg [15:0] n_in = 0;
    reg [63:0] kv_base = 0;
    reg [7:0] kv_layer = 0, kv_head = 0;
    reg [15:0] kv_position = 0, kv_head_dim = 64, kv_heads = 2,
               kv_max_ctx = 128;
    wire busy, done, err_sticky;
    wire [7:0] err_code;
    wire [3:0] last_op;
    wire [15:0] op_count, kv_beat_count;
    wire [31:0] out_checksum;
    wire [63:0] last_kv_addr;
    reg scr_wr_en = 0, scr_rd_en = 0;
    reg [1:0] scr_bank = 0;
    reg [5:0] scr_addr = 0;
    reg [63:0] scr_wr_data = 0;
    wire [63:0] scr_rd_data;
    wire kv_wr_valid;
    reg kv_wr_ready = 1;
    wire [63:0] kv_wr_addr, kv_wr_data;
    wire [7:0] kv_wr_strb;

    piranha_vector_unit dut (
        .clk(clk), .rst(rst), .start(start), .op(op), .n(n_in),
        .kv_base(kv_base), .kv_layer(kv_layer), .kv_head(kv_head),
        .kv_position(kv_position), .kv_head_dim(kv_head_dim),
        .kv_heads(kv_heads), .kv_max_ctx(kv_max_ctx),
        .busy(busy), .done(done), .err_sticky(err_sticky),
        .err_code(err_code), .last_op(last_op), .op_count(op_count),
        .out_checksum(out_checksum), .last_kv_addr(last_kv_addr),
        .kv_beat_count(kv_beat_count),
        .scr_wr_en(scr_wr_en), .scr_bank(scr_bank),
        .scr_addr(scr_addr), .scr_wr_data(scr_wr_data),
        .scr_rd_en(scr_rd_en), .scr_rd_data(scr_rd_data),
        .kv_wr_valid(kv_wr_valid), .kv_wr_ready(kv_wr_ready),
        .kv_wr_addr(kv_wr_addr), .kv_wr_data(kv_wr_data),
        .kv_wr_strb(kv_wr_strb));

    integer in_a [0:255], in_b [0:255], in_c [0:255], out_a [0:255];
    // load global array (which: 0=A 1=B 2=C) into a bank, n elements
    task load_bank; input [1:0] bank; input integer which;
                    input integer cnt;
        integer w, l, v;
        begin
            for (w = 0; w * 4 < cnt; w = w + 1) begin
                scr_wr_data = 0;
                for (l = 0; l < 4; l = l + 1) begin
                    v = (which == 0) ? in_a[w*4+l] :
                        (which == 1) ? in_b[w*4+l] : in_c[w*4+l];
                    scr_wr_data[l*16 +: 16] = v[15:0];
                end
                @(negedge clk);
                scr_bank = bank; scr_addr = w[5:0]; scr_wr_en = 1;
                @(negedge clk); scr_wr_en = 0;
            end
        end
    endtask
    task read_a; input integer cnt;
        integer w, l;
        begin
            for (w = 0; w * 4 < cnt; w = w + 1) begin
                @(negedge clk);
                scr_bank = 0; scr_addr = w[5:0]; scr_rd_en = 1;
                @(negedge clk); scr_rd_en = 0;
                repeat (3) @(negedge clk);
                for (l = 0; l < 4; l = l + 1)
                    out_a[w*4+l] = $signed(scr_rd_data[l*16 +: 16]);
            end
        end
    endtask
    integer last_op_cycles;
    task run_op; input [3:0] o; input integer cnt;
        integer t;
        begin
            @(negedge clk); op = o; n_in = cnt[15:0]; start = 1;
            @(negedge clk); start = 0;
            t = 0;
            while (!done && t < 200000) begin @(posedge clk); t = t + 1; end
            check(done === 1'b1, "vec op done timeout");
            last_op_cycles = t;
            @(negedge clk);
        end
    endtask
    task expect_cksum; input [31:0] exp_v; input [511:0] name;
        begin
            if (out_checksum !== exp_v) begin
                errors = errors + 1;
                $display("FAIL: %0s checksum got=%h exp=%h",
                         name, out_checksum, exp_v);
            end else
                $display("ok   %0s checksum = %h", name, out_checksum);
        end
    endtask
    task expect_a; input integer idx; input integer exp_v;
                   input [511:0] name;
        begin
            if (out_a[idx] !== exp_v) begin
                errors = errors + 1;
                $display("FAIL: %0s idx=%0d got=%0d exp=%0d",
                         name, idx, out_a[idx], exp_v);
            end
        end
    endtask

    // LFSR random in [lo,hi]
    reg [31:0] lfsr = 32'h12345678;
    function integer rnd_range; input integer lo; input integer hi;
        begin
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            rnd_range = lo + (lfsr % (hi - lo + 1));
        end
    endfunction

    real ms, inv_r, ref_r, err_r, mx, esum;
    integer nn, tol;
    // KV beat capture
    integer kv_beats_seen;
    reg [63:0] kv_addr_seen [0:15];
    reg [63:0] kv_data_seen [0:15];
    reg [7:0] kv_strb_seen [0:15];
    always @(posedge clk) begin
        if (kv_wr_valid && kv_wr_ready) begin
            kv_addr_seen[kv_beats_seen] <= kv_wr_addr;
            kv_data_seen[kv_beats_seen] <= kv_wr_data;
            kv_strb_seen[kv_beats_seen] <= kv_wr_strb;
            kv_beats_seen <= kv_beats_seen + 1;
        end
    end

    initial begin
        kv_beats_seen = 0;
        for (i = 0; i < 256; i = i + 1) begin
            in_a[i] = 0; in_b[i] = 0; in_c[i] = 0; out_a[i] = 0;
        end
        repeat (5) @(negedge clk); rst = 0; repeat (3) @(negedge clk);

        // ---- out_checksum fold exactness (golden
        // vec_out_checksum_update, same sequence as
        // test_vector.py): pipelined fold must be bit-identical
        // and final by the done pulse (S_DONE drains the pipe).
        // Residual n=8: two serial_word folds.
        in_a[0]=32767; in_a[1]=-32768; in_a[2]=100; in_a[3]=-100;
        in_a[4]=1000; in_a[5]=-2000; in_a[6]=3000; in_a[7]=-4000;
        in_b[0]=1; in_b[1]=-1; in_b[2]=-200; in_b[3]=200;
        in_b[4]=500; in_b[5]=-700; in_b[6]=900; in_b[7]=-1100;
        load_bank(0,0,8); load_bank(1,1,8);
        run_op(4'd5, 8);
        expect_cksum(32'hee380888, "cksum residual n=8");
        // 16 = 14 pre-pipeline + 2 checksum-drain cycles
        // (golden VEC_CKSUM_PIPE_LATENCY)
        check(last_op_cycles == 16, "residual n=8 cycles 14+2 drain");
        // RoPE n=8: one lo^hi fold.
        in_a[0]=1024; in_a[1]=2048; in_a[2]=-1024; in_a[3]=512;
        in_a[4]=0; in_a[5]=1024; in_a[6]=-2048; in_a[7]=256;
        in_b[0]=1024; in_b[1]=899; in_b[2]=553; in_b[3]=72;
        in_c[0]=0; in_c[1]=491; in_c[2]=862; in_c[3]=1021;
        load_bank(0,0,8); load_bank(1,1,4); load_bank(2,2,4);
        run_op(4'd2, 8);
        expect_cksum(32'hc67811e0, "cksum rope n=8");
        // 58 = 26 pre-multiplier-pipeline + 32 (16 mul micro-steps
        // x VEC_MUL_PIPE_LATENCY; golden vec_mul_pipe_extra_cycles)
        check(last_op_cycles == 58, "rope n=8 cycles 26+32 mul pipe");
        // KV append n=6: two masked beat folds.
        for (i=0;i<8;i=i+1) in_a[i]=100+i;
        load_bank(0,0,8);
        kv_base=64'h100000; kv_layer=2; kv_head=1; kv_position=5;
        run_op(4'd3, 6);
        expect_cksum(32'hfa309cc1, "cksum kv n=6");

        // ---- directed RMSNorm n=4 (golden vec_rmsnorm) ----
        in_a[0]=1024; in_a[1]=-1024; in_a[2]=2048; in_a[3]=0;
        in_b[0]=1024; in_b[1]=1024; in_b[2]=512; in_b[3]=2048;
        load_bank(0,0,4); load_bank(1,1,4);
        run_op(4'd1, 4); check(!err_sticky, "rms4 no err");
        // 192 = 124 + 68 (4 sumsq + 22 isqrt + 8 apply mul steps)
        check(last_op_cycles == 192, "rms4 cycles 124+68 mul pipe");
        read_a(4);
        expect_a(0,836,"rms4"); expect_a(1,-836,"rms4");
        expect_a(2,836,"rms4"); expect_a(3,0,"rms4");

        // ---- RMSNorm n=5, masked lane preserved ----
        in_a[0]=512; in_a[1]=-512; in_a[2]=1024; in_a[3]=-2048;
        in_a[4]=256; in_a[5]=777; in_a[6]=777; in_a[7]=777;
        in_b[0]=1024; in_b[1]=2048; in_b[2]=1024; in_b[3]=512;
        in_b[4]=1024;
        load_bank(0,0,8); load_bank(1,1,8);
        run_op(4'd1, 5); read_a(8);
        expect_a(0,485,"rms5"); expect_a(1,-971,"rms5");
        expect_a(2,971,"rms5"); expect_a(3,-971,"rms5");
        expect_a(4,243,"rms5"); expect_a(5,777,"rms5 masked lane kept");

        // ---- RMSNorm zeros and one-hot boundary ----
        for (i=0;i<8;i=i+1) begin in_a[i]=0; in_b[i]=1024; end
        load_bank(0,0,8); load_bank(1,1,8);
        run_op(4'd1, 8); read_a(8);
        expect_a(0,0,"rms zeros"); expect_a(7,0,"rms zeros");

        // ---- directed RoPE n=8 ----
        in_a[0]=1024; in_a[1]=2048; in_a[2]=-1024; in_a[3]=512;
        in_a[4]=0; in_a[5]=1024; in_a[6]=-2048; in_a[7]=256;
        in_b[0]=1024; in_b[1]=899; in_b[2]=553; in_b[3]=72;   // cos
        in_c[0]=0; in_c[1]=491; in_c[2]=862; in_c[3]=1021;    // sin
        load_bank(0,0,8); load_bank(1,1,4); load_bank(2,2,4);
        run_op(4'd2, 8); read_a(8);
        expect_a(0,1024,"rope"); expect_a(1,1307,"rope");
        expect_a(2,1171,"rope"); expect_a(3,-219,"rope");
        expect_a(4,0,"rope"); expect_a(5,1881,"rope");
        expect_a(6,-1968,"rope"); expect_a(7,529,"rope");

        // ---- directed softmax ----
        in_a[0]=0; in_a[1]=1024; in_a[2]=2048; in_a[3]=-1024;
        load_bank(0,0,4); run_op(4'd4, 4);
        // 95 = 87 + 8 (4 apply mul steps; max/exp-sum unchanged)
        check(last_op_cycles == 95, "softmax4 cycles 87+8 mul pipe");
        read_a(4);
        expect_a(0,89,"softmax"); expect_a(1,243,"softmax");
        expect_a(2,659,"softmax"); expect_a(3,33,"softmax");
        in_a[0]=32767; in_a[1]=-32768; in_a[2]=-32768; in_a[3]=0;
        load_bank(0,0,4); run_op(4'd4, 2); read_a(4);
        expect_a(0,1024,"softmax extreme"); expect_a(1,0,"softmax extreme");
        in_a[0]=-5000; load_bank(0,0,4); run_op(4'd4, 1); read_a(4);
        expect_a(0,1024,"softmax n=1");

        // ---- SiLU / SwiGLU / residual directed + saturate ----
        in_a[0]=0; in_a[1]=1024; in_a[2]=-1024; in_a[3]=8192;
        in_a[4]=-8192; in_a[5]=32767; in_a[6]=-32768; in_a[7]=0;
        load_bank(0,0,8); run_op(4'd7, 7);
        // 56 = 40 + 16 (8 lane mul steps, masked lane included)
        check(last_op_cycles == 56, "silu7 cycles 40+16 mul pipe");
        read_a(8);
        expect_a(0,0,"silu"); expect_a(1,749,"silu");
        expect_a(2,-275,"silu"); expect_a(3,8189,"silu");
        expect_a(4,-3,"silu"); expect_a(5,32767,"silu sat");
        expect_a(6,0,"silu neg sat");
        in_a[0]=1024; in_a[1]=-2048; in_a[2]=0; in_a[3]=4096;
        in_b[0]=2048; in_b[1]=1024; in_b[2]=8192; in_b[3]=-512;
        load_bank(0,0,4); load_bank(1,1,4);
        run_op(4'd6, 4);
        // 42 = 26 + 16 (2 mul micro-steps x 4 lanes; this is the
        // mem_b -> work_word path the pipeline cuts)
        check(last_op_cycles == 42, "swiglu4 cycles 26+16 mul pipe");
        read_a(4);
        expect_a(0,1498,"swiglu"); expect_a(1,-244,"swiglu");
        expect_a(2,0,"swiglu"); expect_a(3,-2011,"swiglu");
        in_a[0]=32767; in_a[1]=-32768; in_a[2]=100; in_a[3]=-100;
        in_b[0]=1; in_b[1]=-1; in_b[2]=-200; in_b[3]=200;
        load_bank(0,0,4); load_bank(1,1,4);
        run_op(4'd5, 4); read_a(4);
        expect_a(0,32767,"residual sat hi");
        expect_a(1,-32768,"residual sat lo");
        expect_a(2,-100,"residual"); expect_a(3,100,"residual");

        // ---- KV append addressing, partial word, backpressure ----
        for (i=0;i<8;i=i+1) in_a[i]=100+i;
        load_bank(0,0,8);
        kv_base=64'h100000; kv_layer=2; kv_head=1; kv_position=5;
        kv_head_dim=64; kv_heads=2; kv_max_ctx=128;
        kv_beats_seen=0; kv_wr_ready=0;
        fork
            run_op(4'd3, 6);
            begin repeat (30) @(negedge clk); kv_wr_ready=1; end
        join
        check(!err_sticky, "kv no err");
        check(kv_beats_seen==2, "kv 2 beats for 6 elems");
        check(kv_addr_seen[0]==64'h114280, "kv row addr golden");
        check(kv_addr_seen[1]==64'h114288, "kv beat1 addr +8");
        check(kv_strb_seen[0]==8'hFF, "kv strb full");
        check(kv_strb_seen[1]==8'h0F, "kv strb partial 2 elems");
        check($signed(kv_data_seen[0][15:0])==100, "kv data lane0");
        check($signed(kv_data_seen[1][31:16])==105, "kv data lane5");
        check(last_kv_addr==64'h114280, "kv last addr observable");
        read_a(8); expect_a(0,100,"kv leaves A unchanged");

        // ---- error paths: nothing written, err_code set ----
        run_op(4'd0, 4); check(err_sticky && err_code==1, "err bad op");
        run_op(4'd1, 0); check(err_sticky && err_code==2, "err n=0");
        run_op(4'd1, 257); check(err_sticky && err_code==2, "err n>depth");
        run_op(4'd2, 6); check(err_sticky && err_code==3, "err rope shape");
        kv_position=128; run_op(4'd3, 4);
        check(err_sticky && err_code==4, "err kv position>=max_ctx");
        kv_position=0; kv_head=2; run_op(4'd3, 4);
        check(err_sticky && err_code==4, "err kv head>=kv_heads");
        kv_head=0;
        read_a(8); expect_a(0,100,"errors leave A unchanged");

        // ---- randomised vs float reference ----
        for (trial=0; trial<24; trial=trial+1) begin
            nn = (trial%4==0)?7:(trial%4==1)?16:(trial%4==2)?64:255;
            for (i=0;i<256;i=i+1) begin
                in_a[i]=rnd_range(-8192,8192);
                in_b[i]=rnd_range(-2048,2048);
            end
            // RMSNorm tol 16 LSB
            load_bank(0,0,256); load_bank(1,1,256);
            run_op(4'd1, nn); read_a(nn);
            ms=0; for (i=0;i<nn;i=i+1) ms=ms+(in_a[i]/1024.0)*(in_a[i]/1024.0);
            inv_r=1.0/$sqrt(ms/nn+1e-6);
            for (i=0;i<nn;i=i+1) begin
                ref_r=(in_a[i]/1024.0)*inv_r*(in_b[i]/1024.0)*1024.0;
                err_r=out_a[i]-ref_r; if (err_r<0) err_r=-err_r;
                if (err_r>16.0) begin errors=errors+1;
                    $display("FAIL rms rand n=%0d i=%0d got=%0d ref=%f",
                             nn,i,out_a[i],ref_r); end
            end
            // softmax tol 4 LSB, sums to ~1024
            load_bank(0,0,256);
            run_op(4'd4, nn); read_a(nn);
            mx=-1e30; for (i=0;i<nn;i=i+1)
                if (in_a[i]/1024.0>mx) mx=in_a[i]/1024.0;
            esum=0; for (i=0;i<nn;i=i+1)
                esum=esum+$exp(in_a[i]/1024.0-mx);
            j=0;
            for (i=0;i<nn;i=i+1) begin
                ref_r=$exp(in_a[i]/1024.0-mx)/esum*1024.0;
                err_r=out_a[i]-ref_r; if (err_r<0) err_r=-err_r;
                if (err_r>4.0) begin errors=errors+1;
                    $display("FAIL softmax rand n=%0d i=%0d got=%0d ref=%f",
                             nn,i,out_a[i],ref_r); end
                j=j+out_a[i];
            end
            check(j>1024-2*nn && j<1024+2*nn, "softmax sums ~1024");
            // SwiGLU tol 12 LSB (|up|<=2 here)
            load_bank(0,0,256); load_bank(1,1,256);
            run_op(4'd6, nn); read_a(nn);
            for (i=0;i<nn;i=i+1) begin
                ref_r=(in_a[i]/1024.0)/(1.0+$exp(-in_a[i]/1024.0))
                      *(in_b[i]/1024.0)*1024.0;
                err_r=out_a[i]-ref_r; if (err_r<0) err_r=-err_r;
                if (err_r>12.0) begin errors=errors+1;
                    $display("FAIL swiglu rand n=%0d i=%0d got=%0d ref=%f",
                             nn,i,out_a[i],ref_r); end
            end
        end
        // randomised RoPE n=64, tol 2 LSB vs dequantised cos/sin
        for (trial=0; trial<6; trial=trial+1) begin
            for (i=0;i<64;i=i+1) in_a[i]=rnd_range(-8192,8192);
            for (i=0;i<32;i=i+1) begin
                ref_r=trial*0.37+i*0.11;
                in_b[i]=$rtoi($cos(ref_r)*1024.0);
                in_c[i]=$rtoi($sin(ref_r)*1024.0);
            end
            load_bank(0,0,64); load_bank(1,1,32); load_bank(2,2,32);
            run_op(4'd2, 64); read_a(64);
            for (i=0;i<32;i=i+1) begin
                ref_r=(in_a[i]*(in_b[i]/1024.0)
                       -in_a[i+32]*(in_c[i]/1024.0));
                err_r=out_a[i]-ref_r; if (err_r<0) err_r=-err_r;
                if (err_r>2.0) begin errors=errors+1;
                    $display("FAIL rope rand i=%0d got=%0d ref=%f",
                             i,out_a[i],ref_r); end
                ref_r=(in_a[i+32]*(in_b[i]/1024.0)
                       +in_a[i]*(in_c[i]/1024.0));
                err_r=out_a[i+32]-ref_r; if (err_r<0) err_r=-err_r;
                if (err_r>2.0) begin errors=errors+1;
                    $display("FAIL rope rand hi i=%0d got=%0d ref=%f",
                             i,out_a[i+32],ref_r); end
            end
        end
        check(op_count>0 && out_checksum!=0, "op_count/checksum move");
        if (errors==0) $display("PASS tb_vector_unit");
        else $display("FAIL tb_vector_unit errors=%0d", errors);
        $finish;
    end
    initial begin #500000000; $display("FAIL tb_vector_unit timeout"); $finish; end
endmodule
