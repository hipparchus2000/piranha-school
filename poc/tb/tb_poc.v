// tb_poc.v -- end-to-end: SD model serves poc_sd.img.hex, PS/2 model
// types "hi<enter>", stub inference replies, framebuffer checked,
// VGA frame period counted. Run: make_sd_image.py poc_sd.img, then
// iverilog -o tb_poc tb/tb_poc.v rtl/*.v && vvp tb_poc
`timescale 1ns/1ps
module tb_poc;
    reg clk=0, pix_clk=0, rst_n=0;
    always #5 clk=~clk; always #20 pix_clk=~pix_clk;
    wire sd_sclk, sd_mosi, sd_cs_n; reg sd_miso=1;
    reg ps2_clk=1, ps2_data=1;
    wire hsync, vsync, pixel, boot_done, boot_error;
    wire [31:0] desc_count, weights_bytes;
    poc_top dut(.clk(clk),.rst_n(rst_n),.pix_clk(pix_clk),
        .sd_sclk(sd_sclk),.sd_mosi(sd_mosi),.sd_cs_n(sd_cs_n),.sd_miso(sd_miso),
        .ps2_clk(ps2_clk),.ps2_data(ps2_data),.hsync(hsync),.vsync(vsync),
        .pixel(pixel),.boot_done(boot_done),.boot_error(boot_error),
        .desc_count(desc_count),.weights_bytes(weights_bytes));

    // ---- SD card SPI slave model -------------------------------------
    reg [7:0] img [0:65535];
    initial $readmemh("poc_sd.img.hex", img);
    reg [7:0] rx_shift; reg [3:0] rx_bits;
    reg [47:0] cmd_frame; reg [2:0] cmd_bytes;
    reg [7:0] resp [0:600]; integer resp_len, resp_idx;
    reg [7:0] tx_shift; reg [3:0] tx_bits;
    integer i; reg [31:0] arg;
    initial begin rx_bits=0; cmd_bytes=0; resp_len=0; resp_idx=0; tx_bits=0; end
    always @(posedge sd_sclk) if (!sd_cs_n) begin
        rx_shift<={rx_shift[6:0],sd_mosi};
        if (rx_bits==7) begin
            rx_bits<=0;
            if (resp_len==0) begin
                cmd_frame<={cmd_frame[39:0],rx_shift[6:0],sd_mosi};
                if (cmd_bytes==5) begin
                    cmd_bytes<=0;
                    arg={cmd_frame[31:0],rx_shift[6:0],sd_mosi} >> 8;
                    case ({cmd_frame[39:32]} & 8'h3F)
                    0: begin resp[0]=8'h01; resp_len=1; end
                    8: begin resp[0]=8'h01; resp[1]=0; resp[2]=0;
                             resp[3]=8'h01; resp[4]=8'hAA; resp_len=5; end
                    55: begin resp[0]=8'h01; resp_len=1; end
                    41: begin resp[0]=8'h00; resp_len=1; end
                    58: begin resp[0]=8'h00; resp[1]=8'h40; resp[2]=0;
                              resp[3]=0; resp[4]=0; resp_len=5; end
                    17: begin resp[0]=8'h00; resp[1]=8'hFE;
                              for (i=0;i<512;i=i+1)
                                  resp[2+i]=img[arg*512+i];
                              resp[514]=8'hFF; resp[515]=8'hFF; resp_len=516; end
                    default: begin resp[0]=8'h05; resp_len=1; end
                    endcase
                    resp_idx=0; tx_bits=0;
                end else cmd_bytes<=cmd_bytes+1;
            end
        end else rx_bits<=rx_bits+1;
    end
    always @(negedge sd_sclk) begin
        if (sd_cs_n) sd_miso<=1;
        else if (resp_len>0) begin
            if (tx_bits==0) begin tx_shift=resp[resp_idx]; sd_miso<=tx_shift[7]; tx_bits<=1; end
            else begin
                sd_miso<=tx_shift[7-tx_bits];
                if (tx_bits==7) begin
                    tx_bits<=0; resp_idx=resp_idx+1;
                    if (resp_idx>=resp_len) begin resp_len=0; resp_idx=0; end
                end else tx_bits<=tx_bits+1;
            end
        end else sd_miso<=1;
    end

    // ---- PS/2 model ---------------------------------------------------
    task ps2_send(input [7:0] code);
        integer b; reg [10:0] f;
        begin
            f[0]=0; f[8:1]=code; f[9]=~(^code); f[10]=1;
            for (b=0;b<11;b=b+1) begin
                ps2_data=f[b]; #200 ps2_clk=0; #200 ps2_clk=1; #200;
            end
            #2000;
        end
    endtask
    task check_row(input integer row, input [8*32-1:0] expect, input integer len);
        integer c; reg [7:0] got;
        begin
            for (c=0;c<len;c=c+1) begin
                got=dut.term.fb[row*80+c];
                if (got!==expect[8*(len-1-c)+:8]) begin
                    $display("FAIL row %0d col %0d got %c expect %c",
                             row,c,got,expect[8*(len-1-c)+:8]);
                    $finish;
                end
            end
        end
    endtask
    integer frame_cycles; reg counting;
    initial begin
        #100 rst_n=1;
        wait (boot_done || boot_error);
        if (boot_error) begin $display("FAIL boot_error"); $finish; end
        $display("boot done, weights_bytes=%0d", weights_bytes);
        if (weights_bytes!==4096) begin $display("FAIL weights"); $finish; end
        #5000;
        ps2_send(8'h33); ps2_send(8'hF0); ps2_send(8'h33);  // h
        ps2_send(8'h43); ps2_send(8'hF0); ps2_send(8'h43);  // i
        ps2_send(8'h5A); ps2_send(8'hF0); ps2_send(8'h5A);  // enter
        wait (desc_count>=52);
        #20000;
        check_row(0,"PIRANHA POC - NO CPU, NO OS",27);
        check_row(1,"> hi",4);
        check_row(2,"PIRANHA: HI.",12);
        $display("framebuffer OK, descriptors=%0d", desc_count);
        // VGA frame period: count pix clocks between vsync falls
        @(negedge vsync); frame_cycles=0; counting=1;
        fork
            begin while (counting) begin @(posedge pix_clk); frame_cycles=frame_cycles+1; end end
            begin @(negedge vsync); counting=0; end
        join
        $display("vga frame pix clocks=%0d (expect 420000)", frame_cycles);
        if (frame_cycles<419990 || frame_cycles>420010) begin
            $display("FAIL vga timing"); $finish;
        end
        $display("TB PASS"); $finish;
    end
    initial begin #200_000_000 $display("FAIL timeout"); $finish; end
endmodule
