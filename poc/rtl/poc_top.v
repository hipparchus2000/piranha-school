// poc_top.v -- CPU/OS-free LLM inference board, proof of concept.
// Everything is a fixed FSM: boot_dma loads weights/font/token table
// from raw SD sectors, chat FSM echoes PS/2 input to the framebuffer,
// byte-level prompt goes to the inference interface (stub tiles in sim),
// sampled byte tokens are detokenised via the SD-loaded token table and
// written to the framebuffer. VGA scanout runs throughout.
`timescale 1ns/1ps
module poc_top (
    input  wire clk, rst_n,          // system clock (sim; board: PLL)
    input  wire pix_clk,             // 25.175 MHz VGA pixel clock
    // SD SPI
    output wire sd_sclk, sd_mosi, sd_cs_n, input wire sd_miso,
    // PS/2
    input  wire ps2_clk, ps2_data,
    // VGA
    output wire hsync, vsync, pixel,
    // status / debug
    output wire boot_done, boot_error,
    output reg  [31:0] desc_count,
    output wire [31:0] weights_bytes
);
    wire sd_req, sd_done, sd_error, sd_ready, sd_bv;
    wire [31:0] sd_sector; wire [7:0] sd_bd; wire [8:0] sd_bi;
    sd_spi sd(.clk(clk),.rst_n(rst_n),.sclk(sd_sclk),.mosi(sd_mosi),
        .cs_n(sd_cs_n),.miso(sd_miso),.req(sd_req),.sector(sd_sector),
        .busy(),.done(sd_done),.error(sd_error),.ready(sd_ready),
        .byte_valid(sd_bv),.byte_data(sd_bd),.byte_index(sd_bi));

    wire ddr_we; wire [31:0] ddr_addr; wire [7:0] ddr_data;
    wire font_we; wire [10:0] font_addr; wire [7:0] font_data;
    wire tok_we; wire [7:0] tok_addr, tok_data;
    wire [7:0] model_id, eos_token;
    reg boot_start;
    boot_dma boot(.clk(clk),.rst_n(rst_n),.start(boot_start),
        .sd_req(sd_req),.sd_sector(sd_sector),.sd_done(sd_done),
        .sd_error(sd_error),.sd_ready(sd_ready),.sd_byte_valid(sd_bv),
        .sd_byte_data(sd_bd),.sd_byte_index(sd_bi),
        .ddr_we(ddr_we),.ddr_addr(ddr_addr),.ddr_data(ddr_data),
        .font_we(font_we),.font_addr(font_addr),.font_data(font_data),
        .tok_we(tok_we),.tok_addr(tok_addr),.tok_data(tok_data),
        .model_id(model_id),.eos_token(eos_token),
        .boot_done(boot_done),.boot_error(boot_error),
        .weights_bytes(weights_bytes));
    // DDR stand-in for PoC: sink with a checksum so writes are observable.
    reg [31:0] ddr_checksum;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) ddr_checksum<=0;
        else if (ddr_we) ddr_checksum<=ddr_checksum+{24'b0,ddr_data}+ddr_addr[7:0];

    reg [7:0] tok_table [0:255];     // detokenise: token byte -> display byte
    always @(posedge clk) if (tok_we) tok_table[tok_addr]<=tok_data;

    wire [7:0] k_ascii; wire k_valid, k_enter, k_bs;
    ps2_keyboard kbd(.clk(clk),.rst_n(rst_n),.ps2_clk(ps2_clk),
        .ps2_data(ps2_data),.ascii(k_ascii),.ascii_valid(k_valid),
        .enter(k_enter),.backspace(k_bs));

    reg  inf_prompt_valid, inf_start; reg [7:0] inf_prompt_byte;
    wire desc_valid; wire [31:0] desc_word;
    wire [7:0] inf_token; wire inf_token_valid, inf_busy, inf_done;
    infer_stub inf(.clk(clk),.rst_n(rst_n),
        .prompt_valid(inf_prompt_valid),.prompt_byte(inf_prompt_byte),
        .start(inf_start),.eos_token(eos_token),
        .desc_valid(desc_valid),.desc_word(desc_word),
        .token(inf_token),.token_valid(inf_token_valid),
        .busy(inf_busy),.done(inf_done));
    always @(posedge clk or negedge rst_n)
        if (!rst_n) desc_count<=0;
        else if (desc_valid) desc_count<=desc_count+1;

    reg fb_we, scroll; reg [6:0] fb_col, col; reg [4:0] fb_row, row;
    reg [7:0] fb_char;
    terminal term(.clk(pix_clk),.rst_n(rst_n),
        .fb_we(fb_we),.fb_col(fb_col),.fb_row(fb_row),.fb_char(fb_char),
        .scroll(scroll),.font_we(font_we),.font_addr(font_addr),
        .font_data(font_data),.cur_col(col),.cur_row(row),.cur_en(1'b1),
        .hsync(hsync),.vsync(vsync),.pixel(pixel),.pix_x(),.pix_y());
    // NOTE: fb/font write ports cross clk->pix_clk in this PoC; a board
    // build puts fb/font in dual-port BRAM, which is the synchroniser.

    localparam C_BOOT=0,C_BANNER=1,C_PROMPT=2,C_EDIT=3,C_SEND=4,C_WAIT=5,
               C_NEWLINE=6,C_CLEAR=7;
    reg [2:0] chat, after_clear;
    reg [7:0] line [0:127]; reg [7:0] line_len, send_idx, banner_idx;
    reg [6:0] clear_col;
    localparam BANNER_LEN=27; // "PIRANHA POC - NO CPU, NO OS"
    function [7:0] banner(input [7:0] i);
        case (i)
        0:banner="P";1:banner="I";2:banner="R";3:banner="A";4:banner="N";
        5:banner="H";6:banner="A";7:banner=" ";8:banner="P";9:banner="O";
        10:banner="C";11:banner=" ";12:banner="-";13:banner=" ";
        14:banner="N";15:banner="O";16:banner=" ";17:banner="C";
        18:banner="P";19:banner="U";20:banner=",";21:banner=" ";
        22:banner="N";23:banner="O";24:banner=" ";25:banner="O";
        default:banner="S"; endcase
    endfunction
    task put_char(input [7:0] c);
        begin fb_we<=1; fb_col<=col; fb_row<=row; fb_char<=c; end
    endtask
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            chat<=C_BOOT; col<=0; row<=0; line_len<=0; send_idx<=0;
            banner_idx<=0; fb_we<=0; scroll<=0; boot_start<=0;
            inf_prompt_valid<=0; inf_start<=0; inf_prompt_byte<=0;
            clear_col<=0; after_clear<=C_PROMPT;
        end else begin
            fb_we<=0; scroll<=0; inf_prompt_valid<=0; inf_start<=0;
            case (chat)
            C_BOOT: begin
                boot_start<=1;
                if (boot_done) begin boot_start<=0; chat<=C_BANNER; end
            end
            C_BANNER: begin
                put_char(banner(banner_idx));
                if (banner_idx==BANNER_LEN-1) begin
                    banner_idx<=0; col<=0; row<=1; chat<=C_PROMPT;
                end else begin banner_idx<=banner_idx+1; col<=col+1; end
            end
            C_PROMPT: begin
                put_char(col==0?">":" ");
                if (col==1) begin col<=2; line_len<=0; chat<=C_EDIT; end
                else col<=col+1;
            end
            C_EDIT: begin
                if (k_valid && line_len<128 && col<79) begin
                    line[line_len]<=k_ascii; line_len<=line_len+1;
                    put_char(k_ascii); col<=col+1;
                end else if (k_bs && line_len>0) begin
                    line_len<=line_len-1; col<=col-1;
                    fb_we<=1; fb_col<=col-1; fb_row<=row; fb_char<=" ";
                end else if (k_enter) begin
                    send_idx<=0; chat<=C_SEND;
                end
            end
            C_SEND: begin // byte-level tokens straight to inference
                if (send_idx<line_len) begin
                    inf_prompt_valid<=1; inf_prompt_byte<=line[send_idx];
                    send_idx<=send_idx+1;
                end else begin
                    inf_start<=1; col<=0;
                    if (row==29) begin scroll<=1; after_clear<=C_WAIT;
                                       clear_col<=0; chat<=C_CLEAR; end
                    else begin row<=row+1; chat<=C_WAIT; end
                end
            end
            C_WAIT: begin
                if (inf_token_valid) begin
                    if (inf_token==eos_token) chat<=C_NEWLINE;
                    else if (col<80) begin
                        put_char(tok_table[inf_token]); col<=col+1;
                    end
                end
                if (inf_done && chat==C_WAIT) chat<=C_NEWLINE;
            end
            C_NEWLINE: begin
                col<=0;
                if (row==29) begin scroll<=1; after_clear<=C_PROMPT;
                                   clear_col<=0; chat<=C_CLEAR; end
                else begin row<=row+1; chat<=C_PROMPT; end
            end
            C_CLEAR: begin // blank the row exposed by scroll (row stays 29)
                fb_we<=1; fb_col<=clear_col; fb_row<=29; fb_char<=" ";
                if (clear_col==79) begin clear_col<=0; chat<=after_clear; end
                else clear_col<=clear_col+1;
            end
            default: chat<=C_BOOT;
            endcase
        end
    end
endmodule
