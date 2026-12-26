// terminal.v -- character framebuffer (80x30) + font RAM + VGA scanout.
// VGA 640x480@60 timing (800x525 totals). HDMI path: same pixel stream
// into a TMDS encoder (8b/10b + serialiser); not in PoC, see README.
// Scroll = base row pointer move + clear of the newly exposed row by the
// writer FSM in poc_top. Cursor drawn by inverting the cell when the
// blink counter phase is high.
`timescale 1ns/1ps
module vga_timing (
    input  wire clk, rst_n,       // clk = 25.175 MHz pixel clock (sim: any)
    output reg  [9:0] x, y,
    output wire hsync, vsync, active, frame_start
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin x<=0; y<=0; end
        else if (x==799) begin x<=0; y<=(y==524)?0:y+1; end
        else x<=x+1;
    end
    assign hsync = ~((x>=656)&&(x<752));
    assign vsync = ~((y>=490)&&(y<492));
    assign active = (x<640)&&(y<480);
    assign frame_start = (x==0)&&(y==0);
endmodule

module terminal (
    input  wire        clk, rst_n,
    // character write port (from chat FSM)
    input  wire        fb_we,
    input  wire [6:0]  fb_col,
    input  wire [4:0]  fb_row,
    input  wire [7:0]  fb_char,
    input  wire        scroll,            // pulse: base row += 1
    // font load port (from boot_dma)
    input  wire        font_we,
    input  wire [10:0] font_addr,
    input  wire [7:0]  font_data,
    // cursor
    input  wire [6:0]  cur_col,
    input  wire [4:0]  cur_row,
    input  wire        cur_en,
    // video out
    output wire        hsync, vsync,
    output reg         pixel,
    output wire [9:0]  pix_x, pix_y
);
    reg [7:0] fb   [0:2399];              // 80x30 cells
    reg [7:0] font [0:2047];              // 128 glyphs x 16 rows
    reg [4:0] base_row;
    reg [23:0] blink;
    integer i;
    initial for (i=0;i<2400;i=i+1) fb[i]=8'h20;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin base_row<=0; blink<=0; end
        else begin
            blink<=blink+1;
            if (scroll) base_row<=(base_row==29)?0:base_row+1;
            if (fb_we) fb[((fb_row+base_row)%30)*80+fb_col]<=fb_char;
            if (font_we) font[font_addr]<=font_data;
        end
    end
    wire [9:0] x, y; wire active, fs;
    vga_timing vt(.clk(clk),.rst_n(rst_n),.x(x),.y(y),
                  .hsync(hsync),.vsync(vsync),.active(active),.frame_start(fs));
    assign pix_x=x; assign pix_y=y;
    wire [6:0] cell_col = x[9:3];
    wire [4:0] cell_row = y[8:4];
    wire [7:0] ch = fb[(((cell_row+base_row)%30)*80)+cell_col];
    wire [7:0] glyph_row = font[{ch[6:0], y[3:0]}];
    wire       glyph_bit = glyph_row[7-x[2:0]];
    wire       in_cursor = cur_en && cell_col==cur_col && cell_row==cur_row
                           && blink[23];
    always @(posedge clk) pixel <= active && (glyph_bit ^ in_cursor);
endmodule
