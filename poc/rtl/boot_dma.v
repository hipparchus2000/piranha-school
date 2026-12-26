// boot_dma.v -- fixed boot script, no CPU. Reads header sector 0, checks
// magic "PIR1", then copies regions sector by sector:
//   weights  -> DDR write port (ddr_addr/ddr_data/ddr_we)
//   font     -> font RAM write port     (8x16 glyphs, 128 chars = 2048 B)
//   tokentab -> token table RAM port    (byte-token -> display byte, 256 B)
// SD layout (512 B sectors, raw, no filesystem): see README.md.
// Header: [0..3]"PIR1" [4..7]weights_sector [8..11]weights_sectors
//         [12..15]font_sector [16..19]tokentab_sector [20]model_id
//         [21]eos_token [22..23]context_len  (all little-endian)
`timescale 1ns/1ps
module boot_dma (
    input  wire        clk, rst_n, start,
    output reg         sd_req,
    output reg  [31:0] sd_sector,
    input  wire        sd_done, sd_error, sd_ready,
    input  wire        sd_byte_valid,
    input  wire [7:0]  sd_byte_data,
    input  wire [8:0]  sd_byte_index,
    output reg         ddr_we,
    output reg  [31:0] ddr_addr,
    output reg  [7:0]  ddr_data,
    output reg         font_we,
    output reg  [10:0] font_addr,
    output reg  [7:0]  font_data,
    output reg         tok_we,
    output reg  [7:0]  tok_addr,
    output reg  [7:0]  tok_data,
    output reg  [7:0]  model_id, eos_token,
    output reg         boot_done, boot_error,
    output reg  [31:0] weights_bytes
);
    localparam S_WAIT=0,S_HDR=1,S_WEIGHTS=2,S_FONT=3,S_TOK=4,S_DONE=5,S_ERR=6;
    reg [2:0]  state;
    reg [31:0] w_sector, w_sectors, f_sector, t_sector, sec_cnt;
    reg        magic_ok;
    reg        issued;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=S_WAIT; sd_req<=0; sd_sector<=0; ddr_we<=0; font_we<=0;
            tok_we<=0; boot_done<=0; boot_error<=0; issued<=0; magic_ok<=1;
            w_sector<=0; w_sectors<=0; f_sector<=0; t_sector<=0; sec_cnt<=0;
            model_id<=0; eos_token<=0; weights_bytes<=0;
        end else begin
            sd_req<=0; ddr_we<=0; font_we<=0; tok_we<=0;
            if (sd_error && state!=S_WAIT && state!=S_DONE) state<=S_ERR;
            // byte routing by state
            if (sd_byte_valid) begin
                case (state)
                S_HDR: begin
                    case (sd_byte_index)
                        0: if (sd_byte_data!="P") magic_ok<=0;
                        1: if (sd_byte_data!="I") magic_ok<=0;
                        2: if (sd_byte_data!="R") magic_ok<=0;
                        3: if (sd_byte_data!="1") magic_ok<=0;
                        4,5,6,7:   w_sector[8*(sd_byte_index-4)+:8]<=sd_byte_data;
                        8,9,10,11: w_sectors[8*(sd_byte_index-8)+:8]<=sd_byte_data;
                        12,13,14,15: f_sector[8*(sd_byte_index-12)+:8]<=sd_byte_data;
                        16,17,18,19: t_sector[8*(sd_byte_index-16)+:8]<=sd_byte_data;
                        20: model_id<=sd_byte_data;
                        21: eos_token<=sd_byte_data;
                        default: ;
                    endcase
                end
                S_WEIGHTS: begin
                    ddr_we<=1; ddr_data<=sd_byte_data;
                    ddr_addr<=(sec_cnt<<9)+{23'b0,sd_byte_index};
                end
                S_FONT: if (sec_cnt<4) begin
                    font_we<=1; font_data<=sd_byte_data;
                    font_addr<=(sec_cnt[1:0]<<9)+{2'b0,sd_byte_index};
                end
                S_TOK: if (sec_cnt==0) begin
                    tok_we<=1; tok_data<=sd_byte_data; tok_addr<=sd_byte_index[7:0];
                end
                default: ;
                endcase
            end
            case (state)
            S_WAIT: if (start && sd_ready) begin
                sd_sector<=0; sd_req<=1; issued<=1; state<=S_HDR;
            end
            S_HDR: if (sd_done) begin
                if (!magic_ok) state<=S_ERR;
                else begin sec_cnt<=0; issued<=0; state<=S_WEIGHTS; end
            end
            S_WEIGHTS: begin
                if (!issued) begin
                    if (sec_cnt>=w_sectors) begin sec_cnt<=0; state<=S_FONT; end
                    else begin sd_sector<=w_sector+sec_cnt; sd_req<=1; issued<=1; end
                end else if (sd_done) begin
                    issued<=0; sec_cnt<=sec_cnt+1;
                    weights_bytes<=weights_bytes+512;
                end
            end
            S_FONT: begin // 4 sectors = 2048 B font
                if (!issued) begin
                    if (sec_cnt>=4) begin sec_cnt<=0; state<=S_TOK; end
                    else begin sd_sector<=f_sector+sec_cnt; sd_req<=1; issued<=1; end
                end else if (sd_done) begin issued<=0; sec_cnt<=sec_cnt+1; end
            end
            S_TOK: begin
                if (!issued) begin sd_sector<=t_sector; sd_req<=1; issued<=1; end
                else if (sd_done) begin issued<=0; state<=S_DONE; end
            end
            S_DONE: boot_done<=1;
            S_ERR:  boot_error<=1;
            default: state<=S_ERR;
            endcase
        end
    end
endmodule
