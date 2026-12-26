// ps2_keyboard.v -- PS/2 device-to-host receiver + scancode set 2 decode.
// Two wires, shift register, odd-parity check. Break codes (F0 xx) and
// extended (E0) swallowed. Output: ASCII byte strobe for printable keys,
// plus enter/backspace strobes. Shift tracked for capitals/symbols subset.
`timescale 1ns/1ps
module ps2_keyboard (
    input  wire clk, rst_n,
    input  wire ps2_clk, ps2_data,
    output reg  [7:0] ascii,
    output reg        ascii_valid, enter, backspace
);
    reg [2:0] sync_c, sync_d;
    always @(posedge clk) begin
        sync_c<={sync_c[1:0],ps2_clk}; sync_d<={sync_d[1:0],ps2_data};
    end
    wire fall = (sync_c[2:1]==2'b10);
    reg [10:0] frame; reg [3:0] bits;
    reg        break_next, ext_next, shift;
    reg [7:0]  code; reg code_valid;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin bits<=0; frame<=0; code_valid<=0; end
        else begin
            code_valid<=0;
            if (fall) begin
                frame<={sync_d[2],frame[10:1]};
                if (bits==10) begin
                    bits<=0;
                    // frame: [0]=start(0) [8:1]=data [9]=parity [10]=stop(1)
                    if (frame[1]==0 && sync_d[2]==1 &&
                        (^frame[9:2])==1) begin   // odd parity incl. data
                        code<=frame[9:2]; code_valid<=1;
                    end
                end else bits<=bits+1;
            end
        end
    end
    function [7:0] decode(input [7:0] c, input sh);
        case (c)
            8'h1C: decode=sh?"A":"a"; 8'h32: decode=sh?"B":"b";
            8'h21: decode=sh?"C":"c"; 8'h23: decode=sh?"D":"d";
            8'h24: decode=sh?"E":"e"; 8'h2B: decode=sh?"F":"f";
            8'h34: decode=sh?"G":"g"; 8'h33: decode=sh?"H":"h";
            8'h43: decode=sh?"I":"i"; 8'h3B: decode=sh?"J":"j";
            8'h42: decode=sh?"K":"k"; 8'h4B: decode=sh?"L":"l";
            8'h3A: decode=sh?"M":"m"; 8'h31: decode=sh?"N":"n";
            8'h44: decode=sh?"O":"o"; 8'h4D: decode=sh?"P":"p";
            8'h15: decode=sh?"Q":"q"; 8'h2D: decode=sh?"R":"r";
            8'h1B: decode=sh?"S":"s"; 8'h2C: decode=sh?"T":"t";
            8'h3C: decode=sh?"U":"u"; 8'h2A: decode=sh?"V":"v";
            8'h1D: decode=sh?"W":"w"; 8'h22: decode=sh?"X":"x";
            8'h35: decode=sh?"Y":"y"; 8'h1A: decode=sh?"Z":"z";
            8'h16: decode=sh?"!":"1"; 8'h1E: decode=sh?"@":"2";
            8'h26: decode=sh?"#":"3"; 8'h25: decode=sh?"$":"4";
            8'h2E: decode=sh?"%":"5"; 8'h36: decode=sh?"^":"6";
            8'h3D: decode=sh?"&":"7"; 8'h3E: decode=sh?"*":"8";
            8'h46: decode=sh?"(":"9"; 8'h45: decode=sh?")":"0";
            8'h29: decode=" ";        8'h4E: decode=sh?"_":"-";
            8'h55: decode=sh?"+":"="; 8'h41: decode=sh?"<":",";
            8'h49: decode=sh?">":"."; 8'h4A: decode=sh?"?":"/";
            8'h4C: decode=sh?":":";"; 8'h52: decode=sh?34:39;
            default: decode=0;
        endcase
    endfunction
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ascii<=0; ascii_valid<=0; enter<=0; backspace<=0;
            break_next<=0; ext_next<=0; shift<=0;
        end else begin
            ascii_valid<=0; enter<=0; backspace<=0;
            if (code_valid) begin
                if (code==8'hF0) break_next<=1;
                else if (code==8'hE0) ext_next<=1;
                else begin
                    if (code==8'h12||code==8'h59) shift<=~break_next;
                    else if (!break_next && !ext_next) begin
                        if (code==8'h5A) enter<=1;
                        else if (code==8'h66) backspace<=1;
                        else if (decode(code,shift)!=0) begin
                            ascii<=decode(code,shift); ascii_valid<=1;
                        end
                    end
                    break_next<=0; ext_next<=0;
                end
            end
        end
    end
endmodule
