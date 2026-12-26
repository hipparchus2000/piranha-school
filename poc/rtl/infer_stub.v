// infer_stub.v -- stand-in for the Piranha tile array + descriptor
// sequencer, plus the sampler. Interface is the real one the board uses:
//   prompt bytes in (byte-level tokens, no BPE), start pulse,
//   descriptor stream out (one descriptor per layer-step, counted),
//   logit stream in from tiles -> sampler -> token byte out, eos ends.
// The stub "model" is deterministic so the chat loop is testable end to
// end: it answers "PIRANHA: " + the prompt upper-cased + "." + EOS.
// Real tiles replace the logit source; nothing else in the board changes.
//
// Sampler: argmax over a streamed logit vector with an LFSR that, when
// temp_en, occasionally swaps in the runner-up (toy temperature; real
// top-k/softmax sampling is a sorter + exp LUT, see README).
`timescale 1ns/1ps
module sampler (
    input  wire clk, rst_n, temp_en,
    input  wire logit_valid, logit_last,
    input  wire [7:0] logit_token,
    input  wire signed [15:0] logit_val,
    output reg  [7:0] token, output reg token_valid
);
    reg signed [15:0] best, second;
    reg [7:0] best_tok, second_tok;
    reg [15:0] lfsr;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            best<=-32768; second<=-32768; best_tok<=0; second_tok<=0;
            lfsr<=16'hACE1; token<=0; token_valid<=0;
        end else begin
            token_valid<=0;
            lfsr<={lfsr[14:0], lfsr[15]^lfsr[13]^lfsr[12]^lfsr[10]};
            if (logit_valid) begin
                if (logit_val>best) begin
                    second<=best; second_tok<=best_tok;
                    best<=logit_val; best_tok<=logit_token;
                end else if (logit_val>second) begin
                    second<=logit_val; second_tok<=logit_token;
                end
                if (logit_last) begin
                    token <= (temp_en && lfsr[3:0]==4'h0) ? second_tok
                             : (logit_val>best ? logit_token : best_tok);
                    token_valid<=1;
                    best<=-32768; second<=-32768;
                end
            end
        end
    end
endmodule

module infer_stub #(parameter LAYERS = 4, parameter MAX_PROMPT = 128) (
    input  wire clk, rst_n,
    input  wire prompt_valid, input wire [7:0] prompt_byte,
    input  wire start, input wire [7:0] eos_token,
    output reg  desc_valid, output reg [31:0] desc_word,
    output reg  [7:0] token, output reg token_valid,
    output reg  busy, done
);
    reg [7:0] prompt [0:MAX_PROMPT-1];
    reg [7:0] plen, idx, phase;   // phase 0 prefix,1 echo,2 dot,3 eos
    reg [3:0] layer;
    reg [2:0] tick;
    localparam PREFIX_LEN = 9;    // "PIRANHA: "
    function [7:0] prefix(input [7:0] i);
        case (i) 0:prefix="P";1:prefix="I";2:prefix="R";3:prefix="A";
                 4:prefix="N";5:prefix="H";6:prefix="A";7:prefix=":";
                 default:prefix=" "; endcase
    endfunction
    function [7:0] upper(input [7:0] c);
        upper = (c>="a"&&c<="z") ? c-32 : c;
    endfunction
    // logit source for the sampler: two candidates per step, correct one
    // scores 100, decoy (token+1) scores 10. Exercises argmax honestly.
    reg        lg_valid, lg_last; reg [7:0] lg_tok; reg signed [15:0] lg_val;
    reg [7:0]  want;
    wire [7:0] sampled; wire sampled_valid;
    sampler smp(.clk(clk),.rst_n(rst_n),.temp_en(1'b0),
        .logit_valid(lg_valid),.logit_last(lg_last),.logit_token(lg_tok),
        .logit_val(lg_val),.token(sampled),.token_valid(sampled_valid));
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            plen<=0; idx<=0; phase<=0; layer<=0; tick<=0; busy<=0; done<=0;
            desc_valid<=0; desc_word<=0; token<=0; token_valid<=0;
            lg_valid<=0; lg_last<=0; lg_tok<=0; lg_val<=0; want<=0;
        end else begin
            desc_valid<=0; token_valid<=0; lg_valid<=0; lg_last<=0; done<=0;
            if (prompt_valid && !busy && plen<MAX_PROMPT) begin
                prompt[plen]<=prompt_byte; plen<=plen+1;
            end
            if (start && !busy) begin
                busy<=1; idx<=0; phase<=0; layer<=0; tick<=0;
            end else if (busy) begin
                tick<=tick+1;
                if (tick==0) begin
                    // one descriptor per layer per token step
                    desc_valid<=1;
                    desc_word<={8'hD1, 8'b0, layer, 4'b0, idx};
                    layer<=layer+1;
                    if (layer==LAYERS-1) begin layer<=0; tick<=1; end
                    else tick<=0;
                end else if (tick==1) begin
                    want <= (phase==0) ? prefix(idx) :
                            (phase==1) ? upper(prompt[idx]) :
                            (phase==2) ? "." : eos_token;
                    tick<=2;
                end else if (tick==2) begin
                    lg_valid<=1; lg_tok<=want+1; lg_val<=10; tick<=3;
                end else if (tick==3) begin
                    lg_valid<=1; lg_last<=1; lg_tok<=want; lg_val<=100; tick<=4;
                end else if (tick==4) begin
                    if (sampled_valid) begin
                        token<=sampled; token_valid<=1; tick<=0;
                        if (phase==3) begin
                            busy<=0; done<=1; plen<=0;
                        end else if (phase==0 && idx==PREFIX_LEN-1) begin
                            phase<=1; idx<=0;
                            if (plen==0) phase<=2;
                        end else if (phase==1 && idx==plen-1) begin
                            phase<=2; idx<=0;
                        end else if (phase==2) begin phase<=3; idx<=0; end
                        else idx<=idx+1;
                    end
                end
            end
        end
    end
endmodule
