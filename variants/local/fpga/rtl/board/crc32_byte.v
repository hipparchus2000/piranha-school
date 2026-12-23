// CRC-32 (IEEE 802.3, reflected, poly 0xEDB88320) one byte per step,
// combinational. Convention: start crc=32'hFFFFFFFF, feed bytes,
// final value is ~crc. Check: "123456789" -> 32'hCBF43926.
`timescale 1ns/1ps
module crc32_byte (
    input  wire [31:0] crc_in,
    input  wire [7:0]  data_in,
    output reg  [31:0] crc_out
);
    integer i;
    reg [31:0] c;
    always @* begin
        c = crc_in ^ {24'b0, data_in};
        for (i = 0; i < 8; i = i + 1)
            c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
        crc_out = c;
    end
endmodule
