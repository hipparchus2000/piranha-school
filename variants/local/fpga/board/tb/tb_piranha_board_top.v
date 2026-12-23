// Self-checking testbench for piranha_board_top (bring-up top).
// Scaled clock: CLK_HZ/BAUD = 10 cycles per bit, heartbeat 100 cycles,
// so the banner + echo check runs in a few thousand cycles.
// Run (where Icarus Verilog exists):  make -C .. sim
// Not run in the authoring VM (no simulator installed there); the
// checker script only verifies this file exists and names the DUT.
`timescale 1ns/1ps
module tb_piranha_board_top;
    localparam BIT_CYCLES = 10;

    reg        clk50 = 1'b0;
    reg        rst_n = 1'b0;
    reg        uart_rx = 1'b1;
    wire       uart_tx;
    wire [3:0] led;

    piranha_board_top #(
        .CLK_HZ(1152000), .BAUD(115200), .HEARTBEAT_CYCLES(100)
    ) dut (
        .clk50(clk50), .rst_n(rst_n),
        .uart_rx(uart_rx), .uart_tx(uart_tx), .led(led)
    );

    always #5 clk50 = ~clk50;   // period only sets sim time scale

    integer errors = 0;
    reg [7:0] got [0:63];
    integer   got_n = 0;

    // UART TX decoder: wait for start bit, sample mid-bit.
    task recv_byte;
        output [7:0] b;
        integer i;
        begin
            @(negedge uart_tx);
            repeat (BIT_CYCLES/2) @(posedge clk50);
            if (uart_tx !== 1'b0) begin
                $display("FAIL: start bit not low at mid-bit");
                errors = errors + 1;
            end
            for (i = 0; i < 8; i = i + 1) begin
                repeat (BIT_CYCLES) @(posedge clk50);
                b[i] = uart_tx;
            end
            repeat (BIT_CYCLES) @(posedge clk50);
            if (uart_tx !== 1'b1) begin
                $display("FAIL: stop bit not high");
                errors = errors + 1;
            end
        end
    endtask

    task send_byte;
        input [7:0] b;
        integer i;
        begin
            @(negedge clk50); uart_rx = 1'b0;              // start
            repeat (BIT_CYCLES) @(negedge clk50);
            for (i = 0; i < 8; i = i + 1) begin
                uart_rx = b[i];
                repeat (BIT_CYCLES) @(negedge clk50);
            end
            uart_rx = 1'b1;                                // stop
            repeat (BIT_CYCLES) @(negedge clk50);
        end
    endtask

    task expect_banner;
        integer i;
        reg [7:0] b;
        reg [7:0] want [0:25];
        begin
            want[0]="P"; want[1]="I"; want[2]="R"; want[3]="A";
            want[4]="N"; want[5]="H"; want[6]="A"; want[7]=" ";
            want[8]="M"; want[9]="E"; want[10]="G"; want[11]="A";
            want[12]="1"; want[13]="3"; want[14]="8"; want[15]="K";
            want[16]=" "; want[17]="B"; want[18]="R"; want[19]="I";
            want[20]="N"; want[21]="G"; want[22]="U"; want[23]="P";
            want[24]=8'h0D; want[25]=8'h0A;
            for (i = 0; i < 26; i = i + 1) begin
                recv_byte(b);
                got[got_n] = b; got_n = got_n + 1;
                if (b !== want[i]) begin
                    $display("FAIL: banner[%0d] got %02x want %02x",
                             i, b, want[i]);
                    errors = errors + 1;
                end
            end
        end
    endtask

    reg [7:0] b;
    reg       led0_first;
    initial begin
        // Reset held, then released: banner must follow.
        repeat (20) @(posedge clk50);
        if (led[3] !== 1'b1) begin   // banner_done off => pin high
            $display("FAIL: led[3] pin should be high (off) in reset");
            errors = errors + 1;
        end
        rst_n = 1'b1;
        expect_banner;
        repeat (5) @(posedge clk50);
        if (led[3] !== 1'b0) begin   // banner_done on => pin low
            $display("FAIL: led[3] pin should be low (on) after banner");
            errors = errors + 1;
        end

        // Echo: 'A' in, 'A' out.
        fork
            send_byte("A");
            begin
                recv_byte(b);
                if (b !== "A") begin
                    $display("FAIL: echo got %02x want 41", b);
                    errors = errors + 1;
                end
            end
        join

        // '?' re-sends the banner (the '?' itself is not echoed).
        fork
            send_byte("?");
            expect_banner;
        join

        // Heartbeat toggles (100-cycle half period in this TB).
        led0_first = led[0];
        repeat (250) @(posedge clk50);
        if (led[0] === led0_first) begin
            // 250 cycles = 2.5 toggles, so it must differ at some
            // point; sample again after 100 more to be phase-safe.
            repeat (100) @(posedge clk50);
            if (led[0] === led0_first) begin
                $display("FAIL: heartbeat led[0] never toggled");
                errors = errors + 1;
            end
        end

        // Reset key again: banner repeats.
        rst_n = 1'b0;
        repeat (20) @(posedge clk50);
        rst_n = 1'b1;
        expect_banner;

        if (errors == 0) $display("PASS tb_piranha_board_top");
        else             $display("FAIL tb_piranha_board_top errors=%0d", errors);
        $finish;
    end

    initial begin
        #2000000;
        $display("FAIL tb_piranha_board_top timeout");
        $finish;
    end
endmodule
