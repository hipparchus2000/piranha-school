# Board slice (pre-Gowin) — RTL + testbenches

Simulation/synthesis-prep only. No board in hand: no pin assignments,
no DDR PHY, no LUT/Fmax/tok/s claim. Gowin place-and-route, pinout,
DDR3 IP binding and measured timing are bring-up work with Jeff/board.

## RTL (`../rtl/board/`, Verilog-2001, synthesizable intent)

| module | role |
|---|---|
| `reset_sync.v` | async-assert / sync-deassert reset synchronizer |
| `crc32_byte.v` | CRC-32/IEEE byte step (check `123456789`→`CBF43926`) |
| `uart.v` | UART 8N1 RX/TX, `CLK_HZ`/`BAUD` params (50 MHz/115200 default), framing + overrun flags, valid/ready |
| `sync_fifo.v` | power-of-two synchronous FIFO, fall-through read |
| `host_proto.v` | framed host protocol (below), payload buffered, CRC-gated |
| `board_ctrl.v` | executes HELLO/STATUS/LOAD/DESC/RUN/SET_PARAMS/PROMPT/DECODE/RESET_SESSION/SD_LOAD/SD_INIT with bounds checks |
| `desc_queue.v` | 256-bit descriptor FIFO into `piranha_cluster`, push/done counters |
| `ddr_adapter.v` | arbiter + staging FIFO + abstract 256-bit burst DDR user IF; cluster 64-bit reads, host load and SD byte-stream write paths, partial-beat strobes, burst grouping, optional timeout |
| `sd_spi_host.v` | SD SPI init (CMD0/8/55/41/58) + CMD17/CMD18/CMD12 block read, CRC7/CRC16, bounded waits |
| `tang_mega_board_top.v` | Tang Mega top: `NTILE/LANES/WDEPTH/ADEPTH` params (fallback ladder NTILE 1/2/4/8, default 8×16), clk50/rst_n/uart/led, abstract DDR + SD ports, status LEDs/counters |

## Host frame format (simplified HOST-INTERFACE byte stream)

`[0xA5][version=1][op][len16 LE][payload][crc32 LE]`, CRC-32/IEEE
over version..payload. Ops: `01 HELLO 02 STATUS 03 LOAD_MODEL
04 DESC 05 RUN 06 SET_PARAMS 07 PROMPT 08 DECODE 09 RESET_SESSION
0A SD_LOAD 0B SD_INIT`; replies `81..8B`, `FF ERROR [orig_op, code]`
(1 bad_crc 2 bad_version 3 len_too_big 4 unknown_op 5 bad_len
6 queue_full 7 addr_range 8 timeout 9 bad_desc_op 10 sd_error).
Payload layouts are documented in `board_ctrl.v`. A frame only
reaches the controller after its CRC checks out, so corrupt
LOAD/DESC frames have no side effects. One frame at a time: the
host must pace to replies (UART overrun is flagged, not hidden).

Token ids are 32-bit on the wire (Qwen2.5 ids reach 151,664).
Honest limits: TOKEN ids are a deterministic placeholder from
`reduce_result`/prompt, not sampling or model output; RESET_SESSION
clears controller state, KV scrub descriptors are a later slice;
SD data streams before its CRC16 verdict, so a CRC-error block must
be discarded by the consumer; a garbage `0xA5` can make the parser
skip a bogus length (bounded, host retransmits); DDR/SD/UART/LED
ports are abstract until Gowin bring-up binds pins and the DDR3 IP.

## Tests

`sh run_board_tests.sh` (Icarus Verilog): `tb_uart_crc`,
`tb_host_proto`, `tb_desc_ddr`, `tb_sd_spi`, `tb_board_top` —
directed, random, boundary and error paths, all self-checking.
