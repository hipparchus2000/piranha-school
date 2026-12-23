# Tang Mega 138K board slice (slice A: board + Gowin project)

Pre-Gowin bring-up for the Tang Mega 138K Dock
(GW5AST-LV138PG484AC1/I0, PG484A, device version B or C — Jeff's
board not yet identified). Full evidence, conflicts, fallback
configs and the board-day checklist live in
`docs/TANG-MEGA-BOARD.md` at the repo root; this file is the map.

```
rtl/piranha_board_top.v        stage-0 bring-up top: clk50 rst_n
                               uart_rx uart_tx led[3:0]; UART
                               banner+echo, heartbeat/activity LEDs.
rtl/piranha_stage1_top.v       stage-1 full host/cluster/layer/
                               vector design behind the same pins;
                               DDR IF on 32 KiB on-chip SRAM
                               (ddr_sram), SD tied off; NTILE
                               1/2/4/8 tops for fallback (board
                               NTILE<=8, wide mask is cluster-level)
tb/tb_piranha_board_top.v      self-checking testbench (Icarus)
tb/tb_stage1_layer.v           end-to-end LAYER slice through
                               stage-1 top over UART (Icarus)
constraints/tang_mega_138k.cst evidenced balls only; SD/DDR are
                               commented TODO sections, no invented
                               pins
constraints/tang_mega_138k.sdc 50 MHz clk50, async rst_n/uart_rx
gowin/piranha_board_138b.gprj  stage-0 IDE project, device version B
gowin/piranha_board_138c.gprj  stage-0 IDE project, device version C
gowin/piranha_stage1_138b.gprj stage-1 IDE project, device version B
gowin/piranha_stage1_138c.gprj stage-1 IDE project, device version C
gowin/build.tcl                gw_sh flow; DEVICE_VERSION=B|C required
gowin/options.tcl              project options .gprj does not store
                               (dual-purpose CPU/SSPI pins etc.)
scripts/check_board_files.py   offline consistency checks
Makefile                       check / sim / gowin targets
```

Quick start:

```sh
make check                       # no Gowin needed
make sim                         # needs iverilog
make gowin DEVICE_VERSION=B      # stage 0; B or C per FPGA marking
make gowin DEVICE_VERSION=B DESIGN=stage1 NTILE=8   # stage 1
```

No board, Gowin run, Fmax or hardware claim exists yet. The first
real test is the board-day checklist in the root doc: identify B/C
from the laser marking, build, program SRAM first, expect the
`PIRANHA MEGA138K BRINGUP` banner at 115200 8N1 and the PMOD LED
pattern (module in the LEFT connector).
