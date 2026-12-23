# Tang Mega 138K board + Gowin bring-up (slice A)

Status: pre-Gowin, pre-board. Files in
`variants/local/fpga/board/` are ready to open/build the day Jeff's
Tang Mega 138K Dock and a Gowin install are in hand. Nothing here
has run through Gowin synthesis/PnR or on hardware yet; no Fmax,
fit or tok/s claim is made. Licence of this repo remains undecided;
no licence file was added by this slice.

The bring-up top (`piranha_board_top`) proves clock, reset key,
debugger UART and PMOD LEDs only. It is deliberately not the
cluster/host-protocol design: that top swaps in later behind the
same board ports (`clk50 rst_n uart_rx uart_tx led[3:0]`) and the
same constraints.

## Sources (authoritative, in priority order)

1. Sipeed official examples, `sipeed/TangMega-138K-example` at
   commit `77e500376807c1e11e16f18d35b21f839b1cda6f` (the commit
   named for this slice; verified as repo HEAD when read).
   Files cited by path below.
2. Sipeed wiki, Tang Mega 138K Dock:
   https://wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k.html
   plus its linked common-doc questions page (device-version
   identification, programmer behaviour).
3. Gowin SUG1220, *Gowin Software Tcl Commands User Guide*
   (command/option names), and SUG100, *Gowin Software User Guide*
   (dual-purpose pin meanings).

Where sources conflict, the conflict is recorded below and the
safer/majority reading is used. No pin ball in the active `.cst`
comes from memory or inference.

## Board and device identity

- Board: Tang Mega 138K **Dock** (not Pro, not Console). SOM +
  dock, 1 GB DDR3 (2× 512 MB), SD slot (1-bit SDIO/MMC or SPI),
  PCIe, USB3, HDMI TX/RX, GbE, PMOD ×2 (multiplexed with DVP and
  the 2×20 headers), 3 user keys + reconfig key, USB JTAG+UART
  debugger (BL616), 12 V DC + USB power, power button held 2 s
  toggles power (wiki).
- FPGA: **GW5AST-LV138PG484AC1/I0**, package **PG484A**
  (484-ball), 138,240 LUT4, AE350 RISC-V hard core (unused here).
- **Device version B or C: unknown for Jeff's board.** Both exist
  under the same part number. Identify before building:
  FPGA laser marking, **third line, fifth character** is the
  version letter (wiki common-doc). Then:
  - B → `gowin/piranha_board_138b.gprj` /
    `DEVICE_VERSION=B` (Device `GW5AST-138B`, internal ID
    `gw5ast138b-011`, as in official pcie_dma_demo/cam_dvi `.gprj`).
  - C → `gowin/piranha_board_138c.gprj` /
    `DEVICE_VERSION=C` (Device `GW5AST-138C`, internal ID
    `gw5ast138c-007`, as in official ddr_memory `.gprj`).
  - Bitstreams are not assumed interchangeable across B/C
    (official DDR README: match prebuilt bitstream to version;
    retargeting means regenerating **all** Gowin IP). Our bring-up
    RTL has no vendor IP, so only the project device changes.
  - Older official examples (pmod_led, sd_card) use part
    `GW5AST-LV138PG484AC2/I1`, ID `gw5ast138b-010`. That is a
    different speed/temperature grade in those projects, not a
    third option for Jeff's board; do not copy it.
  - SSRAM differs B vs C (wiki: B has SSRAM disabled by Gowin due
    to a silicon defect, fixed in C; B SSRAM would need core VCC
    raised 0.9 V → 1.0 V in hardware). This slice uses no SSRAM;
    do not change any voltage setting for bring-up.
- Board revision: printed on the back below the DIP switch.
  Official examples variously require Dock ≥ 31002 (cam_dvi),
  ≥ 31004 (ddr_memory), SOM ≥ 30153. Pre-31005 boards need the
  R190/R191 auto-power-on solder modification **for PCIe-style
  auto-start testing** (pcie_dma_demo readme); not required for
  USB-powered bring-up, and not to be done speculatively.
  TODO board-day: record Jeff's board + SOM revision numbers here.

### Wiki inconsistencies (do not copy blindly)

- Overview says `GW5AST-LV138PG484AC1/I0`; the Precautions table
  says `GW5AST-LV138FPG676A` (that is the Pro's 676-ball package)
  while also saying select package `PBG484A`, version B/C. The
  PG484A reading matches the official Dock examples and is used.
- Getting Started: educational IDE ≥ V1.9.9, commercial
  ≥ V1.9.11.03. The FAQ swaps the two numbers. See IDE versions.
- FAQ once writes the part as `...AC1/10` (digits) for `...AC1/I0`
  (letter I). Official example readmes repeat the same typo.
- PCIe lane count/speed differs between overview, feature list
  and dock table (x4 Gen2 vs 1-lane @ 5 Gbps). Irrelevant to this
  slice; TODO resolve in any PCIe slice from the schematic.

## Pin evidence (active constraints)

All in `variants/local/fpga/board/constraints/tang_mega_138k.cst`.

| Port | Ball | Electrical | Official evidence (commit 77e5003) |
|---|---|---|---|
| `clk50` | V22 | LVCMOS33, PULL NONE, 3.3 V bank | pcie Pins.cst, cam 138K_DOCK.cst, sd pin.cst, ddr ddr3_1v4_hs.cst, ws2812, udp, joycon, hdmi |
| `rst_n` | AB13 (KEY.1) | LVCMOS33, PULL UP | pcie, sd, ws2812, joycon |
| `uart_tx` | U15 | LVCMOS33, PULL UP, DRIVE 8 | ddr_memory ddr3_1v4_hs.cst |
| `uart_rx` | V14 | LVCMOS33, PULL UP | ddr_memory ddr3_1v4_hs.cst |
| `led[0]` | T18 | LVCMOS33, PULL NONE, DRIVE 8 | pcie Pins.cst (verbatim set/order) |
| `led[1]` | R17 | same | pcie Pins.cst |
| `led[2]` | U21 | same | pcie Pins.cst |
| `led[3]` | R19 | same | pcie Pins.cst |

Notes and resolved conflicts:

- **Clock V22** is the 50 MHz oscillator but not a dedicated GCLK
  pin: expect `WARN (PR1014)` generic clock routing
  (pcie_dma_demo readme). Accepted for this single-domain design;
  a future PLL slice should still source from V22 as the official
  DDR/PCIe examples do. Pull setting differs: NONE in
  cam/sd/ddr, UP+STRONG in pcie. NONE is used; UP/STRONG is the
  documented fallback.
- **Reset AA13 vs AB13 is not a conflict**: AA13 is KEY.0
  (cam_dvi, udp_rgmii_send, dvp_rgb), AB13 is KEY.1 (pcie, sd,
  ws2812, joycon). Default AB13 (majority, and the key the PCIe
  and SD examples use); fallback is a one-line `.cst` change to
  AA13. Both are active-low with pull-up. The design also starts
  by itself after configuration, so the key only re-runs the
  banner/reset.
- **UART direction** is from the FPGA: TX = U15 into the BL616
  debugger, RX = V14 from it, 115200 8N1 (ddr_memory README).
  The sd_card example instead prints serial on R19 (`txp`) — that
  ball is `led[3]` here and must not be reused for UART.
- **LEDs** need a PMOD_LED module in the **LEFT** PMOD connector
  near the board edge; LED0 is far-right, next to HDMI
  (pcie/cam readmes). The same balls appear in pmod_led's 16-LED
  map (odd indices) and cam_dvi's `state_led` map, confirming the
  connector. LEDs are **active-low**: every official top drives
  `~status`. `piranha_board_top` inverts internally.
- LED balls are **dual-purpose CPU/SSPI pins**. Without
  *Use CPU as regular IO* + *Use SSPI as regular IO*, PnR fails
  `ERROR (PR2017)` (pcie readme; impl configs of pcie/cam/pmod/sd
  all set CPU+SSPI true; ddr_memory sets both false and uses no
  PMOD LEDs). `gowin/options.tcl` sets both. JTAG/MSPI/RECONFIG_N
  dual-purpose options stay **off** so the board remains
  programmable and flash-bootable.

### SD and DDR3: TODO, commented only

- SD exact balls evidenced by official `sd_card/eda_proj/src/
  pin.cst`: `sdclk` V15, `sdcmd` Y16, `sddat0` AA15 (LVCMOS33,
  3.3 V bank). They are recorded as comments in the `.cst`, not
  constrained, because the top has no SD ports. Unknown/TODO:
  dat1–dat3, card-detect, write-protect (absent from the example;
  wiki says 1-bit slot), and whether cmd/dat0 need pull-ups
  (example: PULL NONE; check schematic for external pulls).
- DDR3 balls are **not transcribed** into our files. Exact sources
  are `ddr_memory/ddr_memory_test_uart/src/ddr3_1v4_hs.cst`
  (device-C source) and the DDR3 section of
  `cam_dvi/cam2dvi/src/138K_DOCK.cst` (device-B source):
  SSTL15/SSTL15D, `BANK_VCCIO=1.5`, differential ck/dqs, plus
  IP-specific `INS_LOC`/`SET_PARAM`. Conflicts to resolve in the
  DDR slice: DRIVE 8 (ddr_memory) vs 12 (cam_dvi) on most balls;
  `ddr_addr[15]` commented out in cam_dvi; address width depends
  on the generated IP configuration. Rule for that slice: generate
  PLL + DDR3 IP for Jeff's actual B/C, take the `.cst` from that
  flow, regenerate **all** IP on any B↔C retarget.

## Timing constraints

`constraints/tang_mega_138k.sdc`: `clk50` at 20 ns (50 MHz);
`rst_n`/`uart_rx` false paths (async key, synchronised serial).
Warning: the official ddr_memory `.sdc` clocks its `clk` port at
period 10 (100 MHz) while its README says V22 feeds 50 MHz and to
keep the constraint at 50 MHz — that example file is internally
inconsistent and was not copied. SD/DDR clock constraints are
TODO comments until those controllers/IP exist.

## Gowin project and build flow

Two routes, same sources/options:

1. **gw_sh (preferred, reproducible):**
   ```sh
   cd variants/local/fpga/board
   make check                        # offline consistency checks
   make gowin DEVICE_VERSION=B       # or C; no default, by design
   # stages: make gowin-syn / gowin-pnr DEVICE_VERSION=...
   ```
   `gowin/build.tcl` runs `create_project` (part
   GW5AST-LV138PG484AC1/I0, `-device_version B|C`), `add_file`
   for the Verilog/.cst/.sdc, sources `gowin/options.tcl`
   (top module, Verilog-2001, global freq 50, dual-purpose
   CPU/SSPI, place option 2, route option 1, clock route order 1
   — the pcie example's timing settings), then `run syn|pnr|all`.
   Bitstream: `gowin/build_<b|c>/piranha_board_138<b|c>/impl/pnr/
   piranha_board_138<b|c>.fs`. Fallbacks via environment:
   `PLACE_OPTION=0 ROUTE_OPTION=0 CLOCK_ROUTE_ORDER=0`, and
   `LOADING_RATE=210/2` (105 MHz flash loading, pcie example's
   sysControl setting) only if a PCIe slice needs it.
   `PIRANHA_GOWIN_DRY_RUN=1` prints commands without running them
   (also how plain tclsh syntax-checks the script).
2. **IDE GUI:** open `gowin/piranha_board_138b.gprj` or
   `..._138c.gprj`, then apply the options the `.gprj` does not
   store — either source `gowin/options.tcl` in the IDE Tcl
   console or set them in *Project → Configuration*:
   Dual-Purpose Pin: CPU + SSPI as regular IO; Place option 2;
   Route: clock route order 1, route option 1; top module
   `piranha_board_top`. Then Synthesize, Place & Route.
   TODO first IDE open: confirm the `../` relative file paths in
   the `.gprj` resolve in Jeff's IDE version (official examples
   keep sources under `src/`; the gw_sh route uses absolute paths
   and is unaffected). Do not rename/move the project casually —
   the pcie readme warns impl configuration is easily lost that
   way; regenerate with build.tcl instead.

Expected build behaviour: tiny design (estimate: hundreds of LUTs, no BRAM/
DSP/PLL/IP), PR1014 clock-routing warning, no PR2017/PR2028.
PR2028 (constrained location useless) means wrong device/package
selected — recheck B/C project and PG484A part before touching
pins. Check the timing report has no red/violated items and the
resource report before programming anything.

### IDE / Programmer versions

- Wiki: educational IDE ≥ V1.9.9 **or** commercial ≥ V1.9.11.03
  (FAQ swaps these; treat both as "use a current release").
- Official examples: pcie built with IDE 1.9.11.01; cam_dvi and
  ddr_memory require ≥ V1.9.12.02_SP1 (build 84852), and the DDR
  README records a clean V1.9.12.03 source build on device C.
  Recommendation: install the newest available ≥ 1.9.12.02_SP1;
  that satisfies every example. Record the exact version used
  for the first piranha build here. TODO.
- Programmer: **do not use 1.9.10.02** (onboard-debugger issues,
  ch569_hspi2cdc README). Wiki recommends the standalone
  1.9.12 SP1 Programmer. Debugger cable frequency ≤ 2.5 MHz
  (wiki common-doc). Avoid Verify operations if downloads are
  slow (wiki).
- Flash programming mode (wiki): *exFlash Erase, Program through
  GAO-Bridge 5A* (≥ 1.9.11.03) or *…through GAO-Bridge Arora V*
  (≥ 1.9.12), flash device *Generic Flash*, DIP switch in the
  wiki's pictured default position. TODO board-day: confirm DIP
  positions from the board silkscreen/wiki image; they are not
  transcribed here because the image was not machine-readable.
- Licence: commercial IDE needs a Gowin licence (wiki mentions
  Sipeed's floating-licence service); educational edition covers
  138K per the wiki. Which edition Jeff installs is his call;
  nothing in this slice needs commercial-only IP.

## Programming sequence (board day)

1. Identify B/C (laser marking) and board/SOM revisions; write
   them into this doc. Confirm PMOD_LED module in LEFT connector,
   nothing in the multiplexed DVP/header position it shares.
2. `make check`, then build for that version only. Read timing +
   resource reports; expect PR1014 only.
3. Power: USB-C to the debugger port; hold PWR 2 s if the SOM
   LED stays off. If power cycles/LEDs sequence, supply is short:
   add the second USB (USB3 port) or 12 V DC (wiki FAQ). Battery
   indicator flashing is normal.
4. Close any serial terminal first (open COM disables debugger
   JTAG). In Gowin Programmer select device GW5AST-138B or
   GW5AST-138C matching the marking — cam_dvi readme explicitly
   warns to change the Programmer device for C.
5. **SRAM program first** (volatile, nothing overwritten): load
   the `.fs`, program, then open the debugger COM port at
   115200 8N1 (usually the higher-numbered VCP).
6. Verify expected behaviour below. Only then consider exFlash
   programming (GAO-Bridge mode above) for power-on persistence,
   knowing it replaces whatever bitstream the board shipped with.
7. Fallbacks if SRAM programming fails: replug USB (JTAG/UART
   arbitration), direct port not hub, better cable, Programmer
   ≥ 1.9.10.03 / standalone 1.9.12 SP1, cable ≤ 2.5 MHz, check
   two `converter` + COM devices enumerate. openFPGALoader is
   mentioned by the wiki only as a failure FAQ; treat it as an
   untested last resort and verify its board name for the Dock
   (not Pro) before use. TODO if ever needed.

## Expected UART / LED behaviour

- On configuration and on every KEY.1 (AB13) press:
  `PIRANHA MEGA138K BRINGUP\r\n` at 115200 8N1.
- Typing echoes characters back; `?` re-sends the banner.
- LED0 (T18, far right): heartbeat, toggles every 0.5 s.
- LED1 (R17): lights ~0.33 s per received byte.
- LED2 (U21): lights while transmitting / ~0.33 s after.
- LED3 (R19): solid on once the banner has been sent.
- No banner but heartbeat: clock/reset/LED path alive, suspect
  COM port choice, baud, or debugger UART arbitration.
  Banner but no echo: TX path proven, suspect RX/host terminal.
  Nothing at all: power, B/C mismatch, programming, or PMOD
  module absent/wrong connector — in that order.

## Verification done / not done

Done offline (authoring VM, no Gowin, no simulator, no board):

- `scripts/check_board_files.py` passes: both `.gprj` XML
  well-formed with expected Device lines and existing referenced
  files; active `.cst` IO_LOC set is exactly the eight evidenced
  balls; `.sdc` clocks clk50 at 20 ns; top ports as specified;
  `build.tcl` dry-runs under tclsh for B and C and refuses to run
  without `DEVICE_VERSION`.

Not done, explicitly: Gowin synthesis/PnR/bitstream, timing
closure, testbench execution (written, needs iverilog), any
hardware observation, SD/DDR/PCIe anything, B/C identification.
Next slice after board-day: swap the host-protocol/cluster top in
behind these ports, then DDR3 IP generation for the identified
device version.
