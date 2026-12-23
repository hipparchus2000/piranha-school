# Gowin trial — Tang Mega 138K stage 0/1, Education 1.9.11.03, no programming

Purpose: first real Gowin synthesis/PnR evidence for piranha on
Tang Mega 138K. **Trial both device versions B and C; program
nothing.** B/C unknown until FPGA laser marking (line 3, char 5)
is read; a bitstream for the wrong version is not to be loaded.
DDR/SD are tied off in both stages; no vendor IP; 1.9.11.03 is
fine for this trial (DDR gate >=1.9.12.02_SP1 is stage 2 only).

## Exact paths (repo root = <repo>)

    <repo>\variants\local\fpga\board\Makefile
    <repo>\variants\local\fpga\board\gowin\build.tcl
    <repo>\variants\local\fpga\board\gowin\options.tcl
    <repo>\variants\local\fpga\board\gowin\piranha_board_138b.gprj   (stage0 B)
    <repo>\variants\local\fpga\board\gowin\piranha_board_138c.gprj   (stage0 C)
    <repo>\variants\local\fpga\board\gowin\piranha_stage1_138b.gprj  (stage1 B)
    <repo>\variants\local\fpga\board\gowin\piranha_stage1_138c.gprj  (stage1 C)
    <repo>\variants\local\fpga\board\constraints\tang_mega_138k.cst
    <repo>\variants\local\fpga\board\constraints\tang_mega_138k.sdc
    <repo>\variants\local\fpga\board\rtl\piranha_board_top.v         (stage0 top)
    <repo>\variants\local\fpga\board\rtl\piranha_stage1_top.v        (stage1 tops)

Stage1 tops by NTILE: 8=`piranha_stage1_top`,
4=`piranha_stage1_ntile4_top`, 2=`piranha_stage1_ntile2_top`,
1=`piranha_stage1_ntile1_top`. build.tcl selects top from
DESIGN/NTILE; do not edit tops between runs. Device:
GW5AST-LV138PG484AC1/I0, PG484A, `-device_version B|C`.
Options applied by options.tcl: Verilog-2001, global freq 50,
use_cpu_as_gpio + use_sspi_as_gpio (LED balls are dual-purpose;
without them PnR fails PR2017), place 2 / route 1 /
clock-route-order 1. JTAG/MSPI/RECONFIG_N dual-purpose stay off.

## Commands (Windows PowerShell, gw_sh route preferred)

Find gw_sh in the 1.9.11.03 install (`IDE\bin\gw_sh.exe` under
the install dir — confirm on the PC, do not assume drive/path):

    $Repo = '<repo>'                      # fill in on PC
    $GwSh = '<gowin-install>\IDE\bin\gw_sh.exe'
    $Build = "$Repo\variants\local\fpga\board\gowin\build.tcl"
    & $GwSh --version   # if unsupported, record IDE Help>About instead

One build (example stage0 B); env vars are the whole interface:

    $env:DEVICE_VERSION='B'; $env:DESIGN='bringup'; $env:STAGE='all'
    Remove-Item Env:NTILE -ErrorAction SilentlyContinue
    & $GwSh $Build 2>&1 | Tee-Object stage0-B.log

Full matrix — run in this order (fail-fast smoke first, then
the NTILE ladder 8/4/2/1 as tasked; B and C each):

    # stage0: DESIGN=bringup, DEVICE_VERSION=B then C
    # stage1 smoke: DESIGN=stage1 NTILE=1, B then C
    # stage1 ladder: DESIGN=stage1 NTILE=8, then 4, 2, 1, B then C
    #   (skip remaining ladder rungs for a version only if NTILE=8
    #    passes fit+timing cleanly AND Jeff agrees; otherwise run all)

Per run set exactly: DEVICE_VERSION, DESIGN, NTILE (stage1),
STAGE=all. STAGE=syn / STAGE=pnr exist (Makefile gowin-syn/
gowin-pnr) but build.tcl re-creates the project with -force
each invocation, so **use STAGE=all for evidence runs**; split
stages only for debugging a failure. Makefile route (if make
available): `make -C variants/local/fpga/board gowin
DEVICE_VERSION=B DESIGN=stage1 NTILE=8`. GUI route: open the
.gprj for that stage/version, source options.tcl in Tcl console
(or set dual-purpose CPU+SSPI, place 2, route clock-order 1 /
route 1, top module per NTILE), Synthesize, Place & Route.
First GUI open also verifies .gprj relative paths resolve.

**Capture after every run before the next**: NTILE variants
share project name `piranha_stage1_138<b|c>` and output dir, so
each run overwrites the previous impl/. Copy the whole output
tree aside per run, e.g. `trial-results\stage1-B-ntile8\`.

## Expected outputs (per run)

    variants\local\fpga\board\gowin\build_<b|c>\<project>\impl\
      gwsynthesis\<project>.log
      gwsynthesis\<project>_syn.rpt.html      (name may vary by version)
      gwsynthesis\<project>_syn_resource.html / *_syn_rsc.xml (if emitted)
      gwsynthesis\<project>.vg                (netlist)
      pnr\<project>.log
      pnr\<project>.rpt.txt / .rpt.html       (resource + pinout)
      pnr\<project>.tr.html and/or *_tr_content.html / .tr  (timing)
      pnr\<project>.pin.html, <project>.power.html
      pnr\<project>.fs                        (bitstream — DO NOT PROGRAM)

Capture whole impl/ + console log + exact IDE version/build +
command/env used. Report-file names are version-dependent;
absence of one name is not failure if equivalents exist.

## Numbers to capture (every run, table it)

Device/version as built, top module, tool version; LUT, ALU,
LUT+ALU total and % of 138,240; FF/reg count % of 138,240;
BSRAM blocks used /340 and Kbit /6,120 (note SDP32/36 ->
SDP16/18 conversion since 1.9.10 inflates block count);
SSRAM (expect 0; B has SSRAM disabled); DSP 18x18 /298;
PLL /12 (expect 0 stage0/1); IO pins/banks; clock resources;
timing: clk50 constraint 20 ns, setup/hold slack, TNS,
violated paths count, Fmax for clk50 domain, unconstrained
clocks list; warnings by code (PR1014 expected — V22 generic
clock routing; PR2017/PR2028 = fail, see below); runtime;
.fs size + checksum from header if shown.

Reference expectations (Yosys, not Gowin — sanity only):
stage0 hundreds of LUT, 186 FF, 0 BRAM/DSP/PLL (Gowin actual:
280 logic, 179 FF, Fmax 157.666 MHz PASS). Stage1 pre-slice
Gowin NTILE=8 actual: 7,497 logic, 4,942 FF, BSRAM 9, Fmax
30.398 MHz FAIL (reduction tree; pipelined since). Current
stage1 (layer/vector/SRAM) Yosys NTILE=1: 32,949 LUT + 11,325
ALU + ~10,788 FF + BRAM primitives — Yosys far pessimistic vs
Gowin. Large deviation
(>2x, BRAM=0 with FF explosion, DSP explosion) is a finding,
not automatic failure — record and explain.

## Pass / fail criteria

PASS (per run): synthesis + PnR complete, no ERROR; correct
device B/C + PG484A + top; LUT+ALU, FF, BSRAM, DSP all within
device; clk50 setup+hold slack >= 0, Fmax >= 50 MHz, no
unconstrained clock, no red/violated timing items; pin report
shows exactly clk50 V22, rst_n AB13, uart_tx U15, uart_rx V14,
led T18/R17/U21/R19; warnings limited to PR1014 + reviewed
unused/width class. .fs produced (evidence only).

FAIL: any ERROR; PR2017 (dual-purpose options not applied);
PR2028 (wrong device/package — recheck B/C project, do not
touch pins); fit overflow on any resource; negative slack /
Fmax <50 MHz; latch/multi-driver/black-box warnings;
BRAM mapped to FF/mux (check inference); top/device mismatch
in report header. NTILE=8 fail -> ladder 4/2/1 results decide
the stage-1 size; that is the ladder's purpose, not a crisis.

Trial verdict needed back: matrix table (10 runs: stage0 B/C,
stage1 NTILE 8/4/2/1 B/C, plus NTILE1 smoke if run separately),
largest NTILE passing fit+timing per version, timing margin at
50 MHz, warning list, and whether B and C differ materially.
No programming, no Programmer, no flash — board day is a
separate checklist in repo docs/TANG-MEGA-BOARD.md once B/C is
read off the chip.
