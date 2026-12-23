# DDR3 IP + SD preparation — Tang Mega 138K Dock (stage 2, not stage 0/1)

Authoritative sources only: Sipeed wiki Tang Mega 138K Dock;
Sipeed official examples `sipeed/TangMega-138K-example` commit
`77e500376807c1e11e16f18d35b21f839b1cda6f` (as cited in repo
`docs/TANG-MEGA-BOARD.md`); Gowin IPUG281 DDR3 Memory Interface
IP User Guide (screenshots V1.9.12.01). Anything not in those is
labelled UNKNOWN / TO VERIFY. No pin ball is guessed here.

## Upgrade gate — hard

- Installed: Gowin **Education 1.9.11.03**. Stage 0/1 trial
  (no vendor IP) proceeds on it.
- **Do not generate DDR3/PLL IP for stage 2 on 1.9.11.03.**
  Official DDR/cam examples require **>= 1.9.12.02_SP1**
  (build 84852; DDR README records clean 1.9.12.03 on device C).
  Upgrade first, then generate. Regenerate **all** Gowin IP on
  any B<->C retarget and on IDE upgrade; bitstreams/IP are not
  assumed interchangeable across B/C.
- Wiki version lines conflict (educational/commercial floors
  swapped in FAQ); the example requirement is the binding one
  for DDR. Standalone Programmer 1.9.12 SP1 recommended by wiki;
  never 1.9.10.02.

## Board facts (evidenced)

GW5AST-LV138PG484AC1/I0, PG484A, device version B or C unknown
until laser marking line 3 char 5 read. DDR3: 1 GB = 2x 512 MB,
DDR3-800 (400 MHz memory clock) per wiki SOM table. SD slot:
"1-bit SDIO/MMC or SPI mode" per wiki. clk50 V22, rst AB13
(KEY.1), UART U15/V14, LEDs T18/R17/U21/R19 — already in repo
`.cst`, unchanged by this slice.

## DDR3 IP generation — exact steps/params

Preconditions: IDE >=1.9.12.02_SP1; B/C known; board/SOM
revisions recorded (Dock >=31004 for ddr_memory example,
SOM >=30153 per repo doc); DDR chip part marking read off the
SOM or taken from schematic/example IP config — **chip part,
row/column geometry and timing parameters are UNKNOWN from
accessible authoritative text and must not be guessed.**

In the IDE project for the actual B/C (part
GW5AST-LV138PG484AC1/I0, package PG484A, device version B or C):

1. Tools -> IP Core Generator -> DDR -> double-click
   **DDR3 Memory Interface** (IPUG281 ch.8).
2. Module name: `ddr3_memory_interface` (match Sipeed example
   naming so their `.cst` INS_LOC/SET_PARAM references line up;
   record any deviation). Create-in: project `src/` area,
   committed path decided when generated — generated encrypted
   netlist is Gowin's; check licence/redistribution before
   committing it to the public repo (licence undecided overall).
3. Parameters (IPUG281 ch.7):
   - User Interface: **Controller** (controller+PHY), not
     PHY-only. AXI4 interface: **off** — custom user interface
     binds to our adapter shim (below). ECC: **off** (32-bit
     bus, no ECC device evidenced).
   - Memory Type: **Components**. Memory Clock: **400 MHz**
     (800 Mbps). CLK Ratio: **1:4** — the only ratio supported
     on GW5AST-138 (IPUG281 3.1); max rate 800 Mbps (3.2).
   - Dq Width: **32** (2 chips). Dram Width: **16**.
     Rank Address 1 (fixed, MSB unused=0), Bank Address 3
     (fixed). Row/Column Address: **TO VERIFY from chip
     datasheet/example config.** Candidate geometry for a
     4 Gbit x16 device is row 15 / column 10 (address width
     1+3+15+10=29, user data 256-bit, mask 32-bit) — arithmetic
     consistency only, **not** evidence; do not set until the
     part is confirmed. If geometry differs, address width and
     adapter window change with it.
   - Burst Mode: **BL8** (1:4 + BL8 = one 256-bit user beat
     per command, matching adapter beat; IPUG281 4.4.7).
     Burst Type: Sequential **TO VERIFY vs example config**.
   - CL/CWL/AL, Write Recovery, tFAW/tRAS/tRCD/tREFI/tRFC/
     tRRD/tRTP/tWTR, Rtt Nom/Rtt Wr, OUTPUT DRV: **copy from
     the Sipeed ddr_memory generated-IP configuration for the
     same B/C**, cross-checked against the confirmed chip
     datasheet at 400 MHz. No values invented here. Single
     rank: only Rtt Nom needs setting (IPUG281 ch.5).
   - SIM: on for simulation only, **off** for synthesis.
     User Refresh: off (auto refresh). Self-refresh: tie
     `sr_req` low, ignore `sr_ack` initially.
   - ODT: FPGA-side ODT off by default in Gowin software;
     leave off first. Only if init fails/data errors: FloorPlanner
     set DQ/DQS single resistor 50 ohm, disable DQS diff
     resistor (IPUG281 ch.5), record as debug change.
4. PLL (separate Gowin PLL IP, same B/C, same IDE):
   clkin = clk50 (V22, 50 MHz). `memory_clk` **must** come from
   PLL **clkout2** on GW5A (IPUG281 port list), 400 MHz.
   IP `pll_stop` output -> PLL `enclk2` directly on 138K
   (IPUG281 4.4.4). PLL `lock` -> IP `pll_lock` (only legal
   source; floating it causes init failure). IP `clk` = 50 MHz
   crystal (recommended value). IP `clk_out` = memory_clk/4 =
   **100 MHz** user clock. Include the generated `PLL_INIT`
   sequencer exactly as the vendor flow emits it; do not
   hand-roll PLL primitive parameters. Record PLL IP settings
   (input/output freqs, phase) in the stage-2 doc; verify no
   VCO-range warning (a warning-only PLL misconfig can still
   emit a bitstream that never locks).
5. Constraints: take DDR balls/electricals from the official
   flow for the actual version — `ddr_memory/
   ddr_memory_test_uart/src/ddr3_1v4_hs.cst` (device C source)
   or DDR3 section of `cam_dvi/cam2dvi/src/138K_DOCK.cst`
   (device B source): SSTL15/SSTL15D, BANK_VCCIO=1.5,
   differential ck/dqs, IP-specific INS_LOC/SET_PARAM matching
   generated instance names. **Do not hand-transcribe ~70 balls
   into our `.cst` from memory/secondary sources.** Known
   conflicts to resolve against generated IP + example:
   DRIVE 8 (ddr_memory) vs 12 (cam_dvi); `ddr_addr[15]`
   commented in cam_dvi (geometry-dependent). SDC: clk50
   20 ns (not the example's inconsistent 10 ns), memory_clk /
   clk_out generated-clock constraints from IP flow, async
   groups between 50 MHz board domain and 100 MHz clk_out.

## Clock/reset plan

    clk50 V22 50MHz --+--> board/cluster/host/UART domain (50MHz, as stage1)
                      +--> DDR IP clk (50MHz sync/ctrl)
                      +--> PLL clkin -> clkout2 400MHz memory_clk -> DDR IP/PHY -> ck/ckn
    DDR IP clk_out 100MHz -> adapter shim DDR side only
    pll_stop -> PLL enclk2 ; lock -> pll_lock
    rst_n (AB13, synchronised release under clk) -> IP rst_n
    IP ddr_rst (active high) -> shim/user reset
    init_calib_complete gates ALL transactions (IPUG281 4.3.1)

CDC is the main binding work: current design is single-domain
50 MHz. Shim sits between adapter (50 MHz) and IP user IF
(100 MHz clk_out) with async FIFOs both directions; do not
reclock the whole board top to 100 MHz without re-proving
UART/host/cluster timing. SD SPI stays 50 MHz domain.

## Adapter binding checklist (ddr_adapter 256b abstract IF -> IP)

Adapter contract (repo `ddr_adapter.v`): req valid/ready,
write, byte addr 32B-aligned, beats 1..8; write beats
wvalid/wready/wdata[255:0]/wstrb[31:0]/wlast; read beats
rvalid/rready/rdata/rlast/rerr; rsp_valid pulse after last
beat. IP contract (IPUG281): cmd[2:0] write=000 read=001,
cmd_en+cmd_ready; wr_data/wr_data_en/wr_data_end/wr_data_rdy/
wr_data_mask; rd_data/rd_data_valid/rd_data_end, **no read
backpressure**; addr rank-bank-row-column, BL8 occupies 8
addresses. Shim must therefore:

- [ ] One IP command per 256-bit beat: adapter burst of N beats
      becomes N commands, addr step 8, byte_addr>>2 = IP addr
      (32B alignment gives addr[2:0]=0 as BL8 needs). Verify
      against confirmed geometry; rank MSB forced 0.
- [ ] Window: adapter `DDR_BYTES` default 256 MiB vs board
      1 GiB — set deliberately (full 1 GiB only after geometry
      + address map proved; host/SD load bounds follow it).
- [ ] **Mask polarity invert**: adapter wstrb 1=write byte;
      IP wr_data_mask 1=byte masked out. `mask = ~wstrb`.
      Test partial-beat writes explicitly — silent corruption
      otherwise.
- [ ] Write ordering: cmd and wr_data location relationship
      per IPUG281 4.4.6; wr_data_en+wr_data_end together for
      1:4/BL8 single-beat; only advance on wr_data_rdy.
- [ ] Read capture: rd_data has no ready — shim FIFO must
      always accept, sized for max outstanding commands;
      limit outstanding reads to FIFO depth. Count
      rd_data_end to synthesise adapter rlast + rsp_valid;
      IP has no rsp/error — shim generates rsp, timeout ->
      rsp_err (adapter TIMEOUT semantics preserved).
- [ ] No cmd before init_calib_complete; expose calib status
      to host STATUS/LED (stage-1 led mapping revisited).
- [ ] Backpressure/timeout/abandon paths testbench-proven
      against an IP user-IF model before board; then board
      test: write/readback patterns across full window,
      partial strobes, burst boundaries, sustained bandwidth
      measurement (the tok/s number hangs on this; theoretical
      peak 32b x 800Mbps = 3.2 GB/s, IP claims 90% efficiency
      at 1:4 — estimate until measured).
- [ ] B/C: separate generated IP + constraints per version;
      never reuse the other version's netlist.

## SD schematic research — unknowns stay unknown

Evidenced: official sd_card example balls sdclk V15, sdcmd Y16,
sddat0 AA15, LVCMOS33, PULL NONE (clk/cmd DRIVE 8), 3.3V bank
(repo `.cst` comments, commit 77e5003). Wiki: slot is 1-bit
SDIO/MMC or SPI. Wiki Hardware Resources links Schematics and
All PIN Constraints (dl.sipeed.com shareURL) — those pages
returned no extractable text in this session, so the schematic
itself was **not** read. Therefore:

- **dat3/CS ball: UNKNOWN.** SPI mode needs CS on dat3; without
  a proved ball, SD SPI host cannot be bound to the slot.
- **dat1/dat2: UNKNOWN** (1-bit claim suggests unrouted, not
  proof). **Card-detect / write-protect: UNKNOWN.**
- **Pull-ups (cmd/dat0/dat3): UNKNOWN.** Example uses PULL
  NONE in FPGA; external board pulls not evidenced. Do not
  enable FPGA pulls as a guess; SD idle lines floating is a
  real failure mode, so this must be resolved from schematic.
- sd_card example serial `txp` on R19 collides with led[3];
  do not reuse.

Resolution path (board/PC, in order): download schematic +
pin-constraints from wiki Hardware Resources; find SD/TF sheet,
net names for CLK/CMD/DAT0..3/CD, pull resistors/values, SOM
BTB connector pins; map through SOM schematic to FPGA balls;
record board revision the schematic matches. Cross-check any
ball against All PIN Constraints file. Only then add active
`.cst` lines + top ports. If dat3 is genuinely unrouted:
options are 1-bit SDIO host (new RTL, cmd/dat0 only) or PMOD
SD module — decision for Jeff, not assumed. Continuity checks
only power-off/ESD-safe if schematic ambiguous. Until then SD
stays tied off in stage 1 and LOAD/SD time out honestly.
