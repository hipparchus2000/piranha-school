# Piranha-school stage-1 — 48 MHz caveat release

24 December 2026. Jeff's decision: release the current stage-1
design at its measured speed rather than wait for 50 MHz closure,
the same pattern as the F00 Tang Nano 9K 9 MHz release.

## What is released

- Design: `piranha_stage1_top`, NTILE=8, Tang Mega 138K,
  device version B provisional (read the FPGA marking on the
  delivered board; use the 138C project if it is a C part).
- Measured Gowin result (faster PnR 0/0/0, 50 MHz constraint,
  Gowin Education 1.9.11.03): **Fmax 48.048 MHz**, setup TNS
  -8.714 ns over 23 endpoints, hold clean, bitstream
  `piranha_stage1.fs` 41,725,537 bytes generated on Jeff's PC,
  not programmed. Full record: `docs/GOWIN-RESULTS.md`.
- Source pack: `piranha-stage1-payloadpipe.tar.gz` (the exact
  tree that produced the 48.048 MHz result).

## The caveat, stated plainly

48.048 MHz is the measured maximum, **not** the clock the
current bitstream runs at. The board oscillator is 50 MHz and
the stage-1 top currently feeds it straight through, so the
generated bitstream is timing-violating at its actual clock
(23 endpoints, worst slack -0.812 ns). Do not program it as a
"48 MHz release" until the clock is actually 48 MHz or below:

1. Generate a Gowin PLL IP on the PC for the delivered B/C
   part: clkin 50 MHz (V22), clkout 48 MHz (or 45 MHz for
   margin) into the global clock network, lock gating reset
   release. Hand-rolled PLL primitive parameters are not
   acceptable; use the IP flow for the real part.
2. Update `CLK_HZ`/baud/timeout parameters to the new clock
   (UART 115200 8N1 must stay 115200), constrain the generated
   clock in the SDC, and rerun synthesis + PnR.
3. Release criterion: zero setup/hold violations at the
   48 MHz (or chosen lower) constraint, then program and run
   the board checks (banner/echo, LOAD_MODEL + LAYER slice
   over UART) before any tok/s claim.

A fractional clock-enable (e.g. 24-of-25) is **not** a
substitute: enabled cycles would still occasionally be 20 ns
apart, which is exactly the interval that fails.

## Known limits of this release

- No board yet: nothing has run on hardware. Tang Mega 138K
  delivery estimated 31 Dec 2026 – 7 Jan 2027.
- DDR3 not bound: stage 1 uses 32 KiB on-chip SRAM in place
  of DDR (host-loaded layer slices only, no full model).
  DDR3 IP needs Gowin >= 1.9.12.02_SP1.
- SD tied off (CS pin unconfirmed); SD ops error/time out.
- PR1014 generic clock routing warning present; the PLL in
  step 1 above is also the expected fix.
- Faster PnR settings (0/0/0) were for turnaround; a
  timing-driven (2/1/1) verdict run is still owed and may
  close 50 MHz without the PLL derate.
- Next timing cut if 50 MHz is pursued in RTL: pipeline the
  vector-unit exp path (`exp_diff` -> `exp_interp`), the
  current worst path.

## Licence

Software/docs MIT; RTL/hardware source CERN-OHL-P v2; names
and logos not licensed. See `LICENSE`.
