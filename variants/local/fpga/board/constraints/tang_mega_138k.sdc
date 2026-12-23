// Tang Mega 138K timing constraints for piranha_board_top.
// Single clock domain: the 50 MHz board oscillator on clk50 (V22).
// Evidence/conflicts: docs/TANG-MEGA-BOARD.md (repo root).
//
// NOTE: the official ddr_memory example .sdc clocks its `clk` port
// at period 10 (100 MHz) while its README says the Console/Dock
// feeds 50 MHz on V22 and to keep the constraint at 50 MHz. That
// example constraint is not copied; 50 MHz = 20 ns period here.

create_clock -name clk50 -period 20.000 -waveform {0 10.000} [get_ports {clk50}]

// rst_n is an asynchronous human key (async assert, sync deassert in
// the top); uart_rx is asynchronous serial (2-flop synchronised).
// Neither is timed against clk50.
set_false_path -from [get_ports {rst_n}]
set_false_path -from [get_ports {uart_rx}]

// LED and UART TX outputs drive a PMOD module / debugger, not a
// clocked receiver; no output delay is evidenced or needed at
// bring-up. TODO: add set_output_delay only if a future slice
// drives a synchronous external device from these pins.

// Clock routing (Gowin trial 23 Dec 2026): PR1014 generic clock
// routing for clk50 (V22), stage-1 Fmax 30.398 MHz with the worst
// path in the reduction tree (now pipelined in RTL). No pin is
// changed here. Rerun matrix before adding a PLL: clock_route_order
// 1 (current, PCIe example) vs 0, place/route options as in
// options.tcl, same SDC. If generic routing still costs the
// margin, the PLL plan is: Gowin PLL IP generated on the PC for
// the actual B/C (never hand-rolled primitive parameters),
// clkin=clk50 50 MHz, clkout 50 MHz into the global clock network
// for the board domain (100 MHz only with the stage-2 DDR plan in
// docs/DDR3-SD-PREP.md, not by reclocking stage 1), lock gating
// reset release. Generated-clock constraint then comes from the
// IP flow instance path, e.g. (TEMPLATE ONLY, inactive):
//   create_generated_clock -name clk_board -source [get_ports {clk50}] \
//       -multiply_by 1 [get_pins {u_pll/CLKOUT}]   // path TBD from IP
//   set_clock_groups -asynchronous -group {clk50} -group {clk_board}
// Do not activate with a guessed instance name.
//
// =====================================================================
// TODO (later slices) - SD: sdclk is a generated output clock whose
// rate depends on the SD controller mode (identification vs data
// transfer). Constrain it (create_generated_clock / output delays)
// in the SD slice, from the controller design, not by guessing here.
//
// TODO (later slices) - DDR3: memory_clk / ui_clk / PHY clocks come
// from the generated Gowin PLL + DDR3 Memory Interface IP and must
// be constrained with that IP for Jeff's device version (B or C).
// The ddr_memory example uses 400 MHz memory_clk and 100 MHz user
// clock; do not copy its .sdc wholesale (see clk period note above).
// =====================================================================
