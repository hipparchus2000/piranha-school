# Gowin project options for piranha_board_top (Tang Mega 138K Dock).
#
# Sourced by build.tcl after create_project. It can also be sourced
# in the Gowin IDE Tcl console after opening piranha_board_138b.gprj
# or piranha_board_138c.gprj, to apply the same options the .gprj
# file itself does not store.
#
# Evidence: option names per Gowin SUG1220 (Tcl Commands User Guide);
# values per Sipeed official examples at commit 77e5003
# (pcie_dma_demo impl process config + readme troubleshoot section).
# See docs/TANG-MEGA-BOARD.md (repo root).
#
# Expected variables (build.tcl sets them; defaults suit the IDE):
#   output_base_name  bitstream base name
#   place_option      default 2 (timing-driven, PCIe example)
#   route_option      default 1 (timing-driven, PCIe example)
#   clock_route_order default 1 (PCIe example)
#   loading_rate      optional; unset = tool default. Set 210/2
#                     (105 MHz) only for a future PCIe slice.

if {![info exists output_base_name]}  { set output_base_name piranha_board }
if {![info exists place_option]}      { set place_option 2 }
if {![info exists route_option]}      { set route_option 1 }
if {![info exists clock_route_order]} { set clock_route_order 1 }

# gw_cmd is defined by build.tcl (dry-run aware). In the IDE console
# it does not exist, so fall back to running commands directly.
if {[llength [info commands gw_cmd]] == 0} {
    proc gw_cmd {args} { uplevel 1 $args }
}

gw_cmd set_option -synthesis_tool gowinsynthesis
if {![info exists top_module]} { set top_module piranha_board_top }
gw_cmd set_option -top_module $top_module
gw_cmd set_option -output_base_name $output_base_name
gw_cmd set_option -verilog_std v2001
gw_cmd set_option -global_freq 50

# Dual-purpose pins: led[3:0] balls are CPU/SSPI dedicated pins.
# Without these, PnR fails ERROR (PR2017) (pcie_dma_demo readme).
# Deliberately NOT enabled: JTAG, MSPI, RECONFIG_N, MODE - the board
# must stay programmable and bootable from external flash.
gw_cmd set_option -use_cpu_as_gpio 1
gw_cmd set_option -use_sspi_as_gpio 1

gw_cmd set_option -place_option $place_option
gw_cmd set_option -route_option $route_option
gw_cmd set_option -clock_route_order $clock_route_order

if {[info exists loading_rate] && $loading_rate ne ""} {
    gw_cmd set_option -loading_rate $loading_rate
}
