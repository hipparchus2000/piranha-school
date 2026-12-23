# Build piranha_board_top for Tang Mega 138K Dock with Gowin gw_sh.
#
# Usage (from anywhere; paths resolve from this script):
#   DEVICE_VERSION=B gw_sh build.tcl          # synthesis + PnR + .fs
#   DEVICE_VERSION=C STAGE=syn gw_sh build.tcl
#   DEVICE_VERSION=B DESIGN=stage1 NTILE=8 gw_sh build.tcl
#   DEVICE_VERSION=B STAGE=pnr gw_sh build.tcl # after a syn run
#
# Environment:
#   DEVICE_VERSION  REQUIRED, B or C. Jeff's board version is unknown
#                   until the FPGA laser marking is read (third line,
#                   fifth character). There is no default on purpose:
#                   B and C bitstreams are not assumed interchangeable.
#   STAGE           all (default) | syn | pnr
#   DESIGN          bringup (default) | stage1 (full host/cluster/
#                   layer/vector, SRAM DDR IF, SD tied off, same pins)
#   NTILE           stage1 only: 1|2|4|8 (default 8, fallback ladder)
#   PLACE_OPTION    default 2    ROUTE_OPTION default 1
#   CLOCK_ROUTE_ORDER default 1  (pcie_dma_demo timing settings;
#                   fallback 0/0/0 if these ever misbehave)
#   LOADING_RATE    optional, e.g. 210/2 = 105 MHz flash loading for
#                   a future PCIe slice; unset for bring-up.
#   PIRANHA_GOWIN_DRY_RUN=1  print the gw_sh commands, run nothing.
#                   Lets plain tclsh syntax-check this script.
#
# Output: gowin/build_<b|c>/piranha_board_138<b|c>/impl/pnr/*.fs
# (create_project makes a project-named subdirectory under -dir and
# changes into it.) Programming is a separate, deliberate step: see
# docs/TANG-MEGA-BOARD.md (repo root), board-day checklist.

set script_dir [file dirname [file normalize [info script]]]
set board_dir  [file dirname $script_dir]

proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} {
        return $::env($name)
    }
    return $default
}

set dry_run [env_or PIRANHA_GOWIN_DRY_RUN 0]
proc gw_cmd {args} {
    if {$::dry_run} {
        puts "DRY-RUN: $args"
    } else {
        uplevel 1 $args
    }
}

set device_version [string toupper [env_or DEVICE_VERSION ""]]
if {$device_version ne "B" && $device_version ne "C"} {
    puts stderr "ERROR: set DEVICE_VERSION=B or C (read the FPGA marking:"
    puts stderr "third line, fifth character). No default: B/C unknown."
    exit 2
}
set stage [string tolower [env_or STAGE all]]
if {$stage ni {all syn pnr}} {
    puts stderr "ERROR: STAGE must be all, syn or pnr (got '$stage')"
    exit 2
}

set design [string tolower [env_or DESIGN bringup]]
if {$design ni {bringup stage1}} {
    puts stderr "ERROR: DESIGN must be bringup or stage1 (got '$design')"
    exit 2
}
set ntile [env_or NTILE 8]
if {$ntile ni {1 2 4 8}} {
    puts stderr "ERROR: NTILE must be 1, 2, 4 or 8 (got '$ntile')"
    exit 2
}
if {$design eq "stage1"} {
    set top_module [expr {$ntile == 8 ? "piranha_stage1_top" :
                          "piranha_stage1_ntile${ntile}_top"}]
    set project_name piranha_stage1_138[string tolower $device_version]
} else {
    set top_module piranha_board_top
    set project_name piranha_board_138[string tolower $device_version]
}
set part_number GW5AST-LV138PG484AC1/I0
set output_base_name $project_name
set build_root [file join $script_dir build_[string tolower $device_version]]

set place_option      [env_or PLACE_OPTION 2]
set route_option      [env_or ROUTE_OPTION 1]
set clock_route_order [env_or CLOCK_ROUTE_ORDER 1]
set loading_rate      [env_or LOADING_RATE ""]

puts "Piranha board build: device GW5AST-138$device_version"
puts "  part $part_number (PG484A), design $design top $top_module, stage $stage, dry_run $dry_run"

if {!$dry_run} { file mkdir $build_root }
gw_cmd create_project -name $project_name -dir $build_root \
    -pn $part_number -device_version $device_version -force

if {$design eq "stage1"} {
    set fpga_dir [file dirname $board_dir]
    set repo_dir [file dirname [file dirname [file dirname $fpga_dir]]]
    foreach f {shared/rtl/piranha_tile.v shared/rtl/piranha_cluster.v
               shared/rtl/f00_cluster_ctrl.v
               shared/rtl/piranha_layer_seq.v
               shared/rtl/piranha_vec_lut.v
               shared/rtl/piranha_vector_unit.v
               variants/local/fpga/rtl/board/reset_sync.v
               variants/local/fpga/rtl/board/crc32_byte.v
               variants/local/fpga/rtl/board/uart.v
               variants/local/fpga/rtl/board/sync_fifo.v
               variants/local/fpga/rtl/board/host_proto.v
               variants/local/fpga/rtl/board/board_ctrl.v
               variants/local/fpga/rtl/board/desc_queue.v
               variants/local/fpga/rtl/board/ddr_adapter.v
               variants/local/fpga/rtl/board/ddr_sram.v
               variants/local/fpga/rtl/board/sd_spi_host.v
               variants/local/fpga/rtl/board/tang_mega_board_top.v
               variants/local/fpga/board/rtl/piranha_stage1_top.v} {
        gw_cmd add_file -type verilog [file join $repo_dir $f]
    }
} else {
    gw_cmd add_file -type verilog \
        [file join $board_dir rtl piranha_board_top.v]
}
gw_cmd add_file -type cst \
    [file join $board_dir constraints tang_mega_138k.cst]
gw_cmd add_file -type sdc \
    [file join $board_dir constraints tang_mega_138k.sdc]

source [file join $script_dir options.tcl]

switch -- $stage {
    syn { gw_cmd run syn }
    pnr { gw_cmd run pnr }
    all { gw_cmd run all }
}

puts "Done ($stage). Bitstream (stage all/pnr):"
puts "  [file join $build_root $project_name impl pnr $output_base_name.fs]"
puts "Check timing/resource reports in impl/ before programming."
