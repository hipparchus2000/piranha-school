#!/bin/sh
# GHDL simulation + synthesis for the VHDL port of the piranha RTL.
# Reference RTL is Verilog (shared/rtl/*.v); GHDL is VHDL-only, so
# shared/rtl-vhdl/ is a faithful VHDL-2008 translation, tested against
# the same golden vectors as the Icarus testbench.
# Usage: GHDL=/path/to/ghdl sh shared/run_ghdl.sh [test|synth|all]
set -eu
cd "$(dirname "$0")/.."
GHDL=${GHDL:-ghdl}
MODE=${1:-all}
WORK=${TMPDIR:-/tmp}/piranha-ghdl
mkdir -p "$WORK"
RTL="shared/rtl-vhdl/piranha_tile.vhd shared/rtl-vhdl/f00_cluster_ctrl_stub.vhd shared/rtl-vhdl/piranha_cluster.vhd variants/local/fpga/rtl-vhdl/tang_tops.vhd"
# shellcheck disable=SC2086
"$GHDL" -a --std=08 --workdir="$WORK" $RTL shared/tb-vhdl/tb_cluster.vhd
if [ "$MODE" = test ] || [ "$MODE" = all ]; then
  "$GHDL" -e --std=08 --workdir="$WORK" tb_cluster
  timeout 60 "$GHDL" -r --std=08 --workdir="$WORK" tb_cluster \
    --stop-time=1ms | tee "$WORK/tb.log"
  grep -q "TB PASS (0 errors)" "$WORK/tb.log"
fi
if [ "$MODE" = synth ] || [ "$MODE" = all ]; then
  for top in piranha_tile piranha_cluster tang_nano_top tang_mega_top; do
    echo "== GHDL synth $top =="
    timeout 180 "$GHDL" synth --std=08 --workdir="$WORK" "$top" \
      > "$WORK/synth-$top.vhd" 2> "$WORK/synth-$top.log"
    wc -c -l "$WORK/synth-$top.vhd"
    grep "found RAM" "$WORK/synth-$top.log" || true
  done
fi
echo "GHDL $MODE OK (work dir $WORK)"
