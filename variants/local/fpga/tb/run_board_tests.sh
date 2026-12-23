#!/bin/sh
# Board-slice testbenches (pre-Gowin). Icarus Verilog simulation only;
# no board, LUT, Fmax or tok/s claim. Usage: sh run_board_tests.sh
set -u
cd "$(dirname "$0")"
B=../rtl/board
SHARED=../../../../shared/rtl
fail=0
run() {
    name=$1; shift
    echo "== $name"
    if iverilog -g2005 -o "/tmp/$name.vvp" "$@" "tb_$name.v" && \
       timeout 120 vvp "/tmp/$name.vvp" | tee "/tmp/$name.log" | grep -q "^PASS"; then
        echo "PASS $name"
    else
        echo "FAIL $name (see /tmp/$name.log)"; fail=1
    fi
}
run uart_crc   $B/crc32_byte.v $B/uart.v
run host_proto $B/crc32_byte.v $B/sync_fifo.v $B/host_proto.v \
               $B/board_ctrl.v $B/desc_queue.v
run desc_ddr   $B/sync_fifo.v $B/desc_queue.v $B/ddr_adapter.v
run sd_spi     $B/sd_spi_host.v
run board_top  $SHARED/piranha_tile.v $SHARED/piranha_cluster.v \
               $SHARED/f00_cluster_ctrl.v $SHARED/piranha_layer_seq.v \
               $SHARED/piranha_vec_lut.v $SHARED/piranha_vector_unit.v \
               $B/*.v
exit $fail
