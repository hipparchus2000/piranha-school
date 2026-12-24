# Local variant FPGA slice. Verilog only: Icarus simulation, Yosys
# synthesis. No board in hand, no hardware claim. Gowin PnR/Fmax
# needs Gowin tools.
SHARED = ../../../shared
RTL = $(SHARED)/rtl/piranha_tile.v $(SHARED)/rtl/piranha_cluster.v \
      $(SHARED)/rtl/f00_cluster_ctrl.v $(SHARED)/rtl/piranha_layer_seq.v \
      $(SHARED)/rtl/piranha_vec_lut.v $(SHARED)/rtl/piranha_vector_unit.v
BOARD_RTL = rtl/board/reset_sync.v rtl/board/crc32_byte.v \
      rtl/board/uart.v rtl/board/sync_fifo.v rtl/board/host_proto.v \
      rtl/board/board_ctrl.v rtl/board/desc_queue.v \
      rtl/board/ddr_adapter.v rtl/board/ddr_sram.v \
      rtl/board/sd_spi_host.v rtl/board/tang_mega_board_top.v \
      board/rtl/piranha_stage1_top.v

.PHONY: sim sim-tile sim-ctrl sim-wide sim-layer sim-vec sim-all test board-test board-check host-test model-test synth-nano synth-mega synth-stage1 vectors clean
sim: vectors
	iverilog -g2005 -I $(SHARED)/tb -o /tmp/tb_cluster.vvp $(RTL) $(SHARED)/tb/tb_cluster.v
	vvp /tmp/tb_cluster.vvp

sim-tile:
	iverilog -g2005 -o /tmp/tb_tile_pipe.vvp $(SHARED)/rtl/piranha_tile.v \
		$(SHARED)/tb/tb_tile_pipe.v
	vvp /tmp/tb_tile_pipe.vvp

sim-ctrl:
	iverilog -g2005 -o /tmp/tb_controller.vvp $(SHARED)/rtl/f00_cluster_ctrl.v $(SHARED)/tb/tb_controller.v
	vvp /tmp/tb_controller.vvp

sim-wide: vectors
	iverilog -g2005 -I $(SHARED)/tb -o /tmp/tb_wide_mask.vvp $(RTL) $(SHARED)/tb/tb_wide_mask.v
	vvp /tmp/tb_wide_mask.vvp

sim-layer: vectors
	iverilog -g2005 -I $(SHARED)/tb -o /tmp/tb_layer_seq.vvp $(RTL) $(SHARED)/tb/tb_layer_seq.v
	vvp /tmp/tb_layer_seq.vvp

sim-all: sim sim-tile sim-ctrl sim-wide sim-layer sim-vec

sim-vec:
	iverilog -g2005 -o /tmp/tb_vector_unit.vvp \
		$(SHARED)/rtl/piranha_vec_lut.v \
		$(SHARED)/rtl/piranha_vector_unit.v \
		$(SHARED)/tb/tb_vector_unit.v
	vvp /tmp/tb_vector_unit.vvp

test:
	cd $(SHARED) && python3 -m unittest -v

vectors:
	cd $(SHARED) && python3 golden.py --emit-vec-lut-v > rtl/piranha_vec_lut.v
	cd $(SHARED) && python3 golden.py --emit-vh > tb/vectors.vh
	cd $(SHARED) && python3 golden.py --emit-wide-vh > tb/wide_vectors.vh
	cd $(SHARED) && python3 golden.py --emit-layer-vh > tb/layer_vectors.vh

board-test:
	sh tb/run_board_tests.sh
	iverilog -g2005 -o /tmp/tb_piranha_board_top.vvp \
		board/rtl/piranha_board_top.v board/tb/tb_piranha_board_top.v
	vvp /tmp/tb_piranha_board_top.vvp
	iverilog -g2005 -o /tmp/tb_stage1_layer.vvp $(RTL) $(BOARD_RTL) \
		board/tb/tb_stage1_layer.v
	vvp /tmp/tb_stage1_layer.vvp

board-check:
	$(MAKE) -C board check

host-test:
	cd ../host && python3 -m unittest -v

model-test:
	cd ../model && python3 -m unittest -v

synth-stage1:
	yosys synth_stage1.ys

synth-nano:
	yosys synth_nano.ys

synth-mega:
	yosys synth_mega.ys

clean:
	rm -f /tmp/tb_cluster.vvp

