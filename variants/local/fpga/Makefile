# Local variant FPGA slice. Verilog only: Icarus simulation, Yosys
# synthesis. No board in hand, no hardware claim. Gowin PnR/Fmax
# needs Gowin tools.
SHARED = ../../../shared
RTL = $(SHARED)/rtl/piranha_tile.v $(SHARED)/rtl/piranha_cluster.v \
      $(SHARED)/rtl/f00_cluster_ctrl_stub.v

.PHONY: sim test board-test board-check host-test model-test synth-nano synth-mega synth-stage1 vectors clean
sim: vectors
	iverilog -g2005 -I $(SHARED)/tb -o /tmp/tb_cluster.vvp $(RTL) $(SHARED)/tb/tb_cluster.v
	vvp /tmp/tb_cluster.vvp

test:
	cd $(SHARED) && python3 -m unittest -v

vectors:
	cd $(SHARED) && python3 golden.py --emit-vh > tb/vectors.vh

board-test:
	sh tb/run_board_tests.sh
	iverilog -g2005 -o /tmp/tb_piranha_board_top.vvp \
		board/rtl/piranha_board_top.v board/tb/tb_piranha_board_top.v
	vvp /tmp/tb_piranha_board_top.vvp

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

