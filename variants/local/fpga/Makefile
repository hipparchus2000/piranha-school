# Local variant FPGA slice. Simulation + synthesis sizing only;
# no board in hand, no hardware claim. Gowin PnR/Fmax needs Gowin tools.
SHARED = ../../../shared
RTL = $(SHARED)/rtl/piranha_tile.v $(SHARED)/rtl/piranha_cluster.v \
      $(SHARED)/rtl/f00_cluster_ctrl_stub.v

.PHONY: sim test synth-nano synth-mega ghdl-test ghdl-synth vectors clean
sim: vectors
	iverilog -g2005 -I $(SHARED)/tb -o /tmp/tb_cluster.vvp $(RTL) $(SHARED)/tb/tb_cluster.v
	vvp /tmp/tb_cluster.vvp

test:
	cd $(SHARED) && python3 -m unittest -v

vectors:
	cd $(SHARED) && python3 golden.py --emit-vh > tb/vectors.vh

synth-nano:
	yosys synth_nano.ys

synth-mega:
	yosys synth_mega.ys

clean:
	rm -f /tmp/tb_cluster.vvp

# GHDL (VHDL port; reference RTL above is Verilog)
ghdl-test:
	GHDL=$${GHDL:-ghdl} sh $(SHARED)/run_ghdl.sh test

ghdl-synth:
	GHDL=$${GHDL:-ghdl} sh $(SHARED)/run_ghdl.sh synth
