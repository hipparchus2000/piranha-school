# Tang Mega 138K board bring-up slice. See docs/TANG-MEGA-BOARD.md
# (repo root) for evidence, B/C selection and the board-day checklist.
#
#   make check                    offline file/XML/Tcl checks (no Gowin)
#   make sim                      Icarus testbench (if installed)
#   make gowin DEVICE_VERSION=B   gw_sh synthesis + PnR + bitstream
#   make gowin DEVICE_VERSION=B DESIGN=stage1 NTILE=8
#   make gowin-syn DEVICE_VERSION=C
#
# DEVICE_VERSION has no default: Jeff's B/C is unknown until the FPGA
# marking is read. GW_SH overrides the gw_sh path if not on PATH.

GW_SH ?= gw_sh
DEVICE_VERSION ?=
DESIGN ?= bringup
NTILE ?= 8

.PHONY: check sim gowin gowin-syn gowin-pnr clean

check:
	python3 scripts/check_board_files.py

sim:
	iverilog -g2005 -o /tmp/tb_piranha_board_top.vvp \
		rtl/piranha_board_top.v tb/tb_piranha_board_top.v
	vvp /tmp/tb_piranha_board_top.vvp

gowin:
	@test -n "$(DEVICE_VERSION)" || { \
		echo "Set DEVICE_VERSION=B or C (FPGA marking, line 3 char 5)"; \
		exit 2; }
	DEVICE_VERSION=$(DEVICE_VERSION) DESIGN=$(DESIGN) NTILE=$(NTILE) STAGE=all $(GW_SH) gowin/build.tcl

gowin-syn:
	@test -n "$(DEVICE_VERSION)" || { \
		echo "Set DEVICE_VERSION=B or C (FPGA marking, line 3 char 5)"; \
		exit 2; }
	DEVICE_VERSION=$(DEVICE_VERSION) DESIGN=$(DESIGN) NTILE=$(NTILE) STAGE=syn $(GW_SH) gowin/build.tcl

gowin-pnr:
	@test -n "$(DEVICE_VERSION)" || { \
		echo "Set DEVICE_VERSION=B or C (FPGA marking, line 3 char 5)"; \
		exit 2; }
	DEVICE_VERSION=$(DEVICE_VERSION) DESIGN=$(DESIGN) NTILE=$(NTILE) STAGE=pnr $(GW_SH) gowin/build.tcl

clean:
	rm -f /tmp/tb_piranha_board_top.vvp
	rm -rf gowin/build_b gowin/build_c
