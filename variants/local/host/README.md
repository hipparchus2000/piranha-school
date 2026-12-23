# Host client (pre-board)

`piranha_host.py` — stdlib-only client for the board UART protocol
(`../fpga/rtl/board/host_proto.v` + `board_ctrl.v`). Frame codec,
payload builders/parsers and token-id bounds are unit-tested
(`python3 -m unittest -v`); serial transport needs the board.

Board day, after Stage-1 bitstream is in SRAM:

```sh
python3 piranha_host.py --device /dev/ttyUSB0 hello
# expect ntiles=8 (or fallback), lanes=16, max_payload=512, ddr_mib=256
python3 piranha_host.py --device /dev/ttyUSB0 status
python3 piranha_host.py --device /dev/ttyUSB0 prompt 151643
python3 piranha_host.py --device /dev/ttyUSB0 run 1
# TOKEN is a deterministic placeholder in current RTL, not model output.
```

Stage 1 has DDR/SD tied off: `load`/`sd-load`/`sd-init` return
ERROR timeout/sd_error honestly. Token ids >= 151665 are rejected
host-side (Qwen2.5 padding rows; see `../model/README.md`).
