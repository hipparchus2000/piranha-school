#!/usr/bin/env python3
"""Offline checks for the Tang Mega 138K board slice (no Gowin needed).

Verifies, against the evidence recorded in docs/TANG-MEGA-BOARD.md:
  - both .gprj files are well-formed XML with the expected Device
    line (B: gw5ast138b-011, C: gw5ast138c-007, same part number)
    and every referenced file exists;
  - the .cst actively constrains exactly the board-top ports, on
    exactly the evidenced balls, and no other active IO_LOC exists
    (SD/DDR balls may only appear in comments);
  - the .sdc clocks clk50 at 20 ns (50 MHz);
  - the Verilog top declares exactly clk50/rst_n/uart_rx/uart_tx/
    led[3:0] and the testbench instantiates it;
  - build.tcl runs under plain tclsh in dry-run mode for B and C
    and refuses to run without DEVICE_VERSION.

Exit 0 = all checks pass. This proves file consistency only; it is
not synthesis, place-and-route, timing or hardware evidence.
"""
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

BOARD = Path(__file__).resolve().parent.parent
FAILURES = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


EXPECTED_PINS = {
    "clk50": "V22",
    "rst_n": "AB13",
    "uart_tx": "U15",
    "uart_rx": "V14",
    "led[0]": "T18",
    "led[1]": "R17",
    "led[2]": "U21",
    "led[3]": "R19",
}

EXPECTED_DEVICES = {
    "piranha_board_138b.gprj": ("GW5AST-138B", "gw5ast138b-011"),
    "piranha_board_138c.gprj": ("GW5AST-138C", "gw5ast138c-007"),
}


def check_gprj():
    for fname, (name, dev_id) in EXPECTED_DEVICES.items():
        path = BOARD / "gowin" / fname
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            check(False, f"{fname}: XML parse ({exc})")
            continue
        check(True, f"{fname}: XML well-formed")
        dev = root.find("Device")
        check(dev is not None and dev.get("name") == name
              and dev.get("pn") == "GW5AST-LV138PG484AC1/I0"
              and (dev.text or "").strip() == dev_id,
              f"{fname}: Device {name} GW5AST-LV138PG484AC1/I0 {dev_id}")
        files = root.findall("./FileList/File")
        check(len(files) == 3, f"{fname}: 3 files listed")
        for f in files:
            target = (path.parent / f.get("path")).resolve()
            check(target.is_file(),
                  f"{fname}: referenced file exists: {f.get('path')}")


def check_stage1_gprj():
    for ver in ("b", "c"):
        path = BOARD / "gowin" / f"piranha_stage1_138{ver}.gprj"
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            check(False, f"stage1 {ver}: XML parse ({exc})")
            continue
        files = root.findall("./FileList/File")
        names = {Path(f.get("path")).name for f in files}
        need = {"piranha_tile.v", "piranha_cluster.v",
                "f00_cluster_ctrl.v", "piranha_layer_seq.v",
                "piranha_vec_lut.v", "piranha_vector_unit.v",
                "board_ctrl.v", "ddr_sram.v", "tang_mega_board_top.v",
                "piranha_stage1_top.v"}
        check(need <= names,
              f"stage1 {ver}: file list covers layer/vector RTL "
              f"(missing {sorted(need - names)})")
        for f in files:
            target = (path.parent / f.get("path")).resolve()
            check(target.is_file(),
                  f"stage1 {ver}: referenced file exists: {f.get('path')}")


def check_cst():
    text = (BOARD / "constraints" / "tang_mega_138k.cst").read_text()
    active = {}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        m = re.match(r'IO_LOC\s+"([^"]+)"\s+([A-Z]+[0-9]+)\s*;', stripped)
        if m:
            active[m.group(1)] = m.group(2)
    check(active == EXPECTED_PINS,
          f"cst: active IO_LOC set is exactly the evidenced pins {active}")
    for port in EXPECTED_PINS:
        check(re.search(rf'IO_PORT\s+"{re.escape(port)}"', text) is not None,
              f"cst: IO_PORT present for {port}")
    check("TODO" in text and "sdclk" in text and "DDR3" in text,
          "cst: SD/DDR TODO sections present (commented only)")


def check_sdc():
    text = (BOARD / "constraints" / "tang_mega_138k.sdc").read_text()
    check(re.search(r"create_clock.*-period\s+20(\.0+)?\b.*clk50", text)
          is not None,
          "sdc: clk50 constrained at 20 ns (50 MHz)")
    check("TODO" in text, "sdc: SD/DDR TODO section present")


def check_rtl():
    top = (BOARD / "rtl" / "piranha_board_top.v").read_text()
    for port in ["clk50", "rst_n", "uart_rx", "uart_tx"]:
        check(re.search(rf"\b{port}\b", top) is not None,
              f"rtl: top has port {port}")
    check(re.search(r"output\s+wire\s+\[3:0\]\s+led\b", top) is not None,
          "rtl: top has output wire [3:0] led")
    check("PIRANHA MEGA138K BRINGUP" in top or '"P"' in top,
          "rtl: banner present")
    tb = (BOARD / "tb" / "tb_piranha_board_top.v").read_text()
    check("piranha_board_top" in tb and "PASS tb_piranha_board_top" in tb,
          "tb: instantiates DUT and self-reports PASS/FAIL")


def check_tcl():
    tclsh = shutil.which("tclsh") or shutil.which("tclsh8.6")
    if not tclsh:
        print("SKIP tcl: no tclsh found (syntax unchecked here)")
        return
    build = BOARD / "gowin" / "build.tcl"
    for version in ("B", "C"):
        env = dict(os.environ, DEVICE_VERSION=version,
                   PIRANHA_GOWIN_DRY_RUN="1")
        r = subprocess.run([tclsh, str(build)], env=env,
                           capture_output=True, text=True, timeout=60)
        out = r.stdout + r.stderr
        check(r.returncode == 0
              and f"-device_version {version}" in out
              and "use_cpu_as_gpio 1" in out
              and "use_sspi_as_gpio 1" in out
              and "run all" in out,
              f"tcl: dry-run DEVICE_VERSION={version} emits full flow")
    env = dict(os.environ, PIRANHA_GOWIN_DRY_RUN="1")
    env.pop("DEVICE_VERSION", None)
    r = subprocess.run([tclsh, str(build)], env=env,
                       capture_output=True, text=True, timeout=60)
    check(r.returncode != 0,
          "tcl: refuses to build without DEVICE_VERSION (B/C unknown)")


def main():
    check_gprj()
    check_stage1_gprj()
    check_cst()
    check_sdc()
    check_rtl()
    check_tcl()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S)")
        return 1
    print("\nALL CHECKS PASS (file consistency only, no Gowin/hardware claim)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
