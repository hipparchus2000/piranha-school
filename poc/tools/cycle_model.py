#!/usr/bin/env python3
"""Cycle-level Python mirror of the PoC FSMs (no iverilog/verilator on
this VM). Mirrors: SD boot script + header parse, PS/2 frame decode,
line editor, byte-level prompt, stub inference + argmax sampler,
detokenise via SD table, framebuffer writes, VGA timing counts.
The Verilog testbench tb/tb_poc.v checks the same expectations when a
simulator is available; keep the two in step."""
import struct, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from make_sd_image import build, SECTOR

SCAN = {"h": 0x33, "i": 0x43, "enter": 0x5A, "backspace": 0x66}
DECODE = {v: k for k, v in SCAN.items() if len(k) == 1}

def ps2_frame(code):
    bits = [0] + [(code >> i) & 1 for i in range(8)]
    bits.append(1 - (bin(code).count("1") % 2))       # odd parity
    bits.append(1)
    return bits

def ps2_decode(frames):
    out = []
    for f in frames:
        assert f[0] == 0 and f[10] == 1
        code = sum(f[1 + i] << i for i in range(8))
        assert (bin(code).count("1") + f[9]) % 2 == 1, "parity"
        if code == 0x5A: out.append("\n")
        elif code == 0x66: out.append("\b")
        elif code in DECODE: out.append(DECODE[code])
    return "".join(out)

def boot(img):
    assert img[0:4] == b"PIR1"
    w_sec, w_n, f_sec, t_sec = struct.unpack("<IIII", img[4:20])
    model_id, eos = img[20], img[21]
    weights = img[w_sec*SECTOR:(w_sec+w_n)*SECTOR]
    font = img[f_sec*SECTOR:(f_sec+4)*SECTOR]
    tok = img[t_sec*SECTOR:t_sec*SECTOR+256]
    checksum = sum(b + (i & 0xFF) for i, b in enumerate(weights)) & 0xFFFFFFFF
    return dict(weights=weights, font=font, tok=tok, eos=eos,
                model_id=model_id, checksum=checksum)

def sampler_argmax(candidates):        # (token, logit) stream -> token
    return max(candidates, key=lambda c: c[1])[0]

def infer_stub(prompt, eos, layers=4):
    want = b"PIRANHA: " + prompt.upper() + b"." + bytes([eos])
    tokens, descriptors = [], 0
    for w in want:
        descriptors += layers
        tokens.append(sampler_argmax([(w + 1 & 0xFF, 10), (w, 100)]))
    return tokens, descriptors

class Terminal:
    def __init__(self): self.fb = [[" "]*80 for _ in range(30)]; self.col = self.row = 0
    def put(self, ch):
        if ch == "\n": self.col, self.row = 0, min(29, self.row + 1); return
        self.fb[self.row][self.col] = ch; self.col += 1
    def text(self, row): return "".join(self.fb[row]).rstrip()

def vga_counts():
    h_total, v_total = 800, 525
    hsync_low = sum(1 for x in range(h_total) if 656 <= x < 752)
    vsync_low_lines = sum(1 for y in range(v_total) if 490 <= y < 492)
    return dict(frame_pixels=h_total*v_total, hsync_low=hsync_low,
                vsync_low_lines=vsync_low_lines, active=640*480)

def run():
    img = build(weights_sectors=8)
    b = boot(img)
    assert len(b["weights"]) == 4096 and len(b["font"]) == 2048
    assert b["eos"] == 0 and b["tok"][ord("A")] == ord("A")
    typed = ps2_decode([ps2_frame(SCAN[c]) for c in "hi"] +
                       [ps2_frame(SCAN["enter"])])
    assert typed == "hi\n", typed
    term = Terminal()
    for ch in "PIRANHA POC - NO CPU, NO OS": term.put(ch)
    term.put("\n"); term.put(">"); term.put(" ")
    line = ""
    for ch in typed:
        if ch == "\n": break
        line += ch; term.put(ch)
    term.put("\n")
    tokens, descs = infer_stub(line.encode(), b["eos"])
    for t in tokens:
        if t == b["eos"]: break
        term.put(chr(b["tok"][t]))
    assert term.text(0) == "PIRANHA POC - NO CPU, NO OS", term.text(0)
    assert term.text(1) == "> hi", term.text(1)
    assert term.text(2) == "PIRANHA: HI.", term.text(2)
    assert descs == 4 * len(tokens) == 52, descs
    v = vga_counts()
    assert v == dict(frame_pixels=420000, hsync_low=96,
                     vsync_low_lines=2, active=307200), v
    print("boot: weights 4096 B, font 2048 B, tok table 256 B, "
          f"ddr checksum {b['checksum']:#010x}")
    print(f"ps2 typed {typed!r}; framebuffer rows:")
    for r in range(3): print(f"  {term.text(r)!r}")
    print(f"descriptors {descs}, tokens {len(tokens)} incl EOS")
    print(f"vga {v}")
    print("CYCLE MODEL PASS")

if __name__ == "__main__":
    run()
