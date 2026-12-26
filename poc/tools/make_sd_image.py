#!/usr/bin/env python3
"""Build a raw SD image for the CPU/OS-free Piranha PoC board.

Layout (512-byte sectors, no filesystem):
  sector 0            header "PIR1" + region pointers (see boot_dma.v)
  weights_sector..    FP4 weights blob (dummy pattern in PoC)
  font_sector..+3     128 glyphs x 16 rows x 1 byte (8x16)
  tokentab_sector     256-byte detokenise table (token byte -> display)
Usage: make_sd_image.py [out.img] [weights_sectors]
Also writes out.hex (one byte per line) for the Verilog testbench.
"""
import struct, sys

SECTOR = 512

def glyph(ch):
    """Placeholder 8x16 glyph: border + character-code bits.
    Replace with a real font by dropping 2048 bytes into the image;
    the board neither knows nor cares."""
    rows = [0xFF]
    for r in range(14):
        bit = (ch >> (r % 7)) & 1
        rows.append(0x81 | (0x3C if bit else 0x00) | ((ch & 0x0F) << 2 if r % 3 == 0 else 0))
    rows.append(0xFF)
    return bytes(rows)

def build(weights_sectors=8, model_id=1, eos=0):
    weights_sector = 1
    font_sector = weights_sector + weights_sectors
    tok_sector = font_sector + 4
    img = bytearray((tok_sector + 1) * SECTOR)
    header = struct.pack("<4sIII I BBH", b"PIR1", weights_sector,
                         weights_sectors, font_sector, tok_sector,
                         model_id, eos, 512)
    img[0:len(header)] = header
    for i in range(weights_sectors * SECTOR):          # dummy FP4 pattern
        img[weights_sector * SECTOR + i] = (i * 37 + 11) & 0xFF
    for ch in range(128):
        img[font_sector * SECTOR + ch * 16: font_sector * SECTOR + ch * 16 + 16] = glyph(ch)
    for t in range(256):                               # identity printable
        img[tok_sector * SECTOR + t] = t if 32 <= t < 127 else 0x20
    return bytes(img)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "poc_sd.img"
    wsec = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    img = build(wsec)
    open(out, "wb").write(img)
    open(out + ".hex", "w").write("\n".join(f"{b:02x}" for b in img) + "\n")
    print(f"{out}: {len(img)} bytes, {len(img)//SECTOR} sectors, weights {wsec} sectors")
