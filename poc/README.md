> **Canonical home: [BareMetalMind](https://github.com/hipparchus2000/BareMetalMind)** — this PoC now lives there under that name; this copy is kept as a pointer.

# PoC: LLM inference board with no CPU and no OS

Jeff, 26 Dec 2026. Proof of concept, **simulation only — nothing
programmed, no board**. Every function is a fixed FSM; there is no
conventional CPU, no OS, no interrupts, no scheduler. The program is
the wiring.

## What it does

Power on → boot FSM loads weights, font and token table from raw SD
sectors → banner + prompt on a character terminal → type on a PS/2
keyboard → byte-level prompt (no BPE tokenizer anywhere) goes to the
inference interface → sampled byte tokens are detokenised through the
SD-loaded table and written to the framebuffer → prompt again.

```
SD card (SPI) ──boot_dma──► DDR (weights)   font RAM   token table
PS/2 keyboard ──decode──► line editor ──bytes──► inference interface
framebuffer 80x30 + font ──scanout──► VGA 640x480 (HDMI: + TMDS)
inference ──logits──► sampler (argmax/LFSR) ──token──► detok ──► fb
```

## Files

| File | What |
|---|---|
| `rtl/sd_spi.v` | SD SPI-mode init (CMD0/8/55/41/58) + CMD17 sector reads |
| `rtl/boot_dma.v` | fixed boot script: header parse, region copies |
| `rtl/terminal.v` | 80x30 framebuffer, font RAM, VGA timing, scroll, cursor |
| `rtl/ps2_keyboard.v` | PS/2 receiver, parity, set-2 decode, shift |
| `rtl/infer_stub.v` | stub tiles + descriptor stream + sampler |
| `rtl/poc_top.v` | chat FSM wiring it together |
| `tb/tb_poc.v` | SD + PS/2 models, framebuffer + VGA checks |
| `tools/make_sd_image.py` | build raw SD image (+ hex for TB) |
| `tools/cycle_model.py` | Python mirror of the FSMs, end-to-end asserts |
| `tools/run_tests.py` | image + cycle model + syntax; runs TB if iverilog exists |

## SD layout (raw sectors, no filesystem — Jeff: "any way it seems fit")

512-byte sectors. Sector 0 header: `"PIR1"`, then little-endian
weights_sector, weights_sectors, font_sector, tokentab_sector,
model_id, eos_token, context_len. Font = 128 glyphs × 16 rows.
Token table = 256 bytes, token byte → display byte. Weights blob is
opaque to the board: FP4 layout is the tiles' business. Updating the
model = rewriting sectors; there is nothing to mount, parse or patch.

## What is stubbed / honest limits

- **Inference is a stub.** `infer_stub` answers `PIRANHA: <PROMPT>.`
  deterministically, emitting one descriptor per layer per token and a
  2-candidate logit stream so the sampler's argmax is genuinely
  exercised. Real Piranha tiles replace the logit source; the board
  interface (prompt bytes in, descriptors out, logits in, token out)
  does not change.
- **DDR is a checksum sink** in the PoC; board build binds the Tang
  Mega DDR3 controller. Framebuffer/font clock crossing relies on
  dual-port BRAM in a board build.
- **VGA, not HDMI**, for the PoC: same pixel stream into a TMDS
  encoder (8b/10b + serialiser, ~200 LUT estimate) gives HDMI.
- **Font in the image is a placeholder** (border + code bits);
  drop in a real 8x16 font, no RTL change.
- **Sampler** is argmax + LFSR runner-up swap (toy temperature).
  Real top-k/softmax = sorter + exp LUT.
- **Byte-level tokens** mean a byte-level model or a host-side
  conversion; no BPE merge loop exists on the board, by design.
- PS/2, not USB: USB HID enumeration is a protocol stack and is where
  "no CPU" would start to cheat. PS/2 is two wires and a shift register.

## LUT estimate (estimate, not synthesis)

Terminal+font ~600, PS/2 ~250, SD+boot ~500, chat FSM ~400,
sampler ~200, stub excluded: **~2k LUT** beside the tiles — noise
next to NTILE=16 on a Tang Mega 138K. Unmeasured until a Gowin run.

## Test evidence (26 Dec 2026)

No iverilog/verilator on the build VM, so evidence is the Python
cycle model mirroring the FSMs plus Verilog syntax/balance checks;
`tb_poc.v` is written to the same expectations and runs via
`tools/run_tests.py` wherever iverilog exists. **The Verilog TB has
not been run yet — say so plainly.**

```
poc_sd.img: 7168 bytes, 14 sectors, weights 8 sectors
boot: weights 4096 B, font 2048 B, tok table 256 B
ps2 typed 'hi\n'; framebuffer rows:
  'PIRANHA POC - NO CPU, NO OS'
  '> hi'
  'PIRANHA: HI.'
descriptors 52, tokens 13 incl EOS
vga frame 420000 pix, hsync low 96, vsync low 2 lines
ALL POC CHECKS PASS
```
