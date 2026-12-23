# Local variant host interface (design spec, not implemented)

Host = LenaOS/F64, Pi, or PC. Device = Tang FPGA (later appliance
silicon). The host owns tokenisation, sampling policy, and the
conversation; the device owns weights, KV, and per-token compute.
Prompts/tokens cross the link; weights cross once at load; nothing
leaves the local host/device pair.

## Link options (decision at board bring-up)

- Tang Mega 138K (primary local target): USB (CDC/vendor bulk) or
  Ethernet; DDR3 holds the model.
- Tang Nano 9K (optional tile smoke test only): UART
  (bring-up/debug, slow model load) or SPI.
- Appliance silicon: PCIe/USB4-class or direct SoC bus (F64 variant).

The protocol below is link-agnostic: framed messages over a byte
stream or bulk endpoints, little-endian, CRC32 per frame for the
UART/SPI case.

## Messages

| msg | direction | payload |
|---|---|---|
| HELLO | host→dev | protocol version, host caps |
| HELLO_ACK | dev→host | tiles, lanes, BRAM/DDR sizes, defect mask, firmware id |
| LOAD_MODEL | host→dev | model id, quant format, weight blob chunks → DDR |
| LOAD_ACK | dev→host | bytes received, checksum ok/fail |
| SET_PARAMS | host→dev | context len, KV precision, temperature/top-p (device sampling) or raw-logits mode |
| PROMPT | host→dev | token ids (prefill), session id |
| DECODE | host→dev | session id, max tokens, stop tokens |
| TOKEN | dev→host | token id, session id, flags (stop/final), optional logprob |
| RESET_SESSION | host→dev | session id (KV scrub) |
| STATUS | dev→host | busy, tok/s counters, temperature, fault code |

## Execution model

Host writes descriptor rings (shared format, `../../docs/DESCRIPTOR-ISA.md`)
into device SRAM/DDR via LOAD/control messages for bring-up; steady
state, the cluster controller firmware builds descriptors from
PROMPT/DECODE so the host link carries tokens, not per-layer traffic.
Prefill: prompt tokens processed as GEMM tiles. Decode: one token per
step, row-split GEMV, KV in BRAM/DDR. Sampling on device by default
(temperature/top-p in SET_PARAMS), raw logits mode for host-side
sampling/debugging (bandwidth-heavy, off by default).

## Security/privacy

No network stack on device. Model load authenticated by host-side
checksum (signing if appliance product). Session reset scrubs KV.
Defect mask and firmware id reported in HELLO_ACK for auditability.
