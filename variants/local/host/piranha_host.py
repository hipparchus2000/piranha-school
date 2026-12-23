#!/usr/bin/env python3
"""Host client for the piranha Tang Mega board protocol.

Frame: [0xA5][version=1][op][len16 LE][payload][crc32 LE],
CRC-32/IEEE over version..payload (matches rtl/board/host_proto.v).
Stdlib only. Serial access uses termios on POSIX; frame codec and
payload builders/parsers are pure and unit-tested without hardware.

Ops: 01 HELLO 02 STATUS 03 LOAD_MODEL 04 DESC 05 RUN 06 SET_PARAMS
07 PROMPT 08 DECODE 09 RESET_SESSION 0A SD_LOAD 0B SD_INIT
0C LAYER 0D VEC_LOAD 0E VEC_READ.
Replies are op|0x80, or 0xFF ERROR [orig_op, code].

TOKEN replies are a deterministic placeholder in current RTL, not
model output; this client labels them as such.
"""
from __future__ import annotations

import argparse
import binascii
import os
import struct
import sys
import time

SYNC = 0xA5
VERSION = 1
MAX_PAYLOAD = 512

OPS = {
    "hello": 0x01, "status": 0x02, "load": 0x03, "desc": 0x04,
    "run": 0x05, "set-params": 0x06, "prompt": 0x07, "decode": 0x08,
    "reset-session": 0x09, "sd-load": 0x0A, "sd-init": 0x0B,
    "layer": 0x0C, "vec-load": 0x0D, "vec-read": 0x0E,
}
ERRORS = {
    1: "bad_crc", 2: "bad_version", 3: "len_too_big", 4: "unknown_op",
    5: "bad_len", 6: "queue_full", 7: "addr_range", 8: "timeout",
    9: "bad_desc_op", 10: "sd_error", 11: "ddr_error", 13: "busy",
}
# Qwen2.5 tokenizer bound (see ../model/qwen25.py): producible ids are
# < 151665 even though embedding rows are 151936.
MAX_TOKEN_ID = 151665


def encode_frame(op: int, payload: bytes = b"") -> bytes:
    if not 0 <= op <= 255:
        raise ValueError(f"op out of range: {op}")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload {len(payload)} > MAX_PAYLOAD {MAX_PAYLOAD}")
    body = struct.pack("<BBH", VERSION, op, len(payload)) + payload
    crc = binascii.crc32(body) & 0xFFFFFFFF
    return bytes([SYNC]) + body + struct.pack("<I", crc)


def decode_frame(data: bytes) -> tuple[int, bytes]:
    """Decode one complete frame; raise ValueError on any defect."""
    if len(data) < 9:
        raise ValueError(f"frame too short: {len(data)} bytes")
    if data[0] != SYNC:
        raise ValueError(f"bad sync byte {data[0]:#04x}")
    version, op, length = struct.unpack_from("<BBH", data, 1)
    if version != VERSION:
        raise ValueError(f"bad version {version}")
    if length > MAX_PAYLOAD:
        raise ValueError(f"len_too_big {length}")
    if len(data) != 9 + length:
        raise ValueError(f"frame length {len(data)} != 9+{length}")
    payload = data[5:5 + length]
    (crc,) = struct.unpack_from("<I", data, 5 + length)
    if crc != binascii.crc32(data[1:5 + length]) & 0xFFFFFFFF:
        raise ValueError("bad_crc")
    return op, payload


class FrameReader:
    """Incremental parser: feed bytes, get (op, payload) or None.

    Resynchronises on 0xA5; a CRC failure raises ValueError so the
    caller can retransmit (board side does the same)."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def feed(self, chunk: bytes) -> list[tuple[int, bytes]]:
        self.buf += chunk
        out: list[tuple[int, bytes]] = []
        while True:
            while self.buf and self.buf[0] != SYNC:
                del self.buf[0]
            if len(self.buf) < 5:
                return out
            length = struct.unpack_from("<H", self.buf, 3)[0]
            if length > MAX_PAYLOAD:
                del self.buf[0]
                continue
            total = 9 + length
            if len(self.buf) < total:
                return out
            frame = bytes(self.buf[:total])
            del self.buf[:total]
            out.append(decode_frame(frame))


# ---- payload builders (little-endian, mirror board_ctrl.v) ----

def p_hello() -> bytes:
    return struct.pack("<BH", VERSION, 0)


def p_load(addr: int, data: bytes) -> bytes:
    if not 0 <= addr <= 0xFFFFFFFF:
        raise ValueError("addr out of range")
    if len(data) + 4 > MAX_PAYLOAD:
        raise ValueError("load chunk too big; split into <=508-byte chunks")
    return struct.pack("<I", addr) + data


def p_desc(desc32: bytes) -> bytes:
    if len(desc32) != 32:
        raise ValueError("descriptor must be exactly 32 bytes")
    return desc32


def p_run(session: int = 0, max_tokens: int = 1, flags: int = 0) -> bytes:
    return struct.pack("<BHB", session & 0xFF, max_tokens & 0xFFFF, flags & 0xFF)


def p_set_params(ctx: int, kv_prec: int = 1, temp_x256: int = 0,
                 top_p_x256: int = 256, flags: int = 0) -> bytes:
    return struct.pack("<HBHHB", ctx & 0xFFFF, kv_prec & 0xFF,
                       temp_x256 & 0xFFFF, top_p_x256 & 0xFFFF, flags & 0xFF)


def p_prompt(session: int, token_ids: list[int]) -> bytes:
    for t in token_ids:
        if not 0 <= t < MAX_TOKEN_ID:
            raise ValueError(f"token id {t} outside 0..{MAX_TOKEN_ID - 1}")
    if 1 + 4 * len(token_ids) > MAX_PAYLOAD:
        raise ValueError("prompt chunk too big; split")
    return struct.pack("<B", session & 0xFF) + b"".join(
        struct.pack("<I", t) for t in token_ids)


def p_reset_session(session: int = 0) -> bytes:
    return struct.pack("<B", session & 0xFF)


def p_sd_load(lba: int, blocks: int, ddr_addr: int) -> bytes:
    return struct.pack("<IHI", lba & 0xFFFFFFFF, blocks & 0xFFFF,
                       ddr_addr & 0xFFFFFFFF)


def p_layer(mask: int, k_chunks: int, batch: int = 1, position: int = 0,
            expert: int = 0, w_src: int = 0, act_src: int = 0,
            kv_base: int = 0) -> bytes:
    """LAYER: one layer slice via layer sequencer + F00 controller.
    Board NTILE<=8 (mask bits above rejected by RTL); weights at
    w_src + ((proj*NTILE)+tile)*k_chunks*8, activations at act_src."""
    if mask == 0 or mask >> 32:
        raise ValueError("mask must be a nonzero 32-bit tile mask")
    if not 1 <= k_chunks <= 0xFFFF:
        raise ValueError("k_chunks out of range")
    if not 1 <= batch <= 8:
        raise ValueError("batch must be 1..8")
    # [mask32][k16][batch][pos16][expert][w32][act32][kv32] = 22B
    return struct.pack("<IHBHBIII", mask, k_chunks, batch, position,
                       expert, w_src, act_src, kv_base)


def p_vec_load(bank: int, word_off: int, elements: list[int]) -> bytes:
    """VEC_LOAD: int16 Q6.10 elements into vector scratch bank
    0=A 1=B 2=C at word_off (word = 4 elements); count multiple
    of 4, scratch is 64 words/bank."""
    if bank not in (0, 1, 2):
        raise ValueError("bank must be 0, 1 or 2")
    if not elements or len(elements) % 4:
        raise ValueError("elements must be a non-empty multiple of 4")
    if word_off < 0 or word_off + len(elements) // 4 > 64:
        raise ValueError("word range outside 64-word scratch bank")
    for e in elements:
        if not -32768 <= e <= 32767:
            raise ValueError(f"element {e} outside int16")
    return struct.pack("<BH", bank, word_off) + struct.pack(
        f"<{len(elements)}h", *elements)


def p_vec_read(bank: int, word_off: int, words: int = 1) -> bytes:
    if bank not in (0, 1, 2):
        raise ValueError("bank must be 0, 1 or 2")
    if not 1 <= words <= 3 or word_off < 0 or word_off + words > 64:
        raise ValueError("words must be 1..3 within the scratch bank")
    return struct.pack("<BHB", bank, word_off, words)


# ---- reply parsers ----

def parse_reply(op: int, payload: bytes) -> dict:
    if op == 0xFF:
        orig, code = payload[0], payload[1]
        return {"error": ERRORS.get(code, f"code{code}"), "orig_op": orig}
    if op == 0x81 and len(payload) == 16:
        ver, ntiles, lanes, defect = payload[0], payload[1], payload[2], payload[9]
        wdepth, adepth, maxpl = struct.unpack_from("<HHH", payload, 3)
        fwid, ddr_mib = struct.unpack_from("<HH", payload, 10)
        return {"version": ver, "ntiles": ntiles, "lanes": lanes,
                "wdepth": wdepth, "adepth": adepth, "max_payload": maxpl,
                "defect_mask": defect, "fw_id": fwid, "ddr_mib": ddr_mib,
                "caps": payload[14], "vec_words": payload[15]}
    if op == 0x82 and len(payload) in (24, 40):
        flags, defect = payload[0], payload[1]
        level, done, epoch, reduce_v, load_total = struct.unpack_from(
            "<HIHiI", payload, 2)
        proto_err, ddr_err, ctrl_err = struct.unpack_from("<HHH", payload, 18)
        out = {"flags": flags, "defect_mask": defect, "desc_level": level,
               "desc_done": done, "epoch": epoch, "reduce": reduce_v,
               "load_total": load_total, "proto_err": proto_err,
               "ddr_err": ddr_err, "ctrl_err": ctrl_err}
        if len(payload) == 40:
            steps, issued, completed, vec_ops = struct.unpack_from(
                "<HHHH", payload, 28)
            out.update({
                "layer_busy": bool(payload[24] & 1),
                "vec_busy": bool(payload[24] & 2),
                "layer_err": bool(payload[24] & 4),
                "vec_err": bool(payload[24] & 8),
                "ctrl_err_code": payload[25],
                "layer_stage": payload[26],
                "vec_last_op": payload[27],
                "layer_steps": steps, "ctrl_issued": issued,
                "ctrl_completed": completed, "vec_ops": vec_ops,
                "vec_checksum": struct.unpack_from("<I", payload, 36)[0]})
        return out
    if op == 0x8C and len(payload) == 16:
        steps, vec_ops = struct.unpack_from("<HH", payload, 2)
        reduce_v, epoch, vec_cksum = struct.unpack_from("<iHI", payload, 6)
        return {"layer_status": payload[0], "ctrl_err_code": payload[1],
                "layer_steps": steps, "vec_ops": vec_ops,
                "reduce": reduce_v, "epoch": epoch,
                "vec_checksum": vec_cksum}
    if op == 0x8D and len(payload) == 5:
        return {"bank": payload[0],
                "word_off": struct.unpack_from("<H", payload, 1)[0],
                "words": struct.unpack_from("<H", payload, 3)[0]}
    if op == 0x8E and len(payload) >= 11 and (len(payload) - 3) % 8 == 0:
        n = (len(payload) - 3) // 2
        return {"bank": payload[0],
                "word_off": struct.unpack_from("<H", payload, 1)[0],
                "elements": list(struct.unpack_from(f"<{n}h", payload, 3))}
    if op in (0x85, 0x88) and len(payload) == 12:
        session, token, flags, epoch, reduce_v = struct.unpack("<BIBHi", payload)
        return {"session": session, "token_placeholder": token,
                "flags": flags, "epoch": epoch, "reduce": reduce_v,
                "note": "placeholder token, not model output"}
    return {"op": op, "payload_hex": payload.hex()}


class SerialLink:
    """Minimal POSIX serial link (115200 8N1 default)."""

    def __init__(self, device: str, baud: int = 115200, timeout: float = 5.0):
        import termios
        self.fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self.fd)
        speed = getattr(termios, f"B{baud}")
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[4] = speed
        attrs[5] = speed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        self.timeout = timeout
        self.reader = FrameReader()

    def close(self) -> None:
        os.close(self.fd)

    def transact(self, op: int, payload: bytes = b"") -> dict:
        os.write(self.fd, encode_frame(op, payload))
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                chunk = b""
            if chunk:
                for rop, rpayload in self.reader.feed(chunk):
                    return parse_reply(rop, rpayload)
            else:
                time.sleep(0.01)
        raise TimeoutError(f"no reply to op {op:#04x} within {self.timeout}s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", required=True, help="serial device, e.g. /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("command", choices=sorted(OPS))
    ap.add_argument("args", nargs="*", help="command arguments (see README)")
    a = ap.parse_args(argv)
    payload = b""
    if a.command == "hello":
        payload = p_hello()
    elif a.command == "prompt":
        payload = p_prompt(0, [int(x, 0) for x in a.args])
    elif a.command in ("run", "decode"):
        payload = p_run(0, int(a.args[0], 0) if a.args else 1)
    elif a.command == "layer":
        # layer MASK K_CHUNKS [BATCH] [POSITION] [W_SRC] [ACT_SRC] [KV]
        v = [int(x, 0) for x in a.args]
        payload = p_layer(v[0], v[1], *(v[2:3] or [1]),
                          position=v[3] if len(v) > 3 else 0,
                          w_src=v[4] if len(v) > 4 else 0,
                          act_src=v[5] if len(v) > 5 else 0,
                          kv_base=v[6] if len(v) > 6 else 0)
    elif a.command == "sd-load":
        payload = p_sd_load(int(a.args[0], 0), int(a.args[1], 0), int(a.args[2], 0))
    link = SerialLink(a.device, a.baud, a.timeout)
    try:
        print(link.transact(OPS[a.command], payload))
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
