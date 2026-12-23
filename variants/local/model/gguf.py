#!/usr/bin/env python3
"""Minimal stdlib GGUF reader: metadata + tensor directory + dequant.

Just enough to use a locally-present Qwen2.5 GGUF (e.g. the
q4_k_m files already on this machine) as *reference data* for the
tokenizer simulation and the FP4 quality comparison, without vendoring
any weights or vocab into this repo (licence undecided) and without a
third-party gguf package. Nothing here writes GGUF.

Supported tensor types (the ones present in the local
qwen2.5-0.5b-instruct-q4_k_m.gguf, verified by the tests that run
when the file is available): F32, F16, Q5_0, Q8_0, Q4_K, Q6_K.
Dequantisation follows the ggml block layouts:

* Q8_0: 32 weights/block, fp16 scale d, 32 int8.  w = d * q.
* Q5_0: 32 weights/block, fp16 d, uint32 high bits, 16 bytes low
  nibbles.  w = d * (q - 16), q in [0, 31].
* Q4_K: 256 weights/block, fp16 d, fp16 dmin, 12 bytes packed
  6-bit sub-block scales/mins (8 sub-blocks of 32), 128 bytes
  nibbles.  w = d*scale_j*q - dmin*min_j.
* Q6_K: 256 weights/block, 128 bytes low nibbles, 64 bytes high
  2-bit parts, 16 int8 sub-block scales, fp16 d.
  w = d * scale_j * (q - 32), q in [0, 63].

Reference-data honesty: a q4_k_m file's dequantised weights are NOT
the original FP16 checkpoint -- they already carry Q4_K_M-mix
quantisation error. Anything measured against them is labelled
"vs Q4_K_M-dequantised reference" by callers.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

# ggml tensor type ids
GGML_F32, GGML_F16 = 0, 1
GGML_Q5_0, GGML_Q8_0 = 6, 8
GGML_Q4_K, GGML_Q6_K = 12, 14
TYPE_NAMES = {0: "F32", 1: "F16", 6: "Q5_0", 8: "Q8_0",
              12: "Q4_K", 14: "Q6_K"}
# (weights per block, bytes per block)
_BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_Q5_0: (32, 22),
          GGML_Q8_0: (32, 34), GGML_Q4_K: (256, 144),
          GGML_Q6_K: (256, 210)}

_KV_SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
              4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
              10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple          # ggml order: dims[0] is the contiguous (in) dim
    type_id: int
    offset: int          # relative to data start

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, f"type{self.type_id}")

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        if self.type_id not in _BLOCK:
            raise ValueError(f"unsupported ggml type {self.type_id} "
                             f"for tensor {self.name}")
        per_w, per_b = _BLOCK[self.type_id]
        if self.n_elements % per_w:
            raise ValueError(f"tensor {self.name}: {self.n_elements} "
                             f"elements not a multiple of block {per_w}")
        return self.n_elements // per_w * per_b

    @property
    def rows_cols(self) -> tuple[int, int]:
        """(rows=out, cols=in) for a 2-D matrix, repo convention."""
        if len(self.dims) != 2:
            raise ValueError(f"tensor {self.name} is {len(self.dims)}-D")
        return self.dims[1], self.dims[0]


class GGUFFile:
    """Parsed header/metadata/tensor directory; tensor bytes are read
    on demand so a 469 MB file costs only its ~6 MB metadata."""

    def __init__(self, path):
        self.path = str(path)
        self._f = open(path, "rb")
        try:
            self._parse()
        except Exception:
            self._f.close()
            raise

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- parsing ------------------------------------------------------
    def _read(self, n):
        data = self._f.read(n)
        if len(data) != n:
            raise ValueError(f"truncated GGUF at {self._f.tell()}")
        return data

    def _str(self):
        (n,) = struct.unpack("<Q", self._read(8))
        return self._read(n).decode("utf-8")

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self._read(12))
            if et == 8:
                return [self._str() for _ in range(n)]
            if et not in _KV_SCALAR:
                raise ValueError(f"unsupported GGUF array elem type {et}")
            fmt, sz = _KV_SCALAR[et]
            return list(struct.unpack(f"<{n}{fmt}", self._read(n * sz)))
        if t not in _KV_SCALAR:
            raise ValueError(f"unsupported GGUF kv type {t}")
        fmt, sz = _KV_SCALAR[t]
        return struct.unpack("<" + fmt, self._read(sz))[0]

    def _parse(self):
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file (magic {magic!r})")
        self.version, n_tensors, n_kv = struct.unpack(
            "<IQQ", self._read(20))
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        self.metadata = {}
        for _ in range(n_kv):
            key = self._str()
            (t,) = struct.unpack("<I", self._read(4))
            self.metadata[key] = self._value(t)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            (nd,) = struct.unpack("<I", self._read(4))
            dims = struct.unpack(f"<{nd}Q", self._read(8 * nd))
            type_id, offset = struct.unpack("<IQ", self._read(12))
            self.tensors[name] = TensorInfo(name, tuple(dims),
                                            type_id, offset)
        alignment = self.metadata.get("general.alignment", 32)
        pos = self._f.tell()
        self.data_start = -(-pos // alignment) * alignment

    # -- tensor access --------------------------------------------------
    def tensor_bytes(self, name: str) -> bytes:
        info = self.tensors[name]
        self._f.seek(self.data_start + info.offset)
        return self._read(info.n_bytes)

    def dequantize(self, name: str) -> list[float]:
        """All elements, row-major in repo convention: for a matrix,
        element [row * cols + col] with cols = dims[0] (ggml stores
        the input dimension contiguously, which is exactly row-major
        rows=out)."""
        info = self.tensors[name]
        return dequantize_block(info.type_id, self.tensor_bytes(name),
                                info.n_elements)

    def dequantize_rows(self, name: str, rows) -> list[list[float]]:
        """Selected matrix rows without reading the whole tensor --
        the FP4 comparison samples rows from 100+ MB tensors."""
        info = self.tensors[name]
        n_rows, cols = info.rows_cols
        per_w, per_b = _BLOCK[info.type_id]
        if cols % per_w:
            raise ValueError(f"{name}: cols {cols} not block-aligned")
        row_bytes = cols // per_w * per_b
        out = []
        for r in rows:
            if not 0 <= r < n_rows:
                raise ValueError(f"row {r} outside [0, {n_rows})")
            self._f.seek(self.data_start + info.offset + r * row_bytes)
            out.append(dequantize_block(info.type_id,
                                        self._read(row_bytes), cols))
        return out


def _f16(b: bytes) -> float:
    return struct.unpack("<e", b)[0]


def dequantize_block(type_id: int, data: bytes, n: int) -> list[float]:
    if type_id == GGML_F32:
        return list(struct.unpack(f"<{n}f", data[:4 * n]))
    if type_id == GGML_F16:
        return list(struct.unpack(f"<{n}e", data[:2 * n]))
    if type_id not in _BLOCK:
        raise ValueError(f"unsupported ggml type {type_id}")
    per_w, per_b = _BLOCK[type_id]
    if n % per_w or len(data) < n // per_w * per_b:
        raise ValueError("block data length mismatch")
    out: list[float] = []
    for off in range(0, n // per_w * per_b, per_b):
        blk = data[off:off + per_b]
        if type_id == GGML_Q8_0:
            d = _f16(blk[0:2])
            out.extend(d * q for q in struct.unpack("<32b", blk[2:34]))
        elif type_id == GGML_Q5_0:
            d = _f16(blk[0:2])
            (qh,) = struct.unpack("<I", blk[2:6])
            qs = blk[6:22]
            vals = [0] * 32
            for j in range(16):
                lo = qs[j] & 0x0F
                hi = qs[j] >> 4
                vals[j] = lo | (((qh >> j) & 1) << 4)
                vals[j + 16] = hi | (((qh >> (j + 16)) & 1) << 4)
            out.extend(d * (q - 16) for q in vals)
        elif type_id == GGML_Q4_K:
            out.extend(_dequant_q4_k(blk))
        elif type_id == GGML_Q6_K:
            out.extend(_dequant_q6_k(blk))
    return out


def _scale_min_k4(j: int, scales: bytes) -> tuple[int, int]:
    """ggml get_scale_min_k4: 6-bit scale/min for sub-block j in 0..7."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


def _dequant_q4_k(blk: bytes) -> list[float]:
    d, dmin = _f16(blk[0:2]), _f16(blk[2:4])
    scales, qs = blk[4:16], blk[16:144]
    out = [0.0] * 256
    for chunk in range(4):            # 4 groups of 64: low/high nibbles
        for half in range(2):
            j = chunk * 2 + half      # sub-block of 32
            sc, mn = _scale_min_k4(j, scales)
            for i in range(32):
                byte = qs[chunk * 32 + i]
                q = (byte & 0x0F) if half == 0 else (byte >> 4)
                out[j * 32 + i] = d * sc * q - dmin * mn
    return out


def _dequant_q6_k(blk: bytes) -> list[float]:
    ql, qh, scales = blk[0:128], blk[128:192], blk[192:208]
    d = _f16(blk[208:210])
    out = [0.0] * 256
    for half in range(2):             # two 128-weight halves
        for i in range(32):
            for part in range(4):
                # ggml layout: within a half, ql bytes pair up and
                # qh carries 2 bits for each of the 4 outputs.
                if part == 0:
                    q = (ql[half * 64 + i] & 0x0F) | \
                        (((qh[half * 32 + i] >> 0) & 3) << 4)
                    idx = half * 128 + i
                elif part == 1:
                    q = (ql[half * 64 + i + 32] & 0x0F) | \
                        (((qh[half * 32 + i] >> 2) & 3) << 4)
                    idx = half * 128 + i + 32
                elif part == 2:
                    q = (ql[half * 64 + i] >> 4) | \
                        (((qh[half * 32 + i] >> 4) & 3) << 4)
                    idx = half * 128 + i + 64
                else:
                    q = (ql[half * 64 + i + 32] >> 4) | \
                        (((qh[half * 32 + i] >> 6) & 3) << 4)
                    idx = half * 128 + i + 96
                sc = struct.unpack("<b", scales[idx // 16:idx // 16 + 1])[0]
                out[idx] = d * sc * (q - 32)
    return out
