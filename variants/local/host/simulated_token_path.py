#!/usr/bin/env python3
"""Host-side simulated TOKEN path (no board, no serial).

Wires the host protocol shapes to the model simulation
(../model/simulate.py + sampling.py + tokenizer_sim.py) so the full
SET_PARAMS -> PROMPT -> DECODE -> TOKEN flow runs end-to-end with
real sampling replacing the RTL placeholder *in simulation*. Board
replies through piranha_host.parse_reply are still labelled
placeholder there; TOKEN frames produced here carry the same 12-byte
payload layout as board_ctrl.v ([session][token32][flags][epoch16]
[reduce32]) but are parsed by parse_simulated_token(), which reports
``token`` (not ``token_placeholder``) plus the sampling logprob that
the wire payload has no room for. ``reduce`` is 0 in simulation (no
cluster reduction exists to report).

SET_PARAMS wire limits, stated plainly: temperature/top-p are x256
fixed point; there is no top-k or seed field in the current board
protocol, so those stay host-side simulation parameters until the
protocol grows fields for them.
"""
from __future__ import annotations

import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "model"))

import piranha_host as host  # noqa: E402
from sampling import SamplingParams  # noqa: E402
from simulate import SimulatedSession  # noqa: E402
from tokenizer_sim import ByteTokenizer  # noqa: E402

TOKEN_OP = 0x88          # DECODE reply op (RUN reply is 0x85)


def validated_set_params(ctx: int, kv_prec: int = 1,
                         temp_x256: int = 0, top_p_x256: int = 256,
                         flags: int = 0) -> bytes:
    """p_set_params with bounds checked instead of silently masked:
    a host bug that sends temp_x256=70000 must fail here, not wrap
    to a different temperature on the board."""
    for name, v, hi in (("ctx", ctx, 0xFFFF), ("kv_prec", kv_prec, 0xFF),
                        ("temp_x256", temp_x256, 0xFFFF),
                        ("top_p_x256", top_p_x256, 0xFFFF),
                        ("flags", flags, 0xFF)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"{name} must be an int")
        if not 0 <= v <= hi:
            raise ValueError(f"{name}={v} outside [0, {hi}]")
    if ctx == 0:
        raise ValueError("ctx=0 is not a usable context")
    # Reuse the sampling-side validation (top_p_x256=0 rejected).
    SamplingParams.from_set_params_wire(temp_x256, top_p_x256)
    return host.p_set_params(ctx, kv_prec, temp_x256, top_p_x256, flags)


def token_payload(event) -> bytes:
    """12-byte TOKEN payload, board_ctrl.v layout."""
    return struct.pack("<BIBHi", event.session, event.token_id,
                       event.flags, event.epoch & 0xFFFF, 0)


def token_frame(event) -> bytes:
    return host.encode_frame(TOKEN_OP, token_payload(event))


def parse_simulated_token(payload: bytes, event=None) -> dict:
    if len(payload) != 12:
        raise ValueError(f"TOKEN payload {len(payload)} bytes, want 12")
    session, token, flags, epoch, reduce_v = struct.unpack(
        "<BIBHi", payload)
    if token >= host.MAX_TOKEN_ID:
        raise ValueError(
            f"simulated TOKEN id {token} >= {host.MAX_TOKEN_ID} "
            "(padding row); sampling mask has failed")
    out = {"session": session, "token": token, "flags": flags,
           "epoch": epoch, "reduce": reduce_v,
           "note": "simulated sampled token (not board output)"}
    if event is not None:
        out["logprob"] = event.logprob
        out["logprob_full"] = event.logprob_full
        out["candidates"] = event.candidates
        out["source"] = event.source
    return out


class SimulatedHost:
    """Host session against the simulation: tokenize -> PROMPT ids ->
    DECODE -> TOKEN dicts/frames. ``tokenizer`` defaults to the byte
    fallback; pass a BPETokenizer (e.g. from a local GGUF) for real
    Qwen ids. With the byte fallback the stop token is a byte value,
    so pass stop_token_ids accordingly."""

    def __init__(self, tokenizer=None, params: SamplingParams | None = None,
                 context_capacity: int = 4096, logits_fn=None,
                 stop_token_ids=(151645,), session: int = 0):
        self.tokenizer = tokenizer if tokenizer is not None \
            else ByteTokenizer()
        self.session = SimulatedSession(
            session=session,
            params=params if params is not None else SamplingParams(),
            context_capacity=context_capacity, logits_fn=logits_fn,
            stop_token_ids=stop_token_ids,
            vocab_len=min(self.tokenizer.vocab_size, 151665))

    def set_params_wire(self, ctx: int, temp_x256: int = 0,
                        top_p_x256: int = 256, seed: int = 0,
                        top_k: int = 0) -> bytes:
        """Apply SET_PARAMS as the board would receive it; returns the
        exact payload bytes for the wire. Seed/top-k are host-side
        only (no wire field yet)."""
        payload = validated_set_params(ctx, temp_x256=temp_x256,
                                       top_p_x256=top_p_x256)
        self.session.set_params(SamplingParams.from_set_params_wire(
            temp_x256, top_p_x256, seed=seed, top_k=top_k))
        return payload

    def prompt_text(self, text: str, parse_specials: bool = False
                    ) -> list[int]:
        ids = self.tokenizer.encode(text, parse_specials=parse_specials)
        # Validate through the same bound the board path uses, in
        # wire-sized chunks, before the simulation sees them.
        for i in range(0, len(ids), 127):
            host.p_prompt(self.session.session, ids[i:i + 127])
        self.session.prompt(ids)
        return ids

    def prompt_ids(self, ids) -> list[int]:
        ids = list(ids)
        for i in range(0, len(ids), 127):
            host.p_prompt(self.session.session, ids[i:i + 127])
        self.session.prompt(ids)
        return ids

    def decode(self, max_tokens: int) -> list[dict]:
        """DECODE; returns parsed TOKEN dicts (frame round-tripped
        through the host codec so framing bugs cannot hide)."""
        out = []
        for event in self.session.decode(max_tokens):
            op, payload = host.decode_frame(token_frame(event))
            assert op == TOKEN_OP
            out.append(parse_simulated_token(payload, event))
        return out

    def decode_text(self, max_tokens: int) -> str:
        toks = self.decode(max_tokens)
        return self.tokenizer.decode([t["token"] for t in toks],
                                     skip_specials=True)

    def reset(self) -> None:
        self.session.reset()
