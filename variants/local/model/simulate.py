#!/usr/bin/env python3
"""Simulated TOKEN path: prompt -> KV -> logits -> sampled TOKEN.

This replaces the board RTL's deterministic placeholder token *in
simulation only* (host/piranha_host.py still labels real board TOKEN
replies as placeholders; nothing here claims board behaviour).

Two logits sources:
* Caller-supplied ``logits_fn(context_ids) -> logits`` -- the seam
  where a real (or toy) forward pass plugs in. Logits may be full
  vocab_rows (padding rows masked by sampling) or tokenizer_len.
* Default synthetic source, clearly labelled: deterministic
  pseudo-logits hashed from the context with SplitMix64. It exists
  to exercise sampling/KV/host plumbing end-to-end; its output text
  is meaningless and must never be presented as model output.

KV: every prompt and generated token appends one position across all
layers with correct Qwen GQA shapes. K/V values are deterministic
synthetic floats derived from (token, position, layer) unless the
caller supplies ``kv_fn(token, position) -> (ks, vs)``. Shape,
capacity, eviction and lockstep rules are the real KVCache rules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from kv_cache import KVCache
from qwen25 import QWEN25_0_5B, QwenConfig, validate_prompt
from sampling import Sampler, SamplingParams, SplitMix64

FLAG_STOP = 0x01     # token is a stop/EOS token
FLAG_FINAL = 0x02    # last token of this DECODE request


@dataclass(frozen=True)
class TokenEvent:
    session: int
    token_id: int
    flags: int
    epoch: int          # decode step index within the session
    logprob: float      # final-distribution logprob (sampling.py)
    logprob_full: float
    candidates: int
    source: str         # "synthetic-logits" | "caller-logits"

    @property
    def is_stop(self) -> bool:
        return bool(self.flags & FLAG_STOP)

    @property
    def is_final(self) -> bool:
        return bool(self.flags & FLAG_FINAL)


def synthetic_logits(context, vocab_len: int, seed: int = 0
                     ) -> list[float]:
    """Deterministic pseudo-logits from the context hash. A weak
    bigram-ish bias (previous token favours a hashed successor) keeps
    greedy runs from being a single repeated id, which makes plumbing
    bugs visible. NOT a model."""
    h = seed & ((1 << 64) - 1)
    for t in context:
        h = SplitMix64(h ^ (t + 0x9E3779B97F4A7C15)).next_u64()
    rng = SplitMix64(h)
    logits = [(rng.next_float() - 0.5) * 4.0 for _ in range(vocab_len)]
    if context:
        favoured = SplitMix64(h ^ 0xA5A5A5A5).next_u64() % vocab_len
        logits[favoured] += 3.0
    return logits


def synthetic_kv(cfg: QwenConfig, token_id: int, position: int):
    """Deterministic synthetic K/V, real shapes: per layer flat
    kv_dim vectors with values in [-1, 1)."""
    ks, vs = [], []
    for layer in range(cfg.layers):
        for store, salt in ((ks, 0x4B), (vs, 0x56)):
            rng = SplitMix64((token_id + 1) * 1_000_003
                             ^ (position + 1) * 97_409
                             ^ (layer + 1) * 131 ^ salt)
            store.append([rng.next_float() * 2.0 - 1.0
                          for _ in range(cfg.kv_dim)])
    return ks, vs


class SimulatedSession:
    """One session: PROMPT (prefill) then DECODE steps, mirroring
    HOST-INTERFACE.md. ``context_capacity`` bounds prompt+decode via
    the KV cache policy."""

    def __init__(self, cfg: QwenConfig = QWEN25_0_5B, session: int = 0,
                 params: SamplingParams = SamplingParams(),
                 context_capacity: int = 4096, kv_policy: str = "reject",
                 logits_fn=None, kv_fn=None,
                 stop_token_ids=(151645,), vocab_len: int | None = None):
        if not 0 <= session <= 255:
            raise ValueError("session id must fit the wire byte")
        self.cfg = cfg
        self.session = session
        self.kv = KVCache(cfg, capacity=context_capacity,
                          policy=kv_policy)
        self.sampler = Sampler(params)
        self.logits_fn = logits_fn
        self.kv_fn = kv_fn
        # vocab_len < cfg.tokenizer_len when the host tokenizer is
        # the byte fallback or a synthetic BPE vocab: sampled ids
        # must be decodable by that tokenizer.
        self.vocab_len = cfg.tokenizer_len if vocab_len is None \
            else vocab_len
        if not 1 <= self.vocab_len <= cfg.tokenizer_len:
            raise ValueError(
                f"vocab_len {self.vocab_len} outside "
                f"[1, {cfg.tokenizer_len}]")
        self.stop_token_ids = frozenset(stop_token_ids)
        for t in self.stop_token_ids:
            if not 0 <= t < self.vocab_len:
                raise ValueError(f"stop token {t} not producible")
        self.context: list[int] = []
        self.epoch = 0
        self.source = ("caller-logits" if logits_fn is not None
                       else "synthetic-logits")

    # -- protocol-shaped operations --------------------------------------
    def set_params(self, params: SamplingParams) -> None:
        self.sampler.set_params(params)

    def prompt(self, token_ids) -> int:
        """PROMPT: validate ids (padding rows rejected), prefill KV.
        Returns prompt length. May be called once per session after
        reset; appending a second prompt continues the context."""
        ids = validate_prompt(token_ids, self.cfg,
                              max_context=self.cfg.max_positions)
        if self.kv.policy == "reject" and \
                len(self.kv) + len(ids) > self.kv.capacity:
            raise OverflowError(
                f"prompt of {len(ids)} exceeds remaining KV capacity "
                f"{self.kv.capacity - len(self.kv)}")
        for t in ids:
            self._append_token(t)
        return len(ids)

    def _append_token(self, token_id: int) -> None:
        position = self.kv.next_position
        if self.kv_fn is not None:
            ks, vs = self.kv_fn(token_id, position)
        else:
            ks, vs = synthetic_kv(self.cfg, token_id, position)
        self.kv.append_token(ks, vs, position)
        self.context.append(token_id)

    def decode_step(self, final: bool = False) -> TokenEvent:
        """One DECODE step: logits over the current context, sample,
        append the sampled token to KV/context, return the TOKEN
        event. Stop tokens are returned (and appended) with
        FLAG_STOP; the caller decides whether to continue."""
        if not self.context:
            raise ValueError("DECODE before PROMPT: empty context")
        if self.kv.policy == "reject" and len(self.kv) >= self.kv.capacity:
            raise OverflowError(
                "KV cache full; RESET_SESSION or larger context")
        if self.logits_fn is not None:
            logits = self.logits_fn(tuple(self.context))
        else:
            logits = synthetic_logits(self.context, self.vocab_len,
                                      seed=self.sampler.params.seed)
        logits = list(logits)
        result = self.sampler.sample(
            logits, valid_len=min(self.vocab_len, len(logits)))
        flags = 0
        if result.token_id in self.stop_token_ids:
            flags |= FLAG_STOP
        if final:
            flags |= FLAG_FINAL
        event = TokenEvent(
            session=self.session, token_id=result.token_id, flags=flags,
            epoch=self.epoch, logprob=result.logprob,
            logprob_full=result.logprob_full,
            candidates=result.candidates, source=self.source)
        self.epoch += 1
        self._append_token(result.token_id)
        return event

    def decode(self, max_tokens: int) -> list[TokenEvent]:
        """DECODE up to max_tokens, stopping after a stop token.
        The last returned event carries FLAG_FINAL."""
        if isinstance(max_tokens, bool) \
                or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive int")
        events = []
        for i in range(max_tokens):
            ev = self.decode_step(final=(i == max_tokens - 1))
            events.append(ev)
            if ev.is_stop:
                if not ev.is_final:
                    events[-1] = TokenEvent(
                        **{**ev.__dict__, "flags": ev.flags | FLAG_FINAL})
                break
        return events

    def reset(self) -> None:
        """RESET_SESSION: scrub KV, clear context, reseed sampler."""
        self.kv.reset()
        self.context = []
        self.epoch = 0
        self.sampler.reseed()


def check_event(event: TokenEvent, cfg: QwenConfig = QWEN25_0_5B) -> bool:
    return (0 <= event.token_id < cfg.tokenizer_len
            and math.isfinite(event.logprob)
            and event.logprob <= 0.0)
