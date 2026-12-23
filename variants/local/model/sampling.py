#!/usr/bin/env python3
"""Reference token sampling for the local piranha simulation.

Stdlib only. This is the exact, portable specification the simulated
TOKEN path uses today and that a future device sampler (SET_PARAMS
temperature/top-p, see ../HOST-INTERFACE.md) must match bit-for-bit
given the same logits and seed:

* Order of operations: mask non-producible ids -> temperature ->
  top-k -> top-p -> renormalise -> one uniform draw.
* Ties always resolve to the lowest token id, at every stage.
* The RNG is SplitMix64 (specified below, not ``random``): the stream
  depends only on the 64-bit seed, so host, simulation and RTL can
  reproduce the same sequence. One 64-bit word is consumed per
  non-greedy draw; greedy (temperature 0) consumes none.
* Qwen2.5 padding rows: logits may be the full 151,936-row lm_head
  vector; ids >= 151,665 are masked before anything else, however
  large their logits are (see qwen25.py). For non-Qwen test vocabs,
  pass ``valid_len`` explicitly or use a short logits vector.

Logprob convention: ``SampleResult.logprob`` is log P(token) under the
final (truncated, renormalised) sampling distribution -- 0.0 for
greedy. ``logprob_full`` is log P(token) under the untruncated
temperature softmax (temperature 1 when greedy), which is the number
comparable across sampling settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from qwen25 import TOKENIZER_LEN, VOCAB_ROWS

MASK64 = (1 << 64) - 1
_SPLITMIX_INC = 0x9E3779B97F4A7C15


class SplitMix64:
    """SplitMix64 stream (Steele/Lea/Flood). State is one uint64.

    next_u64: state += 0x9E3779B97F4A7C15 (mod 2^64); z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) *
    0x94D049BB133111EB; return z ^ (z >> 31), all mod 2^64.
    next_float: top 53 bits / 2^53, in [0, 1).
    """

    def __init__(self, seed: int = 0):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an int")
        self.state = seed & MASK64
        self.draws = 0

    def next_u64(self) -> int:
        self.state = (self.state + _SPLITMIX_INC) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        self.draws += 1
        return z ^ (z >> 31)

    def next_float(self) -> float:
        """Uniform in [0, 1) with 53-bit resolution."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


@dataclass(frozen=True)
class SamplingParams:
    """Sampling policy. temperature=0 is greedy; top_k=0 disables
    top-k; top_p=1.0 disables nucleus truncation. ``seed`` seeds a
    fresh SplitMix64 when a Sampler is created (or per sample() call
    when no rng is passed)."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0

    def __post_init__(self):
        for name in ("temperature", "top_p"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v}")
        if self.temperature < 0:
            raise ValueError(f"temperature {self.temperature} < 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p {self.top_p} outside (0, 1]")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError("top_k must be an int")
        if self.top_k < 0:
            raise ValueError(f"top_k {self.top_k} < 0")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an int")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    @classmethod
    def from_set_params_wire(cls, temp_x256: int, top_p_x256: int,
                             seed: int = 0, top_k: int = 0
                             ) -> "SamplingParams":
        """Decode the board SET_PARAMS fields (host p_set_params):
        temperature and top-p as x256 fixed point. temp_x256=0 is
        greedy; top_p_x256 must be 1..256 (256 = no truncation).
        The wire format has no top-k or seed field yet -- those are
        host/simulation-side until the protocol grows them."""
        for name, v, hi in (("temp_x256", temp_x256, 0xFFFF),
                            ("top_p_x256", top_p_x256, 0xFFFF)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{name} must be an int")
            if not 0 <= v <= hi:
                raise ValueError(f"{name}={v} outside [0, {hi}]")
        if top_p_x256 == 0:
            raise ValueError("top_p_x256=0 would keep no tokens; "
                             "minimum is 1 (=1/256)")
        return cls(temperature=temp_x256 / 256.0,
                   top_p=top_p_x256 / 256.0, top_k=top_k, seed=seed)

    def to_set_params_wire(self) -> tuple[int, int]:
        """Encode as (temp_x256, top_p_x256), rounding to nearest.
        Raises if the value cannot be represented (temperature above
        65535/256, or a top_p that would round to 0)."""
        temp_x256 = round(self.temperature * 256)
        top_p_x256 = round(self.top_p * 256)
        if temp_x256 > 0xFFFF:
            raise ValueError(
                f"temperature {self.temperature} exceeds wire max "
                f"{0xFFFF / 256}")
        if top_p_x256 < 1:
            raise ValueError(
                f"top_p {self.top_p} rounds to 0 on the wire; "
                "minimum representable is 1/256")
        return temp_x256, top_p_x256


@dataclass(frozen=True)
class SampleResult:
    token_id: int
    prob: float            # under final truncated distribution
    logprob: float         # log(prob); 0.0 for greedy
    logprob_full: float    # untruncated temperature softmax
    candidates: int        # ids surviving top-k/top-p (1 for greedy)
    greedy: bool


def _valid_logits(logits, valid_len):
    vals = list(logits)
    if not vals:
        raise ValueError("logits must be non-empty")
    if valid_len is None:
        # Full Qwen lm_head vector: mask the 271 padding rows. Any
        # other length is taken as an already-truncated vocab.
        valid_len = TOKENIZER_LEN if len(vals) == VOCAB_ROWS else len(vals)
    if isinstance(valid_len, bool) or not isinstance(valid_len, int):
        raise TypeError("valid_len must be an int")
    if not 1 <= valid_len <= len(vals):
        raise ValueError(
            f"valid_len {valid_len} outside [1, {len(vals)}]")
    out = []
    for i in range(valid_len):
        v = vals[i]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"logit {i} is not a number")
        v = float(v)
        if math.isnan(v) or v == math.inf:
            raise ValueError(f"logit {i} is {v}; NaN/+inf not allowed "
                             "(-inf is the mask value)")
        out.append(v)
    if all(v == -math.inf for v in out):
        raise ValueError("all valid logits are -inf; nothing to sample")
    return out


def distribution(logits, params: SamplingParams = SamplingParams(),
                 valid_len: int | None = None
                 ) -> list[tuple[int, float]]:
    """Final sampling distribution as [(token_id, prob)], sorted by
    descending prob, ties by ascending id, probs summing to 1.

    Greedy returns the single argmax with prob 1.0. Top-k keeps the k
    highest logits; top-p then keeps the smallest prefix (in that
    order) whose cumulative probability reaches top_p, always keeping
    at least the top token. Probabilities are renormalised after
    truncation."""
    vals = _valid_logits(logits, valid_len)
    order = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    if params.greedy:
        return [(order[0], 1.0)]
    if params.top_k:
        order = order[:params.top_k]
    # Temperature softmax over the surviving candidates, max-shifted.
    scaled = [vals[i] / params.temperature for i in order]
    m = max(scaled)
    exps = [math.exp(s - m) if s != -math.inf else 0.0 for s in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]
    if params.top_p < 1.0:
        keep, cum = 0, 0.0
        for p in probs:
            keep += 1
            cum += p
            if cum >= params.top_p:
                break
        order, probs = order[:keep], probs[:keep]
        s = sum(probs)
        probs = [p / s for p in probs]
    # Drop exact-zero tail (underflow / -inf): they can never be drawn
    # and would only confuse candidate counts. Top token always > 0.
    return [(i, p) for i, p in zip(order, probs) if p > 0.0]


def _logprob_full(vals, token_id, temperature):
    t = temperature if temperature > 0 else 1.0
    scaled = [v / t for v in vals]
    m = max(scaled)
    lse = m + math.log(sum(math.exp(s - m) if s != -math.inf else 0.0
                           for s in scaled))
    return scaled[token_id] - lse


def sample(logits, params: SamplingParams = SamplingParams(),
           rng: SplitMix64 | None = None,
           valid_len: int | None = None) -> SampleResult:
    """Draw one token. With no rng, a fresh SplitMix64(params.seed)
    is used, so sample() alone is a pure function of (logits, params).
    Pass a shared rng (see Sampler) for a sequence."""
    vals = _valid_logits(logits, valid_len)
    dist = distribution(vals, params, valid_len=len(vals))
    if params.greedy:
        token, prob = dist[0]
    else:
        stream = rng if rng is not None else SplitMix64(params.seed)
        u = stream.next_float()
        cum, token, prob = 0.0, dist[-1][0], dist[-1][1]
        for tid, p in dist:
            cum += p
            if u < cum:
                token, prob = tid, p
                break
    return SampleResult(
        token_id=token, prob=prob, logprob=math.log(prob),
        logprob_full=_logprob_full(vals, token, params.temperature),
        candidates=len(dist), greedy=params.greedy)


class Sampler:
    """Stateful sampler: one SplitMix64 stream across decode steps.
    Reseeding resets the stream (new session / RESET_SESSION)."""

    def __init__(self, params: SamplingParams = SamplingParams()):
        self.params = params
        self.rng = SplitMix64(params.seed)

    def reseed(self, seed: int | None = None) -> None:
        self.rng = SplitMix64(self.params.seed if seed is None else seed)

    def set_params(self, params: SamplingParams) -> None:
        """Apply new policy; the RNG stream is reseeded only if the
        seed changed, so a mid-session temperature change does not
        replay the same uniforms."""
        if params.seed != self.params.seed:
            self.rng = SplitMix64(params.seed)
        self.params = params

    def sample(self, logits, valid_len: int | None = None) -> SampleResult:
        return sample(logits, self.params, rng=self.rng,
                      valid_len=valid_len)
