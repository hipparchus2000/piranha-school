#!/usr/bin/env python3
"""Complete KV-cache simulation for Qwen2.5 GQA shapes.

Stdlib only, float64 host values (the device stores FP8+scales; byte
accounting for that format is cross-checked against qwen25.kv_bytes,
values here stay exact so attention references can be compared).

Shape, per layer: K and V each [kv_heads][positions][head_dim].
For Qwen2.5-0.5B: 24 layers x 2 kv_heads x 64 head_dim (kv_dim 128),
14 q_heads in GQA groups of 7. For 1.5B: 28 x 2 x 128, 12 q_heads,
groups of 6. Query head h reads KV head h // gqa_group -- the cache
stores each KV head once, never expanded per query head.

Semantics:
* ``append(layer, k, v, position)`` writes one position in one layer
  (prefill/decode layer sequencing); ``append_token(ks, vs, pos)``
  writes all layers for one token (decode step). Positions must be
  strictly increasing per layer and identical across layers for a
  token; a layer may not run ahead of the others by more than the
  in-flight token (checked on append_token / lengths()).
* Capacity is fixed at construction (context limit). Overflow
  policy: ``reject`` (default, raise -- the host must RESET_SESSION
  or start a new session) or ``sliding`` (evict oldest positions,
  keeping absolute position ids so RoPE phases of survivors are
  unchanged; evicted count is tracked, never silent).
* ``evict(n)`` / ``truncate(length)`` drop oldest / newest positions
  explicitly; ``reset()`` scrubs values to zero and empties the cache
  (RESET_SESSION semantics: no stale K/V readable afterwards).
* Reads: ``keys(layer, kv_head)`` / ``values(...)`` return copies;
  ``attention(layer, q_head, q)`` runs the float reference decode
  attention for one query head over cached positions.
"""
from __future__ import annotations

import math

from qwen25 import QWEN25_0_5B, QwenConfig, kv_bytes, kv_bytes_per_position
from vectors import attention_head_reference, gqa_kv_head


def _check_vec(name, vec, length):
    vals = list(vec)
    if len(vals) != length:
        raise ValueError(f"{name} length {len(vals)} != {length}")
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{name} element is not a number")
        if not math.isfinite(v):
            raise ValueError(f"{name} element {v} is not finite")
        out.append(float(v))
    return out


class KVCache:
    def __init__(self, cfg: QwenConfig = QWEN25_0_5B,
                 capacity: int = 4096, policy: str = "reject"):
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an int")
        if not 1 <= capacity <= cfg.max_positions:
            raise ValueError(
                f"capacity {capacity} outside [1, {cfg.max_positions}]")
        if policy not in ("reject", "sliding"):
            raise ValueError(f"unknown overflow policy {policy!r}")
        self.cfg = cfg
        self.capacity = capacity
        self.policy = policy
        self.evicted = 0
        # [layer][kv_head] -> list of head_dim vectors, oldest first.
        self._k = [[[] for _ in range(cfg.kv_heads)]
                   for _ in range(cfg.layers)]
        self._v = [[[] for _ in range(cfg.kv_heads)]
                   for _ in range(cfg.layers)]
        self._positions: list[int] = []   # absolute ids, oldest first
        self._layer_len = [0] * cfg.layers

    # -- shape / accounting ---------------------------------------------
    def shapes(self) -> dict:
        cfg = self.cfg
        return {
            "layers": cfg.layers,
            "q_heads": cfg.q_heads,
            "kv_heads": cfg.kv_heads,
            "head_dim": cfg.head_dim,
            "kv_dim": cfg.kv_dim,
            "gqa_group": cfg.gqa_group,
            "capacity": self.capacity,
            "length": len(self._positions),
            "k_shape": (cfg.layers, cfg.kv_heads,
                        len(self._positions), cfg.head_dim),
            "v_shape": (cfg.layers, cfg.kv_heads,
                        len(self._positions), cfg.head_dim),
            "elements": 2 * cfg.layers * cfg.kv_dim
            * len(self._positions),
            # Device storage for the same positions (FP8 + per-head
            # scales), from the accounting model -- must agree.
            "device_bytes_fp8_scales": kv_bytes(
                cfg, len(self._positions)),
            "device_bytes_per_position": kv_bytes_per_position(cfg),
            "host_float64_bytes": 2 * cfg.layers * cfg.kv_dim
            * len(self._positions) * 8,
        }

    def __len__(self) -> int:
        return len(self._positions)

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(self._positions)

    @property
    def next_position(self) -> int:
        return self._positions[-1] + 1 if self._positions else 0

    def layer_lengths(self) -> tuple[int, ...]:
        return tuple(self._layer_len)

    # -- writes -----------------------------------------------------------
    def _prepare_position(self, position: int) -> None:
        """Validate/register a new absolute position (once per token,
        on the first layer that writes it)."""
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError("position must be an int")
        if position < 0 or position >= self.cfg.max_positions:
            raise ValueError(
                f"position {position} outside "
                f"[0, {self.cfg.max_positions})")
        if self._positions and position <= self._positions[-1]:
            raise ValueError(
                f"position {position} not after last "
                f"{self._positions[-1]}; positions are append-only "
                "(truncate/reset first)")
        if len(self._positions) >= self.capacity:
            if self.policy == "reject":
                raise OverflowError(
                    f"KV cache full at capacity {self.capacity}; "
                    "reset the session or use policy='sliding'")
            self.evict(len(self._positions) - self.capacity + 1)
        self._positions.append(position)

    def append(self, layer: int, k, v, position: int) -> None:
        """Append one position to one layer. ``k``/``v`` are flat
        kv_dim vectors ([kv_head][head_dim] concatenated) or nested
        [kv_heads][head_dim]. Layers must fill in lockstep per token:
        a layer may write position p only if every layer has written
        all earlier positions."""
        cfg = self.cfg
        if not 0 <= layer < cfg.layers:
            raise ValueError(f"layer {layer} outside [0, {cfg.layers})")
        k_heads = self._split_heads("k", k)
        v_heads = self._split_heads("v", v)
        # First layer to reach a new position registers it.
        if self._layer_len[layer] == len(self._positions):
            self._prepare_position(position)
        else:
            expect = self._positions[self._layer_len[layer]]
            if position != expect:
                raise ValueError(
                    f"layer {layer} writing position {position}, "
                    f"expected {expect} (layers fill in lockstep)")
        for h in range(cfg.kv_heads):
            self._k[layer][h].append(k_heads[h])
            self._v[layer][h].append(v_heads[h])
        self._layer_len[layer] += 1

    def _split_heads(self, name, vec):
        cfg = self.cfg
        seq = list(vec)
        if seq and isinstance(seq[0], (list, tuple)):
            if len(seq) != cfg.kv_heads:
                raise ValueError(
                    f"{name} has {len(seq)} heads, want {cfg.kv_heads}")
            return [_check_vec(f"{name}[{h}]", seq[h], cfg.head_dim)
                    for h in range(cfg.kv_heads)]
        flat = _check_vec(name, seq, cfg.kv_dim)
        d = cfg.head_dim
        return [flat[h * d:(h + 1) * d] for h in range(cfg.kv_heads)]

    def append_token(self, ks, vs, position: int) -> None:
        """Append one token across all layers. ``ks``/``vs`` are
        per-layer flat kv_dim (or nested-head) vectors."""
        ks, vs = list(ks), list(vs)
        if len(ks) != self.cfg.layers or len(vs) != self.cfg.layers:
            raise ValueError(
                f"need {self.cfg.layers} layers of K and V, got "
                f"{len(ks)}/{len(vs)}")
        # Validate everything before mutating, so a bad layer cannot
        # leave a half-written token.
        split_k = [self._split_heads(f"k[{l}]", ks[l])
                   for l in range(self.cfg.layers)]
        split_v = [self._split_heads(f"v[{l}]", vs[l])
                   for l in range(self.cfg.layers)]
        if any(n != len(self._positions) for n in self._layer_len):
            raise ValueError("layers out of lockstep; finish the "
                             "in-flight token before append_token")
        self._prepare_position(position)
        for l in range(self.cfg.layers):
            for h in range(self.cfg.kv_heads):
                self._k[l][h].append(split_k[l][h])
                self._v[l][h].append(split_v[l][h])
            self._layer_len[l] += 1

    def append_prefill(self, ks, vs, start_position: int = 0) -> int:
        """Append a prompt: ``ks[layer][token]`` flat kv_dim vectors.
        Returns the number of tokens appended."""
        ks, vs = list(ks), list(vs)
        if len(ks) != self.cfg.layers or len(vs) != self.cfg.layers:
            raise ValueError("prefill needs per-layer K and V")
        n = len(ks[0]) if ks else 0
        if any(len(ks[l]) != n or len(vs[l]) != n
               for l in range(self.cfg.layers)):
            raise ValueError("prefill token count differs by layer")
        for t in range(n):
            self.append_token([ks[l][t] for l in range(self.cfg.layers)],
                              [vs[l][t] for l in range(self.cfg.layers)],
                              start_position + t)
        return n

    # -- eviction / reset -------------------------------------------------
    def evict(self, n: int) -> int:
        """Drop the n oldest positions (all layers/heads). Returns
        how many were actually dropped. Absolute position ids of the
        survivors are unchanged."""
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("n must be an int")
        if n < 0:
            raise ValueError("cannot evict a negative count")
        drop = min(n, len(self._positions))
        if drop:
            del self._positions[:drop]
            for l in range(self.cfg.layers):
                for h in range(self.cfg.kv_heads):
                    del self._k[l][h][:drop]
                    del self._v[l][h][:drop]
                self._layer_len[l] -= drop
            self.evicted += drop
        return drop

    def truncate(self, length: int) -> None:
        """Keep only the first ``length`` positions (speculative-
        decode rollback / prompt reuse)."""
        if not 0 <= length <= len(self._positions):
            raise ValueError(
                f"truncate length {length} outside "
                f"[0, {len(self._positions)}]")
        drop = len(self._positions) - length
        if drop:
            del self._positions[length:]
            for l in range(self.cfg.layers):
                for h in range(self.cfg.kv_heads):
                    del self._k[l][h][length:]
                    del self._v[l][h][length:]
                self._layer_len[l] = length

    def reset(self) -> None:
        """RESET_SESSION: scrub stored values, empty the cache."""
        for l in range(self.cfg.layers):
            for h in range(self.cfg.kv_heads):
                for vec in self._k[l][h] + self._v[l][h]:
                    for i in range(len(vec)):
                        vec[i] = 0.0
                self._k[l][h] = []
                self._v[l][h] = []
            self._layer_len[l] = 0
        self._positions = []
        self.evicted = 0

    # -- reads --------------------------------------------------------------
    def _check_layer_head(self, layer, kv_head):
        if not 0 <= layer < self.cfg.layers:
            raise ValueError(f"layer {layer} out of range")
        if not 0 <= kv_head < self.cfg.kv_heads:
            raise ValueError(f"kv_head {kv_head} out of range")

    def keys(self, layer: int, kv_head: int) -> list[list[float]]:
        self._check_layer_head(layer, kv_head)
        return [list(v) for v in self._k[layer][kv_head]]

    def values(self, layer: int, kv_head: int) -> list[list[float]]:
        self._check_layer_head(layer, kv_head)
        return [list(v) for v in self._v[layer][kv_head]]

    def kv_for_q_head(self, layer: int, q_head: int):
        """(keys, values) a query head attends to under GQA."""
        head = gqa_kv_head(q_head, self.cfg)
        return self.keys(layer, head), self.values(layer, head)

    def attention(self, layer: int, q_head: int, q) -> list[float]:
        """Float reference decode attention for one query head over
        all cached positions (causal by construction: only past and
        current positions are ever in the cache)."""
        if not self._positions:
            raise ValueError("attention over empty KV cache")
        qv = _check_vec("q", q, self.cfg.head_dim)
        keys, values = self.kv_for_q_head(layer, q_head)
        return attention_head_reference(qv, keys, values)
