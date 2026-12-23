#!/usr/bin/env python3
"""Discrete cohort/queue simulator validating token_cost_model.py.

The analytic model (``token_cost_model.py``) prices tokens from
ceilings -- compute, one shared-HBM ceiling (weight streaming plus
KV re-reads, traffic summed), comms, latency -- at an assumed
achieved efficiency (0.65) and a chosen batch. (Pre-23-Dec-2026 it
used independent weight/KV ceilings and active-parameter MoE traffic;
this simulator's findings corrected both, and the corrections are
now applied in the analytic model.) This simulator exists to test
those assumptions, not to repeat
them: it runs a seeded workload of requests through a continuous-
batching cohort scheduler on one accelerator-equivalent, charging each
decode step for the resources it actually uses, and reports where the
analytic ceilings hold, where they are optimistic, and by how much.

What the simulator adds over the analytic model:

* **Cohort formation / queueing.** Requests arrive (Poisson or fixed
  spacing), wait, are admitted up to ``max_batch``, prefill in chunks
  interleaved with decode, generate, and leave. At low offered load
  the cohort underfills and throughput is arrival-limited, however
  good the silicon; an admission hold trades latency for fill.
* **Shared HBM.** Weight streaming and KV re-reads draw on the same
  HBM bandwidth, so their times ADD. The pre-correction analytic
  model took the max of two independent ceilings, which
  double-counted HBM when both are significant; the analytic model
  now sums the traffic too. ``shared_hbm=False`` reproduces the
  pre-correction assumption so the size of the correction stays
  measurable.
* **MoE expert touch and imbalance.** Per step, tokens route to
  experts (seeded, with a popularity skew). Weight bytes charged are
  the experts actually touched -- which grows with batch towards all
  experts (the analytic model now charges the expected touched
  fraction the same way) -- and
  expert compute is charged at the slowest expert's load (expert
  parallelism waits for the straggler), not the mean.
* **Context growth.** KV and attention are charged at each sequence's
  actual current context (prompt + generated so far), not a fixed
  context for every token.
* **Prefill interference.** Prefill MACs share the array with decode;
  a prompt-heavy workload pays for its prompt tokens.
* **Step overheads.** Per-layer descriptor/barrier overhead and a
  latency floor are charged per step, so small-batch latency is
  visible instead of assumed away.

Efficiency is an OUTPUT here: ``inner_efficiency`` is the kernel-level
achieved/peak when the array is fed (a scenario knob, default 0.85);
the reported achieved efficiency additionally includes cohort fill,
MoE imbalance, overheads, prefill share and idle time. Comparing that
against the analytic 0.65 is the validation.

Everything is a parametric estimate on stated assumptions. No figure
here is measured silicon, a vendor specification, or a workload trace;
arrival/output distributions are synthetic and seeded.
"""
from __future__ import annotations

import argparse
import bisect
import functools
import json
import math
import random
from dataclasses import dataclass, replace

from token_cost_model import (MODELS, VOLUME_SCENARIOS, Model, System,
                              binding_ceilings, ceilings)

MAX_STEPS_GUARD = 2_000_000


def _check(name, value, lo, hi, *, integer=False, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer, got {value}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < lo or (value == lo and not lo_inclusive) or value > hi:
        raise ValueError(f"{name}={value} outside allowed range")
    return int(value) if integer else float(value)


@dataclass(frozen=True)
class MoeSpec:
    """MoE structure, mirroring the analytic Model's expert fields
    (the simulator routes stochastically; the analytic model charges
    the expected touch fraction). Expert weight
    bytes are derived from the analytic model's total/active params:
    shared (attention + shared expert) params are always touched;
    routed expert params are split over ``num_experts``."""

    num_experts: int = 64
    top_k: int = 2
    shared_frac_of_active: float = 0.25  # fraction of active params shared
    skew: float = 0.0    # 0 = uniform routing; >0 = Zipf-like popularity

    def __post_init__(self):
        _check("num_experts", self.num_experts, 1, 100_000, integer=True)
        _check("top_k", self.top_k, 1, self.num_experts, integer=True)
        _check("shared_frac_of_active", self.shared_frac_of_active, 0, 1)
        _check("skew", self.skew, 0, 4)

    def expert_params(self, model: Model) -> float:
        routed_total = model.total_params - self.shared_params(model)
        return routed_total / self.num_experts

    def shared_params(self, model: Model) -> float:
        return model.active_params * self.shared_frac_of_active

    def routed_active_params(self, model: Model) -> float:
        return model.active_params - self.shared_params(model)

    def popularity(self) -> list[float]:
        """Routing probability per expert (rank-ordered Zipf-like)."""
        if self.skew == 0:
            return [1.0 / self.num_experts] * self.num_experts
        w = [1.0 / (i + 1) ** self.skew for i in range(self.num_experts)]
        total = sum(w)
        return [x / total for x in w]


@dataclass(frozen=True)
class Workload:
    """Synthetic seeded workload. ``arrival_rate`` requests/second;
    ``n_requests`` total. Prompt/output lengths are fixed values with
    optional lognormal-ish spread (``length_cv`` = coefficient of
    variation, 0 = all identical)."""

    n_requests: int = 256
    arrival_rate: float = 20.0
    prompt_tokens: int = 1024
    output_tokens: int = 256
    length_cv: float = 0.0
    poisson_arrivals: bool = True
    seed: int = 20261223

    def __post_init__(self):
        _check("n_requests", self.n_requests, 1, 1_000_000, integer=True)
        _check("arrival_rate", self.arrival_rate, 0, 1e9, lo_inclusive=False)
        _check("prompt_tokens", self.prompt_tokens, 1, 10_000_000,
               integer=True)
        _check("output_tokens", self.output_tokens, 1, 10_000_000,
               integer=True)
        _check("length_cv", self.length_cv, 0, 3)
        _check("seed", self.seed, -(1 << 62), 1 << 62, integer=True)


@dataclass(frozen=True)
class SimConfig:
    """Scheduler + machine assumptions layered on the analytic
    Model/System pair. Defaults are the reference chip from
    token_cost_model (volume scenario) with kernel-level inner
    efficiency 0.85 -- deliberately above the analytic 0.65, so the
    gap the simulator finds is attributable to cohort/MoE/KV effects,
    not baked in."""

    model: Model = MODELS[0]
    system: System = VOLUME_SCENARIOS[1]
    max_batch: int = 64
    inner_efficiency: float = 0.85
    shared_hbm: bool = True
    moe: MoeSpec | None = None
    prefill_chunk: int = 512        # prefill tokens per interleaved step
    charge_prefill: bool = True
    admission_hold_s: float = 0.0   # wait this long to fill the cohort
    step_overhead_s_per_layer: float = 0.0
    context_cap: int | None = None  # cap charged context (analytic parity)
    moe_partitions: int = 8  # expert-parallel partitions (chips/clusters
    # holding disjoint expert subsets); step waits for slowest partition

    def __post_init__(self):
        _check("max_batch", self.max_batch, 1, 1_000_000, integer=True)
        _check("inner_efficiency", self.inner_efficiency, 0, 1,
               lo_inclusive=False)
        _check("prefill_chunk", self.prefill_chunk, 1, 10_000_000,
               integer=True)
        _check("admission_hold_s", self.admission_hold_s, 0, 3600)
        _check("step_overhead_s_per_layer",
               self.step_overhead_s_per_layer, 0, 1)
        if self.context_cap is not None:
            _check("context_cap", self.context_cap, 1, 10_000_000,
                   integer=True)
        _check("moe_partitions", self.moe_partitions, 1, 100_000,
               integer=True)


@dataclass
class _Request:
    arrival: float
    prompt: int
    output: int
    prefilled: int = 0
    generated: int = 0
    admitted_at: float | None = None
    first_token_at: float | None = None
    done_at: float | None = None

    @property
    def context(self) -> int:
        return self.prompt + self.generated


def _length(rng: random.Random, mean: int, cv: float) -> int:
    if cv == 0:
        return mean
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = math.log(mean) - sigma * sigma / 2
    return max(1, round(rng.lognormvariate(mu, sigma)))


def _make_requests(w: Workload) -> list[_Request]:
    rng = random.Random(w.seed)
    reqs, t = [], 0.0
    for _ in range(w.n_requests):
        if w.poisson_arrivals:
            t += rng.expovariate(w.arrival_rate)
        else:
            t += 1.0 / w.arrival_rate
        reqs.append(_Request(
            arrival=t,
            prompt=_length(rng, w.prompt_tokens, w.length_cv),
            output=_length(rng, w.output_tokens, w.length_cv)))
    return reqs


def moe_step_factors(moe: MoeSpec, batch: int,
                     rng: random.Random, partitions: int = 8) -> dict:
    """Route ``batch`` tokens (top_k each) and report the step's expert
    touch fraction and load imbalance. Experts are assigned to
    ``partitions`` expert-parallel partitions round-robin by popularity
    rank (so hot experts spread across partitions); the step waits for
    the slowest partition, so ``imbalance`` is max/mean partition load.
    ``expert_imbalance`` (max/mean single-expert load) is reported too:
    it is what a one-expert-per-partition placement would suffer, and
    at small batch it is brutal because mean expert load is ~1 token.
    With top_k>1 a token's experts are drawn without replacement by
    popularity-weighted sampling; the approximation is documented --
    it is a routing model, not a router."""
    _check("partitions", partitions, 1, 100_000, integer=True)
    _check("batch", batch, 1, 1_000_000, integer=True)
    counts = [0] * moe.num_experts
    cum = _popularity_cum(moe.num_experts, moe.skew)
    for _ in range(batch):
        chosen = set()
        while len(chosen) < moe.top_k:
            chosen.add(bisect.bisect_left(cum, rng.random()))
        for e in chosen:
            counts[e] += 1
    touched = sum(1 for c in counts if c > 0)
    mean_load = batch * moe.top_k / moe.num_experts
    part_loads = [0] * partitions
    for expert, c in enumerate(counts):
        part_loads[expert % partitions] += c
    mean_part = batch * moe.top_k / partitions
    return {
        "touched_experts": touched,
        "touch_fraction": touched / moe.num_experts,
        "max_load": max(counts),
        "mean_load": mean_load,
        "expert_imbalance": max(counts) / mean_load if mean_load else 1.0,
        "partition_loads": part_loads,
        "imbalance": max(part_loads) / mean_part if mean_part else 1.0,
        "counts": counts,
    }


@functools.lru_cache(maxsize=64)
def _popularity_cum(num_experts: int, skew: float) -> tuple:
    pop = MoeSpec(num_experts=num_experts, top_k=1, skew=skew).popularity()
    cum, acc = [], 0.0
    for p in pop:
        acc += p
        cum.append(acc)
    cum[-1] = 1.0
    return tuple(cum)


def expected_touch_fraction(num_experts: int, batch: int, top_k: int) -> float:
    """Uniform-routing closed form: 1 - (1 - top_k/E)^batch approx
    (exact for with-replacement draws). The analytic model implicitly
    assumes touch bytes = active bytes at every batch; this is the
    correction factor's numerator."""
    _check("num_experts", num_experts, 1, 100_000, integer=True)
    _check("batch", batch, 1, 1_000_000, integer=True)
    _check("top_k", top_k, 1, num_experts, integer=True)
    return 1.0 - (1.0 - top_k / num_experts) ** batch


def step_time(cfg: SimConfig, contexts: list[int], prefill_tokens: int,
              rng: random.Random, prefill_avg_context: float = 0.0) -> dict:
    """Charge one decode step (plus an interleaved prefill chunk) for
    a cohort with the given per-sequence contexts. Resource times:
    compute and comms and latency overlap HBM; weight+KV share HBM
    when ``shared_hbm``. Returns the breakdown, not just the total."""
    model, system = cfg.model, cfg.system
    batch = len(contexts)
    if batch == 0 and prefill_tokens == 0:
        raise ValueError("empty step")
    capped = [min(c, cfg.context_cap) if cfg.context_cap else c
              for c in contexts]
    attn_mac = sum(2.0 * model.layers * model.hidden * c for c in capped)
    moe_info = None
    imbalance = 1.0
    if cfg.moe is not None and batch > 0:
        moe_info = moe_step_factors(cfg.moe, batch, rng,
                                    partitions=cfg.moe_partitions)
        imbalance = moe_info["imbalance"]
        shared_mac = batch * cfg.moe.shared_params(model)
        routed_mac = batch * cfg.moe.routed_active_params(model)
        # Expert-parallel step waits for the slowest expert.
        decode_mac = shared_mac + routed_mac * imbalance + attn_mac
        weight_bytes = (
            cfg.moe.shared_params(model)
            + moe_info["touched_experts"] * cfg.moe.expert_params(model)
        ) * model.bytes_per_weight
    else:
        decode_mac = batch * model.active_params + attn_mac
        weight_bytes = model.weight_bytes_per_step if batch else 0.0
    prefill_mac = 0.0
    if cfg.charge_prefill and prefill_tokens:
        # Matrix MACs for the chunk plus causal attention at the
        # chunk's average attended context (caller-supplied).
        prefill_mac = prefill_tokens * (
            model.active_params
            + 2.0 * model.layers * model.hidden * prefill_avg_context)
    useful_mac = batch * model.active_params + attn_mac + (
        prefill_tokens * model.active_params if cfg.charge_prefill else 0)
    compute_s = (decode_mac + prefill_mac) / (
        system.mac_per_second * cfg.inner_efficiency)
    kv_bytes = sum(capped) * model.kv_bytes_per_position
    if system.hbm_bandwidth > 0:
        if cfg.shared_hbm:
            hbm_s = (weight_bytes + kv_bytes) / system.hbm_bandwidth
        else:
            hbm_s = max(weight_bytes, kv_bytes) / system.hbm_bandwidth
        weight_s = weight_bytes / system.hbm_bandwidth
        kv_s = kv_bytes / system.hbm_bandwidth
    else:
        hbm_s = weight_s = kv_s = 0.0
    comms_s = 0.0
    if system.link_bandwidth > 0 and system.comms_bytes_per_token > 0:
        comms_s = batch * system.comms_bytes_per_token \
            / system.link_bandwidth
    latency_s = system.min_step_seconds if batch else 0.0
    overhead_s = cfg.step_overhead_s_per_layer * model.layers
    total_s = max(compute_s, hbm_s, comms_s, latency_s) + overhead_s
    bound = max((("compute", compute_s), ("hbm", hbm_s),
                 ("comms", comms_s), ("latency", latency_s)),
                key=lambda kv: kv[1])[0]
    return {
        "batch": batch, "prefill_tokens": prefill_tokens,
        "compute_s": compute_s, "hbm_s": hbm_s, "weight_s": weight_s,
        "kv_s": kv_s, "comms_s": comms_s, "latency_s": latency_s,
        "overhead_s": overhead_s, "total_s": total_s, "bound": bound,
        "weight_bytes": weight_bytes, "kv_bytes": kv_bytes,
        "useful_mac": useful_mac, "charged_mac": decode_mac + prefill_mac,
        "imbalance": imbalance, "moe": moe_info,
    }


def simulate(cfg: SimConfig, workload: Workload) -> dict:
    """Run the cohort scheduler to completion. Deterministic given the
    workload seed (routing draws use a derived seed)."""
    reqs = _make_requests(workload)
    rng = random.Random(workload.seed ^ 0x5EED)
    waiting: list[_Request] = []
    cohort: list[_Request] = []      # admitted, prefilling or decoding
    next_arrival = 0
    now = 0.0
    steps = 0
    idle_s = 0.0
    busy_s = 0.0
    decode_tokens = 0
    prefill_tokens_done = 0
    useful_mac = 0.0
    bound_counts: dict[str, int] = {}
    batch_samples: list[int] = []
    imbalance_samples: list[float] = []
    touch_samples: list[float] = []
    hold_deadline: float | None = None

    while next_arrival < len(reqs) or waiting or cohort:
        # Admit arrivals up to now.
        while next_arrival < len(reqs) and reqs[next_arrival].arrival <= now:
            waiting.append(reqs[next_arrival])
            next_arrival += 1
        # Admission: fill cohort slots. With an admission hold and a
        # partially-filled cohort, wait for more arrivals (bounded by
        # the hold) instead of running a thin cohort -- unless the
        # cohort is empty and waiting is non-empty past the hold, or
        # no more arrivals are coming.
        can_admit = waiting and len(cohort) < cfg.max_batch
        if can_admit and cfg.admission_hold_s > 0 and cohort:
            if hold_deadline is None:
                hold_deadline = now + cfg.admission_hold_s
            more_coming = next_arrival < len(reqs)
            fillable = len(cohort) + len(waiting) < cfg.max_batch
            if more_coming and fillable and now < hold_deadline:
                wake = min(reqs[next_arrival].arrival, hold_deadline)
                idle_s += wake - now
                now = wake
                continue
        if can_admit:
            while waiting and len(cohort) < cfg.max_batch:
                r = waiting.pop(0)
                r.admitted_at = now
                cohort.append(r)
            hold_deadline = None
        if not cohort:
            if next_arrival < len(reqs):
                wake = reqs[next_arrival].arrival
                idle_s += max(0.0, wake - now)
                now = max(now, wake)
                continue
            break
        # One step: prefill chunk for the earliest prefilling request,
        # decode token for every fully-prefilled request.
        prefilling = [r for r in cohort if r.prefilled < r.prompt]
        decoding = [r for r in cohort if r.prefilled >= r.prompt]
        prefill_take = 0
        if prefilling and cfg.charge_prefill:
            r = prefilling[0]
            prefill_take = min(cfg.prefill_chunk, r.prompt - r.prefilled)
        elif prefilling and not cfg.charge_prefill:
            for r in prefilling:
                r.prefilled = r.prompt
            decoding = list(cohort)
            prefilling = []
        contexts = [r.context for r in decoding]
        prefill_avg_ctx = (prefilling[0].prefilled + prefill_take / 2
                           if prefill_take else 0.0)
        st = step_time(cfg, contexts, prefill_take, rng,
                       prefill_avg_context=prefill_avg_ctx)
        now += st["total_s"]
        busy_s += st["total_s"]
        steps += 1
        if steps > MAX_STEPS_GUARD:
            raise RuntimeError("step guard exceeded; workload too large")
        useful_mac += st["useful_mac"]
        bound_counts[st["bound"]] = bound_counts.get(st["bound"], 0) + 1
        if contexts:
            batch_samples.append(len(contexts))
        if st["moe"] is not None:
            imbalance_samples.append(st["imbalance"])
            touch_samples.append(st["moe"]["touch_fraction"])
        if prefill_take:
            r = prefilling[0]
            r.prefilled += prefill_take
            prefill_tokens_done += prefill_take
            if r.prefilled >= r.prompt and r.first_token_at is None:
                r.first_token_at = now
        for r in decoding:
            if r.first_token_at is None:
                r.first_token_at = now
            r.generated += 1
            decode_tokens += 1
            if r.generated >= r.output:
                r.done_at = now
        cohort = [r for r in cohort if r.done_at is None]

    makespan = now
    lat = sorted(r.done_at - r.arrival for r in reqs)
    ttft = sorted((r.first_token_at - r.arrival) for r in reqs
                  if r.first_token_at is not None)

    def pct(xs, q):
        if not xs:
            return float("nan")
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    peak = cfg.system.mac_per_second
    return {
        "label": "parametric estimate, synthetic workload, not measured",
        "model": cfg.model.name, "system": cfg.system.name,
        "max_batch": cfg.max_batch,
        "requests": len(reqs),
        "decode_tokens": decode_tokens,
        "prefill_tokens": prefill_tokens_done,
        "steps": steps,
        "makespan_s": makespan,
        "busy_s": busy_s, "idle_s": idle_s,
        "decode_tok_per_s": decode_tokens / makespan if makespan else 0.0,
        "decode_tok_per_s_busy": decode_tokens / busy_s if busy_s else 0.0,
        "total_tok_per_s": (decode_tokens + prefill_tokens_done) / makespan
        if makespan else 0.0,
        "mean_batch": (sum(batch_samples) / len(batch_samples)
                       if batch_samples else 0.0),
        "cohort_fill": (sum(batch_samples) / len(batch_samples)
                        / cfg.max_batch if batch_samples else 0.0),
        "achieved_efficiency_wall": useful_mac / (peak * makespan)
        if makespan else 0.0,
        "achieved_efficiency_busy": useful_mac / (peak * busy_s)
        if busy_s else 0.0,
        "bound_step_share": {k: v / steps for k, v in bound_counts.items()}
        if steps else {},
        "mean_imbalance": (sum(imbalance_samples) / len(imbalance_samples)
                           if imbalance_samples else None),
        "mean_touch_fraction": (sum(touch_samples) / len(touch_samples)
                                if touch_samples else None),
        "latency_mean_s": sum(lat) / len(lat),
        "latency_p50_s": pct(lat, 0.50),
        "latency_p95_s": pct(lat, 0.95),
        "ttft_mean_s": sum(ttft) / len(ttft) if ttft else float("nan"),
        "ttft_p95_s": pct(ttft, 0.95),
    }


def analytic_comparison(cfg: SimConfig, workload: Workload) -> dict:
    """Simulator vs analytic ceilings at the same max_batch. The
    analytic figure is the token-cost model's min ceiling (its
    efficiency assumption included); the ratio is the correction the
    simulator applies under this workload."""
    sim = simulate(cfg, workload)
    c = ceilings(cfg.model, cfg.system, cfg.max_batch)
    binding = binding_ceilings(c)   # *_only entries are diagnostics
    analytic = min(binding.values())
    return {
        "sim": sim,
        "analytic_ceilings": c,
        "analytic_tok_per_s": analytic,
        "analytic_bound": min(binding, key=binding.get),
        "sim_over_analytic": sim["decode_tok_per_s"] / analytic,
        "sim_busy_over_analytic": sim["decode_tok_per_s_busy"] / analytic,
    }


def batch_sweep(cfg: SimConfig, workload: Workload,
                batches=(1, 2, 4, 8, 16, 32, 64, 128, 256)) -> list[dict]:
    """Throughput/efficiency vs cohort cap at fixed offered load.
    Offered load must be high enough to fill large cohorts or the
    sweep measures arrivals, not silicon -- the caller states it."""
    out = []
    for b in batches:
        _check("batch", b, 1, 1_000_000, integer=True)
        r = analytic_comparison(replace(cfg, max_batch=b), workload)
        out.append({
            "batch": b,
            "sim_tok_per_s": r["sim"]["decode_tok_per_s"],
            "analytic_tok_per_s": r["analytic_tok_per_s"],
            "analytic_bound": r["analytic_bound"],
            "sim_over_analytic": r["sim_over_analytic"],
            "mean_batch": r["sim"]["mean_batch"],
            "efficiency_wall": r["sim"]["achieved_efficiency_wall"],
            "latency_p95_s": r["sim"]["latency_p95_s"],
        })
    return out


def saturation_batch(rows: list[dict], frac: float = 0.9) -> int | None:
    """Smallest swept batch reaching ``frac`` of the largest swept
    throughput -- the simulator's saturation point on that sweep."""
    _check("frac", frac, 0, 1, lo_inclusive=False)
    if not rows:
        return None
    peak = max(r["sim_tok_per_s"] for r in rows)
    for r in rows:
        if r["sim_tok_per_s"] >= frac * peak:
            return r["batch"]
    return None


def sensitivity(cfg: SimConfig, workload: Workload) -> dict:
    """One-at-a-time sensitivity of simulated throughput to the main
    assumptions: inner efficiency, HBM bandwidth, context (via prompt
    length), MoE skew (if MoE), step overhead, latency floor, comms."""
    base = simulate(cfg, workload)["decode_tok_per_s"]
    variants = {
        "base": cfg,
        "inner_eff_0.4": replace(cfg, inner_efficiency=0.4),
        "inner_eff_0.65": replace(cfg, inner_efficiency=0.65),
        "inner_eff_0.95": replace(cfg, inner_efficiency=0.95),
        "hbm_x0.5": replace(cfg, system=replace(
            cfg.system, hbm_bandwidth=cfg.system.hbm_bandwidth * 0.5)),
        "hbm_x2": replace(cfg, system=replace(
            cfg.system, hbm_bandwidth=cfg.system.hbm_bandwidth * 2)),
        "shared_hbm_off": replace(cfg, shared_hbm=False),
        "overhead_2us_per_layer": replace(
            cfg, step_overhead_s_per_layer=2e-6),
        "latency_floor_10ms": replace(cfg, system=replace(
            cfg.system, min_step_seconds=0.010)),
        # Analytic scenario leaves comms_bytes_per_token=0 (ceiling
        # off); charge 100x the layers*hidden all-reduce estimate
        # from DESIGN.md to find where comms would bind.
        "comms_100x_allreduce": replace(cfg, system=replace(
            cfg.system,
            comms_bytes_per_token=100 * cfg.model.layers
            * cfg.model.hidden)),
    }
    if cfg.moe is not None:
        variants["moe_skew_0"] = replace(cfg, moe=replace(cfg.moe, skew=0.0))
        variants["moe_skew_1"] = replace(cfg, moe=replace(cfg.moe, skew=1.0))
    out = {}
    for name, c in variants.items():
        tps = base if name == "base" else \
            simulate(c, workload)["decode_tok_per_s"]
        out[name] = {"decode_tok_per_s": tps,
                     "ratio_to_base": tps / base if base else float("nan")}
    # Context sensitivity goes through the workload prompt length.
    for label, prompt in (("context_prompt_256", 256),
                          ("context_prompt_8192", 8192)):
        tps = simulate(cfg, replace(workload,
                                    prompt_tokens=prompt))["decode_tok_per_s"]
        out[label] = {"decode_tok_per_s": tps,
                      "ratio_to_base": tps / base if base else float("nan")}
    return out


# Reference configurations matching token_cost_model.MODELS indices:
# 0=7B dense, 2=70B dense, 3=MoE 70B/10B active.
def dense_cfg(model_index: int = 0, **kw) -> SimConfig:
    return SimConfig(model=MODELS[model_index], **kw)


def moe_cfg(**kw) -> SimConfig:
    kw.setdefault("moe", MoeSpec())
    return SimConfig(model=MODELS[3], **kw)


# Two workload families, kept separate because they answer different
# questions:
# * STEADY_DECODE validates the analytic decode ceilings like-for-like:
#   saturated arrivals, mean context ~4096 (prompt 3968 + output 256),
#   prefill NOT charged (disaggregated prefill pool / decode-only
#   accounting, matching the analytic model's per-decode-token basis).
# * WORKLOAD charges prefill on the same array, so decode tok/s falls
#   by roughly the prompt:output MAC share; total tok/s (prompt +
#   decode) is the comparable figure there.
STEADY_DECODE = Workload(n_requests=256, arrival_rate=10_000.0,
                         prompt_tokens=3968, output_tokens=256)
WORKLOAD = Workload(n_requests=512, arrival_rate=10_000.0,
                    prompt_tokens=1024, output_tokens=256)
SATURATED = WORKLOAD  # backwards-compatible alias


def _sweep_table(lines, label, cfg, workload, note):
    rows = batch_sweep(cfg, workload)
    lines.append(f"## Batch sweep -- {label} ({note})\n")
    lines.append("| max_batch | sim decode tok/s | analytic tok/s | "
                 "analytic bound | sim/analytic | mean batch | "
                 "efficiency (wall) | p95 latency s (incl queue) |")
    lines.append("|---:|---:|---:|---|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['batch']} | {r['sim_tok_per_s']:,.0f} | "
            f"{r['analytic_tok_per_s']:,.0f} | {r['analytic_bound']} | "
            f"{r['sim_over_analytic']:.2f} | {r['mean_batch']:.1f} | "
            f"{r['efficiency_wall']:.2f} | {r['latency_p95_s']:.2f} |")
    lines.append(f"\nSaturation batch (90% of swept peak): "
                 f"{saturation_batch(rows)}\n")
    return rows


def report_markdown() -> str:
    lines = []
    lines.append("Simulator validation report (generated by "
                 "`simulator.py --markdown`). Parametric estimates on "
                 "synthetic seeded workloads; nothing measured. "
                 "Inner (kernel) efficiency 0.85 unless stated; the "
                 "analytic model assumes 0.65 achieved.\n")
    lines.append("# Steady-state decode validation (prefill not "
                 "charged, mean context ~4096, saturated arrivals)\n")
    for label, cfg in (("7B dense", dense_cfg(0, charge_prefill=False)),
                       ("70B dense", dense_cfg(2, charge_prefill=False)),
                       ("MoE 70B/10B uniform",
                        moe_cfg(charge_prefill=False)),
                       ("MoE 70B/10B skew=0.8",
                        moe_cfg(moe=MoeSpec(skew=0.8),
                                charge_prefill=False))):
        _sweep_table(lines, label, cfg, STEADY_DECODE,
                     "decode-only basis, analytic-comparable")
    lines.append("# Workload runs (prefill charged on the same array, "
                 "max_batch=64, saturated arrivals)\n")
    lines.append("| model | prompt/output | decode tok/s | total "
                 "tok/s (incl prompt) | efficiency (wall) | mean "
                 "batch | bound share |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for label, cfg in (("7B dense", dense_cfg(0)),
                       ("70B dense", dense_cfg(2)),
                       ("MoE 70B/10B skew=0.8",
                        moe_cfg(moe=MoeSpec(skew=0.8)))):
        for prompt, output in ((512, 512), (1024, 256), (4096, 256)):
            w = replace(WORKLOAD, prompt_tokens=prompt,
                        output_tokens=output)
            r = simulate(cfg, w)
            bounds = ", ".join(f"{k} {v:.0%}" for k, v in
                               sorted(r["bound_step_share"].items()))
            lines.append(
                f"| {label} | {prompt}/{output} | "
                f"{r['decode_tok_per_s']:,.0f} | "
                f"{r['total_tok_per_s']:,.0f} | "
                f"{r['achieved_efficiency_wall']:.2f} | "
                f"{r['mean_batch']:.1f} | {bounds} |")
    lines.append("")
    lines.append("# Sensitivity at max_batch=64 (steady-state decode "
                 "basis)\n")
    for label, cfg in (("7B dense", dense_cfg(0, charge_prefill=False)),
                       ("70B dense", dense_cfg(2, charge_prefill=False)),
                       ("MoE 70B/10B skew=0.8",
                        moe_cfg(moe=MoeSpec(skew=0.8),
                                charge_prefill=False))):
        s = sensitivity(cfg, STEADY_DECODE)
        lines.append(f"## {label}\n")
        lines.append("| variant | sim decode tok/s | ratio to base |")
        lines.append("|---|---:|---:|")
        for name, v in s.items():
            lines.append(f"| {name} | {v['decode_tok_per_s']:,.0f} | "
                         f"{v['ratio_to_base']:.3f} |")
        lines.append("")
    lines.append("# MoE expert touch (uniform routing, 64 experts, "
                 "top-2)\n")
    lines.append("| batch | expected touch fraction | touched expert "
                 "bytes/step vs analytic active bytes |")
    lines.append("|---:|---:|---:|")
    moe = MoeSpec()
    model = MODELS[3]
    for b in (1, 8, 32, 64, 128, 256):
        frac = expected_touch_fraction(moe.num_experts, b, moe.top_k)
        touched_params = moe.shared_params(model) + frac * (
            model.total_params - moe.shared_params(model))
        lines.append(f"| {b} | {frac:.3f} | "
                     f"{touched_params / model.active_params:.2f}x |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.json:
        out = {}
        for label, cfg in (("7B", dense_cfg(0, charge_prefill=False)),
                           ("70B", dense_cfg(2, charge_prefill=False)),
                           ("MoE", moe_cfg(moe=MoeSpec(skew=0.8),
                                           charge_prefill=False))):
            r = analytic_comparison(cfg, STEADY_DECODE)
            out[label] = {
                "sim_tok_per_s": r["sim"]["decode_tok_per_s"],
                "analytic_tok_per_s": r["analytic_tok_per_s"],
                "sim_over_analytic": r["sim_over_analytic"],
                "efficiency_wall": r["sim"]["achieved_efficiency_wall"],
                "mean_batch": r["sim"]["mean_batch"],
            }
        print(json.dumps(out, indent=2))
    else:
        print(report_markdown(), end="")


if __name__ == "__main__":
    main()
