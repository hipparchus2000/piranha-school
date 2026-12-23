#!/usr/bin/env python3
"""Quantitative token-cost model for datacentre piranha inference silicon.

Stdlib only. All vendor-ish numbers are parametric scenarios, labelled as
estimates in RESULTS.md / DESIGN.md. Nothing here is a measured price,
a vendor quote, or measured silicon.

Physics / accounting basis
--------------------------
Per generated token (decode) or processed token (prefill), a dense or
MoE transformer does approximately

    MAC/token ~= active_params + 2 * layers * hidden * context   (attention)

multiply-accumulates (1 MAC = 2 FLOP). Ceilings cap aggregate
throughput per accelerator-equivalent (sharding a model over N chips
multiplies every ceiling by N, provided interconnect is not the
binding constraint, which is modelled as its own ceiling):

  compute : MAC/s * efficiency / MAC-per-token        (batch-independent)
  hbm     : HBM_BW / (touched_weight_bytes_per_step / batch
                      + context * kv_bytes_per_position)
            Weight streaming and KV re-reads draw on the SAME HBM
            bandwidth, so their times add (simulator correction,
            applied 23 Dec 2026; the old independent weights/KV
            ceilings double-counted HBM). Batch amortises the weight
            stream only; every sequence re-reads its own KV cache
            every token. ``weights_only`` / ``kv_only`` are kept in
            the ceilings dict as labelled diagnostics, never binding.
            For MoE, touched bytes are the experts actually touched
            per step (see Model.expert_touch_frac), not active params.
  comms   : link_BW / comms_bytes_per_token           (optional)
  latency : batch / min_step_seconds                  (batch-1 floor)

Decode-only basis: prefill MACs are not priced here. Prompt-heavy
workloads pay prefill compute on top (SIMULATOR.md workload runs);
pricing that needs a prompt:output mix input, a later slice.
Efficiency 0.65 is the compute-ceiling assumption only; achieved MAC
efficiency when HBM-bound is an output (~0.23 7B / 0.55 70B at batch
64 per simulator), not a knob to lower to fit HBM-bound cases.

Cost per million tokens, whole-system (never chip-only):

    hw_pence/M     = capex_gbp * finance_factor / lifetime_tokens * 1e8
    energy_pence/M = avg_power_kW * PUE * elec_gbp_per_kWh
                     / tokens_per_hour * 1e8
    opex_pence/M   = capex_gbp * opex_frac_per_year * lifetime_years
                     / lifetime_tokens * 1e8

where lifetime_tokens = tok/s_at_full_occupancy * utilisation
                        * lifetime_seconds, and avg_power includes idle
power at the stated utilisation. Capex is the whole-system share per
accelerator (silicon + HBM + board + host share + network + rack + PSU
+ cooling share), not the die alone.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace

SECONDS_PER_YEAR = 365.25 * 24 * 3600


def _check(name, value, lo, hi, *, lo_inclusive=True, hi_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < lo or (value == lo and not lo_inclusive):
        raise ValueError(f"{name}={value} below allowed minimum {lo}")
    if value > hi or (value == hi and not hi_inclusive):
        raise ValueError(f"{name}={value} above allowed maximum {hi}")
    return float(value)


@dataclass(frozen=True)
class Model:
    """Transformer shape. active_params = params touched per token."""

    name: str
    active_params: float          # e.g. 7e9 dense, 10e9 for 70B-total MoE
    total_params: float           # >= active; capacity / residency basis
    layers: int
    hidden: int
    kv_bytes_per_position: float  # K+V, all layers, at stored precision
    context: int = 4096
    bytes_per_weight: float = 0.53  # FP4 0.5 + group scales ~6% (estimate)
    num_experts: int = 0            # 0 = dense
    top_k: int = 0                  # experts routed per token (MoE only)
    shared_frac_of_active: float = 0.25  # shared/attention frac of active
    routing_skew: float = 0.0       # 0 = uniform; >0 Zipf-like popularity

    def __post_init__(self):
        _check("active_params", self.active_params, 1e6, 1e13)
        _check("total_params", self.total_params, self.active_params, 1e13)
        _check("layers", self.layers, 1, 1000)
        _check("hidden", self.hidden, 64, 65536)
        _check("kv_bytes_per_position", self.kv_bytes_per_position, 0, 1e7)
        _check("context", self.context, 1, 10_000_000)
        _check("bytes_per_weight", self.bytes_per_weight, 0.1, 4.0)
        _check("num_experts", self.num_experts, 0, 100_000)
        if int(self.num_experts) != self.num_experts:
            raise ValueError("num_experts must be an integer")
        _check("top_k", self.top_k, 0, 100_000)
        if int(self.top_k) != self.top_k:
            raise ValueError("top_k must be an integer")
        if self.num_experts == 0 and self.top_k != 0:
            raise ValueError("dense model (num_experts=0) requires top_k=0")
        if self.num_experts > 0 and not 1 <= self.top_k <= self.num_experts:
            raise ValueError("MoE requires 1 <= top_k <= num_experts")
        _check("shared_frac_of_active", self.shared_frac_of_active, 0, 1)
        _check("routing_skew", self.routing_skew, 0, 4)

    @property
    def mac_per_token(self) -> float:
        return self.active_params + 2.0 * self.layers * self.hidden * self.context

    @property
    def weight_bytes_per_step(self) -> float:
        """Active-parameter weight bytes per decode step. For MoE this is
        NOT the streamed bytes (see touched_weight_bytes_per_step)."""
        return self.active_params * self.bytes_per_weight

    def expert_touch_frac(self, batch: int) -> float:
        """Fraction of the routed-expert pool touched in one decode step.

        Uniform routing (headline, conservative):
            frac = 1 - (1 - top_k/num_experts)**batch
        Skew > 0: popularity-sum approximation
            frac = mean_i(1 - (1-p_i)**(top_k*batch))
        with Zipf-like p_i as in simulator MoeSpec.popularity;
        labelled approximate. Dense models touch no expert pool: 0.
        """
        _check("batch", batch, 1, 1_000_000)
        if int(batch) != batch:
            raise ValueError("batch must be an integer")
        if self.num_experts == 0:
            return 0.0
        if self.routing_skew == 0:
            return 1.0 - (1.0 - self.top_k / self.num_experts) ** batch
        w = [1.0 / (i + 1) ** self.routing_skew
             for i in range(self.num_experts)]
        total = sum(w)
        draws = self.top_k * batch
        return sum(1.0 - (1.0 - wi / total) ** draws
                   for wi in w) / self.num_experts

    def touched_params_per_step(self, batch: int) -> float:
        """Params whose weight bytes are streamed in one decode step.

        Dense: active_params. MoE: shared params always, plus the
        touched fraction of the routed pool (total - shared). At large
        batch this approaches total_params, however small active is.
        """
        if self.num_experts == 0:
            _check("batch", batch, 1, 1_000_000)
            return float(self.active_params)
        shared = self.active_params * self.shared_frac_of_active
        frac = self.expert_touch_frac(batch)
        return shared + frac * (self.total_params - shared)

    def touched_weight_bytes_per_step(self, batch: int) -> float:
        return self.touched_params_per_step(batch) * self.bytes_per_weight

    @property
    def total_weight_bytes(self) -> float:
        return self.total_params * self.bytes_per_weight

    @property
    def kv_bytes_read_per_token(self) -> float:
        return self.context * self.kv_bytes_per_position


@dataclass(frozen=True)
class System:
    """One accelerator-equivalent, whole-system costed."""

    name: str
    mac_per_second: float         # peak MAC/s (TOPS = 2x this / 1e12)
    hbm_bandwidth: float          # bytes/s; 0 = SRAM-resident weights
    capex_gbp: float              # whole-system share, not die-only
    power_w: float                # full-load wall share incl host/network
    idle_power_frac: float = 0.25
    efficiency: float = 0.65      # achieved/peak MAC when compute-bound
    link_bandwidth: float = 0.0   # bytes/s inter-chip; 0 = ignore comms
    comms_bytes_per_token: float = 0.0
    min_step_seconds: float = 0.0  # latency floor per decode step
    sram_bytes: float = 0.0       # on-chip SRAM for residency accounting

    def __post_init__(self):
        _check("mac_per_second", self.mac_per_second, 1e9, 1e16)
        _check("hbm_bandwidth", self.hbm_bandwidth, 0, 1e14)
        _check("capex_gbp", self.capex_gbp, 1, 1e8)
        _check("power_w", self.power_w, 1, 1e6)
        _check("idle_power_frac", self.idle_power_frac, 0, 1)
        _check("efficiency", self.efficiency, 0, 1, lo_inclusive=False)
        _check("link_bandwidth", self.link_bandwidth, 0, 1e14)
        _check("comms_bytes_per_token", self.comms_bytes_per_token, 0, 1e9)
        _check("min_step_seconds", self.min_step_seconds, 0, 10)
        _check("sram_bytes", self.sram_bytes, 0, 1e12)


@dataclass(frozen=True)
class Economics:
    lifetime_years: float = 5.0
    utilisation: float = 0.70     # fraction of wall time productively busy
    electricity_gbp_per_kwh: float = 0.10   # wholesale scenario, not a quote
    pue: float = 1.15
    finance_factor: float = 1.0   # 1.0 = straight-line, no cost of capital
    opex_frac_per_year: float = 0.05  # maintenance/facility, frac of capex

    def __post_init__(self):
        _check("lifetime_years", self.lifetime_years, 0, 30, lo_inclusive=False)
        _check("utilisation", self.utilisation, 0, 1, lo_inclusive=False)
        _check("electricity_gbp_per_kwh", self.electricity_gbp_per_kwh, 0, 10)
        _check("pue", self.pue, 1.0, 3.0)
        _check("finance_factor", self.finance_factor, 0.5, 5.0)
        _check("opex_frac_per_year", self.opex_frac_per_year, 0, 1.0)


@dataclass(frozen=True)
class Result:
    model: str
    system: str
    batch: int
    tok_per_s: float              # at full occupancy, per accelerator-equiv
    bound: str
    ceilings: dict
    hw_pence_per_m: float
    energy_pence_per_m: float
    opex_pence_per_m: float

    @property
    def total_pence_per_m(self) -> float:
        return self.hw_pence_per_m + self.energy_pence_per_m + self.opex_pence_per_m

    @property
    def hw_share(self) -> float:
        t = self.total_pence_per_m
        return self.hw_pence_per_m / t if t else 0.0


def binding_ceilings(c: dict) -> dict:
    """Ceilings that can bind; ``*_only`` entries are diagnostics."""
    return {k: v for k, v in c.items() if not k.endswith("_only")}


def ceilings(model: Model, system: System, batch: int) -> dict:
    _check("batch", batch, 1, 1_000_000)
    if int(batch) != batch:
        raise ValueError("batch must be an integer")
    c = {"compute": system.mac_per_second * system.efficiency / model.mac_per_token}
    if system.hbm_bandwidth > 0:
        touched = model.touched_weight_bytes_per_step(batch)
        kv = model.kv_bytes_read_per_token
        # One HBM, summed traffic: weight bytes amortised over the
        # batch plus per-sequence KV re-reads, same bandwidth.
        c["hbm"] = system.hbm_bandwidth / (touched / batch + kv)
        c["weights_only"] = batch * system.hbm_bandwidth / touched
        if kv > 0:
            c["kv_only"] = system.hbm_bandwidth / kv
    if system.link_bandwidth > 0 and system.comms_bytes_per_token > 0:
        c["comms"] = system.link_bandwidth / system.comms_bytes_per_token
    if system.min_step_seconds > 0:
        c["latency"] = batch / system.min_step_seconds
    return c


def evaluate(model: Model, system: System, econ: Economics, batch: int,
             speculative_factor: float = 1.0) -> Result:
    """speculative_factor: net accepted-tokens multiplier after draft cost
    (1.0 = off; >1 only if acceptance beats the extra verify compute)."""
    _check("speculative_factor", speculative_factor, 0.1, 10.0)
    c = ceilings(model, system, batch)
    binding = binding_ceilings(c)
    bound = min(binding, key=binding.get)
    tok_s = c[bound] * speculative_factor
    lifetime_tokens = tok_s * econ.utilisation * econ.lifetime_years * SECONDS_PER_YEAR
    hw = system.capex_gbp * econ.finance_factor / lifetime_tokens * 1e8
    opex = (system.capex_gbp * econ.opex_frac_per_year * econ.lifetime_years
            / lifetime_tokens * 1e8)
    avg_power_kw = system.power_w / 1000.0 * (
        system.idle_power_frac
        + econ.utilisation * (1.0 - system.idle_power_frac))
    # tokens actually produced per hour at stated utilisation
    tokens_per_hour = tok_s * econ.utilisation * 3600.0
    energy = (avg_power_kw * econ.pue * econ.electricity_gbp_per_kwh
              / tokens_per_hour * 1e8)
    return Result(model.name, system.name, int(batch), tok_s, bound, c,
                  hw, energy, opex)


def weight_stream_compute_crossover(model: Model, system: System) -> float:
    """Weight-stream/compute crossover batch ONLY: where the
    weights_only diagnostic equals the compute ceiling, on an
    active-parameter weight basis. This is not the scheduler target
    and not where HBM stops binding (KV traffic shares the HBM);
    see saturation_batch. The old ~30-35 figure was this crossover
    misread as saturation."""
    if system.hbm_bandwidth == 0:
        return 1.0
    return (system.mac_per_second * system.efficiency / model.mac_per_token
            * model.weight_bytes_per_step / system.hbm_bandwidth)


# Backwards-compatible alias; documented as crossover only, above.
required_batch_to_saturate_compute = weight_stream_compute_crossover


def saturation_batch(model: Model, system: System, frac: float = 0.9) -> int:
    """Smallest integer batch reaching ``frac`` of the asymptotic
    ceiling min(compute, HBM_BW/(context*kv_bytes_per_position)).

    Throughput here is min(compute, hbm) (comms/latency ceilings are
    separate constraints, not batch-saturation physics). The MoE
    values are asymptote-chasing, not a scheduler recommendation:
    latency at those batches is absurd for most serving. Practical
    target cohort >=64, preferably 128 where latency allows.
    """
    _check("frac", frac, 0, 1, lo_inclusive=False)
    compute = (system.mac_per_second * system.efficiency
               / model.mac_per_token)
    kv = model.kv_bytes_read_per_token
    asymptote = compute
    if system.hbm_bandwidth > 0 and kv > 0:
        asymptote = min(compute, system.hbm_bandwidth / kv)
    target = frac * asymptote

    def throughput(batch: int) -> float:
        c = ceilings(model, system, batch)
        return min(c["compute"], c.get("hbm", math.inf))

    if throughput(1) >= target:
        return 1
    lo, hi = 1, 1_000_000
    if throughput(hi) < target:
        raise ValueError(
            f"frac={frac} of asymptote not reached by batch {hi}")
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if throughput(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def chips_for_sram_residency(model: Model, system: System,
                             usable_frac: float = 0.85) -> int:
    """Chips needed to hold all weights in aggregate on-chip SRAM.
    usable_frac leaves room for KV/activations/defect sparing."""
    _check("usable_frac", usable_frac, 0, 1, lo_inclusive=False)
    if system.sram_bytes <= 0:
        raise ValueError("system has no SRAM figure")
    return math.ceil(model.total_weight_bytes / (system.sram_bytes * usable_frac))


def mac_studio_reconciliation(capex_gbp=3799.0, tok_per_s=106.0, power_w=140.0,
                              lifetime_years=5.0,
                              electricity_gbp_per_kwh=0.25) -> dict:
    """Reconcile the remembered Mac Studio estimate. Inputs from memory
    23 Dec 2026: GBP3,799 whole unit, 106 tok/s (122 MLX), 140 W, 5 yr,
    continuous single-stream 7B. Electricity price was not recorded, so
    it is an explicit assumption here. Label: estimate, recheck before
    any purchase."""
    _check("capex_gbp", capex_gbp, 1, 1e7)
    _check("tok_per_s", tok_per_s, 0, 1e6, lo_inclusive=False)
    _check("power_w", power_w, 0, 1e5, lo_inclusive=False)
    _check("lifetime_years", lifetime_years, 0, 30, lo_inclusive=False)
    _check("electricity_gbp_per_kwh", electricity_gbp_per_kwh, 0, 10)
    tokens = tok_per_s * lifetime_years * SECONDS_PER_YEAR
    hw_p = capex_gbp / tokens * 1e8
    kwh = power_w / 1000.0 * lifetime_years * SECONDS_PER_YEAR / 3600.0
    energy_p = kwh * electricity_gbp_per_kwh / tokens * 1e8
    total = hw_p + energy_p
    return {"capex_gbp": capex_gbp, "tok_per_s": tok_per_s, "power_w": power_w,
            "lifetime_years": lifetime_years,
            "electricity_gbp_per_kwh": electricity_gbp_per_kwh,
            "lifetime_tokens": tokens, "hw_pence_per_m": hw_p,
            "energy_pence_per_m": energy_p, "total_pence_per_m": total,
            "hw_share": hw_p / total if total else 0.0}


# ---- Reference design point and scenarios (all parametric estimates) ----
# Tile: 256 FP4 MAC/cycle (16 subarrays x 16), 64 KiB weight SRAM + 16 KiB
# scratch. Cluster: 16 tiles + 1 F00-class controller. Chip: 64 clusters =
# 1024 tiles at 1.25 GHz -> 327.7 TMAC/s = 655 TOPS FP4, 80 MiB tile SRAM.
TILES_PER_CHIP = 1024
MAC_PER_TILE_PER_CYCLE = 256
CLOCK_HZ = 1.25e9
CHIP_MAC_PER_S = TILES_PER_CHIP * MAC_PER_TILE_PER_CYCLE * CLOCK_HZ
CHIP_SRAM_BYTES = TILES_PER_CHIP * 80 * 1024

MODELS = [
    Model("7B dense", 7e9, 7e9, layers=32, hidden=4096,
          kv_bytes_per_position=32 * 8 * 128 * 2),          # GQA FP8 KV
    Model("32B dense", 32e9, 32e9, layers=64, hidden=5120,
          kv_bytes_per_position=64 * 8 * 128 * 2),
    Model("70B dense", 70e9, 70e9, layers=80, hidden=8192,
          kv_bytes_per_position=80 * 8 * 128 * 2),
    # MoE structure 64 experts, top-2, shared 25% of active:
    # simulator-modelled for 70B/10B. Applying the same structure to
    # 200B/20B is a stated assumption, not simulator-validated.
    Model("MoE 70B total / 10B active", 10e9, 70e9, layers=48, hidden=6144,
          kv_bytes_per_position=48 * 8 * 128 * 2,
          num_experts=64, top_k=2),
    Model("MoE 200B total / 20B active", 20e9, 200e9, layers=64, hidden=8192,
          kv_bytes_per_position=64 * 8 * 128 * 2,
          num_experts=64, top_k=2),
]

def piranha_chip(capex_gbp: float, name: str) -> System:
    return System(name=name, mac_per_second=CHIP_MAC_PER_S,
                  hbm_bandwidth=3.0e12, capex_gbp=capex_gbp, power_w=450.0,
                  efficiency=0.65, sram_bytes=CHIP_SRAM_BYTES,
                  link_bandwidth=200e9, comms_bytes_per_token=0.0,
                  min_step_seconds=0.0005)

VOLUME_SCENARIOS = [
    piranha_chip(40000.0, "piranha low-volume GBP40k/chip-system"),
    piranha_chip(12000.0, "piranha volume GBP12k/chip-system"),
    piranha_chip(6000.0, "piranha high-volume GBP6k/chip-system"),
]

# Parametric GPU-class scenarios: NOT vendor prices or specs. They exist
# to show which (capex, power, effective MAC/s) combinations land where.
GPU_SCENARIOS = [
    System("GPU-class scenario A (GBP25k, 0.7kW, 250 TMAC/s eff-peak)",
           mac_per_second=250e12, hbm_bandwidth=3.0e12, capex_gbp=25000.0,
           power_w=700.0, efficiency=0.55, min_step_seconds=0.0005),
    System("GPU-class scenario B (GBP45k, 1.2kW, 650 TMAC/s)",
           mac_per_second=650e12, hbm_bandwidth=6.0e12, capex_gbp=45000.0,
           power_w=1200.0, efficiency=0.55, min_step_seconds=0.0005),
    System("GPU-class scenario C (GBP70k, 2.0kW, 1400 TMAC/s)",
           mac_per_second=1400e12, hbm_bandwidth=9.0e12, capex_gbp=70000.0,
           power_w=2000.0, efficiency=0.55, min_step_seconds=0.0005),
]

BASE_ECON = Economics()


def _fmt(x, nd=2):
    return f"{x:,.{nd}f}"


def results_markdown() -> str:
    out = []
    out.append("# Piranha datacentre — quantitative results (generated)\n")
    out.append("Generated by `token_cost_model.py --markdown`. Every figure is a "
               "parametric estimate on the stated basis; no vendor prices, no "
               "measured silicon. Whole-system capex per accelerator (silicon + "
               "HBM + board + host/network/rack/PSU/cooling share), never "
               "chip-only. Base economics: 5-year life, 70% utilisation, "
               "electricity 10p/kWh wholesale scenario, PUE 1.15, opex 5% of "
               "capex/year, straight-line amortisation. Context 4096, FP4 "
               "weights 0.53 B/weight incl. group scales, FP8 KV.\n")
    out.append("Basis corrections applied 23 Dec 2026 (simulator "
               "validation, SIMULATOR.md): weight streaming and KV "
               "re-reads share one HBM ceiling (traffic summed, not "
               "independent ceilings); MoE weight traffic is experts "
               "actually touched per step (64 experts, top-2, shared "
               "25% of active, uniform routing headline; skew 0.8 is "
               "a sensitivity row), not active parameters. The 64/2/"
               "25% structure is simulator-modelled for MoE 70B/10B; "
               "applying it to MoE 200B/20B is a stated assumption, "
               "not simulator-validated. Decode-only basis: prefill "
               "is not priced here -- prompt-heavy decode tok/s falls "
               "by roughly the prompt:output MAC share (SIMULATOR.md "
               "workload runs); pricing prefill needs a prompt:output "
               "mix input, next slice, not silently assumed. "
               "Efficiency 0.65 is the compute-ceiling assumption; "
               "achieved MAC efficiency at batch 64 is an output, "
               "HBM-bound (~0.23 7B / 0.55 70B per simulator), and is "
               "not lowered to fit HBM-bound cases.\n")

    out.append("## Reference chip\n")
    out.append(f"1024 tiles x 256 FP4 MAC/cycle x 1.25 GHz = "
               f"{CHIP_MAC_PER_S/1e12:.1f} TMAC/s = {2*CHIP_MAC_PER_S/1e12:.0f} "
               f"TOPS FP4 peak; tile SRAM aggregate "
               f"{CHIP_SRAM_BYTES/2**20:.0f} MiB; HBM 3 TB/s parametric; "
               f"450 W whole-system share; efficiency 0.65.\n")

    out.append("## Batch sensitivity — volume scenario (GBP12k/chip-system)\n")
    out.append("| model | batch | tok/s/chip-equiv | bound | hw p/M | energy p/M | opex p/M | total p/M |")
    out.append("|---|---:|---:|---|---:|---:|---:|---:|")
    sysv = VOLUME_SCENARIOS[1]
    for m in MODELS:
        for b in (1, 8, 32, 64, 128, 256):
            r = evaluate(m, sysv, BASE_ECON, b)
            out.append(f"| {m.name} | {b} | {_fmt(r.tok_per_s,0)} | {r.bound} | "
                       f"{_fmt(r.hw_pence_per_m)} | {_fmt(r.energy_pence_per_m)} | "
                       f"{_fmt(r.opex_pence_per_m)} | **{_fmt(r.total_pence_per_m)}** |")
    out.append("")
    out.append("Reading: batch 1 is HBM-bound (weight streaming) and "
               "roughly 3-30x dearer per token than batch 64 (MoE least, "
               "because batch 1 touches few experts; 70B dense most). "
               "At batch 64 every reference model is HBM-bound: weight "
               "bytes amortised over the batch plus per-sequence KV "
               "re-reads on the same 3 TB/s. 70B dense reaches the "
               "compute ceiling by batch 128; the others keep gaining "
               "towards their KV asymptote. Gains 64->128: 7B +10%, "
               "70B +18% (to compute), MoE 70/10 +32%, MoE 200/20 "
               "+47% -- MoE keeps gaining because touched-expert bytes "
               "amortise. Batching is the product; practical target "
               "cohort >=64, preferably 128 where latency allows.\n")
    out.append("MoE touch at batch 64 (uniform): touch fraction "
               f"{MODELS[3].expert_touch_frac(64):.3f} of the expert pool, "
               f"touched bytes {MODELS[3].touched_params_per_step(64)/MODELS[3].active_params:.2f}x "
               "the active-parameter figure; at batch 1 touched is "
               f"{MODELS[3].touched_params_per_step(1)/MODELS[3].active_params:.2f}x active "
               "(the old active-parameter model was pessimistic there). "
               "Routing skew 0.8 sensitivity (approximate popularity-sum): "
               f"MoE 70/10 batch 64 {_fmt(evaluate(replace(MODELS[3], routing_skew=0.8), sysv, BASE_ECON, 64).tok_per_s,0)} tok/s, "
               f"{_fmt(evaluate(replace(MODELS[3], routing_skew=0.8), sysv, BASE_ECON, 64).total_pence_per_m)} p/M -- "
               "skew helps because fewer experts are touched. Structural "
               "fixes (expert residency/replication, hot-expert SRAM, "
               "fewer/larger experts) beat batch for MoE; not booked "
               "until placement is simulated.\n")

    out.append("## Saturation batch and SRAM residency\n")
    out.append("| model | saturation batch (90% of asymptote) | weight-stream/compute crossover (diagnostic) | chips to hold all weights in SRAM | MAC/token incl attention |")
    out.append("|---|---:|---:|---:|---:|")
    for m in MODELS:
        out.append(f"| {m.name} | {saturation_batch(m, sysv)} | "
                   f"{weight_stream_compute_crossover(m, sysv):.0f} | "
                   f"{chips_for_sram_residency(m, sysv)} | {m.mac_per_token/1e9:.1f}B |")
    out.append("")
    out.append("Saturation batch = smallest batch reaching 90% of the "
               "asymptotic ceiling min(compute, HBM_BW/(context x KV "
               "bytes)). The crossover column is the old ~30-35 figure: "
               "where weight streaming alone would stop binding against "
               "compute -- a diagnostic, not the scheduler target, "
               "because KV traffic shares the HBM. 70B HBM/compute "
               "crossover is ~95 (compute binds from batch 128 in the "
               "table). The MoE saturation batches (830 / 1777) are "
               "asymptote-chasing, not a scheduler recommendation: "
               "latency there is absurd for most serving. SRAM "
               "residency at 85% usable SRAM removes touched-weight "
               "traffic from HBM (leaving the KV term) but needs many "
               "chips for capacity; residency wins on latency/"
               "determinism and small hot models/experts, not "
               "automatically on p/M.\n")

    out.append("## Volume / capex sensitivity (batch 64)\n")
    out.append("| scenario | " + " | ".join(m.name for m in MODELS) + " |")
    out.append("|---|" + "---:|" * len(MODELS))
    for s in VOLUME_SCENARIOS + GPU_SCENARIOS:
        cells = [_fmt(evaluate(m, s, BASE_ECON, 64).total_pence_per_m) for m in MODELS]
        out.append(f"| {s.name} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("Units: total pence per million tokens. GPU rows are parametric "
               "scenarios, not vendor prices/specs, and get the same "
               "shared-HBM / MoE-touch physics as piranha rows -- "
               "otherwise the comparison is rigged (scenario C 70B is "
               "HBM-bound under the corrected model).\n")

    out.append("## Utilisation and electricity sensitivity (70B dense, batch 64, volume)\n")
    out.append("| utilisation | elec 5p/kWh | elec 10p/kWh | elec 20p/kWh | elec 45p/kWh |")
    out.append("|---:|---:|---:|---:|---:|")
    m70 = MODELS[2]
    for u in (0.3, 0.5, 0.7, 0.9):
        cells = []
        for e in (0.05, 0.10, 0.20, 0.45):
            r = evaluate(m70, sysv, replace(BASE_ECON, utilisation=u,
                                            electricity_gbp_per_kwh=e), 64)
            cells.append(_fmt(r.total_pence_per_m))
        out.append(f"| {u:.0%} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("Hardware amortisation dominates at wholesale electricity; "
               "utilisation is the strongest lever after batch and capex. "
               "Energy only dominates when electricity is domestic-priced or "
               "capex is very cheap.\n")

    out.append("## Context sensitivity (7B dense, batch 64, volume) — KV wall\n")
    out.append("| context | tok/s/chip-equiv | bound | total p/M |")
    out.append("|---:|---:|---|---:|")
    for ctx in (1024, 4096, 16384, 32768, 131072):
        m = replace(MODELS[0], context=ctx)
        r = evaluate(m, sysv, BASE_ECON, 64)
        out.append(f"| {ctx} | {_fmt(r.tok_per_s,0)} | {r.bound} | {_fmt(r.total_pence_per_m)} |")
    out.append("")

    out.append("## Speculative decoding sensitivity (70B, batch 64, volume)\n")
    out.append("| net speculative factor | total p/M |")
    out.append("|---:|---:|")
    for f in (0.8, 1.0, 1.3, 1.6, 2.0):
        r = evaluate(m70, sysv, BASE_ECON, 64, speculative_factor=f)
        out.append(f"| {f} | {_fmt(r.total_pence_per_m)} |")
    out.append("")
    out.append("Net factor = accepted tokens per verify step divided by extra "
               "compute; below 1.0 speculation loses money. Estimate only.\n")

    out.append("## Mac Studio reconciliation (single-stream, whole unit)\n")
    out.append("Memory basis 23 Dec 2026: GBP3,799 whole unit, 106 tok/s "
               "(122 tok/s MLX), 140 W, 5 years continuous 7B. Electricity "
               "price was not recorded; shown parametrically. Estimate, "
               "recheck before any purchase.\n")
    out.append("| tok/s | elec p/kWh | hw p/M | energy p/M | total p/M | hw share |")
    out.append("|---:|---:|---:|---:|---:|---:|")
    for tps in (106.0, 122.0, 150.0):
        for e in (0.10, 0.25, 0.457):
            d = mac_studio_reconciliation(tok_per_s=tps,
                                          electricity_gbp_per_kwh=e)
            out.append(f"| {tps:.0f} | {e*100:.1f} | {_fmt(d['hw_pence_per_m'],1)} | "
                       f"{_fmt(d['energy_pence_per_m'],1)} | "
                       f"**{_fmt(d['total_pence_per_m'],1)}** | {d['hw_share']:.1%} |")
    out.append("")
    out.append("Reconciliation: the remembered ~28p/M with ~57.5% hardware / "
               "42.5% energy split is NOT reproduced by 106 tok/s at any "
               "plausible electricity price (that gives ~30-40p/M, hw share "
               "57% only at ~45.7p/kWh, where total is ~39.5p/M). ~28p/M "
               "total is reproduced by 122 tok/s at ~25p/kWh (split ~71/29) "
               "or 150 tok/s at ~45.7p/kWh (split ~57.5/42.5). So 28p/M is "
               "the right order for continuous single-stream 7B on that "
               "unit, but the exact split depends on unrecorded inputs; "
               "treat 28p/M as an estimate with basis above, not a "
               "measurement. Note also: this is batch-1 single-stream. A "
               "batched server workload on the same unit would be far "
               "cheaper per token until its compute/KV ceiling; the "
               "datacentre comparison must not claim all of that factor "
               "for custom silicon.\n")

    out.append("## Cloud reference\n")
    out.append("Jeff's Muse tokens: 2B for GBP18 (19 Dec 2026) = 0.9p/M; "
               "500M for GBP9 (9 Dec) = 1.8p/M. Task basis ~1p/M. Token mix "
               "(input/output/cached, model active size, subsidy) is "
               "unknown, so this is a price reference, not a cost "
               "measurement. On the corrected volume scenario at batch "
               "64, ~1p/M is below even 7B dense (1.65p/M) and needs "
               "batch ~256 plus high-volume capex (GBP6k, batch 256 "
               "~0.79p/M by scaling) or smaller-active models on these "
               "scenarios; 70B dense lands at 6.33p/M. That gap is the "
               "design target, stated plainly.\n")

    out.append("## Rack scaling (volume scenario, batch 64, 70B dense)\n")
    out.append("| unit | chips | peak TOPS FP4 | SRAM | power | capex scenario | tok/s |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    r = evaluate(m70, sysv, BASE_ECON, 64)
    for label, n in (("chip", 1), ("node", 8), ("rack", 128), ("pod", 1024)):
        out.append(f"| {label} | {n} | {2*CHIP_MAC_PER_S*n/1e12:,.0f} | "
                   f"{CHIP_SRAM_BYTES*n/2**30:.1f} GiB | {450*n/1000:.1f} kW | "
                   f"GBP{12000*n:,} | {_fmt(r.tok_per_s*n,0)} |")
    out.append("")
    out.append("Power is whole-system share per chip; rack PUE/cooling in "
               "economics, not in the kW column. Tok/s assumes interconnect "
               "does not bind; see DESIGN.md collectives budget.\n")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markdown", action="store_true", help="print RESULTS.md")
    ap.add_argument("--json", action="store_true", help="print headline JSON")
    args = ap.parse_args()
    if args.json:
        sysv = VOLUME_SCENARIOS[1]
        print(json.dumps({
            "chip_tmac_per_s": CHIP_MAC_PER_S / 1e12,
            "chip_tops_fp4": 2 * CHIP_MAC_PER_S / 1e12,
            "batch64_volume_pence_per_m": {
                m.name: evaluate(m, sysv, BASE_ECON, 64).total_pence_per_m
                for m in MODELS},
            "mac_studio_106tok_25p": mac_studio_reconciliation(),
        }, indent=2))
    else:
        print(results_markdown(), end="")


if __name__ == "__main__":
    main()
