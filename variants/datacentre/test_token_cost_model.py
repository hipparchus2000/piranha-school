#!/usr/bin/env python3
"""Boundary tests for token_cost_model.

Recipe (Jeff): limit-1 / limit / limit+1 at each bound, ~3 seeded random
in-range, 2 above, 2 below, type boundaries. Run: python3 -m unittest -v
"""
import math
import random
import unittest
from dataclasses import replace

from token_cost_model import (
    BASE_ECON, MODELS, VOLUME_SCENARIOS, Economics, Model, System,
    binding_ceilings, ceilings, chips_for_sram_residency, evaluate,
    mac_studio_reconciliation, required_batch_to_saturate_compute,
    results_markdown, saturation_batch, weight_stream_compute_crossover,
)

M7, M70, MMOE = MODELS[0], MODELS[2], MODELS[3]
SYS = VOLUME_SCENARIOS[1]


class TestBounds(unittest.TestCase):
    def test_batch_bounds(self):
        for bad in (-1, 0, 1_000_001, 2_000_000):      # 2 below-ish, 2 above
            with self.assertRaises(ValueError):
                ceilings(M7, SYS, bad)
        ceilings(M7, SYS, 1)                            # limit
        ceilings(M7, SYS, 2)                            # limit+1
        ceilings(M7, SYS, 999_999)
        ceilings(M7, SYS, 1_000_000)
        with self.assertRaises(ValueError):
            ceilings(M7, SYS, 1.5)                      # non-integer
        with self.assertRaises(TypeError):
            ceilings(M7, SYS, "64")                     # type boundary
        with self.assertRaises(TypeError):
            ceilings(M7, SYS, True)                     # bool is not a batch

    def test_utilisation_bounds(self):
        for bad in (-0.1, 0.0, 1.0001, 2.0):
            with self.assertRaises(ValueError):
                replace(BASE_ECON, utilisation=bad)
        replace(BASE_ECON, utilisation=0.0001)
        replace(BASE_ECON, utilisation=0.9999)
        replace(BASE_ECON, utilisation=1.0)             # limit

    def test_efficiency_and_pue_bounds(self):
        for bad in (-0.1, 0.0, 1.0001, 2.0):
            with self.assertRaises(ValueError):
                replace(SYS, efficiency=bad)
        replace(SYS, efficiency=1.0)
        for bad in (0.5, 0.9999, 3.0001, 10.0):
            with self.assertRaises(ValueError):
                replace(BASE_ECON, pue=bad)
        replace(BASE_ECON, pue=1.0)
        replace(BASE_ECON, pue=3.0)

    def test_model_bounds(self):
        with self.assertRaises(ValueError):
            replace(M7, total_params=M7.active_params - 1)   # total < active
        replace(M7, total_params=M7.active_params)           # limit: dense
        for bad in (0, -1, 10_000_001, 20_000_000):
            with self.assertRaises(ValueError):
                replace(M7, context=bad)
        replace(M7, context=1)
        replace(M7, context=10_000_000)
        for bad in (0.0, 0.0999, 4.0001, 8.0):
            with self.assertRaises(ValueError):
                replace(M7, bytes_per_weight=bad)

    def test_nan_inf_and_types(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                replace(BASE_ECON, electricity_gbp_per_kwh=bad)
        with self.assertRaises(TypeError):
            replace(BASE_ECON, electricity_gbp_per_kwh="10p")
        with self.assertRaises(TypeError):
            Model("x", "7B", 7e9, 32, 4096, 65536)

    def test_speculative_factor_bounds(self):
        for bad in (0.0, 0.0999, 10.0001, 100.0):
            with self.assertRaises(ValueError):
                evaluate(M70, SYS, BASE_ECON, 64, speculative_factor=bad)
        evaluate(M70, SYS, BASE_ECON, 64, speculative_factor=0.1)
        evaluate(M70, SYS, BASE_ECON, 64, speculative_factor=10.0)


class TestPhysics(unittest.TestCase):
    def test_batch_amortises_weights_not_kv_or_compute(self):
        # Shared HBM: one binding hbm ceiling; weights_only/kv_only
        # are diagnostics. Batch amortises the weight term only.
        c1, c64 = ceilings(M70, SYS, 1), ceilings(M70, SYS, 64)
        self.assertAlmostEqual(
            c64["weights_only"] / c1["weights_only"], 64.0)
        self.assertAlmostEqual(c64["compute"], c1["compute"])
        self.assertAlmostEqual(c64["kv_only"], c1["kv_only"])
        self.assertNotIn("weights", c64)
        self.assertNotIn("kv", c64)
        self.assertNotIn("weights_only", binding_ceilings(c64))
        self.assertNotIn("kv_only", binding_ceilings(c64))
        # Summed traffic: hbm ceiling is below either diagnostic
        # when both weight and KV traffic matter.
        self.assertLess(c64["hbm"],
                        min(c64["weights_only"], c64["kv_only"]))

    def test_cost_falls_with_batch_then_plateaus(self):
        costs = [evaluate(M70, SYS, BASE_ECON, b).total_pence_per_m
                 for b in (1, 8, 32, 64, 256, 4096)]
        self.assertTrue(all(a >= b for a, b in zip(costs, costs[1:])))
        self.assertAlmostEqual(costs[-1], costs[-2])   # compute ceiling

    def test_saturation_batch_consistency(self):
        # Crossover (old function) is weights_only vs compute only.
        b = weight_stream_compute_crossover(M70, SYS)
        self.assertEqual(b, required_batch_to_saturate_compute(M70, SYS))
        c = ceilings(M70, SYS, max(1, math.ceil(b)))
        self.assertGreaterEqual(c["weights_only"], c["compute"] * 0.99)
        # Saturation batch reaches 90% of asymptote, and batch-1
        # does not (limit-1 / limit).
        for model, pinned in ((M7, 125), (MODELS[1], 285), (M70, 73),
                              (MMOE, 830), (MODELS[4], 1777)):
            sb = saturation_batch(model, SYS)
            self.assertEqual(sb, pinned, model.name)
            kv = model.kv_bytes_read_per_token
            asymptote = min(ceilings(model, SYS, sb)["compute"],
                            SYS.hbm_bandwidth / kv)
            at = min(ceilings(model, SYS, sb)["compute"],
                     ceilings(model, SYS, sb)["hbm"])
            below = min(ceilings(model, SYS, sb - 1)["compute"],
                        ceilings(model, SYS, sb - 1)["hbm"])
            self.assertGreaterEqual(at, 0.9 * asymptote)
            self.assertLess(below, 0.9 * asymptote)

    def test_saturation_batch_frac_bounds(self):
        for bad in (-0.1, 0.0, 1.0001, 2.0):       # 2 below, 2 above
            with self.assertRaises(ValueError):
                saturation_batch(M7, SYS, frac=bad)
        with self.assertRaises(TypeError):
            saturation_batch(M7, SYS, frac="0.9")
        self.assertEqual(saturation_batch(M70, SYS, frac=0.5),
                         saturation_batch(M70, SYS, frac=0.5))
        self.assertLess(saturation_batch(M7, SYS, frac=0.5),
                        saturation_batch(M7, SYS, frac=0.9))

    def test_seeded_random_monotonicity(self):
        rng = random.Random(20261223)
        for _ in range(3):                              # 3 seeded in-range
            active = rng.uniform(1e9, 1e11)
            m = Model("rand", active, active * rng.uniform(1, 5),
                      layers=rng.randint(8, 96), hidden=rng.choice(
                          [2048, 4096, 8192]),
                      kv_bytes_per_position=rng.uniform(1e4, 3e5),
                      context=rng.choice([1024, 4096, 16384]))
            lo = evaluate(m, SYS, BASE_ECON, 4).total_pence_per_m
            hi = evaluate(m, SYS, BASE_ECON, 256).total_pence_per_m
            self.assertGreaterEqual(lo, hi)
            dearer = evaluate(m, replace(SYS, capex_gbp=SYS.capex_gbp * 2),
                              BASE_ECON, 64).total_pence_per_m
            base = evaluate(m, SYS, BASE_ECON, 64).total_pence_per_m
            self.assertGreater(dearer, base)
            # Same shape as MoE (experts set): cost still falls
            # with batch as touched-expert bytes amortise.
            moe = replace(m, num_experts=64, top_k=2)
            self.assertGreaterEqual(
                evaluate(moe, SYS, BASE_ECON, 4).total_pence_per_m,
                evaluate(moe, SYS, BASE_ECON, 256).total_pence_per_m)

    def test_zero_electricity_zero_energy_cost(self):
        r = evaluate(M70, SYS, replace(BASE_ECON, electricity_gbp_per_kwh=0.0), 64)
        self.assertEqual(r.energy_pence_per_m, 0.0)
        self.assertGreater(r.hw_pence_per_m, 0.0)

    def test_hw_share_and_split_sum(self):
        r = evaluate(M70, SYS, BASE_ECON, 64)
        self.assertAlmostEqual(
            r.hw_pence_per_m + r.energy_pence_per_m + r.opex_pence_per_m,
            r.total_pence_per_m)
        self.assertTrue(0 < r.hw_share < 1)

    def test_sram_residency(self):
        self.assertEqual(chips_for_sram_residency(M7, SYS), 53)
        with self.assertRaises(ValueError):
            chips_for_sram_residency(M7, replace(SYS, sram_bytes=0))
        for bad in (0.0, -0.1, 1.0001, 2.0):
            with self.assertRaises(ValueError):
                chips_for_sram_residency(M7, SYS, usable_frac=bad)


class TestMacStudio(unittest.TestCase):
    def test_reconciliation_106tok_25p(self):
        d = mac_studio_reconciliation()
        self.assertAlmostEqual(d["hw_pence_per_m"], 22.7, places=1)
        self.assertAlmostEqual(d["total_pence_per_m"], 31.9, places=1)
        self.assertAlmostEqual(d["hw_share"], 0.712, places=3)

    def test_28p_split_needs_150tok_at_45p(self):
        d = mac_studio_reconciliation(tok_per_s=150.0,
                                      electricity_gbp_per_kwh=0.457)
        self.assertAlmostEqual(d["total_pence_per_m"], 28.0, delta=0.3)
        self.assertAlmostEqual(d["hw_share"], 0.575, delta=0.01)

    def test_bounds(self):
        for kw in ({"tok_per_s": 0}, {"tok_per_s": -1},
                   {"power_w": 0}, {"lifetime_years": 0}):
            with self.assertRaises(ValueError):
                mac_studio_reconciliation(**kw)



class TestSharedHbmAndMoeTouch(unittest.TestCase):
    """Simulator corrections applied 23 Dec 2026; pinned values from
    the corrections spec (independent arithmetic)."""

    def test_headline_batch64_pinned(self):
        pinned = [(MODELS[0], 9191, 1.65), (MODELS[1], 3741, 4.06),
                  (MODELS[2], 2399, 6.33), (MODELS[3], 3300, 4.60),
                  (MODELS[4], 1514, 10.02)]
        for model, tok_s, pence in pinned:
            r = evaluate(model, SYS, BASE_ECON, 64)
            self.assertAlmostEqual(r.tok_per_s, tok_s,
                                   delta=tok_s * 0.01, msg=model.name)
            self.assertAlmostEqual(r.total_pence_per_m, pence,
                                   delta=0.01, msg=model.name)
            self.assertEqual(r.bound, "hbm", model.name)
        # 70B plateau now at compute from batch 128.
        r128 = evaluate(M70, SYS, BASE_ECON, 128)
        self.assertEqual(r128.bound, "compute")
        self.assertAlmostEqual(r128.total_pence_per_m, 5.37, delta=0.01)

    def test_kv_zero_reduces_to_weights_only(self):
        m = replace(M7, kv_bytes_per_position=0)
        c = ceilings(m, SYS, 64)
        self.assertAlmostEqual(c["hbm"], c["weights_only"])
        self.assertNotIn("kv_only", c)

    def test_no_hbm_no_hbm_ceiling(self):
        c = ceilings(M7, replace(SYS, hbm_bandwidth=0), 64)
        self.assertNotIn("hbm", c)
        self.assertNotIn("weights_only", c)
        self.assertNotIn("kv_only", c)

    def test_touch_fraction_pinned(self):
        self.assertAlmostEqual(MMOE.expert_touch_frac(1), 0.031, delta=0.001)
        self.assertAlmostEqual(MMOE.expert_touch_frac(64), 0.869, delta=0.001)
        self.assertAlmostEqual(MMOE.expert_touch_frac(256), 1.000, delta=0.001)
        self.assertAlmostEqual(
            MMOE.touched_params_per_step(1) / MMOE.active_params,
            0.46, delta=0.01)
        self.assertAlmostEqual(
            MMOE.touched_params_per_step(64) / MMOE.active_params,
            6.12, delta=0.01)
        # Batch 1 MoE reverses: cheaper than old model said.
        self.assertAlmostEqual(
            evaluate(MMOE, SYS, BASE_ECON, 1).tok_per_s, 1054, delta=11)

    def test_dense_touched_is_active(self):
        for b in (1, 64, 256):
            self.assertEqual(M7.touched_params_per_step(b),
                             float(M7.active_params))
            self.assertEqual(M7.expert_touch_frac(b), 0.0)

    def test_top_k_all_experts_touches_all(self):
        m = replace(MMOE, top_k=MMOE.num_experts)
        for b in (1, 2, 64):
            self.assertAlmostEqual(m.expert_touch_frac(b), 1.0)

    def test_skew_sensitivity(self):
        skewed = replace(MMOE, routing_skew=0.8)
        frac = skewed.expert_touch_frac(64)
        self.assertAlmostEqual(frac, 0.71, delta=0.01)
        self.assertLess(frac, MMOE.expert_touch_frac(64))
        r = evaluate(skewed, SYS, BASE_ECON, 64)
        self.assertAlmostEqual(r.tok_per_s, 3660, delta=37)
        self.assertAlmostEqual(r.total_pence_per_m, 4.15, delta=0.02)

    def test_moe_field_bounds(self):
        # experts: 0 (dense) or 1..100000, integer
        replace(M7, num_experts=0)
        replace(MMOE, num_experts=1, top_k=1)
        replace(MMOE, num_experts=100_000, top_k=2)
        for bad in (-1, -100, 100_001, 200_000):
            with self.assertRaises(ValueError):
                replace(MMOE, num_experts=bad)
        with self.assertRaises(ValueError):
            replace(MMOE, num_experts=64.5)
        with self.assertRaises(TypeError):
            replace(MMOE, num_experts="64")
        with self.assertRaises(TypeError):
            replace(MMOE, num_experts=True)
        # top_k: dense requires 0; MoE 1..experts
        with self.assertRaises(ValueError):
            replace(M7, top_k=1)
        for bad in (0, -1, 65, 1000):
            with self.assertRaises(ValueError):
                replace(MMOE, top_k=bad)
        replace(MMOE, top_k=1)
        replace(MMOE, top_k=64)
        # shared_frac 0..1, skew 0..4 (limit-1/limit/limit+1 style)
        for bad in (-0.1, -1.0, 1.0001, 2.0):
            with self.assertRaises(ValueError):
                replace(MMOE, shared_frac_of_active=bad)
        replace(MMOE, shared_frac_of_active=0.0)
        replace(MMOE, shared_frac_of_active=1.0)
        for bad in (-0.1, -1.0, 4.0001, 8.0):
            with self.assertRaises(ValueError):
                replace(MMOE, routing_skew=bad)
        replace(MMOE, routing_skew=0.0)
        replace(MMOE, routing_skew=4.0)

    def test_results_markdown_deterministic_revised(self):
        md = results_markdown()
        self.assertEqual(md, results_markdown())
        for headline in ("**1.65**", "**6.33**", "**4.60**"):
            self.assertIn(headline, md)
        self.assertNotIn("**1.36**", md)
        self.assertNotIn("**2.04**", md)
        self.assertIn("Decode-only basis", md)
        self.assertIn("not simulator-validated", md)


if __name__ == "__main__":
    unittest.main()
