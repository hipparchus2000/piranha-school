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
    ceilings, chips_for_sram_residency, evaluate,
    mac_studio_reconciliation, required_batch_to_saturate_compute,
)

M7, M70 = MODELS[0], MODELS[2]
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
        c1, c64 = ceilings(M70, SYS, 1), ceilings(M70, SYS, 64)
        self.assertAlmostEqual(c64["weights"] / c1["weights"], 64.0)
        self.assertAlmostEqual(c64["compute"], c1["compute"])
        self.assertAlmostEqual(c64["kv"], c1["kv"])

    def test_cost_falls_with_batch_then_plateaus(self):
        costs = [evaluate(M70, SYS, BASE_ECON, b).total_pence_per_m
                 for b in (1, 8, 32, 64, 256, 4096)]
        self.assertTrue(all(a >= b for a, b in zip(costs, costs[1:])))
        self.assertAlmostEqual(costs[-1], costs[-2])   # compute ceiling

    def test_saturation_batch_consistency(self):
        b = required_batch_to_saturate_compute(M70, SYS)
        c = ceilings(M70, SYS, max(1, math.ceil(b)))
        self.assertGreaterEqual(c["weights"], c["compute"] * 0.99)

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


if __name__ == "__main__":
    unittest.main()
