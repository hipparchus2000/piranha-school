#!/usr/bin/env python3
"""Tests for simulator.py: analytic convergence under analytic
assumptions, the corrections where assumptions fail (shared HBM, MoE
touch/imbalance, cohort underfill, prefill share), and boundaries.

Recipe (Jeff): limit-1/limit/limit+1, ~3 seeded random in-range,
2 above, 2 below, type boundaries. Workloads are kept small so the
suite runs in seconds; the full sweeps live in SIMULATOR.md.
Run from this directory: python3 -m unittest test_simulator -v
"""
import math
import random
import unittest
from dataclasses import replace

import simulator as sim
from token_cost_model import (MODELS, VOLUME_SCENARIOS,
                              binding_ceilings, ceilings)

SMALL = sim.Workload(n_requests=128, arrival_rate=10_000.0,
                     prompt_tokens=3840, output_tokens=128)
STEADY7 = sim.dense_cfg(0, charge_prefill=False)


class TestAnalyticConvergence(unittest.TestCase):
    """When every analytic assumption is forced to hold -- full cohort,
    fixed context, no prefill charge, shared HBM (the corrected
    analytic basis), inner efficiency = analytic 0.65 -- the
    simulator must reproduce the analytic ceiling. This is the
    validation anchor: divergence elsewhere is then attributable to
    the named assumption, not simulator error."""

    def test_converges_to_analytic_when_assumptions_hold(self):
        for idx in (0, 2):
            cfg = sim.dense_cfg(idx, charge_prefill=False,
                                shared_hbm=True, inner_efficiency=0.65,
                                context_cap=4096)
            r = sim.analytic_comparison(cfg, SMALL)
            self.assertAlmostEqual(r["sim_over_analytic"], 1.0, delta=0.05,
                                   msg=f"model {MODELS[idx].name}")

    def test_shared_hbm_is_a_real_correction(self):
        # Weight streaming + KV re-reads share one HBM: times add.
        # At batch 64 both are significant for 7B and 70B. The
        # pre-correction analytic max-of-ceilings was optimistic by
        # 0.82-0.85x; the corrected analytic model now agrees with
        # the simulator (9,191 vs sim 9,187 tok/s steady-state).
        for idx in (0, 2):
            shared = sim.simulate(
                sim.dense_cfg(idx, charge_prefill=False), SMALL)
            indep = sim.simulate(
                sim.dense_cfg(idx, charge_prefill=False,
                              shared_hbm=False), SMALL)
            self.assertLess(shared["decode_tok_per_s"],
                            indep["decode_tok_per_s"])
        r = sim.analytic_comparison(STEADY7, SMALL)
        self.assertGreater(r["sim_over_analytic"], 0.9)
        self.assertLess(r["sim_over_analytic"], 1.1)
        self.assertEqual(r["analytic_bound"], "hbm")

    def test_step_time_shared_vs_independent(self):
        rng = random.Random(1)
        contexts = [4096] * 64
        shared = sim.step_time(STEADY7, contexts, 0, rng)
        indep = sim.step_time(replace(STEADY7, shared_hbm=False),
                              contexts, 0, rng)
        self.assertAlmostEqual(shared["hbm_s"],
                               shared["weight_s"] + shared["kv_s"])
        self.assertAlmostEqual(indep["hbm_s"],
                               max(indep["weight_s"], indep["kv_s"]))
        self.assertGreater(shared["total_s"], indep["total_s"])


class TestCohortQueue(unittest.TestCase):
    def test_underfilled_cohort_is_arrival_limited(self):
        # Same silicon, sparse arrivals: throughput collapses to the
        # arrival rate however large max_batch is.
        sparse = sim.Workload(n_requests=16, arrival_rate=0.5,
                              prompt_tokens=512, output_tokens=64)
        r = sim.simulate(sim.dense_cfg(0), sparse)
        self.assertLess(r["mean_batch"], 4)
        self.assertGreater(r["idle_s"], 0)
        # Offered decode load is 0.5 req/s * 64 tok = 32 tok/s.
        self.assertLess(r["decode_tok_per_s"], 64)

    def test_admission_hold_trades_latency_for_fill(self):
        # Moderate arrivals: holding to fill the cohort raises mean
        # batch; the cost is queueing latency. Directional check on a
        # seeded workload.
        w = sim.Workload(n_requests=64, arrival_rate=30.0,
                         prompt_tokens=512, output_tokens=128)
        no_hold = sim.simulate(sim.dense_cfg(0, max_batch=32), w)
        hold = sim.simulate(
            sim.dense_cfg(0, max_batch=32, admission_hold_s=0.5), w)
        self.assertGreaterEqual(hold["mean_batch"], no_hold["mean_batch"])

    def test_batch_sweep_saturates(self):
        rows = sim.batch_sweep(STEADY7, SMALL, batches=(1, 8, 64))
        tps = [r["sim_tok_per_s"] for r in rows]
        self.assertTrue(tps[0] < tps[1] < tps[2])
        self.assertEqual(sim.saturation_batch(rows, frac=0.9), 64)
        self.assertIsNone(sim.saturation_batch([]))
        with self.assertRaises(ValueError):
            sim.saturation_batch(rows, frac=0)
        with self.assertRaises(ValueError):
            sim.saturation_batch(rows, frac=1.1)

    def test_prefill_charge_reduces_decode_throughput(self):
        w = sim.Workload(n_requests=32, arrival_rate=10_000.0,
                         prompt_tokens=2048, output_tokens=128)
        charged = sim.simulate(sim.dense_cfg(2), w)
        free = sim.simulate(sim.dense_cfg(2, charge_prefill=False), w)
        self.assertLess(charged["decode_tok_per_s"],
                        free["decode_tok_per_s"])
        # Total tokens (prompt+decode) is the fairer figure when
        # prefill is charged.
        self.assertGreater(charged["total_tok_per_s"],
                           charged["decode_tok_per_s"])
        self.assertEqual(charged["prefill_tokens"], 32 * 2048)

    def test_deterministic_given_seed(self):
        a = sim.simulate(sim.moe_cfg(moe=sim.MoeSpec(skew=0.8)), SMALL)
        b = sim.simulate(sim.moe_cfg(moe=sim.MoeSpec(skew=0.8)), SMALL)
        self.assertEqual(a["decode_tok_per_s"], b["decode_tok_per_s"])
        self.assertEqual(a["mean_touch_fraction"],
                         b["mean_touch_fraction"])


class TestMoe(unittest.TestCase):
    def test_expected_touch_fraction(self):
        self.assertAlmostEqual(sim.expected_touch_fraction(64, 1, 2),
                               2 / 64)
        self.assertGreater(sim.expected_touch_fraction(64, 64, 2), 0.85)
        self.assertGreater(sim.expected_touch_fraction(64, 256, 2), 0.999)
        # Monotone in batch.
        fracs = [sim.expected_touch_fraction(64, b, 2)
                 for b in (1, 8, 32, 64, 256)]
        self.assertTrue(all(x < y for x, y in zip(fracs, fracs[1:])))
        for bad in ((0, 64, 2), (64, 0, 2), (64, 64, 65)):
            with self.assertRaises(ValueError):
                sim.expected_touch_fraction(*bad)

    def test_touch_bytes_vs_analytic_active(self):
        # The analytic caveat, quantified: at batch 64 uniform top-2/64
        # routing touches ~87% of experts, so streamed expert bytes are
        # ~6x the analytic active-parameter figure on one equiv.
        moe, model = sim.MoeSpec(), MODELS[3]
        frac = sim.expected_touch_fraction(64, 64, 2)
        touched = moe.shared_params(model) + frac * (
            model.total_params - moe.shared_params(model))
        self.assertGreater(touched / model.active_params, 5.0)
        # At batch 1 the analytic figure is pessimistic instead.
        frac1 = sim.expected_touch_fraction(64, 1, 2)
        touched1 = moe.shared_params(model) + frac1 * (
            model.total_params - moe.shared_params(model))
        self.assertLess(touched1 / model.active_params, 1.0)

    def test_routing_imbalance_and_skew(self):
        rng = random.Random(20261223)
        uni = [sim.moe_step_factors(sim.MoeSpec(), 64, rng)
               for _ in range(20)]
        skew = [sim.moe_step_factors(sim.MoeSpec(skew=0.8), 64, rng)
                for _ in range(20)]
        mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)
        # Skew touches fewer experts (HBM win) at higher imbalance.
        self.assertLess(mean(skew, "touch_fraction"),
                        mean(uni, "touch_fraction"))
        self.assertGreater(mean(skew, "expert_imbalance"),
                           mean(uni, "expert_imbalance"))
        # Partition imbalance is far tamer than expert imbalance.
        self.assertLess(mean(uni, "imbalance"),
                        mean(uni, "expert_imbalance"))
        self.assertGreaterEqual(mean(uni, "imbalance"), 1.0)

    def test_moe_sim_matches_corrected_analytic_at_batch64(self):
        # Analytic now charges expected expert touch (uniform
        # headline 3,300 tok/s); sim with skew 0.8 touches fewer
        # experts (~3,645), so sim/analytic is ~1.1, not the
        # pre-correction 0.49.
        r = sim.analytic_comparison(
            sim.moe_cfg(moe=sim.MoeSpec(skew=0.8), charge_prefill=False),
            SMALL)
        self.assertGreater(r["sim_over_analytic"], 0.9)
        self.assertLess(r["sim_over_analytic"], 1.3)
        self.assertEqual(r["analytic_bound"], "hbm")
        self.assertIsNotNone(r["sim"]["mean_touch_fraction"])
        self.assertGreater(r["sim"]["mean_touch_fraction"], 0.5)


class TestCeilingsAndSensitivity(unittest.TestCase):
    def test_kv_context_ceiling(self):
        short = sim.simulate(STEADY7, replace(SMALL, prompt_tokens=256))
        long = sim.simulate(STEADY7, replace(SMALL, prompt_tokens=16384))
        self.assertGreater(short["decode_tok_per_s"],
                           2 * long["decode_tok_per_s"])

    def test_latency_floor_binds_small_batch(self):
        cfg = sim.dense_cfg(0, charge_prefill=False, max_batch=1)
        base = sim.simulate(cfg, SMALL)
        floored = sim.simulate(
            replace(cfg, system=replace(cfg.system,
                                        min_step_seconds=0.010)), SMALL)
        self.assertLess(floored["decode_tok_per_s"],
                        base["decode_tok_per_s"])
        # 10 ms floor at batch 1 caps at 100 tok/s.
        self.assertLessEqual(floored["decode_tok_per_s"], 100.0)

    def test_comms_ceiling(self):
        cfg = STEADY7
        base = sim.simulate(cfg, SMALL)
        choked = sim.simulate(
            replace(cfg, system=replace(
                cfg.system,
                comms_bytes_per_token=50_000_000)), SMALL)
        self.assertLess(choked["decode_tok_per_s"],
                        base["decode_tok_per_s"] / 2)
        self.assertIn("comms", choked["bound_step_share"])

    def test_sensitivity_directions(self):
        s = sim.sensitivity(STEADY7, SMALL)
        self.assertEqual(s["base"]["ratio_to_base"], 1.0)
        self.assertAlmostEqual(s["hbm_x0.5"]["ratio_to_base"], 0.5,
                               delta=0.05)
        self.assertGreater(s["hbm_x2"]["ratio_to_base"], 1.5)
        self.assertGreater(s["shared_hbm_off"]["ratio_to_base"], 1.0)
        self.assertLess(s["context_prompt_8192"]["ratio_to_base"], 1.0)
        self.assertGreater(s["context_prompt_256"]["ratio_to_base"], 1.0)
        self.assertLessEqual(s["overhead_2us_per_layer"]["ratio_to_base"],
                             1.0)

    def test_efficiency_is_output_not_input(self):
        # KV/HBM-bound 7B at batch 64: achieved MAC efficiency is far
        # below the 0.85 inner efficiency and below analytic 0.65 --
        # the array is starved by HBM, which is the finding.
        r = sim.simulate(STEADY7, SMALL)
        self.assertLess(r["achieved_efficiency_wall"], 0.4)
        self.assertGreater(r["mean_batch"], 60)


class TestBoundaries(unittest.TestCase):
    def test_workload_bounds(self):
        for kw in ({"n_requests": 0}, {"n_requests": -1},
                   {"arrival_rate": 0}, {"arrival_rate": -1},
                   {"prompt_tokens": 0}, {"output_tokens": 0},
                   {"length_cv": -0.1}, {"length_cv": 3.1}):
            with self.assertRaises(ValueError):
                replace(sim.Workload(), **kw)
        replace(sim.Workload(), n_requests=1, arrival_rate=1e-9)
        with self.assertRaises(TypeError):
            replace(sim.Workload(), n_requests="32")
        with self.assertRaises(TypeError):
            replace(sim.Workload(), output_tokens=True)
        with self.assertRaises(ValueError):
            replace(sim.Workload(), arrival_rate=float("nan"))
        with self.assertRaises(ValueError):
            replace(sim.Workload(), arrival_rate=math.inf)

    def test_config_bounds(self):
        for kw in ({"max_batch": 0}, {"max_batch": -1},
                   {"inner_efficiency": 0}, {"inner_efficiency": 1.1},
                   {"prefill_chunk": 0}, {"admission_hold_s": -1},
                   {"moe_partitions": 0}):
            with self.assertRaises(ValueError):
                replace(sim.SimConfig(), **kw)
        replace(sim.SimConfig(), inner_efficiency=1.0, max_batch=1)
        with self.assertRaises(TypeError):
            replace(sim.SimConfig(), max_batch="64")

    def test_moe_spec_bounds(self):
        for kw in ({"num_experts": 0}, {"top_k": 0}, {"top_k": 65},
                   {"skew": -0.1}, {"skew": 4.1},
                   {"shared_frac_of_active": 1.1}):
            with self.assertRaises(ValueError):
                replace(sim.MoeSpec(), **kw)
        replace(sim.MoeSpec(), top_k=64)   # limit: all experts
        replace(sim.MoeSpec(), skew=0.0)

    def test_seeded_random_workloads_complete(self):
        rng = random.Random(20261223)
        for _ in range(3):  # 3 seeded in-range workloads
            w = sim.Workload(
                n_requests=rng.choice([8, 16, 32]),
                arrival_rate=rng.choice([1.0, 10.0, 1000.0]),
                prompt_tokens=rng.choice([128, 1024, 4096]),
                output_tokens=rng.choice([16, 64, 256]),
                length_cv=rng.choice([0.0, 0.5]),
                seed=rng.randrange(1 << 30))
            cfg = sim.dense_cfg(rng.choice([0, 2]),
                                max_batch=rng.choice([4, 16, 64]))
            r = sim.simulate(cfg, w)
            self.assertEqual(r["requests"], w.n_requests)
            self.assertGreater(r["decode_tokens"], 0)
            self.assertGreater(r["makespan_s"], 0)
            self.assertLessEqual(r["mean_batch"], cfg.max_batch + 1e-9)

    def test_analytic_ceilings_corrected(self):
        # Guard: corrected analytic headline (shared HBM), 7B batch 64.
        c = ceilings(MODELS[0], VOLUME_SCENARIOS[1], 64)
        self.assertAlmostEqual(min(binding_ceilings(c).values()),
                               9191, delta=10)


if __name__ == "__main__":
    unittest.main()
