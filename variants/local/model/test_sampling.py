#!/usr/bin/env python3
import math
import random
import unittest

import sampling as s
from qwen25 import TOKENIZER_LEN, VOCAB_ROWS


class TestRNG(unittest.TestCase):
    def test_splitmix64_known_vectors(self):
        # Reference stream for seed 0 (SplitMix64 spec values).
        rng = s.SplitMix64(0)
        self.assertEqual([rng.next_u64() for _ in range(3)],
                         [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4,
                          0x06C45D188009454F])
        self.assertEqual(rng.draws, 3)

    def test_seed_masked_and_float_range(self):
        a, b = s.SplitMix64(-1), s.SplitMix64((1 << 64) - 1)
        self.assertEqual([a.next_u64() for _ in range(5)],
                         [b.next_u64() for _ in range(5)])
        rng = s.SplitMix64(12345)
        vals = [rng.next_float() for _ in range(2000)]
        self.assertTrue(all(0.0 <= v < 1.0 for v in vals))
        self.assertAlmostEqual(sum(vals) / len(vals), 0.5, delta=0.03)
        with self.assertRaises(TypeError):
            s.SplitMix64(True)


class TestParams(unittest.TestCase):
    def test_boundaries(self):
        s.SamplingParams(temperature=0.0, top_p=1.0, top_k=0)
        s.SamplingParams(temperature=1e-9, top_p=1e-9, top_k=1)
        for kw in ({"temperature": -0.1}, {"top_p": 0.0},
                   {"top_p": 1.0001}, {"top_k": -1},
                   {"temperature": math.inf}, {"top_p": math.nan}):
            with self.assertRaises(ValueError, msg=str(kw)):
                s.SamplingParams(**kw)
        with self.assertRaises(TypeError):
            s.SamplingParams(top_k=1.5)

    def test_wire_roundtrip_and_bounds(self):
        p = s.SamplingParams.from_set_params_wire(0, 256)
        self.assertTrue(p.greedy)
        self.assertEqual(p.top_p, 1.0)
        p = s.SamplingParams.from_set_params_wire(179, 230)
        self.assertAlmostEqual(p.temperature, 179 / 256)
        self.assertEqual(p.to_set_params_wire(), (179, 230))
        self.assertEqual(
            s.SamplingParams(temperature=0.7, top_p=0.9)
            .to_set_params_wire(), (179, 230))
        with self.assertRaises(ValueError):
            s.SamplingParams.from_set_params_wire(0, 0)
        with self.assertRaises(ValueError):
            s.SamplingParams.from_set_params_wire(65536, 256)
        with self.assertRaises(ValueError):
            s.SamplingParams(temperature=300.0).to_set_params_wire()
        with self.assertRaises(ValueError):
            s.SamplingParams(top_p=0.001).to_set_params_wire()


class TestDistribution(unittest.TestCase):
    def test_greedy_argmax_and_ties(self):
        self.assertEqual(s.distribution([1.0, 3.0, 3.0, 2.0]), [(1, 1.0)])
        r = s.sample([1.0, 3.0, 3.0])
        self.assertEqual((r.token_id, r.logprob, r.candidates), (1, 0.0, 1))
        self.assertLess(r.logprob_full, 0.0)

    def test_temperature_softmax_exact(self):
        dist = dict(s.distribution(
            [0.0, math.log(2.0)],
            s.SamplingParams(temperature=1.0)))
        self.assertAlmostEqual(dist[0], 1 / 3)
        self.assertAlmostEqual(dist[1], 2 / 3)
        # Halving temperature squares the odds.
        dist = dict(s.distribution(
            [0.0, math.log(2.0)],
            s.SamplingParams(temperature=0.5)))
        self.assertAlmostEqual(dist[1], 4 / 5)

    def test_top_k(self):
        dist = s.distribution([5.0, 1.0, 4.0, 2.0],
                              s.SamplingParams(temperature=1.0, top_k=2))
        self.assertEqual([i for i, _ in dist], [0, 2])
        self.assertAlmostEqual(sum(p for _, p in dist), 1.0)
        # top_k larger than vocab is a no-op; top_k=1 is argmax.
        self.assertEqual(len(s.distribution(
            [1.0, 2.0], s.SamplingParams(temperature=1.0, top_k=99))), 2)
        self.assertEqual(s.sample(
            [1.0, 2.0], s.SamplingParams(temperature=1.0, top_k=1)
        ).token_id, 1)

    def test_top_p_nucleus(self):
        # probs 0.5/0.25/0.125/0.125: top_p=0.7 keeps first two.
        logits = [math.log(p) for p in (0.5, 0.25, 0.125, 0.125)]
        dist = s.distribution(logits, s.SamplingParams(
            temperature=1.0, top_p=0.7))
        self.assertEqual([i for i, _ in dist], [0, 1])
        self.assertAlmostEqual(dist[0][1], 0.5 / 0.75)
        # Boundary: cumulative exactly reaching top_p stops there.
        dist = s.distribution(logits, s.SamplingParams(
            temperature=1.0, top_p=0.75))
        self.assertEqual([i for i, _ in dist], [0, 1])
        # Tiny top_p still keeps the top token.
        dist = s.distribution(logits, s.SamplingParams(
            temperature=1.0, top_p=1e-9))
        self.assertEqual([i for i, _ in dist], [0])
        self.assertEqual(dist[0][1], 1.0)

    def test_top_k_then_top_p_order(self):
        logits = [math.log(p) for p in (0.4, 0.3, 0.2, 0.1)]
        dist = s.distribution(logits, s.SamplingParams(
            temperature=1.0, top_k=3, top_p=0.8))
        # After top-k renormalise (0.444/0.333/0.222), nucleus 0.8
        # needs all three; applying top-p first would keep two.
        self.assertEqual([i for i, _ in dist], [0, 1, 2])

    def test_padding_rows_masked(self):
        logits = [0.0] * VOCAB_ROWS
        logits[42] = 1.0
        logits[TOKENIZER_LEN] = 1e9        # first padding row
        logits[VOCAB_ROWS - 1] = 1e9
        self.assertEqual(s.sample(logits).token_id, 42)
        dist = s.distribution(logits, s.SamplingParams(temperature=1.0))
        self.assertTrue(all(i < TOKENIZER_LEN for i, _ in dist))
        self.assertEqual(dist[0][0], 42)

    def test_minus_inf_mask_and_rejects(self):
        dist = s.distribution([0.0, -math.inf, 0.0],
                              s.SamplingParams(temperature=1.0))
        self.assertEqual([i for i, _ in dist], [0, 2])
        for bad in ([], [math.nan], [math.inf], [-math.inf, -math.inf],
                    ["x"]):
            with self.assertRaises((ValueError, TypeError), msg=str(bad)):
                s.sample(bad, s.SamplingParams(temperature=1.0))
        with self.assertRaises(ValueError):
            s.sample([1.0, 2.0], valid_len=3)
        with self.assertRaises(ValueError):
            s.sample([1.0, 2.0], valid_len=0)


class TestSampling(unittest.TestCase):
    def test_seeded_reproducible_and_stream(self):
        logits = [float(i % 7) for i in range(50)]
        p = s.SamplingParams(temperature=0.8, top_p=0.95, seed=7)
        self.assertEqual(s.sample(logits, p), s.sample(logits, p))
        a, b = s.Sampler(p), s.Sampler(p)
        seq_a = [a.sample(logits).token_id for _ in range(20)]
        seq_b = [b.sample(logits).token_id for _ in range(20)]
        self.assertEqual(seq_a, seq_b)
        self.assertGreater(len(set(seq_a)), 1)
        a.reseed()
        self.assertEqual([a.sample(logits).token_id for _ in range(20)],
                         seq_a)

    def test_greedy_consumes_no_rng(self):
        sampler = s.Sampler(s.SamplingParams(temperature=0.0, seed=3))
        sampler.sample([1.0, 2.0])
        self.assertEqual(sampler.rng.draws, 0)

    def test_empirical_distribution(self):
        # Seeded, so exact counts are stable; tolerance is wide.
        p = s.SamplingParams(temperature=1.0, seed=99)
        sampler = s.Sampler(p)
        logits = [math.log(0.7), math.log(0.3)]
        n = 4000
        hits = sum(1 for _ in range(n)
                   if sampler.sample(logits).token_id == 0)
        self.assertAlmostEqual(hits / n, 0.7, delta=0.03)

    def test_randomised_invariants(self):
        rng = random.Random(20261223)
        for trial in range(300):
            n = rng.choice([1, 2, 3, 17, 256])
            logits = [rng.gauss(0, 3) for _ in range(n)]
            p = s.SamplingParams(
                temperature=rng.choice([0.0, 0.1, 0.7, 1.0, 2.5]),
                top_k=rng.choice([0, 1, 2, 5, 1000]),
                top_p=rng.choice([1.0, 0.9, 0.5, 0.01]),
                seed=trial)
            dist = s.distribution(logits, p)
            self.assertAlmostEqual(sum(v for _, v in dist), 1.0,
                                   places=9)
            self.assertTrue(all(v > 0 for _, v in dist))
            r = s.sample(logits, p)
            self.assertIn(r.token_id, [i for i, _ in dist])
            self.assertAlmostEqual(math.exp(r.logprob), r.prob)
            self.assertLessEqual(r.logprob_full, 0.0)
            if p.greedy or p.top_k == 1:
                self.assertEqual(r.token_id,
                                 max(range(n), key=lambda i: logits[i]))


if __name__ == "__main__":
    unittest.main()
