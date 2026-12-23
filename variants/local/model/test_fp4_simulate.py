#!/usr/bin/env python3
import math
import os
import random
import struct
import unittest

import fp4_quality as fq
import gguf
import simulate as sim
from qwen25 import TOKENIZER_LEN
from sampling import SamplingParams

GGUF = os.environ.get("PIRANHA_QWEN_GGUF", "")


class TestCodecs(unittest.TestCase):
    def test_fp4_values_and_ties(self):
        self.assertEqual([fq.fp4_decode(c) for c in range(8)],
                         [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        self.assertEqual([fq.fp4_decode(c) for c in range(8, 16)],
                         [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
        # Ties to even magnitude index; saturation; -0 -> code 0.
        self.assertEqual(fq.fp4_encode(0.25), 0)
        self.assertEqual(fq.fp4_encode(0.75), 2)
        self.assertEqual(fq.fp4_encode(2.5), 4)
        self.assertEqual(fq.fp4_encode(100.0), 7)
        self.assertEqual(fq.fp4_encode(-100.0), 15)
        self.assertEqual(fq.fp4_encode(-0.0), 0)
        for c in range(16):
            if c != 8:
                self.assertEqual(fq.fp4_encode(fq.fp4_decode(c)), c)

    def test_fp8_e4m3(self):
        self.assertEqual(fq.fp8_e4m3_decode(0x38), 1.0)
        self.assertEqual(fq.fp8_e4m3_decode(0x7E), 448.0)
        self.assertTrue(math.isnan(fq.fp8_e4m3_decode(0x7F)))
        self.assertEqual(fq.fp8_e4m3_decode(0x01), 2.0 ** -9)
        for v in (0.0, 0.001, 0.02, 1.0, 3.3, 100.0, 448.0, 1e6):
            code = fq.fp8_e4m3_encode(v)
            self.assertNotEqual(code & 0x7F, 0x7F)
            if v <= 448:
                self.assertAlmostEqual(
                    fq.fp8_e4m3_decode(code), v,
                    delta=max(v * 0.07, 2.0 ** -9))
        self.assertEqual(fq.fp8_e4m3_encode(1e6), 0x7E)

    def test_quantisers_directed(self):
        self.assertEqual(fq.quantize_fp4_g32([0.0] * 32), [0.0] * 32)
        row = [6.0] + [0.0] * 31
        self.assertEqual(fq.quantize_fp4_g32(row)[0], 6.0)
        # Group boundary: second group has its own scale.
        row = [6.0] * 32 + [0.006] * 32
        out = fq.quantize_fp4_g32(row)
        self.assertAlmostEqual(out[32], 0.006, delta=0.001)
        out = fq.quantize_q8_g32([127.0] + [0.0] * 31)
        self.assertEqual(out[0], 127.0)
        self.assertEqual(fq.quantize_fp16([1.0, 0.1])[0], 1.0)

    def test_metrics_exact(self):
        m = fq.error_metrics([1.0, -1.0], [1.0, -1.0])
        self.assertEqual((m["mse"], m["cosine"], m["rel_frobenius"]),
                         (0.0, 1.0, 0.0))
        self.assertEqual(m["snr_db"], math.inf)
        m = fq.error_metrics([3.0, 4.0], [0.0, 0.0])
        self.assertAlmostEqual(m["rel_frobenius"], 1.0)
        self.assertAlmostEqual(m["rmse"], math.sqrt(12.5))

    def test_synthetic_ordering_and_proxy(self):
        rows = fq.synthetic_rows("gaussian", n_rows=32, width=256)
        res = fq.compare_rows(rows)
        self.assertLess(res["fp16"]["rel_frobenius"],
                        res["q8_g32"]["rel_frobenius"])
        self.assertLess(res["q8_g32"]["rel_frobenius"],
                        res["fp4_g32"]["rel_frobenius"])
        # FP4 g32 on Gaussian weights: ~10% relative error is the
        # measured behaviour, pin the band so format bugs show up.
        self.assertTrue(0.08 < res["fp4_g32"]["rel_frobenius"] < 0.14)
        proxy = fq.perplexity_proxy(rows)
        # Regression: shared seed between rows/activations once
        # collapsed this KL to ~1e-8; it must be ~1e-3 scale.
        self.assertGreater(proxy["fp4_g32"]["mean_kl_nats"], 1e-4)
        self.assertGreater(proxy["fp4_g32"]["ppl_ratio_proxy"], 1.0)
        self.assertLess(proxy["q8_g32"]["mean_kl_nats"],
                        proxy["fp4_g32"]["mean_kl_nats"])

    def test_randomised_error_bounds(self):
        rng = random.Random(5)
        for _ in range(50):
            row = [rng.gauss(0, 0.05) for _ in range(rng.choice(
                [1, 31, 32, 33, 896]))]
            for fmt in fq.FORMATS:
                out = fq.FORMATS[fmt][0](row)
                self.assertEqual(len(out), len(row))
                self.assertTrue(all(math.isfinite(v) for v in out))


class TestGGUFDequant(unittest.TestCase):
    """Synthetic blocks with known contents (layout self-checks)."""

    def test_q8_0_block(self):
        blk = struct.pack("<e", 0.5) + struct.pack(
            "<32b", *range(-16, 16))
        out = gguf.dequantize_block(gguf.GGML_Q8_0, blk, 32)
        self.assertEqual(out, [0.5 * q for q in range(-16, 16)])

    def test_q5_0_block(self):
        # d=1, high bits all set for first half only, low nibbles 0.
        blk = struct.pack("<eI", 1.0, 0x0000FFFF) + bytes(16)
        out = gguf.dequantize_block(gguf.GGML_Q5_0, blk, 32)
        self.assertEqual(out[:16], [0.0] * 16)    # q=16 -> 0
        self.assertEqual(out[16:], [-16.0] * 16)  # q=0

    def test_q4_k_block(self):
        # d=1, dmin=0, all sub-block scales 1, nibbles all 2.
        scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 0x11, 0x11, 0x11, 0x11])
        # j<4: scale=scales[j]=1, min=scales[j+4]=0.
        # j>=4: scale=(scales[j+4]&0xF)|((scales[j-4]>>6)<<4)=1,
        #       min=(scales[j+4]>>4)|((scales[j]>>6)<<4)=1 -> with
        #       dmin=0 the min term vanishes.
        blk = struct.pack("<ee", 1.0, 0.0) + scales + bytes([0x22] * 128)
        out = gguf.dequantize_block(gguf.GGML_Q4_K, blk, 256)
        self.assertEqual(out, [2.0] * 256)

    def test_q6_k_block(self):
        # d=1, scales all 1, q=32 everywhere -> zeros.
        # ql nibble 0, qh 2-bit parts 2 -> q = 0 | 2<<4 = 32.
        blk = bytes(128) + bytes([0xAA] * 64) + bytes([1] * 16) \
            + struct.pack("<e", 1.0)
        out = gguf.dequantize_block(gguf.GGML_Q6_K, blk, 256)
        self.assertEqual(out, [0.0] * 256)

    def test_unsupported_type(self):
        with self.assertRaises(ValueError):
            gguf.dequantize_block(99, b"\x00" * 64, 32)


@unittest.skipUnless(GGUF and os.path.exists(GGUF),
                     "set PIRANHA_QWEN_GGUF to a local Qwen2.5 GGUF")
class TestRealWeights(unittest.TestCase):
    def test_tied_embedding_cosine_validates_dequant(self):
        # output.weight (Q8_0) and token_embd.weight (Q5_0) are the
        # same tied matrix in the checkpoint; dequantised rows must
        # agree to ~0.999 cosine or a block layout is wrong.
        with gguf.GGUFFile(GGUF) as g:
            rows = [0, 100, 9707, 151644]
            a = g.dequantize_rows("token_embd.weight", rows)
            b = g.dequantize_rows("output.weight", rows)
        for x, y in zip(a, b):
            cos = sum(p * q for p, q in zip(x, y)) / math.sqrt(
                sum(p * p for p in x) * sum(q * q for q in y))
            self.assertGreater(cos, 0.998)

    def test_sample_and_compare(self):
        picked, prov = fp4_sample = fq.sample_gguf_rows(
            GGUF, rows_per_tensor=4)
        self.assertGreater(prov["weights_sampled"], 100_000)
        self.assertIn("NOT the FP16", prov["reference"])
        all_rows = [r for rows in picked.values() for r in rows]
        res = fq.compare_rows(all_rows)
        self.assertTrue(0.08 < res["fp4_g32"]["rel_frobenius"] < 0.15)
        self.assertLess(res["q8_g32"]["rel_frobenius"], 0.01)
        self.assertLess(res["fp16"]["rel_frobenius"], 0.001)


class TestSimulate(unittest.TestCase):
    def test_greedy_caller_logits_and_stop(self):
        # Logits always favour token 7, then EOS after it appears.
        def logits_fn(ctx):
            v = [0.0] * TOKENIZER_LEN
            v[151645 if 7 in ctx else 7] = 10.0
            return v
        s = sim.SimulatedSession(logits_fn=logits_fn)
        s.prompt([1, 2, 3])
        events = s.decode(10)
        self.assertEqual([e.token_id for e in events], [7, 151645])
        self.assertTrue(events[-1].is_stop)
        self.assertTrue(events[-1].is_final)
        self.assertEqual(events[0].source, "caller-logits")
        self.assertEqual(len(s.kv), 5)
        self.assertTrue(all(sim.check_event(e) for e in events))

    def test_padding_logits_never_sampled(self):
        def logits_fn(ctx):
            v = [0.0] * 151936
            v[151700] = 1e9
            v[5] = 1.0
            return v
        s = sim.SimulatedSession(
            logits_fn=logits_fn,
            params=SamplingParams(temperature=1.0, seed=1))
        s.prompt([1])
        for e in s.decode(5):
            self.assertLess(e.token_id, TOKENIZER_LEN)

    def test_synthetic_deterministic_and_labelled(self):
        def run():
            s = sim.SimulatedSession(
                params=SamplingParams(temperature=0.7, top_p=0.9,
                                      seed=42),
                vocab_len=256, stop_token_ids=(10,))
            s.prompt([72, 105])
            return [e.token_id for e in s.decode(8)]
        self.assertEqual(run(), run())
        s = sim.SimulatedSession(vocab_len=256, stop_token_ids=(10,))
        with self.assertRaises(ValueError):
            s.decode(1)                       # before prompt
        with self.assertRaises(ValueError):
            s.prompt([151665])                # padding row rejected
        s.prompt([1])
        ev = s.decode(1)[0]
        self.assertEqual(ev.source, "synthetic-logits")

    def test_capacity_and_reset(self):
        s = sim.SimulatedSession(context_capacity=4, vocab_len=256,
                                 stop_token_ids=(10,))
        with self.assertRaises(OverflowError):
            s.prompt([1, 2, 3, 4, 5])
        s.prompt([1, 2, 3])
        s.decode(1)
        self.assertEqual(len(s.kv), 4)
        with self.assertRaises(OverflowError):
            s.decode(1)
        s.reset()
        self.assertEqual((len(s.kv), s.context, s.epoch), (0, [], 0))
        s.prompt([9])
        self.assertEqual(len(s.decode(2)), 2)


if __name__ == "__main__":
    unittest.main()
