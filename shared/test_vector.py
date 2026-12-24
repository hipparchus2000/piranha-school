#!/usr/bin/env python3
"""Tests for the fixed-point vector-unit golden mirror (golden.py
vec_*): directed values (same constants as tb/tb_vector_unit.v),
boundaries, seeded random vs float references within the stated
tolerances, KV addressing, and LUT generation consistency."""
import math
import random
import unittest

import golden as g

LSB = 1 / 1024


class TestDirected(unittest.TestCase):
    def test_rmsnorm(self):
        self.assertEqual(
            g.vec_rmsnorm([1024, -1024, 2048, 0],
                          [1024, 1024, 512, 2048]),
            [836, -836, 836, 0])
        self.assertEqual(g.vec_rmsnorm([0] * 8, [1024] * 8), [0] * 8)
        self.assertEqual(g.vec_rmsnorm([1024], [2048]), [2048])

    def test_rope(self):
        cos = [1024, 899, 553, 72]
        sin = [0, 491, 862, 1021]
        self.assertEqual(
            g.vec_rope([1024, 2048, -1024, 512, 0, 1024, -2048, 256],
                       cos, sin),
            [1024, 1307, 1171, -219, 0, 1881, -1968, 529])
        # position 0: cos=1, sin=0 is identity
        self.assertEqual(g.vec_rope([5, -7], [1024], [0]), [5, -7])

    def test_softmax(self):
        self.assertEqual(g.vec_softmax([0, 1024, 2048, -1024]),
                         [89, 243, 659, 33])
        self.assertEqual(g.vec_softmax([-5000]), [1024])
        self.assertEqual(g.vec_softmax([32767, -32768]), [1024, 0])
        self.assertEqual(g.vec_softmax([7, 7, 7, 7]), [256] * 4)

    def test_silu_swiglu_residual(self):
        self.assertEqual(
            [g.vec_silu(x) for x in (0, 1024, -1024, 8192, -8192,
                                     32767, -32768)],
            [0, 749, -275, 8189, -3, 32767, 0])
        self.assertEqual(
            g.vec_swiglu([1024, -2048, 0, 4096],
                         [2048, 1024, 8192, -512]),
            [1498, -244, 0, -2011])
        self.assertEqual(g.vec_residual([32767, -32768], [1, -1]),
                         [32767, -32768])

    def test_out_checksum_fold(self):
        # Same directed sequence as tb/tb_vector_unit.v from reset:
        # residual n=8 (2 word folds) -> RoPE n=8 (lo^hi fold) ->
        # KV n=6 (2 masked beat folds). Pipelined RTL fold must be
        # bit-identical; done waits VEC_CKSUM_PIPE_LATENCY cycles
        # for the pipeline to drain.
        self.assertEqual(g.VEC_CKSUM_PIPE_LATENCY, 2)

        def pack(xs):
            w = 0
            for i, x in enumerate(xs):
                w |= (x & 0xFFFF) << (16 * i)
            return w

        ck = 0
        res = g.vec_residual(
            [32767, -32768, 100, -100, 1000, -2000, 3000, -4000],
            [1, -1, -200, 200, 500, -700, 900, -1100])
        self.assertEqual(res, [32767, -32768, -100, 100,
                               1500, -2700, 3900, -5100])
        for i in (0, 4):
            ck = g.vec_out_checksum_update(ck, pack(res[i:i + 4]))
        self.assertEqual(ck, 0xEE380888)
        rope = g.vec_rope([1024, 2048, -1024, 512, 0, 1024, -2048, 256],
                          [1024, 899, 553, 72], [0, 491, 862, 1021])
        ck = g.vec_out_checksum_update(ck, pack(rope[:4]) ^ pack(rope[4:]))
        self.assertEqual(ck, 0xC67811E0)
        for word in (pack([100, 101, 102, 103]), pack([104, 105, 0, 0])):
            ck = g.vec_out_checksum_update(ck, word)
        self.assertEqual(ck, 0xFA309CC1)
        # boundaries: rotl5 wrap and 32-bit overflow of both adds
        self.assertEqual(g.vec_out_checksum_update(0xF8000000, 0),
                         0x0000001F)
        self.assertEqual(
            g.vec_out_checksum_update(0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF),
            0xFFFFFFFD)
        self.assertEqual(g.vec_out_checksum_update(0, 0), 0)
        for bad in ((-1, 0), (1 << 32, 0), (0, -1), (0, 1 << 64)):
            with self.assertRaises(ValueError):
                g.vec_out_checksum_update(*bad)

    def test_mul_pipe_latency(self):
        # 3-cycle multiplier pipeline (operand capture -> product
        # capture -> consume; Gowin mem_b DO -> work_word fix):
        # +2 cycles per multiplier micro-step, arithmetic
        # bit-identical (directed values above unchanged, TB
        # cycle checks in tb_vector_unit.v use these deltas).
        self.assertEqual(g.VEC_MUL_PIPE_LATENCY, 2)
        cases = {(g.VEC_OP_RMSNORM, 4): 68,    # 4 sumsq+22 isqrt+8 apply
                 (g.VEC_OP_RMSNORM, 5): 92,    # masked lanes still step
                 (g.VEC_OP_ROPE, 8): 32,       # 4 mul x 4 pair lanes
                 (g.VEC_OP_SOFTMAX, 4): 8,     # apply pass only
                 (g.VEC_OP_SILU, 7): 16,       # 8 lane steps
                 (g.VEC_OP_SWIGLU, 4): 16,     # 2 mul x 4 lanes
                 (g.VEC_OP_RESIDUAL, 8): 0,
                 (g.VEC_OP_KV_APPEND, 6): 0,
                 (g.VEC_OP_RMSNORM, 256): 1580,
                 (g.VEC_OP_SWIGLU, 256): 1024}
        for (op, n), extra in cases.items():
            self.assertEqual(g.vec_mul_pipe_extra_cycles(op, n), extra,
                             (op, n))
        for op, n in ((0, 4), (8, 4), (1, 0), (1, 257), (2, 6)):
            with self.assertRaises(ValueError):
                g.vec_mul_pipe_extra_cycles(op, n)

    def test_kv_addr(self):
        self.assertEqual(
            g.kv_append_addr(0x100000, 2, 1, 5, 64, 2, 128), 0x114280)
        self.assertEqual(g.kv_append_addr(0, 0, 0, 0, 64, 2, 128), 0)
        self.assertEqual(g.kv_append_addr(0, 0, 0, 1, 64, 2, 128), 128)
        self.assertEqual(g.kv_append_addr(0, 0, 1, 0, 64, 2, 128),
                         128 * 128)
        self.assertEqual(g.kv_append_addr(0, 1, 0, 0, 64, 2, 128),
                         2 * 128 * 128)
        for bad in (dict(head=2), dict(position=128), dict(head_dim=0),
                    dict(kv_heads=0), dict(max_ctx=0), dict(layer=256)):
            kw = dict(base=0, layer=0, head=0, position=0, head_dim=64,
                      kv_heads=2, max_ctx=128)
            kw.update(bad)
            with self.assertRaises(ValueError):
                g.kv_append_addr(**kw)

    def test_bad_inputs(self):
        for fn in (lambda: g.vec_rmsnorm([], []),
                   lambda: g.vec_rmsnorm([1], [1, 2]),
                   lambda: g.vec_rope([1, 2, 3], [1024], [0]),
                   lambda: g.vec_softmax([]),
                   lambda: g.vec_swiglu([1], [1, 2]),
                   lambda: g.vec_silu(32768),
                   lambda: g.vec_exp_neg(65536)):
            with self.assertRaises(ValueError):
                fn()

    def test_lut_shape(self):
        self.assertEqual(len(g.EXP_LUT), 257)
        self.assertEqual(len(g.SIG_LUT), 257)
        self.assertEqual(g.EXP_LUT[0], 65536)
        self.assertEqual(g.SIG_LUT[128], 32768)
        self.assertTrue(all(a >= b for a, b in
                            zip(g.EXP_LUT, g.EXP_LUT[1:])))
        self.assertTrue(all(a <= b for a, b in
                            zip(g.SIG_LUT, g.SIG_LUT[1:])))
        text = g.emit_vec_lut_v()
        self.assertIn("module piranha_vec_exp_lut", text)
        self.assertIn('mem[256]', text)


class TestRandomVsFloat(unittest.TestCase):
    def test_tolerances(self):
        rng = random.Random(20261223)
        worst = {"rms": 0, "softmax": 0, "silu": 0, "swiglu": 0,
                 "rope": 0}
        for _ in range(300):
            n = rng.choice([1, 3, 4, 7, 16, 64, 255, 256])
            xs = [rng.randint(-8192, 8192) for _ in range(n)]
            ws = [rng.randint(-2048, 2048) for _ in range(n)]
            up = [rng.randint(-4096, 4096) for _ in range(n)]
            cases = [
                ("rms", g.vec_rmsnorm(xs, ws), g.vec_rmsnorm_f(xs, ws),
                 16),
                ("softmax", g.vec_softmax(xs), g.vec_softmax_f(xs), 4),
                ("swiglu", g.vec_swiglu(xs, up),
                 [g.vec_silu_f(x) * u / 1024 for x, u in zip(xs, up)],
                 12),
            ]
            for name, out, ref, tol in cases:
                err = max(abs(o / 1024 - r) for o, r in zip(out, ref))
                worst[name] = max(worst[name], err / LSB)
                self.assertLessEqual(err, tol * LSB, (name, n, err))
            err = max(abs(g.vec_silu(x) / 1024 - g.vec_silu_f(x))
                      for x in xs)
            worst["silu"] = max(worst["silu"], err / LSB)
            self.assertLessEqual(err, 4 * LSB)
            if n >= 2 and n % 2 == 0:
                half = n // 2
                angs = [rng.uniform(-3, 3) for _ in range(half)]
                cos = [round(math.cos(a) * 1024) for a in angs]
                sin = [round(math.sin(a) * 1024) for a in angs]
                out = g.vec_rope(xs, cos, sin)
                ref = [0.0] * n
                for i in range(half):
                    a, b = xs[i] / 1024, xs[i + half] / 1024
                    c, s = math.cos(angs[i]), math.sin(angs[i])
                    ref[i] = a * c - b * s
                    ref[i + half] = b * c + a * s
                err = max(abs(o / 1024 - r) for o, r in zip(out, ref))
                worst["rope"] = max(worst["rope"], err / LSB)
                self.assertLessEqual(err, 12 * LSB)
        # record headroom in failure messages if tolerances tighten
        self.assertTrue(all(v <= 16 for v in worst.values()), worst)


if __name__ == "__main__":
    unittest.main()
