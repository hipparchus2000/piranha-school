#!/usr/bin/env python3
"""Boundary tests for fpga/golden.py. Recipe: limit-1/limit/limit+1,
3 seeded random in-range, 2 above, 2 below, type boundaries."""
import random
import unittest

import golden


class TestDecode(unittest.TestCase):
    def test_fp4_all_codes(self):
        expected = [0, 1, 2, 3, 4, 6, 8, 12,
                    0, -1, -2, -3, -4, -6, -8, -12]
        self.assertEqual([golden.dec_fp4(c) for c in range(16)], expected)

    def test_fp4_bounds(self):
        for bad in (-2, -1, 16, 17):
            with self.assertRaises(ValueError):
                golden.dec_fp4(bad)
        golden.dec_fp4(0)
        golden.dec_fp4(15)
        with self.assertRaises(TypeError):
            golden.dec_fp4("1")

    def test_fp8_spot_and_bounds(self):
        self.assertEqual(golden.dec_fp8(0x38), 32)    # 1.0 * 32
        self.assertEqual(golden.dec_fp8(0xB8), -32)   # -1.0
        self.assertEqual(golden.dec_fp8(0x00), 0)
        self.assertEqual(golden.dec_fp8(0x7F), 0)     # NaN code -> 0
        self.assertEqual(golden.dec_fp8(0x01), 0)     # subnormal truncates
        self.assertEqual(golden.dec_fp8(0x10), 1)
        for bad in (-2, -1, 256, 257):
            with self.assertRaises(ValueError):
                golden.dec_fp8(bad)
        golden.dec_fp8(255)

    def test_seeded_random_gemv_vs_bruteforce(self):
        rng = random.Random(20261223)
        for _ in range(3):
            row, batch = rng.randrange(4), rng.randrange(2)
            brute = sum(golden.dec_fp4(golden.weight_code(row, k))
                        * golden.dec_fp8(golden.act_code(batch, k))
                        for k in range(golden.K))
            self.assertEqual(golden.gemv_row(row, batch), brute)


class TestCycles(unittest.TestCase):
    def test_run_cycles(self):
        self.assertEqual(golden.run_cycles(0, 1), 1)
        self.assertEqual(golden.run_cycles(4, 2), 10)
        self.assertEqual(golden.cluster_run_cycles(4, 2), 15)
        self.assertEqual(golden.run_cycles(1, 1), 3)
        for args in ((-1, 1), (-2, 1), (4, 0), (4, -1)):
            with self.assertRaises(ValueError):
                golden.run_cycles(*args)

    def test_packing_roundtrip(self):
        word = golden.pack_weight_word(2, 1)
        for i in range(16):
            self.assertEqual((word >> (4 * i)) & 0xF,
                             golden.weight_code(2, 16 + i))
        half = golden.pack_act_half(1, 0, 1)
        for i in range(8):
            self.assertEqual((half >> (8 * i)) & 0xFF,
                             golden.act_code(1, 8 + i))


if __name__ == "__main__":
    unittest.main()
