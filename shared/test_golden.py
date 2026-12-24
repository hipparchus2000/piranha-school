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
        self.assertEqual(golden.run_cycles(4, 2), 14)
        self.assertEqual(golden.cluster_run_cycles(4, 2), 19)
        self.assertEqual(golden.run_cycles(1, 1), 7)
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


class TestDescriptorMask(unittest.TestCase):
    def test_legacy_encoding_unchanged(self):
        # mask < 256: byte-identical to pre-widening layout
        d = golden.encode_desc(3, 0x0F, 4, 0, 0, 3, 0, 2, 1, 0)
        self.assertEqual(d, 3 | (0x0F << 8) | (4 << 16) | (3 << 160)
                         | (2 << 176) | (1 << 184))
        self.assertEqual(golden.decode_mask(d), 0x0F)

    def test_wide_mask_roundtrip_boundaries(self):
        for mask in (0, 1, 0xFF, 0x100, 0xFFFF, 0x10000,
                     0x80000001, 0xFFFFFFFF):
            d = golden.encode_desc(3, mask, 4)
            self.assertEqual(golden.decode_mask(d), mask)
            self.assertEqual(bool((d >> 184) & 0x20), mask > 0xFF)
        rng = random.Random(7)
        for _ in range(3):
            mask = rng.randrange(1 << 32)
            self.assertEqual(
                golden.decode_mask(golden.encode_desc(1, mask)), mask)
        for bad in (-2, -1, 1 << 32, (1 << 32) + 1):
            with self.assertRaises(ValueError):
                golden.encode_desc(3, bad)
        with self.assertRaises(ValueError):
            golden.encode_desc(3, 0x100, flags=0x20)  # owned bit
        # reserved wide bits fault on decode
        d = golden.encode_desc(3, 0x100) | (1 << 152)
        with self.assertRaises(ValueError):
            golden.decode_mask(d)


class TestLayerSequence(unittest.TestCase):
    def test_order_and_count(self):
        seq = golden.layer_sequence(ntile=4, k_chunks=4, batch=1,
                                    position=3)
        self.assertEqual(len(seq), 47)
        ops = [d & 0xFF for d in seq]
        stages = [(d >> 192) & 0xFF for d in seq
                  if d & 0xFF == golden.OP_VEC]
        self.assertEqual(stages, [1, 2, 3, 4, 5, 1, 6, 5])
        run_events = [(d >> 160) & 0xFF for d in seq
                      if d & 0xFF == golden.OP_RUN]
        self.assertEqual(run_events,
                         [0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97])
        self.assertEqual(ops[0], golden.OP_CFG)
        self.assertEqual(ops[-2:], [golden.OP_REDUCE, golden.OP_BARRIER])
        self.assertEqual(golden.layer_vec_checksum(seq), 0x4C838ACF)

    def test_wide_and_sparse_masks(self):
        seq = golden.layer_sequence(ntile=16, k_chunks=4)
        self.assertEqual(len(seq), 131)
        self.assertTrue(any(golden.decode_mask(d) == 0xFFFF
                            for d in seq))
        self.assertTrue(any(golden.decode_mask(d) == 0x8000
                            for d in seq))
        sparse = golden.layer_sequence(ntile=4, mask=0b0101)
        dma_w = [d for d in sparse if d & 0xFF == golden.OP_DMA_W]
        self.assertEqual(len(dma_w), 14)  # 2 tiles x 7 projections
        for bad in (0, 33):
            with self.assertRaises(ValueError):
                golden.layer_sequence(ntile=bad)


if __name__ == "__main__":
    unittest.main()
