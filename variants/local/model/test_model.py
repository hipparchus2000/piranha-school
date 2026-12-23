#!/usr/bin/env python3
"""Tests for the local Qwen2.5 model: directed exact shapes/bytes,
boundary token/context values, seeded-random slices vs brute force,
and cross-checks against shared/golden.py RTL arithmetic.

Recipe (Jeff): limit-1/limit/limit+1, ~3 seeded random in-range,
2 above, 2 below, type boundaries.
Run from this directory: python3 -m unittest -v
"""
import importlib.util
import math
import random
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import performance as perf
import qwen25 as q
import vectors as vec

M05, M15 = q.QWEN25_0_5B, q.QWEN25_1_5B


def _load_shared_golden():
    path = Path(__file__).resolve().parents[3] / "shared" / "golden.py"
    spec = importlib.util.spec_from_file_location("shared_golden", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestShapes(unittest.TestCase):
    def test_published_shapes(self):
        self.assertEqual((M05.hidden, M05.intermediate, M05.layers,
                          M05.q_heads, M05.kv_heads, M05.head_dim,
                          M05.kv_dim), (896, 4864, 24, 14, 2, 64, 128))
        self.assertEqual((M15.hidden, M15.intermediate, M15.layers,
                          M15.q_heads, M15.kv_heads, M15.head_dim,
                          M15.kv_dim), (1536, 8960, 28, 12, 2, 128, 256))
        for cfg in q.MODELS:
            self.assertEqual(cfg.vocab_rows, 151936)
            self.assertEqual(cfg.tokenizer_len, 151665)
            self.assertEqual(cfg.spare_rows, 271)
            self.assertEqual(cfg.max_positions, 32768)
            self.assertEqual(cfg.rope_theta, 1_000_000.0)
            self.assertTrue(cfg.tied_embeddings)

    def test_exact_param_totals_match_published_rounding(self):
        self.assertEqual(q.param_counts(M05)["total"], 494_032_768)
        self.assertEqual(q.param_counts(M15)["total"], 1_543_714_304)
        self.assertEqual(q.param_counts(M05)["per_layer"], 14_912_384)
        self.assertEqual(q.param_counts(M15)["per_layer"], 46_797_824)
        self.assertEqual(q.param_counts(M05)["embedding"], 136_134_656)
        self.assertEqual(q.param_counts(M15)["embedding"], 233_373_696)

    def test_layer_tensor_shapes_and_biases(self):
        shapes = {t.name: (t.rows, t.cols, t.kind)
                  for t in q.layer_tensors(M05)}
        self.assertEqual(shapes["q_proj"], (896, 896, "matrix"))
        self.assertEqual(shapes["k_proj"], (128, 896, "matrix"))
        self.assertEqual(shapes["v_proj"], (128, 896, "matrix"))
        self.assertEqual(shapes["o_proj"], (896, 896, "matrix"))
        self.assertEqual(shapes["gate_proj"], (4864, 896, "matrix"))
        self.assertEqual(shapes["up_proj"], (4864, 896, "matrix"))
        self.assertEqual(shapes["down_proj"], (896, 4864, "matrix"))
        # Qwen2: q/k/v biases only, no o/MLP bias.
        self.assertIn("q_bias", shapes)
        self.assertNotIn("o_bias", shapes)
        self.assertNotIn("gate_bias", shapes)

    def test_config_validation_boundaries(self):
        with self.assertRaises(ValueError):
            replace(M05, hidden=895)          # not divisible by heads
        with self.assertRaises(ValueError):
            replace(M05, kv_heads=3)          # 14 not multiple of 3
        with self.assertRaises(ValueError):
            replace(M05, tied_embeddings=False)
        with self.assertRaises(TypeError):
            replace(M05, hidden="896")
        with self.assertRaises(TypeError):
            replace(M05, layers=True)


class TestStorageAndKv(unittest.TestCase):
    def test_fp4_g32_bytes_exact(self):
        s05, s15 = q.storage_bytes(M05), q.storage_bytes(M15)
        self.assertEqual(s05["total"], 262_560_000)
        self.assertEqual(s15["total"], 820_311_040)
        self.assertAlmostEqual(s05["effective_bytes_per_param"], 0.5315,
                               places=4)
        # Scales are 1/17 of matrix bytes at group 32 / FP8 scale:
        # 0.5 weight + 1/32 scale per weight.
        emb = s05["embedding"]
        self.assertEqual(emb["weight_bytes"], 151936 * 896 // 2)
        self.assertEqual(emb["scale_bytes"], 151936 * 896 // 32)

    def test_group_size_and_fp8_tradeoff(self):
        g16 = q.storage_bytes(M05, q.FP4_G16)["total"]
        g32 = q.storage_bytes(M05, q.FP4_G32)["total"]
        g64 = q.storage_bytes(M05, q.FP4_G64)["total"]
        fp8 = q.storage_bytes(M05, q.FP8_WEIGHTS)["total"]
        self.assertGreater(g16, g32)
        self.assertGreater(g32, g64)
        self.assertGreater(fp8, 1.8 * g32)
        with self.assertRaises(ValueError):
            q.QuantSpec(weight_bits=3)
        with self.assertRaises(ValueError):
            q.QuantSpec(group_size=0)

    def test_truncate_spare_rows(self):
        full = q.storage_bytes(M05)["total"]
        trunc = q.storage_bytes(M05, truncate_spare_rows=True)["total"]
        self.assertEqual(full - trunc,
                         q.storage_bytes(M05)["spare_row_bytes"])
        self.assertEqual(q.storage_bytes(M05)["spare_row_bytes"], 128_996)

    def test_kv_bytes(self):
        self.assertEqual(q.kv_bytes_per_position(M05), 6240)
        self.assertEqual(q.kv_bytes_per_position(M15), 14448)
        self.assertEqual(q.kv_bytes(M05, 4096), 25_559_040)
        self.assertEqual(q.kv_bytes(M15, 4096), 59_179_008)
        # Data-only figures match the older repo table (~25/~59 MB).
        self.assertEqual(q.kv_bytes(M05, 4096, scale_bytes_per_head=0),
                         25_165_824)
        self.assertEqual(q.kv_bytes(M05, 0), 0)
        self.assertEqual(q.kv_bytes(M05, 32768), 204_472_320)
        for bad in (-2, -1, 32769, 40000):
            with self.assertRaises(ValueError):
                q.kv_bytes(M05, bad)
        # FP16 KV doubles data bytes.
        self.assertGreater(q.kv_bytes(M05, 4096, elem_bytes=2),
                           1.9 * q.kv_bytes(M05, 4096))
        self.assertEqual(q.max_context_for_kv_budget(M05, 25_559_040),
                         4096)
        self.assertEqual(q.max_context_for_kv_budget(M05, 10**12), 32768)
        self.assertEqual(q.max_context_for_kv_budget(M05, 6239), 0)


class TestMacAccounting(unittest.TestCase):
    def test_matrix_macs(self):
        m = q.matrix_macs_per_token(M05)
        self.assertEqual(m["per_layer_ops"]["gate_proj"], 4864 * 896)
        self.assertEqual(m["per_layer"], 14_909_440)
        self.assertEqual(m["lm_head"], 151936 * 896)
        self.assertEqual(m["total"], 493_961_216)
        useful = q.matrix_macs_per_token(M05, lm_head_rows=151665)
        self.assertEqual(m["total"] - useful["total"], 271 * 896)
        with self.assertRaises(ValueError):
            q.matrix_macs_per_token(M05, lm_head_rows=151937)

    def test_attention_macs(self):
        self.assertEqual(q.attention_macs_decode(M05, 1), 2 * 24 * 896)
        self.assertEqual(q.attention_macs_decode(M05, 4096),
                         2 * 24 * 896 * 4096)
        # Prefill pairs: P=4 causal pairs = 10.
        self.assertEqual(q.attention_macs_prefill(M05, 4),
                         2 * 24 * 896 * 10)
        self.assertEqual(q.attention_macs_prefill(M05, 4, prior_context=100),
                         2 * 24 * 896 * (400 + 10))
        with self.assertRaises(ValueError):
            q.attention_macs_prefill(M05, 32768, prior_context=1)
        for bad in (0, -1, 32769):
            with self.assertRaises(ValueError):
                q.attention_macs_decode(M05, bad)

    def test_non_mac_ops(self):
        ops = q.non_mac_ops_decode(M05, 4096)
        self.assertEqual(ops["per_layer"]["softmax_elements"], 14 * 4096)
        self.assertEqual(ops["per_layer"]["rope_pairs"], (896 + 128) // 2)
        self.assertEqual(ops["per_layer"]["silu_mul_elements"], 4864)
        self.assertGreater(ops["all_layers"]["total_elements"], 0)


class TestTokenizerBounds(unittest.TestCase):
    def test_token_id_boundaries(self):
        for good in (0, 1, 151642, 151643, 151644, 151645, 151664):
            self.assertEqual(q.validate_token_id(good), good)
        for bad in (-2, -1):                       # 2 below
            with self.assertRaises(ValueError):
                q.validate_token_id(bad)
        for bad in (151665, 151935):               # padding rows
            with self.assertRaisesRegex(ValueError, "padding"):
                q.validate_token_id(bad)
        for bad in (151936, 151937, 10**9):        # 2+ above
            with self.assertRaises(ValueError):
                q.validate_token_id(bad)
        for bad in ("1", 1.0, True, None):         # type boundaries
            with self.assertRaises(TypeError):
                q.validate_token_id(bad)

    def test_prompt_and_session_bounds(self):
        self.assertEqual(q.validate_prompt([1, 2, 151645]),
                         (1, 2, 151645))
        with self.assertRaises(ValueError):
            q.validate_prompt([])
        with self.assertRaises(ValueError):
            q.validate_prompt([0] * 32769)
        q.validate_prompt([0] * 32768)             # limit
        with self.assertRaises(ValueError):
            q.validate_prompt([0] * 4097, max_context=4096)
        self.assertEqual(q.validate_session(4096, 0, max_context=4096),
                         4096)
        with self.assertRaises(ValueError):
            q.validate_session(4096, 1, max_context=4096)
        with self.assertRaises(ValueError):
            q.validate_session(0, 10)

    def test_argmax_masks_spare_rows(self):
        logits = [0.0] * q.VOCAB_ROWS
        logits[151935] = 1e9        # padding row must never win
        logits[42] = 5.0
        self.assertEqual(q.argmax_masked(logits), 42)
        logits2 = [0.0] * q.TOKENIZER_LEN
        logits2[151664] = 1.0
        self.assertEqual(q.argmax_masked(logits2), 151664)
        with self.assertRaises(ValueError):
            q.argmax_masked([0.0] * 100)
        bad = [0.0] * q.TOKENIZER_LEN
        bad[3] = float("nan")
        with self.assertRaises(ValueError):
            q.argmax_masked(bad)

    def test_frame_bytes(self):
        self.assertEqual(q.prompt_frame_bytes(100), 16 + 400)
        self.assertEqual(q.prompt_frame_bytes(0), 16)
        with self.assertRaises(ValueError):
            q.prompt_frame_bytes(10, id_bytes=2)   # 16 bits < 151665 ids
        q.prompt_frame_bytes(10, id_bytes=3)       # 24 bits fits


class TestVectors(unittest.TestCase):
    def test_decoders_match_shared_golden_every_code(self):
        golden = _load_shared_golden()
        self.assertEqual([vec.dec_fp4(c) for c in range(16)],
                         [golden.dec_fp4(c) for c in range(16)])
        self.assertEqual([vec.dec_fp8(c) for c in range(256)],
                         [golden.dec_fp8(c) for c in range(256)])
        for bad in (-2, -1, 16, 17):
            with self.assertRaises(ValueError):
                vec.dec_fp4(bad)
        for bad in (-2, -1, 256, 257):
            with self.assertRaises(ValueError):
                vec.dec_fp8(bad)
        with self.assertRaises(TypeError):
            vec.dec_fp8("0x38")

    def test_directed_layer_slices(self):
        vecs = vec.layer_slice_vectors(M05)
        ops = {v.op for v in vecs}
        self.assertEqual(ops, {"q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj",
                               "lm_head"})
        self.assertEqual(len(vecs), 8 * 3 * 3)
        for v in vecs:  # brute-force recomputation
            brute = sum(vec.dec_fp4(w) * vec.dec_fp8(a)
                        for w, a in zip(v.weight_codes, v.act_codes))
            self.assertEqual(v.acc, brute)
            self.assertLessEqual(abs(v.acc), vec.acc_bound(v.k_len))
        # Boundary rows present for lm_head.
        lm_rows = {v.row for v in vecs if v.op == "lm_head"}
        self.assertEqual(lm_rows, {0, 151936 // 2, 151935})
        with self.assertRaises(ValueError):
            vec.layer_slice_vectors(M05, k_window=100000)

    def test_seeded_random_slices_vs_bruteforce(self):
        rng = random.Random(20261223)
        for _ in range(3):  # 3 seeded in-range configs
            cfg = rng.choice(q.MODELS)
            for v in vec.random_slice_vectors(cfg, n=4,
                                              seed=rng.randrange(1 << 30)):
                brute = sum(vec.dec_fp4(w) * vec.dec_fp8(a)
                            for w, a in zip(v.weight_codes, v.act_codes))
                self.assertEqual(v.acc, brute)
        # Deterministic for a fixed seed.
        a = vec.random_slice_vectors(M15, n=3, seed=7)
        b = vec.random_slice_vectors(M15, n=3, seed=7)
        self.assertEqual([v.acc for v in a], [v.acc for v in b])

    def test_full_row_and_int32_bound(self):
        for cfg in q.MODELS:
            for op in ("q_proj", "down_proj", "lm_head"):
                acc = vec.full_row_acc(cfg, op, 0)
                self.assertLessEqual(abs(acc), 2**31 - 1)
        # Worst Qwen row K=8960 cannot overflow int32 in RTL arithmetic.
        self.assertEqual(vec.acc_bound(8960), 12 * 511 * 8960)
        self.assertLess(vec.acc_bound(8960), 2**31 // 10)
        with self.assertRaises(ValueError):
            vec.full_row_acc(M05, "nope", 0)
        with self.assertRaises(ValueError):
            vec.full_row_acc(M05, "q_proj", 896)

    def test_scaled_value_exact(self):
        self.assertEqual(vec.scaled_value(64), Fraction(1))
        self.assertEqual(vec.scaled_value(128, 0.5, 0.25),
                         Fraction(1, 4))

    def test_emit_formats(self):
        vecs = vec.layer_slice_vectors(M05)[:3]
        vh = vec.vectors_to_vh(vecs)
        self.assertIn("EXP_Q_PROJ_R0_K0_B0", vh)
        js = vec.vectors_to_json(vecs)
        self.assertIn('"op": "q_proj"', js)


class TestNonMacReferences(unittest.TestCase):
    def test_rmsnorm(self):
        out = vec.rmsnorm([1.0, -1.0], [1.0, 2.0], eps=1e-6)
        self.assertAlmostEqual(out[0], 1.0, places=5)
        self.assertAlmostEqual(out[1], -2.0, places=5)
        with self.assertRaises(ValueError):
            vec.rmsnorm([], [])
        with self.assertRaises(ValueError):
            vec.rmsnorm([1.0], [1.0, 2.0])

    def test_rope_position_zero_is_identity_and_preserves_norm(self):
        v = [0.3, -1.2, 2.0, 0.7]
        self.assertEqual(vec.rope_rotate(v, 0), v)
        r = vec.rope_rotate(v, 100)
        self.assertAlmostEqual(sum(x * x for x in r),
                               sum(x * x for x in v), places=12)
        with self.assertRaises(ValueError):
            vec.rope_rotate([1.0, 2.0, 3.0], 1)
        with self.assertRaises(ValueError):
            vec.rope_rotate(v, -1)

    def test_softmax_silu_swiglu(self):
        self.assertEqual(vec.softmax([0.0, 0.0]), [0.5, 0.5])
        big = vec.softmax([1000.0, 1001.0])   # no overflow
        self.assertAlmostEqual(sum(big), 1.0)
        self.assertAlmostEqual(vec.silu(0.0), 0.0)
        self.assertAlmostEqual(vec.silu(20.0), 20.0, places=6)
        self.assertEqual(vec.swiglu([0.0], [5.0]), [0.0])
        with self.assertRaises(ValueError):
            vec.softmax([])

    def test_gqa_mapping_and_attention_reference(self):
        self.assertEqual([vec.gqa_kv_head(h, M05) for h in range(14)],
                         [0] * 7 + [1] * 7)
        self.assertEqual([vec.gqa_kv_head(h, M15) for h in range(12)],
                         [0] * 6 + [1] * 6)
        with self.assertRaises(ValueError):
            vec.gqa_kv_head(14, M05)
        # Single position: attention output is that V row exactly.
        out = vec.attention_head_reference([1.0, 0.0], [[3.0, 4.0]],
                                           [[7.0, 8.0]])
        self.assertEqual(out, [7.0, 8.0])
        # Equal scores: mean of V rows.
        out = vec.attention_head_reference(
            [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 4.0]])
        self.assertEqual(out, [1.0, 2.0])


class TestPerformance(unittest.TestCase):
    def test_gemv_cycles_matches_golden_run_cycles(self):
        golden = _load_shared_golden()
        hw = perf.Hardware("t", tiles=4, lanes=16, clock_hz=50e6,
                           ddr_bytes_per_s=1e9)
        g = perf.gemv_cycles(rows=4, cols=64, hw=hw, batch=2)
        self.assertEqual(g["tile_cycles"], golden.run_cycles(4, 2))
        self.assertEqual(g["overhead_cycles"],
                         golden.cluster_run_cycles(4, 2)
                         - golden.run_cycles(4, 2))
        # Wave tail waste is counted.
        g2 = perf.gemv_cycles(rows=9, cols=64, hw=hw, batch=1)
        self.assertEqual(g2["waves"], 3)
        self.assertAlmostEqual(g2["wave_efficiency"], 9 / 12)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                perf.gemv_cycles(rows=bad, cols=64, hw=hw)

    def test_descriptor_mask_overhead(self):
        hw8 = perf.Hardware("t8", 8, 16, 100e6, 4e9)
        hw64 = perf.Hardware("t64", 64, 16, 100e6, 4e9)
        self.assertEqual(hw8.descriptors_per_op, 1)
        self.assertEqual(hw64.descriptors_per_op, 8)  # 8-bit mask
        wide = replace(hw64, mask_tiles=64)
        self.assertEqual(wide.descriptors_per_op, 1)

    def test_decode_estimate_basis_and_bounds(self):
        hw = perf.SCENARIOS[1]  # 8x16, 100 MHz, DDR 4 GB/s assumed
        d = perf.decode_estimate(M05, hw, context=4096)
        self.assertEqual(d["label"], "estimate, not measured")
        self.assertEqual(d["bound"], "ddr")
        self.assertAlmostEqual(d["tok_per_s_estimate"], 13.86, places=1)
        self.assertEqual(d["kv_read_bytes"], q.kv_bytes(M05, 4096))
        self.assertLess(d["weight_bytes"],
                        q.storage_bytes(M05)["total"])  # small resident
        # More bandwidth never hurts; more tiles never hurts decode.
        faster = perf.decode_estimate(
            M05, replace(hw, ddr_bytes_per_s=8e9), 4096)
        self.assertGreater(faster["tok_per_s_estimate"],
                           d["tok_per_s_estimate"])
        self.assertEqual(faster["bound"], "compute")
        wider = perf.decode_estimate(M05, replace(hw, tiles=64), 4096)
        self.assertGreaterEqual(wider["tok_per_s_estimate"],
                                d["tok_per_s_estimate"])
        # Longer context never helps.
        long_ctx = perf.decode_estimate(M05, hw, 32768)
        self.assertLess(long_ctx["tok_per_s_estimate"],
                        d["tok_per_s_estimate"])
        for bad in (0, -1, 32769, 40000):
            with self.assertRaises(ValueError):
                perf.decode_estimate(M05, hw, bad)

    def test_prefill_estimate(self):
        hw = perf.SCENARIOS[1]
        p = perf.prefill_estimate(M05, hw, prompt=512, chunk=128)
        self.assertEqual(p["chunks"], 4)
        self.assertEqual(p["bound"], "compute")
        self.assertAlmostEqual(p["seconds"], 20.2, delta=0.5)
        # Larger chunk streams weights fewer times.
        p_big = perf.prefill_estimate(M05, hw, prompt=512, chunk=512)
        self.assertLess(p_big["ddr_bytes"], p["ddr_bytes"])
        # More tiles help prefill a lot (compute-bound).
        p_wide = perf.prefill_estimate(
            M05, replace(hw, tiles=64), prompt=512, chunk=128)
        self.assertLess(p_wide["seconds"], p["seconds"] / 4)
        with self.assertRaises(ValueError):
            perf.prefill_estimate(M05, hw, prompt=0)
        with self.assertRaises(ValueError):
            perf.prefill_estimate(M05, hw, prompt=32768,
                                  prior_context=1)

    def test_hardware_validation(self):
        for kw in ({"tiles": 0}, {"lanes": 0}, {"clock_hz": 0},
                   {"ddr_bytes_per_s": -1}, {"mac_efficiency": 0},
                   {"mac_efficiency": 1.1}, {"ddr_efficiency": 2}):
            base = dict(name="t", tiles=8, lanes=16, clock_hz=1e8,
                        ddr_bytes_per_s=4e9)
            base.update(kw)
            with self.assertRaises(ValueError):
                perf.Hardware(**base)
        with self.assertRaises(TypeError):
            perf.Hardware("t", "8", 16, 1e8, 4e9)
        with self.assertRaises(ValueError):
            perf.Hardware("t", 8, 16, float("nan"), 4e9)

    def test_sensitivity_directions(self):
        s = perf.sensitivity(M05, perf.SCENARIOS[1])
        self.assertEqual(s["base"]["ratio_to_base"], 1.0)
        self.assertLess(s["ddr_x0.5"]["ratio_to_base"], 1.0)
        self.assertGreater(s["ddr_x2"]["ratio_to_base"], 1.0)
        self.assertLess(s["context_32768"]["ratio_to_base"], 1.0)
        self.assertGreater(s["context_512"]["ratio_to_base"], 1.0)
        # DDR-bound base: doubling clock barely helps.
        self.assertLess(s["clock_x2"]["ratio_to_base"], 1.05)


if __name__ == "__main__":
    unittest.main()
