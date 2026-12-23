#!/usr/bin/env python3
import os
import random
import unittest

import kv_cache as kv
import tokenizer_sim as tz
from qwen25 import QWEN25_0_5B, QWEN25_1_5B, QwenConfig, kv_bytes
from vectors import attention_head_reference

GGUF = os.environ.get("PIRANHA_QWEN_GGUF", "")

# Small synthetic byte-BPE vocab: every byte token plus a few merges.
def synthetic_bpe():
    tokens = [tz.BYTE_ENCODER[b] for b in range(256)]
    # 'Ġ' is byte 32 (space) in the byte alphabet.
    extra = ["Ġt", "th", "the", "Ġthe", "in", "ing", "Ġa"]
    tokens += extra
    # Merge order must build up consistently (as real BPE data
    # does): th -> the -> Ġthe.
    merges = [("t", "h"), ("th", "e"), ("Ġ", "the"),
              ("i", "n"), ("in", "g"), ("Ġ", "a")]
    special = len(tokens)
    tokens.append("<|im_end|>")
    pad = len(tokens)
    tokens.append("[PAD]")
    return tz.BPETokenizer(tokens, merges, special_ids=[special],
                           padding_ids=[pad], eos_id=special)


class TestPretokenize(unittest.TestCase):
    def test_directed(self):
        cases = {
            "Hello world": ["Hello", " world"],
            "don't": ["don", "'t"],
            "WE'RE": ["WE", "'RE"],
            "123": ["1", "2", "3"],
            "a1b": ["a", "1", "b"],
            "  hi": [" ", " hi"],
            "hi  ": ["hi", "  "],
            "hi\nthere": ["hi", "\n", "there"],
            "hi\n\nthere": ["hi", "\n\n", "there"],
            "f(x):": ["f", "(x", "):"],
            "café": ["café"],
            "": [],
        }
        for text, want in cases.items():
            self.assertEqual(tz.pretokenize(text), want, msg=text)

    def test_lossless_random(self):
        rng = random.Random(7)
        alphabet = "abcXYZ019 \n\t.,'!?é你😀_-"
        for _ in range(500):
            s = "".join(rng.choice(alphabet)
                        for _ in range(rng.randrange(40)))
            self.assertEqual("".join(tz.pretokenize(s)), s)


class TestSyntheticBPE(unittest.TestCase):
    def setUp(self):
        self.tok = synthetic_bpe()

    def test_encode_decode_roundtrip(self):
        for s in ["the", " the", "thing", "a thing", "héllo 😀",
                  "tabs\tand\nnewlines", ""]:
            ids = self.tok.encode(s)
            self.assertEqual(self.tok.decode(ids), s, msg=s)
            self.assertNotIn(len(self.tok.tokens) - 1, ids)  # padding

    def test_merges_applied(self):
        the_id = self.tok.token_to_id["Ġthe"]
        self.assertEqual(self.tok.encode(" the"), [the_id])
        self.assertEqual(self.tok.encode("the"),
                         [self.tok.token_to_id["the"]])

    def test_specials_default_literal_opt_in_parse(self):
        literal = self.tok.encode("x<|im_end|>")
        self.assertNotIn(self.tok.eos_id, literal)
        parsed = self.tok.encode("x<|im_end|>", parse_specials=True)
        self.assertEqual(parsed[-1], self.tok.eos_id)
        self.assertEqual(self.tok.decode(parsed), "x<|im_end|>")
        self.assertEqual(self.tok.decode(parsed, skip_specials=True),
                         "x")

    def test_decode_rejects_padding_and_oob(self):
        pad = len(self.tok.tokens) - 1
        with self.assertRaises(ValueError):
            self.tok.decode([pad])
        with self.assertRaises(ValueError):
            self.tok.decode([len(self.tok.tokens)])
        with self.assertRaises(ValueError):
            self.tok.decode([-1])
        self.assertEqual(self.tok.vocab_size,
                         len(self.tok.tokens) - 1)

    def test_byte_fallback_contract(self):
        b = tz.ByteTokenizer()
        for s in ["hello", "café 😀", ""]:
            self.assertEqual(b.decode(b.encode(s)), s)
        self.assertEqual(b.vocab_size, 256)
        with self.assertRaises(ValueError):
            b.decode([256])


@unittest.skipUnless(GGUF and os.path.exists(GGUF),
                     "set PIRANHA_QWEN_GGUF to a local Qwen2.5 GGUF")
class TestRealQwenTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tz.BPETokenizer.from_gguf(GGUF)

    def test_bounds(self):
        self.assertTrue(tz.qwen_bounds_ok(self.tok))
        self.assertEqual(self.tok.eos_id, 151645)
        self.assertEqual(len(self.tok.special_tokens), 22)
        self.assertEqual(len(self.tok.padding_ids), 271)

    def test_known_ids(self):
        # Qwen2.5 ids verified against the local GGUF vocab/merges.
        self.assertEqual(self.tok.encode("Hello world"), [9707, 1879])
        self.assertEqual(self.tok.encode("The"), [785])
        self.assertEqual(self.tok.encode("12345"),
                         [16, 17, 18, 19, 20])
        self.assertEqual(
            self.tok.encode("<|im_start|>user\nHi<|im_end|>",
                            parse_specials=True),
            [151644, 872, 198, 13048, 151645])

    def test_roundtrip_corpus(self):
        corpus = ["Hello, world!", "don't can't we're",
                  "  leading and  trailing  ",
                  "line one\nline two\n\npara", "café — naïve…",
                  "你好世界", "emoji 😀 test",
                  "def f(x):\n    return x + 1"]
        for s in corpus:
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s)

    def test_chat_prompt(self):
        ids = self.tok.chat_prompt([("user", "Hi")])
        self.assertEqual(ids[0], 151644)
        self.assertEqual(
            self.tok.decode(ids),
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n")


SMALL = QwenConfig(name="small", hidden=32, intermediate=64, layers=3,
                   q_heads=4, kv_heads=2, vocab_rows=100,
                   tokenizer_len=90, max_positions=64)


def make_token(cfg, base):
    ks = [[base + layer * 100 + i for i in range(cfg.kv_dim)]
          for layer in range(cfg.layers)]
    vs = [[-(base + layer * 100 + i) for i in range(cfg.kv_dim)]
          for layer in range(cfg.layers)]
    return ks, vs


class TestKVCache(unittest.TestCase):
    def test_shapes_both_qwen_sizes(self):
        for cfg, kv_dim, group in ((QWEN25_0_5B, 128, 7),
                                   (QWEN25_1_5B, 256, 6)):
            c = kv.KVCache(cfg, capacity=16)
            ks, vs = make_token(cfg, 0)
            c.append_token(ks, vs, 0)
            sh = c.shapes()
            self.assertEqual(sh["kv_dim"], kv_dim)
            self.assertEqual(sh["gqa_group"], group)
            self.assertEqual(sh["k_shape"],
                             (cfg.layers, cfg.kv_heads, 1, cfg.head_dim))
            self.assertEqual(sh["device_bytes_fp8_scales"],
                             kv_bytes(cfg, 1))

    def test_append_readback_gqa(self):
        c = kv.KVCache(SMALL, capacity=8)
        for t in range(3):
            ks, vs = make_token(SMALL, t * 1000)
            c.append_token(ks, vs, t)
        self.assertEqual(len(c), 3)
        self.assertEqual(c.positions, (0, 1, 2))
        self.assertEqual(c.next_position, 3)
        # q heads 0,1 -> kv head 0; 2,3 -> kv head 1 (group 2)
        k0, _ = c.kv_for_q_head(1, 0)
        k1, _ = c.kv_for_q_head(1, 1)
        k2, _ = c.kv_for_q_head(1, 2)
        self.assertEqual(k0, k1)
        self.assertNotEqual(k0, k2)
        self.assertEqual(k0[2][:3], [2000 + 100 + i for i in range(3)])
        # Reads are copies.
        k0[0][0] = -999
        self.assertNotEqual(c.keys(1, 0)[0][0], -999)

    def test_per_layer_append_and_lockstep(self):
        c = kv.KVCache(SMALL, capacity=8)
        ks, vs = make_token(SMALL, 0)
        for layer in range(SMALL.layers):
            c.append(layer, ks[layer], vs[layer], 0)
        self.assertEqual(c.layer_lengths(), (1, 1, 1))
        with self.assertRaises(ValueError):
            c.append(0, ks[0], vs[0], 0)     # position not increasing
        c.append(0, ks[0], vs[0], 1)
        with self.assertRaises(ValueError):
            c.append(1, ks[1], vs[1], 2)     # wrong in-flight position
        with self.assertRaises(ValueError):
            c.append_token(ks, vs, 2)        # layers out of lockstep

    def test_prefill(self):
        c = kv.KVCache(SMALL, capacity=8)
        ks = [[[float(t)] * SMALL.kv_dim for t in range(4)]
              for _ in range(SMALL.layers)]
        vs = [[[float(-t)] * SMALL.kv_dim for t in range(4)]
              for _ in range(SMALL.layers)]
        self.assertEqual(c.append_prefill(ks, vs), 4)
        self.assertEqual(c.positions, (0, 1, 2, 3))

    def test_capacity_reject_and_sliding(self):
        c = kv.KVCache(SMALL, capacity=2, policy="reject")
        for t in range(2):
            ks, vs = make_token(SMALL, t)
            c.append_token(ks, vs, t)
        ks, vs = make_token(SMALL, 9)
        with self.assertRaises(OverflowError):
            c.append_token(ks, vs, 2)
        self.assertEqual(len(c), 2)          # unchanged after reject

        c = kv.KVCache(SMALL, capacity=2, policy="sliding")
        for t in range(5):
            ks, vs = make_token(SMALL, t * 1000)
            c.append_token(ks, vs, t)
        self.assertEqual(c.positions, (3, 4))  # absolute ids kept
        self.assertEqual(c.evicted, 3)
        self.assertEqual(c.keys(0, 0)[0][0], 3000.0)

    def test_evict_truncate_reset(self):
        c = kv.KVCache(SMALL, capacity=8)
        for t in range(4):
            ks, vs = make_token(SMALL, t * 1000)
            c.append_token(ks, vs, t)
        self.assertEqual(c.evict(1), 1)
        self.assertEqual(c.positions, (1, 2, 3))
        self.assertEqual(c.evict(99), 3)
        self.assertEqual(len(c), 0)
        for t in range(3):
            ks, vs = make_token(SMALL, t)
            c.append_token(ks, vs, 10 + t)
        c.truncate(1)
        self.assertEqual(c.positions, (10,))
        with self.assertRaises(ValueError):
            c.truncate(2)
        c.reset()
        self.assertEqual(len(c), 0)
        self.assertEqual(c.evicted, 0)
        ks, vs = make_token(SMALL, 0)
        c.append_token(ks, vs, 0)            # reusable after reset

    def test_attention_matches_reference(self):
        c = kv.KVCache(SMALL, capacity=8)
        rng = random.Random(3)
        for t in range(5):
            ks = [[rng.gauss(0, 1) for _ in range(SMALL.kv_dim)]
                  for _ in range(SMALL.layers)]
            vs = [[rng.gauss(0, 1) for _ in range(SMALL.kv_dim)]
                  for _ in range(SMALL.layers)]
            c.append_token(ks, vs, t)
        q = [rng.gauss(0, 1) for _ in range(SMALL.head_dim)]
        got = c.attention(2, 3, q)
        keys, values = c.kv_for_q_head(2, 3)
        want = attention_head_reference(q, keys, values)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=12)
        with self.assertRaises(ValueError):
            kv.KVCache(SMALL, capacity=4).attention(0, 0, q)

    def test_validation_boundaries(self):
        with self.assertRaises(ValueError):
            kv.KVCache(SMALL, capacity=0)
        with self.assertRaises(ValueError):
            kv.KVCache(SMALL, capacity=SMALL.max_positions + 1)
        with self.assertRaises(ValueError):
            kv.KVCache(SMALL, capacity=4, policy="drop")
        c = kv.KVCache(SMALL, capacity=4)
        ks, vs = make_token(SMALL, 0)
        with self.assertRaises(ValueError):
            c.append_token(ks[:-1], vs, 0)
        bad = [row[:] for row in ks]
        bad[0][0] = float("nan")
        with self.assertRaises(ValueError):
            c.append_token(bad, vs, 0)
        self.assertEqual(len(c), 0)          # no half-written token
        with self.assertRaises(ValueError):
            c.append_token(ks, vs, SMALL.max_positions)

    def test_randomised_against_model(self):
        rng = random.Random(20261223)
        c = kv.KVCache(SMALL, capacity=6, policy="sliding")
        model = []
        for t in range(50):
            ks, vs = make_token(SMALL, t * 1000)
            c.append_token(ks, vs, t)
            model.append(t)
            model = model[-6:]
            self.assertEqual(list(c.positions), model)
            self.assertEqual(c.layer_lengths(),
                             (len(model),) * SMALL.layers)
            if rng.random() < 0.2 and len(model) > 1:
                c.truncate(len(model) - 1)
                model.pop()


if __name__ == "__main__":
    unittest.main()
