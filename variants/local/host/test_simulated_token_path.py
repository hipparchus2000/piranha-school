#!/usr/bin/env python3
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import piranha_host as host
import simulated_token_path as stp
from sampling import SamplingParams


class TestSimulatedTokenPath(unittest.TestCase):
    def test_validated_set_params(self):
        payload = stp.validated_set_params(4096, temp_x256=179,
                                           top_p_x256=230)
        self.assertEqual(payload, host.p_set_params(4096, 1, 179, 230, 0))
        for kw in ({"ctx": 0}, {"ctx": 65536}, {"temp_x256": 70000},
                   {"top_p_x256": 0}, {"kv_prec": 256}):
            args = {"ctx": 4096, **kw}
            with self.assertRaises(ValueError, msg=str(kw)):
                stp.validated_set_params(**args)

    def test_end_to_end_byte_tokenizer(self):
        h = stp.SimulatedHost(
            params=SamplingParams(temperature=0.7, top_p=0.9, seed=42),
            stop_token_ids=(10,))
        wire = h.set_params_wire(4096, temp_x256=179, top_p_x256=230,
                                 seed=42)
        self.assertEqual(len(wire), 8)
        self.assertEqual(h.prompt_text("Hello"), [72, 101, 108, 108, 111])
        toks = h.decode(5)
        self.assertEqual(len(toks), 5)
        for t in toks:
            self.assertIn("token", t)
            self.assertNotIn("token_placeholder", t)
            self.assertLess(t["token"], 256)
            self.assertIn("simulated", t["note"])
            self.assertEqual(t["source"], "synthetic-logits")
        self.assertTrue(toks[-1]["flags"] & 0x02)  # FINAL

    def test_deterministic_replay_after_reset(self):
        h = stp.SimulatedHost(
            params=SamplingParams(temperature=0.8, seed=7),
            stop_token_ids=(10,))
        h.prompt_text("Hi")
        first = [t["token"] for t in h.decode(6)]
        h.reset()
        h.prompt_text("Hi")
        self.assertEqual([t["token"] for t in h.decode(6)], first)

    def test_prompt_padding_row_rejected(self):
        h = stp.SimulatedHost(stop_token_ids=(10,))
        with self.assertRaises(ValueError):
            h.prompt_ids([151665])
        h.prompt_ids([151664])

    def test_token_frame_codec_and_padding_guard(self):
        h = stp.SimulatedHost(stop_token_ids=(10,))
        h.prompt_text("x")
        event = h.session.decode(1)[0]
        op, payload = host.decode_frame(stp.token_frame(event))
        self.assertEqual(op, 0x88)
        parsed = stp.parse_simulated_token(payload, event)
        self.assertEqual(parsed["token"], event.token_id)
        # A padding-row token in a frame is a hard error, not output.
        import struct
        bad = struct.pack("<BIBHi", 0, 151665, 0, 0, 0)
        with self.assertRaises(ValueError):
            stp.parse_simulated_token(bad)

    def test_caller_logits_stop(self):
        def logits_fn(ctx):
            v = [0.0] * 256
            v[10 if 65 in ctx else 65] = 9.0
            return v
        h = stp.SimulatedHost(logits_fn=logits_fn, stop_token_ids=(10,))
        h.prompt_text("?")
        toks = h.decode(5)
        self.assertEqual([t["token"] for t in toks], [65, 10])
        self.assertEqual(h.tokenizer.decode(
            [t["token"] for t in toks], skip_specials=True), "A\n")


if __name__ == "__main__":
    unittest.main()
