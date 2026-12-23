#!/usr/bin/env python3
import random
import struct
import unittest

import piranha_host as h


class TestCodec(unittest.TestCase):
    def test_roundtrip_all_ops(self):
        for op in list(h.OPS.values()) + [0x81, 0xFF]:
            for payload in (b"", b"\x00", bytes(range(32)), b"\xa5" * 512):
                self.assertEqual(h.decode_frame(h.encode_frame(op, payload)),
                                 (op, payload))

    def test_crc_check_value(self):
        # CRC-32/IEEE check value, same as rtl crc32_byte tb.
        import binascii
        self.assertEqual(binascii.crc32(b"123456789") & 0xFFFFFFFF, 0xCBF43926)

    def test_boundaries(self):
        h.encode_frame(0x01, b"x" * 512)
        with self.assertRaises(ValueError):
            h.encode_frame(0x01, b"x" * 513)
        with self.assertRaises(ValueError):
            h.encode_frame(256)
        with self.assertRaises(ValueError):
            h.decode_frame(b"\xa5\x01\x01")
        bad = bytearray(h.encode_frame(0x01, b"hi"))
        bad[-1] ^= 1
        with self.assertRaises(ValueError):
            h.decode_frame(bytes(bad))

    def test_reader_resync_and_split(self):
        r = h.FrameReader()
        frame = h.encode_frame(0x81, b"hello")
        self.assertEqual(r.feed(b"garbage" + frame[:4]), [])
        self.assertEqual(r.feed(frame[4:]), [(0x81, b"hello")])
        two = h.encode_frame(0x82, b"") + h.encode_frame(0xFF, b"\x01\x08")
        self.assertEqual(len(r.feed(two)), 2)

    def test_seeded_random(self):
        rng = random.Random(20261223)
        for _ in range(200):
            op = rng.randrange(256)
            payload = bytes(rng.randrange(256) for _ in range(rng.randrange(513)))
            self.assertEqual(h.decode_frame(h.encode_frame(op, payload)),
                             (op, payload))


class TestPayloads(unittest.TestCase):
    def test_prompt_token_bound(self):
        h.p_prompt(0, [0, 151664])  # last producible id
        with self.assertRaises(ValueError):
            h.p_prompt(0, [151665])  # padding row, must reject
        with self.assertRaises(ValueError):
            h.p_prompt(0, [-1])

    def test_load_and_desc_bounds(self):
        self.assertEqual(len(h.p_load(0, b"x" * 508)), 512)
        with self.assertRaises(ValueError):
            h.p_load(0, b"x" * 509)
        with self.assertRaises(ValueError):
            h.p_desc(b"x" * 31)

    def test_parse_hello_status_token_error(self):
        hello = bytes([1, 8, 16]) + struct.pack("<HHH", 1024, 256, 512) \
            + bytes([0]) + struct.pack("<HH", 1, 256) + b"\x00\x00"
        d = h.parse_reply(0x81, hello)
        self.assertEqual((d["ntiles"], d["lanes"], d["ddr_mib"]), (8, 16, 256))
        status = bytes([8, 0]) + struct.pack("<HIHiI", 0, 3, 5, -7, 1024) \
            + struct.pack("<HHH", 0, 0, 0)
        d = h.parse_reply(0x82, status)
        self.assertEqual((d["desc_done"], d["reduce"]), (3, -7))
        tok = struct.pack("<BIBHi", 0, 151645, 0, 5, 1104)
        d = h.parse_reply(0x85, tok)
        self.assertEqual(d["token_placeholder"], 151645)
        self.assertIn("placeholder", d["note"])
        self.assertEqual(h.parse_reply(0xFF, bytes([3, 8]))["error"], "timeout")


    def test_layer_vec_payloads_and_replies(self):
        pay = h.p_layer(0b11, 4, batch=1, position=3, w_src=0,
                        act_src=4096, kv_base=8192)
        self.assertEqual(len(pay), 22)
        mask, k, batch, pos, expert = struct.unpack_from("<IHBHB", pay)
        self.assertEqual((mask, k, batch, pos, expert), (3, 4, 1, 3, 0))
        self.assertEqual(struct.unpack_from("<III", pay, 10),
                         (0, 4096, 8192))
        for bad in (lambda: h.p_layer(0, 4), lambda: h.p_layer(1, 0),
                    lambda: h.p_layer(1, 4, batch=9),
                    lambda: h.p_vec_load(3, 0, [0] * 4),
                    lambda: h.p_vec_load(0, 63, [0] * 8),
                    lambda: h.p_vec_load(0, 0, [0] * 3),
                    lambda: h.p_vec_read(0, 62, 3)):
            with self.assertRaises(ValueError):
                bad()
        self.assertEqual(len(h.p_vec_load(1, 0, [1024] * 64)), 3 + 128)
        d = h.parse_reply(0x8C, struct.pack("<BBHHiHI", 0, 0, 33, 8,
                                            8192, 9, 0xDEADBEEF))
        self.assertEqual((d["layer_status"], d["layer_steps"],
                          d["vec_ops"], d["reduce"]), (0, 33, 8, 8192))
        d = h.parse_reply(0x8E, struct.pack("<BH4h", 0, 2, 1, -2, 3, -4))
        self.assertEqual(d["elements"], [1, -2, 3, -4])
        status40 = bytes(24) + bytes([0b0101, 0, 6, 6]) \
            + struct.pack("<HHHHI", 33, 33, 33, 8, 12345)
        d = h.parse_reply(0x82, status40)
        self.assertTrue(d["layer_busy"] and d["layer_err"])
        self.assertEqual((d["layer_steps"], d["vec_ops"]), (33, 8))
        self.assertEqual(h.parse_reply(0xFF, bytes([12, 13]))["error"],
                         "busy")


if __name__ == "__main__":
    unittest.main()
