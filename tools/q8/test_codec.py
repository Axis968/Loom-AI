#!/usr/bin/env python3
"""Synthetic format regressions; no model checkpoint or network needed."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import codec

HERE = Path(__file__).resolve().parent
RAW = struct.pack("<9f", 0, 0, 0, 1.2, -2.4, 0.12, -0.0, -0.75, 2)
META = dict(schema=1, params=9, weights_sha256=codec.sha(RAW), tensors=[
    dict(name="w", shape=[2, 3], offset=0, count=6),
    dict(name="b", shape=[3], offset=6, count=3),
])


class Lq8wTests(unittest.TestCase):
    def setUp(self):
        self.packed, _ = codec.encode(META, RAW, set())

    def test_roundtrip(self):
        self.assertEqual(self.packed, codec.encode(META, RAW, set())[0])
        restored = codec.decode(self.packed, META)
        self.assertEqual(restored[24:], RAW[24:])
        for a, b in zip(struct.unpack("<9f", RAW), struct.unpack("<9f", restored), strict=True):
            self.assertLessEqual(abs(a-b), 0.012)

    def test_retained_tensor_exact(self):
        packed, _ = codec.encode(META, RAW, {"w"})
        self.assertEqual(codec.decode(packed, META), RAW)

    def test_source_integrity(self):
        with self.assertRaises(ValueError):
            codec.encode(META, bytes(len(RAW)), set())

    def test_all_prefixes_truncated(self):
        for i in range(len(self.packed)):
            with self.assertRaises(ValueError):
                codec.decode(self.packed[:i], META)

    def test_trailing(self):
        with self.assertRaises(ValueError):
            codec.decode(self.packed + b"\0", META)

    def test_header_and_huge_record(self):
        for offset, invalid in ((8, 2_000_001), (24, 0xFFFFFFFF)):
            with self.subTest(offset=offset):
                bad = bytearray(self.packed)
                struct.pack_into("<I", bad, offset, invalid)
                with self.assertRaises(ValueError):
                    codec.decode(bad)

    def test_reserved_codec(self):
        for i in (16, 17):
            bad = bytearray(self.packed)
            bad[i] = 2
            with self.assertRaises(ValueError):
                codec.decode(bad)

    def test_invalid_floats(self):
        for v in (float("nan"), float("inf"), -2.0, -0.0):
            bad = bytearray(self.packed)
            struct.pack_into("<f", bad, 28, v)
            with self.assertRaises(ValueError):
                codec.decode(bad)
        bad = bytearray(self.packed)
        struct.pack_into("<f", bad, len(bad)-4, float("inf"))
        with self.assertRaises(ValueError):
            codec.decode(bad)

    def test_invalid_codes(self):
        for i, v in ((32, 1), (39, 128)):
            bad = bytearray(self.packed)
            bad[i] = v
            with self.assertRaises(ValueError):
                codec.decode(bad)

    def test_manifest_shape(self):
        other = json.loads(json.dumps(META))
        other["tensors"][0]["shape"] = [3, 2]
        with self.assertRaises(ValueError):
            codec.decode(self.packed, other)

    def test_python_cli_roundtrip_and_payload_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            source, packed, decoded = (base / n for n in ("fp32", "packed", "decoded"))

            def run(script, *args, check=True):
                return subprocess.run([sys.executable, "-B", str(HERE/script), *map(str,args)],
                    capture_output=True, text=True, check=check)

            run("make_fixture.py", source)
            pack_receipt = json.loads(run("codec.py", "pack", source, packed).stdout)
            result = json.loads(run("codec.py", "unpack", packed, decoded).stdout)
            old, rebuilt = (folder.joinpath("weights.bin").read_bytes() for folder in (source, decoded))
            self.assertEqual(len(old), len(rebuilt))
            self.assertEqual(result["sha256"], codec.sha(rebuilt))
            self.assertGreater(pack_receipt["ratio"], 3.0)
            self.assertEqual(old[4096*4:(4096+64)*4], rebuilt[4096*4:(4096+64)*4])
            out = base / "should-not-exist"
            f = packed / "weights.q8"
            original = f.read_bytes()
            tampered = bytearray(original)
            tampered[-1] ^= 1
            f.write_bytes(tampered)
            self.assertNotEqual(run("codec.py", "unpack", packed, out, check=False).returncode, 0)
            self.assertFalse(out.exists())

    def test_rust_bit_exact_and_safe_output(self):
        hint = os.environ.get("LQ8W_TEST_RUST")
        suffix = ".exe" if os.name == "nt" else ""
        binary = Path(hint).resolve() if hint else HERE / f"nerial-q8-unpack{suffix}"
        if not binary.is_file():
            if hint:
                self.fail(f"Configured Rust decoder not found: {binary}")
            self.skipTest("compile decode.rs or set LQ8W_TEST_RUST to test Rust")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            infile, outfile, reject = p / "test.q8", p / "out.bin", p / "bad.bin"
            infile.write_bytes(self.packed)
            subprocess.run([binary, infile, outfile], capture_output=True, check=True)
            original = outfile.read_bytes()
            self.assertEqual(original, codec.decode(self.packed, META))
            self.assertNotEqual(subprocess.run([binary, infile, outfile], capture_output=True).returncode, 0)
            self.assertEqual(outfile.read_bytes(), original)
            infile.write_bytes(self.packed[:-1])
            self.assertNotEqual(subprocess.run([binary, infile, reject], capture_output=True).returncode, 0)
            self.assertFalse(reject.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
