#!/usr/bin/env python3
"""Generate a small deterministic synthetic package to exercise LQ8W."""
import argparse
import json
import math
from pathlib import Path
import struct
from codec import sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    p = cli.parse_args().destination
    raw, tensors = bytearray(), []
    state = 0x375AE1B7

    def add(name, shape, values):
        n = math.prod(shape)
        assert len(values) == n
        tensors.append(dict(name=name, shape=shape, offset=len(raw) // 4, count=n))
        raw.extend(struct.pack(f"<{n}f", *values))

    def matrix(rows, cols):
        nonlocal state
        out = []
        for r in range(rows):
            for _ in range(cols):
                state = (1664525 * state + 1013904223) & 0xFFFFFFFF
                out.append(0.0 if r % 11 == 0 else (((state >> 16) & 2047) - 1024) / 1024)
        return out

    add("demo.weight", [64, 64], matrix(64, 64))
    add("demo.bias", [64], [-0.0] + [i / 64 for i in range(63)])
    add("projection.weight", [32, 64], matrix(32, 64))
    add("projection.bias", [32], [i / 64 for i in range(32)])
    meta = dict(schema=1, synthetic=True, params=len(raw)//4, tensors=tensors, weights_sha256=sha(raw))
    p.mkdir(exist_ok=False)
    (p / "weights.bin").write_bytes(raw)
    (p / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
