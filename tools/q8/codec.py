#!/usr/bin/env python3
"""Lossy storage codec for Nérial FP32 flat tensors; no pickle or dependencies.

Format (little-endian): magic 8, parameter_count u32, tensor_count u32,
then per tensor tag u8 + three zero bytes, rows u32, columns u32.
Tag 0 contains rows*columns IEEE-754 f32 raw. Tag 1 stores rows repetitions of
one f32 symmetric scale followed by columns i8 values in [-127,127].
A zero scale is allowed only with an all-zero row. Tensors remain in manifest
order. Row = contiguous last axis, all leading dimensions flattened.

Decode restores IEEE float32 weights; this reduces storage, not resident FP32
tensor memory. Decoding the file verifies all internal bounds and, in unpack,
SHA-256 plus manifest correspondence before producing outputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import struct
import sys
import time

MAGIC = b"LQ8W\0\x01\r\n"
HEADER = struct.Struct("<8sII")
RECORD = struct.Struct("<B3sII")
F32 = struct.Struct("<f")
MAX_FLOATS = 2_000_000
MAX_TENSORS = 512
MAX_FILE = MAX_FLOATS * 8 + HEADER.size + RECORD.size * MAX_TENSORS
MAX_META = 1_000_000

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def exact_int(n):
    return type(n) is int

def checked_read(p, max_size):
    with p.open("rb") as f:
        b = f.read(max_size + 1)
    if len(b) > max_size:
        raise ValueError(f"{p.name}: file exceeds bound")
    return b

def load_meta(path):
    meta = json.loads(checked_read(path, MAX_META))
    if not isinstance(meta, dict):
        raise ValueError("manifest must be an object")
    descriptors(meta)
    return meta

def descriptors(meta):
    rows = meta.get("tensors")
    if meta.get("schema") != 1 or not isinstance(rows, list) or not 1 <= len(rows) <= MAX_TENSORS:
        raise ValueError("unsupported tensor manifest")
    cursor, names = 0, set()
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("invalid tensor descriptor")
        name, shape = item.get("name"), item.get("shape")
        if not isinstance(name, str) or not name or len(name) > 1024 or name in names:
            raise ValueError("duplicate or invalid tensor name")
        names.add(name)
        if not isinstance(shape, list) or not 1 <= len(shape) <= 8 or any(
            not exact_int(n) or not 1 <= n <= MAX_FLOATS for n in shape
        ):
            raise ValueError("invalid tensor shape")
        n = math.prod(shape)
        if not exact_int(item.get("offset")) or item["offset"] != cursor:
            raise ValueError("tensor offsets are not canonical")
        if not exact_int(item.get("count")) or item["count"] != n or item.get("len", n) != n:
            raise ValueError("invalid tensor element count")
        cursor += n
        if not 1 <= cursor <= MAX_FLOATS:
            raise ValueError("checkpoint exceeds supported budget")
    if not exact_int(meta.get("params")) or meta["params"] != cursor:
        raise ValueError("wrong aggregate parameter count")
    return rows

def encode(meta, raw, keep):
    rows = descriptors(meta)
    if len(raw) != meta["params"] * 4 or sha(raw) != meta.get("weights_sha256"):
        raise ValueError("FP32 length or SHA-256 disagrees with source manifest")
    if not keep.issubset({r["name"] for r in rows}):
        raise ValueError("unknown tensor in --keep-f32")
    data = bytearray(HEADER.pack(MAGIC, meta["params"], len(rows)))
    methods = []
    for row in rows:
        name, shape = row["name"], row["shape"]
        n, col = row["count"], shape[-1]
        chunk = memoryview(raw)[row["offset"] * 4:(row["offset"]+n) * 4]
        values = struct.Struct(f"<{col}f")
        quantize = len(shape) >= 2 and col > 2 and name not in keep
        data.extend(RECORD.pack(int(quantize), b"\0\0\0", n//col, col))
        methods.append([name, "q8" if quantize else "f32"])
        for j in range(0,n*4,col*4):
            vector = values.unpack_from(chunk,j)
            if not all(map(math.isfinite, vector)):
                raise ValueError(f"non-finite checkpoint tensor: {name}")
            if not quantize:
                data.extend(chunk[j:j+col*4])
                continue
            scale = F32.unpack(F32.pack(max(map(abs, vector))/127))[0]
            if scale == 0:
                data.extend(b"\0" * (4 + col))
                continue
            data.extend(F32.pack(scale))
            data.extend((max(-127,min(127,round(v/scale))) & 255) for v in vector)
    return bytes(data), methods

def decode(blob, meta=None):
    if len(blob) > MAX_FILE or len(blob) < HEADER.size:
        raise ValueError("packed model too short or too large")
    magic, total, layers = HEADER.unpack_from(blob)
    if magic != MAGIC or not 1 <= total <= MAX_FLOATS or not 1 <= layers <= MAX_TENSORS:
        raise ValueError("unsupported packed model header")
    rows = None if meta is None else descriptors(meta)
    if rows is not None and (len(rows)!=layers or meta["params"]!=total):
        raise ValueError("packed header disagrees with manifest")
    out, p, count = bytearray(), HEADER.size, 0
    for i in range(layers):
        if p + RECORD.size > len(blob):
            raise ValueError("truncated tensor header")
        tag, reserved, r, c = RECORD.unpack_from(blob,p)
        p += RECORD.size
        n = r*c
        if reserved != b"\0\0\0" or tag not in (0,1) or not 1 <= n <= total-count:
            raise ValueError("invalid tensor record")
        if rows is not None and (rows[i]["count"]!=n or rows[i]["shape"][-1]!=c):
            raise ValueError("packed tensor record disagrees with shape")
        needed = n*4 if tag==0 else r*(4+c)
        if p+needed > len(blob):
            raise ValueError("truncated tensor")
        if tag==0:
            end = p+needed
            if any(not math.isfinite(x[0]) for x in struct.iter_unpack("<f", memoryview(blob)[p:end])):
                raise ValueError("non-finite FP32 tensor")
            out.extend(memoryview(blob)[p:end])
            p = end
        else:
            for _ in range(r):
                scale = F32.unpack_from(blob,p)[0]
                if not math.isfinite(scale) or math.copysign(1,scale) < 0:
                    raise ValueError("non-finite or negative Q8 scale")
                vals = memoryview(blob)[p+4:p+4+c].cast("b")
                if -128 in vals or (scale==0 and any(vals)):
                    raise ValueError("invalid Q8 code")
                p += 4+c
                try:
                    out.extend(struct.pack(f"<{c}f",*(scale*x for x in vals)))
                except OverflowError as e:
                    raise ValueError("decoded non-finite value") from e
        count += n
    if count!=total or p!=len(blob):
        raise ValueError("bad tensor count or trailing bytes")
    return bytes(out)

def select_meta(dest, obj):
    (dest/"meta.json").write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n", encoding="utf-8")

def pack(source, destination, keep):
    meta = load_meta(source/"meta.json")
    if meta.get("compression") is not None:
        raise ValueError("pass a flat FP32 source, not a compressed package")
    old = checked_read(source/"weights.bin",MAX_FLOATS*4)
    packed, methods = encode(meta,old,set(keep))
    t = time.perf_counter()
    reconstructed = decode(packed,meta)
    elapsed = time.perf_counter()-t
    ss, maximum = 0., 0.
    for (a,),(b,) in zip(struct.iter_unpack("<f",old),struct.iter_unpack("<f",reconstructed),strict=True):
        err = abs(a-b)
        maximum = max(err,maximum)
        ss += err*err
    out_meta = dict(meta)
    out_meta["compression"] = {
        "format": "LQ8W-v1",
        "source_flat_sha256": sha(old),
        "payload_sha256": sha(packed),
        "dequantized_sha256": sha(reconstructed),
        "bytes": len(packed),
        "tensors_by_format": {"q8":sum(m[1]=="q8" for m in methods),"f32":sum(m[1]=="f32" for m in methods)},
        "kept_at_fp32": sorted(set(keep)),
    }
    destination.mkdir(parents=False,exist_ok=False)
    (destination/"weights.q8").write_bytes(packed)
    select_meta(destination,out_meta)
    summary = dict(source_bytes=len(old),payload_bytes=len(packed),provided_meta_bytes=(source/"meta.json").stat().st_size,
                   packed_meta_bytes=(destination/"meta.json").stat().st_size,ratio=len(old)/len(packed),max_abs_error=maximum,
                   rmse=(ss/meta["params"])**.5, decode_ms=elapsed*1000,
                   **out_meta["compression"])
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False))

def unpack(source,destination):
    meta = load_meta(source/"meta.json")
    c = meta.pop("compression",None)
    if not isinstance(c,dict) or c.get("format") != "LQ8W-v1" or c.get("source_flat_sha256") != meta.get("weights_sha256"):
        raise ValueError("expected LQ8W-v1 manifest with original flat hash")
    packed = checked_read(source/"weights.q8",MAX_FILE)
    if c.get("bytes") != len(packed) or c.get("payload_sha256") != sha(packed):
        raise ValueError("compressed payload failed integrity check")
    result = decode(packed,meta)
    result_hash = sha(result)
    if c.get("dequantized_sha256") != result_hash:
        raise ValueError("decoded weights failed integrity check")
    meta["weights_sha256"] = result_hash
    meta["dequantized_from"] = c
    destination.mkdir(parents=False,exist_ok=False)
    (destination/"weights.bin").write_bytes(result)
    select_meta(destination,meta)
    print(json.dumps(dict(output=str(destination),bytes=len(result),sha256=result_hash)))

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sp=cli.add_subparsers(dest="action",required=True)
    for action in ("pack","unpack"):
        ap=sp.add_parser(action)
        ap.add_argument("source",type=Path)
        ap.add_argument("destination",type=Path)
        if action=="pack":
            ap.add_argument("--keep-f32",action="append",default=[])
    a=cli.parse_args()
    try:
        if a.action=="pack": pack(a.source,a.destination,a.keep_f32)
        else: unpack(a.source,a.destination)
    except (ValueError,OSError) as exc:
        cli.exit(1,f"Invalid compression input: {exc}\n")

if __name__=="__main__":
    main()
