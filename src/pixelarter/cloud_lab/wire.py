"""Bounded frames over an authenticated transport. Never extract paths or load returned code."""

import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np

VERSION = "pixelarter-rgb-v1"
HEADER_LIMIT = 2 << 20
MAX_MODEL = 160_000_000
MAX_PIXELS = 40_000_000
MAX_CASES = 4096
MAX_FILE = 1_500_000_000
SHA = re.compile("[0-9a-f]{64}")


def check(value, message="invalid cloud Lab packet"):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def revision():
    """Compare the actual checkout and installed worker, including the inference implementation."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def exact(stream, n):
    data = stream.read(n)
    check(len(data) == n, "truncated cloud Lab packet")
    return data


def number(n, limit):
    check(type(n) is int and 0 < n <= limit)
    return n


def header(stream):
    line = stream.readline(HEADER_LIMIT + 1)
    check(len(line) <= HEADER_LIMIT and line.endswith(b"\n"))
    doc = json.loads(line)
    check(isinstance(doc, dict) and line == encode(doc) + b"\n")
    return doc


def put_header(stream, doc):
    line = encode(doc) + b"\n"
    check(len(line) <= HEADER_LIMIT)
    stream.write(line)


def validate(plan):
    check(plan.keys() == {"version", "revision", "context", "models", "images", "resident"})
    check(plan["version"] == VERSION and plan["revision"] == revision(), "worker revision mismatch")
    check(SHA.fullmatch(plan["context"]) and type(plan["resident"]) is bool)
    models, images = plan["models"], plan["images"]
    check(isinstance(models, list) and 1 <= len(models) <= 8)
    check(isinstance(images, list) and 1 <= len(images) <= MAX_CASES)
    for model in models:
        check(model.keys() == {"sha256", "size", "channels", "blocks"})
        check(SHA.fullmatch(model["sha256"]))
        number(model["size"], MAX_MODEL)
        number(model["channels"], 256)
        number(model["blocks"], 32)
    check(len({m["sha256"] for m in models}) == len(models), "duplicate weights")
    pixels = 0
    for case in images:
        check(case.keys() == {"h", "w", "sha256", "second"})
        check(SHA.fullmatch(case["sha256"]))
        n = number(case["h"], 8192) * number(case["w"], 8192)
        check(n <= 4_194_304)
        palettes = case["second"]
        check(isinstance(palettes, list) and len(palettes) <= 16)
        for pal in palettes:
            check(0 < len(pal) <= 6 * 4096 and len(pal) % 6 == 0 and re.fullmatch("[0-9a-f]+", pal))
        pixels += n * (1 + len(palettes))
    check(pixels <= MAX_PIXELS and pixels * len(models) <= 250_000_000, "image budget exceeded")
    return sha(encode(plan))


def put_rgb(stream, binding, rgb):
    raw = rgb.tobytes()
    compressed = zlib.compress(raw, 2)
    stream.write(struct.pack(">I", len(compressed)))
    stream.write(hashlib.sha256(binding + raw).digest())
    stream.write(compressed)


def read_rgb(stream, binding, case):
    n = 3 * case["h"] * case["w"]
    length = number(struct.unpack(">I", exact(stream, 4))[0], n + 65536)
    digest = exact(stream, 32)
    dec = zlib.decompressobj()
    raw = dec.decompress(exact(stream, length), n + 1)
    check(
        len(raw) == n and dec.eof and not dec.unused_data and not dec.unconsumed_tail,
        "invalid RGB length",
    )
    check(hashlib.sha256(binding + raw).digest() == digest, "RGB frame checksum mismatch")
    return np.frombuffer(raw, dtype=np.uint8).reshape(case["h"], case["w"], 3).copy()


def frame(plan_id, model, case, step=0):
    return f"{plan_id}/{model}/{case}/{step}/".encode()
