"""Atomic snapshots of one artwork's visible RGB outputs for one evaluation job."""

import hashlib
import json
import os
from pathlib import Path


def model_directory(request, model, runtime):
    def directory_for(evaluator):
        identity = [request["benchmark_sha256"], evaluator, model, runtime]
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return Path(request["cache"]) / fingerprint

    directory = directory_for(request["evaluator"])
    # A caller migrating a pre-v1 job can name byte-compatible earlier worker identities.
    # Checksum verification still applies to every individual artwork.
    if request.get("compatible_evaluators"):
        candidates = [directory, *(directory_for(key) for key in request["compatible_evaluators"])]
        directory = max(candidates, key=lambda p: sum(1 for _ in p.glob("*.rgb")))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def checksum(path, data):
    digest = hashlib.sha256(f"{path.parent.name}/{path.name}:".encode())
    digest.update(data)
    return digest.digest()


def read_work(path, pixel_bytes, cases):
    # A missing or damaged unit can always be recomputed from the bound inputs.
    try:
        with path.open("rb") as stream:
            digest = stream.read(32)
            data = stream.read(1 + pixel_bytes + 1)
    except FileNotFoundError:
        return None
    if len(data) != 1 + pixel_bytes or data[0] > cases or checksum(path, data) != digest:
        return None
    return data[0], data[1:]


def save_work(path, rechecks, pixels):
    data = bytes([rechecks]) + pixels
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(checksum(path, data))
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
