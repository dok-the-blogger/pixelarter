"""Cloud Lab desktop CLI and private stdin/stdout worker."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from . import wire, worker
from .bench import Bench
from .transport import exchange


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    remote = commands.add_parser("worker", help="receive a private binary stream, CUDA required")
    remote.add_argument("--resident-dir", type=Path)
    for action in ("plan", "ssh", "local", "pack", "finish"):
        cmd = commands.add_parser(action)
        cmd.add_argument("config", type=Path)
        if action != "local":
            cmd.add_argument("--resident", action="store_true")
        if action in ("ssh", "pack"):
            cmd.add_argument("--approve-sha256", required=True)
        if action in ("ssh", "finish", "local"):
            cmd.add_argument("dest", type=Path)
        if action in ("finish", "pack"):
            cmd.add_argument("--packet", required=True, type=Path)
        if action == "ssh":
            cmd.add_argument("--host", required=True)
            cmd.add_argument("--timeout", type=int, default=5400)
        if action == "local":
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.action == "worker":
        worker.run(sys.stdin.buffer, sys.stdout.buffer, resident_dir=args.resident_dir)
        return
    start = time.monotonic()
    bench = Bench(args.config, resident=getattr(args, "resident", False))
    print(
        json.dumps(
            {
                "plan_sha256": bench.plan_id,
                "code_sha256": bench.plan["revision"],
                "resident": bench.plan["resident"],
                "models": len(bench.registry.models),
                "weights_bytes": sum(m["size"] for m in bench.plan["models"]),
                "images": len(bench.images),
                "second_passes_per_model": sum(len(p) for _, p in bench.images.values()),
                "suites": list(bench.suites),
            }
        ),
        flush=True,
    )
    if args.action == "plan":
        return
    if args.action == "pack":
        wire.check(bench.plan_id == args.approve_sha256, "approved plan changed")
        with args.packet.open("xb") as f:
            if os.name == "posix":
                os.fchmod(f.fileno(), 0o600)
            bench.pack(f)
        return
    wire.check(not args.dest.exists() and args.dest.parent.is_dir(), "need a new output directory")
    if args.action == "finish":
        with args.packet.open("rb") as f:
            bench.publish(f, args.dest)
    else:
        with tempfile.TemporaryFile() as stream, tempfile.TemporaryFile() as result:
            bench.pack(stream)
            stream.seek(0)
            if args.action == "ssh":
                wire.check(bench.plan_id == args.approve_sha256, "approved plan changed")
                command = "python -I -B -m pixelarter.cloud_lab worker"
                if args.resident:
                    command += " --resident-dir resident"
                exchange(args.host, command, stream, result, args.timeout, wire.MAX_FILE)
            else:
                worker.run(stream, result, device=args.device)
            result.seek(0)
            bench.publish(result, args.dest, device=getattr(args, "device", "cuda"))
    print(json.dumps({"status": "published", "elapsed_s": round(time.monotonic() - start, 2)}))


if __name__ == "__main__":
    main()
