"""Client for the private RunPod relay. No provider credentials on this computer."""

import argparse
import io
import json
import os
import re
import secrets
import tempfile
import uuid
import zipfile
from decimal import Decimal
from pathlib import Path

from . import wire
from .bench import Bench
from .transport import exchange
from .wire import check

PART = 8 * 1024**2
LIMIT = 900_000_000
REMOTE = "/usr/bin/python3 -I -B /opt/dok-compute/lab-v1/launch.py"


def source():
    """Deterministic, uncompressed worker source archive, checked against the relay's pin."""
    buf = io.BytesIO()
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(buf, "w", allowZip64=False) as archive:
        for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
            check(not path.is_symlink())
            info = zipfile.ZipInfo("pixelarter/" + path.relative_to(root).as_posix())
            info.create_system = 0
            info.external_attr = 0o600 << 16
            archive.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"))
    check(buf.tell() <= 4 * 1024**2)
    return buf.getvalue()


def proposal(bench, config):
    check(config.keys() == {"run_id", "policy"})
    ident = uuid.UUID(config["run_id"])
    check(ident.int and str(ident) == config["run_id"])
    p = config["policy"]
    check(
        p.keys()
        == {
            "cloud",
            "gpu_id",
            "max_gpu_usd_hour",
            "max_total_cents",
            "fixed_cost_cents",
            "reserved_paid_seconds",
            "deadline_seconds",
        }
    )
    check(p["cloud"] == "SECURE" and p["gpu_id"] in {f"NVIDIA GeForce RTX {n}090" for n in "345"})
    price = p["max_gpu_usd_hour"]
    check(isinstance(price, str) and re.fullmatch(r"[0-9]{1,2}(?:\.[0-9]{1,8})?", price))
    check(0 < Decimal(price) <= 10)
    for k in ("max_total_cents", "fixed_cost_cents", "reserved_paid_seconds", "deadline_seconds"):
        wire.number(p[k], 21600)
    check(p["fixed_cost_cents"] < p["max_total_cents"] <= 1000)
    check(p["reserved_paid_seconds"] + 140 <= min(18000, p["deadline_seconds"]))
    check(not bench.plan["resident"], "new pods require the weights")
    # Worst-case zlib streams. Reject a result that might exceed the return transport.
    check(reply_bound(bench) <= 384_000_000, "split the suites: result may exceed relay limit")
    code = source()
    request = {
        **config,
        "schema": "lab-pod-v1",
        "plan": bench.plan_id,
        "code": wire.sha(code),
        "code_size": len(code),
    }
    return request, code, wire.sha(wire.encode(request))


def reply_bound(bench):
    def size(case):
        n = case["w"] * case["h"] * 3
        return (n + (n >> 12) + (n >> 14) + (n >> 25) + 13 + 36) * (1 + len(case["second"]))

    return 1024 + sum(map(size, bench.plan["images"])) * len(bench.plan["models"])


def summary(bench, request, approval):
    return {
        "request": request,
        "approval_sha256": approval,
        "images": len(bench.images),
        "second_passes_per_model": sum(len(p) for _, p in bench.images.values()),
        "models": len(bench.registry.models),
        "weights_bytes": sum(m["size"] for m in bench.plan["models"]),
        "max_reply_bytes": reply_bound(bench),
        "suites": list(bench.suites),
    }


def secret_file(path, create):
    if create:
        key = secrets.token_bytes(32)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        return key
    key = path.read_bytes()
    check(len(key) == 32)
    return key


def seal(stream, request, code, bench, key, approval):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    check(wire.sha(code) == request["code"] and wire.sha(wire.encode(request)) == approval)
    check(bench.plan_id == request["plan"])
    with tempfile.TemporaryFile() as clear:
        clear.write(code)
        bench.pack(clear)
        size = clear.tell()
        check(0 < size <= LIMIT, "relay size limit")
        clear.seek(0)
        wire.put_header(
            stream, {"request": request, "approval": approval, "key": key.hex(), "size": size}
        )
        cipher = AESGCM(key)
        for i in range((size + PART - 29) // (PART - 28)):
            nonce = secrets.token_bytes(12)
            stream.write(
                nonce + cipher.encrypt(nonce, clear.read(PART - 28), f"{approval}/{i}".encode())
            )


def deliver(bench, reply, key, approval, dest):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    reply.seek(0)
    iv = wire.exact(reply, 12)
    data = reply.read(384_000_017)
    check(len(data) <= 384_000_016, "oversized result")
    rgb = AESGCM(key).decrypt(iv, data, ("closed/" + approval).encode())
    bench.publish(io.BytesIO(rgb), dest)


def execute(args):
    bench = Bench(args.config)
    config = json.loads(args.request.read_text(encoding="utf-8-sig"))
    request, code, approval = proposal(bench, config)
    print(json.dumps(summary(bench, request, approval)), flush=True)
    if args.action == "plan":
        return
    check(approval == args.approve_sha256, "approved plan changed")
    check(not args.dest.exists() and args.dest.parent.is_dir(), "need a new output directory")
    create = args.action == "start"
    check(not create or args.confirm_paid, "explicit paid approval required")
    if create:
        # Validate both endpoints before claiming a one-shot run locally.
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        AESGCM(b"\0" * 32)
        with tempfile.TemporaryFile() as stream, tempfile.TemporaryFile() as status:
            wire.put_header(stream, {"request": request, "approval": approval})
            exchange(args.host, REMOTE + " check", stream, status, 60, 1024)
            status.seek(0)
            check(status.read() == b"ready\n", "relay is not ready")
    vault = Path(os.environ.get("LOCALAPPDATA", Path.home())) / ".pixelarter-cloud"
    vault.mkdir(mode=0o700, exist_ok=True)
    keypath = vault / (request["run_id"] + ".pxkey")
    with tempfile.TemporaryFile() as stream, tempfile.TemporaryFile() as result:
        key = secret_file(keypath, create)
        if create:
            seal(stream, request, code, bench, key, approval)
            command = REMOTE + " start --confirm-paid " + approval
        else:
            wire.put_header(stream, {"run_id": request["run_id"], "approval": approval})
            command = REMOTE + " fetch"
        exchange(
            args.host,
            command,
            stream,
            result,
            request["policy"]["deadline_seconds"] + 2400 if create else 1200,
            384_000_028,
        )
        deliver(bench, result, key, approval, args.dest)
    print(json.dumps({"run_id": request["run_id"], "status": "published"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "start", "fetch"):
        cmd = actions.add_parser(name)
        cmd.add_argument("config", type=Path)
        cmd.add_argument("request", type=Path)
        if name != "plan":
            cmd.add_argument("dest", type=Path)
            cmd.add_argument("--host", default="main")
            cmd.add_argument("--approve-sha256", required=True)
        if name == "start":
            cmd.add_argument("--confirm-paid", action="store_true", required=True)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
