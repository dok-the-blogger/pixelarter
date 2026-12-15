"""Передача одной заявки в DOK Compute lab-v2. Без аренд при просмотре статуса."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import uuid
from pathlib import Path

from pixelarter.cloud_lab import runpod, wire
from pixelarter.cloud_lab.bench import Bench
from pixelarter.cloud_lab.transport import exchange
from pixelarter.cloud_lab.wire import check

BASE = "/usr/bin/python3 -I -B /opt/dok-compute/lab-v2/"
HANDOFF = BASE + "handoff.py "
CLI = BASE + "launch.py "


def request(host, command, stream, timeout=60):
    reply = io.BytesIO()
    exchange(host, command, stream, reply, timeout, 32768)
    reply.seek(0)
    if command == CLI + "check":
        check(reply.read() == b"ready\n", "relay is not ready")
        return None
    result = wire.header(reply)
    check(not reply.read(1), "trailing data")
    return result


def status(host, run_id, approval):
    check(str(uuid.UUID(run_id)) == run_id and wire.SHA.fullmatch(approval))
    # SSH получает stdin как дескриптор процесса, в том числе для коротких запросов.
    with tempfile.TemporaryFile() as stream:
        wire.put_header(stream, {"run_id": run_id, "approval": approval})
        result = request(host, HANDOFF + "status", stream)
    check(result.keys() == {"run_id", "events"} and result["run_id"] == run_id)
    check(isinstance(result["events"], list) and len(result["events"]) <= 32)
    return result


def submit(host, config, policy, approved, *, confirm_paid=False):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    check(confirm_paid is True, "explicit paid approval required")
    AESGCM(bytes(32))
    bench = Bench(config)
    doc, code, approval = runpod.proposal(bench, policy)
    check(approved == approval, "approved plan changed")
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / ".pixelarter-cloud"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    keyfile = folder / (doc["run_id"] + ".pxkey")
    check(not keyfile.exists(), "already claimed, use status or fetch")
    with tempfile.TemporaryFile() as query:
        wire.put_header(query, {"request": doc, "approval": approval})
        request(host, CLI + "check", query)
    # После создания файла ключа этот UUID не может быть повторно отправлен.
    key = runpod.secret_file(keyfile, True)
    with tempfile.TemporaryFile() as stream:
        runpod.seal(stream, doc, code, bench, key, approval)
        result = request(host, HANDOFF + "submit --confirm-paid " + approval, stream, 2400)
    check(
        result == {"accepted": True, "run_id": doc["run_id"], "approval": approval}
        and result["accepted"] is True,
        "missing receipt, check status",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("submit", "status"):
        cmd = actions.add_parser(name)
        if name == "submit":
            cmd.add_argument("config", type=Path)
            cmd.add_argument("--confirm-paid", action="store_true", required=True)
        cmd.add_argument("request", type=Path)
        cmd.add_argument("--host", required=True)
        cmd.add_argument("--approve-sha256", required=True)
    args = parser.parse_args()
    policy = json.loads(args.request.read_text(encoding="utf-8-sig"))
    if args.action == "status":
        result = status(args.host, policy["run_id"], args.approve_sha256)
    else:
        result = submit(
            args.host, args.config, policy, args.approve_sha256, confirm_paid=args.confirm_paid
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
