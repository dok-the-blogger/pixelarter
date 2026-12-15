"""Exercise real Lab inference in separate workspaces with disposable, tiny Unified weights."""

import hashlib
import io
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from pixelarter.cloud_lab import wire, worker
from pixelarter.cloud_lab.bench import Bench
from pixelarter.config import ModelConfig
from pixelarter.formats.pixelart import save_pixelart
from pixelarter.lab import LabRunner, import_wild_manifest
from pixelarter.lab.paired import QUASI_ART_CASES, load_batch_suite
from pixelarter.lab.registry import sha256_file
from pixelarter.lab.strokes import VERSION, fingerprinted_inputs
from pixelarter.models.factory import build_model
from pixelarter.models.pixelart import PixelArtImage


@pytest.fixture
def sample(tmp_path):
    models = []
    for i in range(2):
        ident = f"hidden-job-{i}"
        path = tmp_path / "runs" / ident / "latest_model.pth"
        path.parent.mkdir(parents=True)
        torch.manual_seed(i)
        model = build_model(ModelConfig(name="unified_palette_cnn", base_channels=16, num_blocks=2))
        torch.save({"model_state_dict": model.state_dict()}, path)
        models.append(
            {
                "alias": f"private-{i}",
                "job_id": ident,
                "sha256": sha256_file(path),
                "channels": 16,
                "blocks": 2,
            }
        )
    lab = tmp_path / "bench"
    lab.mkdir()
    rgb = np.zeros((32, 32), dtype=np.int32)
    rgb[1:-1, 4::4] = 1
    rgb[16, :] = 2
    save_pixelart(
        PixelArtImage(
            width=32,
            height=32,
            palette_mode="embedded",
            palette_id=None,
            palette=["#222233", "#ededed", "#def012"],
            transparent_index=None,
            indices=rgb,
        ),
        lab / "hidden-name.pixelart",
    )
    paired = lab / "paired_suite.json"
    paired.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "works_dir": ".",
                "cases": list(QUASI_ART_CASES),
                "strokes": True,
                "benchmark": "calib_art_quasi",
            }
        )
    )
    _, sha, works, _ = load_batch_suite(paired)
    fingerprint = hashlib.sha256((VERSION + sha).encode())
    fingerprinted_inputs(works[0], fingerprint)
    wild = lab / "wild_suite.json"
    source = lab / "secret"
    source.mkdir()
    Image.fromarray(np.random.default_rng(32).integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(
        source / "source.jpg"
    )
    manifest = lab / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "works": [
                    {
                        "id": "secret",
                        "title": "hidden title",
                        "grid": [16, 16],
                        "cell_size": 4,
                        "sample_side": 4,
                        "palette_rgb": [[0, 0, 0], [255, 255, 255]],
                        "modes": {"mean": {}, "medoid": {}},
                    }
                ]
            }
        )
    )
    import_wild_manifest(manifest, output_manifest_path=wild)
    config = tmp_path / "private.json"
    config.write_text(
        json.dumps(
            {
                "models": models,
                "pair": ["private-0", "private-1"],
                "suites": [
                    {
                        "name": "art",
                        "dir": "bench",
                        "works": 1,
                        "paired_sha256": sha256_file(paired),
                        "wild_sha256": sha256_file(wild),
                        "strokes_sha256": fingerprint.hexdigest(),
                    }
                ],
            }
        )
    )
    return config


def packet(bench):
    stream = io.BytesIO()
    bench.pack(stream)
    stream.seek(0)
    return stream


def test_real_round_trip_matches_lab_including_wild_and_strokes(sample, tmp_path):
    bench = Bench(sample)
    stream = packet(bench)
    for value in (
        b"hidden-name",
        b"hidden-job",
        b"private-0",
        b"hidden title",
        str(tmp_path).encode(),
    ):
        assert value not in stream.getvalue()
    reply = io.BytesIO()
    worker.run(stream, reply, device="cpu")
    reply.seek(0)
    out = tmp_path / "report"
    bench.publish(reply, out, device="cpu")
    lab = tmp_path / "bench"
    native = LabRunner(tmp_path / "native", device="cpu")
    wild = lab / "wild_suite.json"
    ui, digest = native.evaluate_wild_suite(bench.registry, json.loads(wild.read_bytes()))
    native.publish(
        bench.registry,
        paired_path=lab / "paired_suite.json",
        wild_path=wild,
        wild_ui=ui,
        wild_digest=digest,
        auto_quasi=False,
    )
    assert native.model_forward_calls > 0
    expected = json.loads((native.lab_dir / "ai_digest.json").read_bytes())
    actual = json.loads((out / "art" / "ai_digest.json").read_bytes())
    assert actual["cache_stats"]["model_forward_calls"] == 0
    assert actual["cache_stats"]["raw_misses"] == 0
    for data in (expected, actual):
        del data["generated_at"], data["cache_stats"], data["strokes"]["cache"]
    assert actual == expected
    assert (out / "art" / "lab-data.js").read_bytes().startswith(b"window.__PIXELARTER_LAB_DATA__")
    assert (out / "art" / "index.html").is_file()
    for inp in (reply.getvalue()[:-10], reply.getvalue() + b"x", reply.getvalue()[:400]):
        with pytest.raises(ValueError):
            bench.publish(io.BytesIO(inp), tmp_path / "bad", device="cpu")
        assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="already exists"):
        bench.publish(io.BytesIO(), out)


def test_resident_and_corruption(sample, tmp_path):
    bench = Bench(sample, resident=True)
    data = packet(bench).getvalue()
    resident = tmp_path / "resident"
    resident.mkdir()
    assert len(data) < 50000
    for m in bench.registry.models:
        shutil.copyfile(m.weights_path, resident / (m.weights_sha256 + ".pth"))
    with pytest.raises(ValueError, match="weight source"):
        worker.run(io.BytesIO(data), io.BytesIO(), device="cpu")
    with pytest.raises(ValueError):
        worker.run(io.BytesIO(data + b"x"), io.BytesIO(), device="cpu", resident_dir=resident)
    reply = io.BytesIO()
    worker.run(io.BytesIO(data), reply, device="cpu", resident_dir=resident)
    changed = bytearray(reply.getvalue())
    changed[changed.index(10) + 6] ^= 1
    for broken, device in ((changed, "cpu"), (reply.getvalue(), "cuda")):
        with pytest.raises(ValueError):
            bench.publish(io.BytesIO(broken), tmp_path / "bad", device=device)
    with pytest.raises(ValueError, match="wrong result plan"):
        Bench(sample).publish(io.BytesIO(reply.getvalue()), tmp_path / "bad", device="cpu")
    (resident / (bench.registry.models[0].weights_sha256 + ".pth")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint"):
        worker.run(io.BytesIO(data), reply, device="cpu", resident_dir=resident)


def test_fail_closed(sample, tmp_path):
    bench = Bench(sample)
    changed = bytearray(packet(bench).getvalue())
    changed[changed.index(10) + 3] ^= 1
    with pytest.raises(ValueError, match="checkpoint"):
        worker.run(io.BytesIO(changed), io.BytesIO(), device="cpu")
    with pytest.raises(ValueError, match="revision"):
        wire.validate(dict(bench.plan, revision="0" * 64))
    with pytest.raises(ValueError):
        wire.validate(dict(bench.plan, images=[dict(bench.plan["images"][0], h=40000)]))
    with pytest.raises(ValueError):
        wire.validate(dict(bench.plan, command="anything"))
    parsed = json.loads(sample.read_bytes())
    parsed["suites"][0]["strokes_sha256"] = "0" * 64
    sample.write_text(json.dumps(parsed))
    with pytest.raises(ValueError, match="strokes"):
        Bench(sample)
    (tmp_path / "bench" / "paired_suite.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        Bench(sample)


def test_paid_approval_envelope_and_replay(sample, tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from pixelarter.cloud_lab import runpod

    bench = Bench(sample)
    request = {
        "run_id": "729600f7-ec88-49e3-b24e-327a3475a194",
        "policy": {
            "cloud": "SECURE",
            "gpu_id": "NVIDIA GeForce RTX 4090",
            "max_gpu_usd_hour": "0.89",
            "max_total_cents": 125,
            "fixed_cost_cents": 8,
            "deadline_seconds": 7200,
            "reserved_paid_seconds": 2700,
        },
    }
    doc, code, approval = runpod.proposal(bench, request)
    assert len(code) < 4 * 1024**2
    key = runpod.secret_file(tmp_path / "key", True)
    assert runpod.secret_file(tmp_path / "key", False) == key
    with pytest.raises(FileExistsError):
        runpod.secret_file(tmp_path / "key", True)
    stream = io.BytesIO()
    runpod.seal(stream, doc, code, bench, key, approval)
    stream.seek(0)
    header = wire.header(stream)
    assert header["approval"] == approval
    frames = bytearray()
    aes = AESGCM(key)
    idx = 0
    while part := stream.read(runpod.PART):
        frames.extend(aes.decrypt(part[:12], part[12:], f"{approval}/{idx}".encode()))
        idx += 1
    assert len(frames) == header["size"]
    assert frames == code + packet(bench).read()
    request["policy"]["max_total_cents"] += 1
    assert runpod.proposal(bench, request)[2] != approval
    with pytest.raises(ValueError):
        runpod.seal(io.BytesIO(), doc, code, bench, key, approval)
    request["policy"]["cloud"] = "COMMUNITY"
    with pytest.raises(ValueError):
        runpod.proposal(bench, request)


def test_ssh_transfer_is_gated(monkeypatch, sample, tmp_path):
    from pixelarter.cloud_lab import __main__ as cli

    def unexpected(*args):
        pytest.fail("SSH was contacted")

    monkeypatch.setattr(cli, "exchange", unexpected)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cloud_lab",
            "ssh",
            str(sample),
            str(tmp_path / "out"),
            "--approve-sha256",
            "0" * 64,
            "--host",
            "already-provisioned",
        ],
    )
    with pytest.raises(ValueError, match="approved plan changed"):
        cli.main()
    assert not (tmp_path / "out").exists()


def test_only_tensors_are_transferred_and_plan_is_repeatable(sample):
    original = json.loads(sample.read_bytes())
    job = original["models"][0]
    path = sample.parent / "runs" / job["job_id"] / "latest_model.pth"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved.update(
        config={"data_dir": "hidden-training-folder"},
        optimizer_state_dict={"x": torch.ones(100000)},
    )
    torch.save(saved, path)
    job["sha256"] = sha256_file(path)
    sample.write_text(json.dumps(original))
    bench = Bench(sample)
    assert bench.plan_id == Bench(sample).plan_id
    assert bench.registry.models[0].weights_sha256 == job["sha256"]
    assert bench.plan["models"][0]["size"] < path.stat().st_size
    assert b"hidden-training-folder" not in packet(bench).getvalue()
    state = torch.load(io.BytesIO(bench.tensors[0]), map_location="cpu", weights_only=True)
    assert state.keys() == saved["model_state_dict"].keys()
    assert all(torch.equal(v, state[k]) for k, v in saved["model_state_dict"].items())


def test_preflight_cpu_lab_has_no_network_or_inference(sample, monkeypatch):
    from pixelarter.cloud_lab import runpod
    from pixelarter.lab.registry import ModelRegistry

    def unexpected(*args, **kwargs):
        pytest.fail("plan may not run inference, contact relay or write a key")

    for key in ("exchange", "secret_file", "seal"):
        monkeypatch.setattr(runpod, key, unexpected)
    monkeypatch.setattr(worker, "run", unexpected)
    root = sample.parent / "lab-cloud-plan-test"
    root.mkdir()
    config = {
        "operation": "plan",
        "request": {
            "run_id": "729600f7-ec88-49e3-b24e-327a3475a194",
            "policy": {
                "cloud": "SECURE",
                "gpu_id": "NVIDIA GeForce RTX 4090",
                "max_gpu_usd_hour": "0.89",
                "max_total_cents": 150,
                "fixed_cost_cents": 8,
                "deadline_seconds": 7200,
                "reserved_paid_seconds": 3600,
            },
        },
    }
    spec = json.loads(sample.read_bytes())
    for m in spec["models"]:
        m["path"] = "../runs/" + m["job_id"] + "/latest_model.pth"
    spec["suites"][0]["dir"] = "../bench"
    (root / "bench.cloud-lab.json").write_text(json.dumps(spec))
    meta = root / "cloud-preflight.json"
    meta.write_text(json.dumps(config))
    registry = ModelRegistry()
    registry.save(root / "models.json")
    with pytest.raises(ValueError):
        LabRunner(root, device="cuda").publish(registry)
    stats = LabRunner(root, device="cpu").publish(registry)
    report = json.loads((root / "ai_digest.json").read_bytes())
    assert (
        not stats.model_forward_calls
        and not report["paid_start"]
        and not report["scores_available"]
    )
    assert report["models"] == 2 and report["second_passes_per_model"] == 2
    assert len(report["approval_sha256"]) == 64 and (root / "index.html").is_file()
    assert "hidden-job" not in (root / "lab-data.js").read_text()
    config["operation"] = "start"
    meta.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        LabRunner(root, device="cpu").publish(registry)


def test_changed_paired_reference_cannot_publish_without_strokes(sample, tmp_path):
    manifest = tmp_path / "bench/paired_suite.json"
    suite = json.loads(manifest.read_bytes())
    suite["strokes"] = False
    suite["cases"] = ["clean"]
    manifest.write_text(json.dumps(suite))
    spec = json.loads(sample.read_bytes())
    spec["suites"][0].pop("strokes_sha256")
    spec["suites"][0]["paired_sha256"] = sha256_file(manifest)
    sample.write_text(json.dumps(spec))
    bench = Bench(sample)
    reply = io.BytesIO()
    worker.run(packet(bench), reply, device="cpu")
    # Same RGB grids. Only the fingerprint of the underlying dataset has changed.
    (tmp_path / "bench/hidden-name.pixelart").rename(tmp_path / "bench/renamed.pixelart")
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="paired reference data changed"):
        bench.publish(io.BytesIO(reply.getvalue()), out, device="cpu")
    assert not out.exists()


def test_detached_handoff(sample, tmp_path, monkeypatch):
    import runpy
    import subprocess
    import sys
    from pathlib import Path

    from pixelarter.cloud_lab import runpod

    pytest.importorskip("cryptography")
    client = runpy.run_path(str(Path(__file__).parents[1] / "scripts/cloud_lab_remote.py"))
    policy = {
        "run_id": "3494c30a-1ff6-4af0-ab52-21e2718eeb02",
        "policy": {
            "cloud": "SECURE",
            "gpu_id": "NVIDIA GeForce RTX 4090",
            "max_gpu_usd_hour": "0.89",
            "max_total_cents": 125,
            "fixed_cost_cents": 8,
            "deadline_seconds": 7200,
            "reserved_paid_seconds": 2700,
        },
    }
    doc, _, approval = runpod.proposal(Bench(sample), policy)
    calls = []
    ident = policy["run_id"]
    receipt = {"accepted": True, "run_id": ident, "approval": approval}

    def exchange(host, command, stream, reply, timeout, limit):
        assert host == "demo"
        stream.seek(0)
        # Pass the actual stdin handle across a process boundary, just like SSH.
        probe = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
            ],
            stdin=stream,
            stdout=subprocess.PIPE,
            check=True,
            timeout=15,
        )
        received = io.BytesIO(probe.stdout)
        header = wire.header(received)
        calls.append(command)
        if command.endswith("/launch.py check"):
            assert header == {"request": doc, "approval": approval}
            reply.write(b"ready\n")
        elif command.endswith("/handoff.py submit --confirm-paid " + approval):
            assert header["approval"] == approval and header["request"] == doc
            assert header["key"] not in command
            assert received.read(8)
            wire.put_header(reply, receipt)
        elif command.endswith("/handoff.py status"):
            assert header == {"run_id": ident, "approval": approval}
            wire.put_header(reply, {"run_id": ident, "events": [{"stage": "grant"}]})
        else:
            pytest.fail("unexpected SSH command")

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setitem(client["submit"].__globals__, "exchange", exchange)
    args = ("demo", sample, policy, approval)
    with pytest.raises(ValueError, match="explicit paid"):
        client["submit"](*args)
    with pytest.raises(ValueError, match="plan changed"):
        client["submit"](*args[:3], "1" * 64, confirm_paid=True)
    assert calls == []
    assert client["submit"](*args, confirm_paid=True) == receipt
    with pytest.raises(ValueError, match="already claimed"):
        client["submit"](*args, confirm_paid=True)
    assert len(calls) == 2
    sample.unlink()
    assert client["status"]("demo", ident, approval)["events"] == [{"stage": "grant"}]
    assert len(calls) == 3
