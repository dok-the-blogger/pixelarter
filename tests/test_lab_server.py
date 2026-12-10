"""End-to-end functional and ALLOW/DENY security tests for `pixelarter.lab.server`."""

from __future__ import annotations

import http.client
import io
import json
import threading
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import torch
from PIL import Image

from pixelarter.config import ModelConfig
from pixelarter.lab import (
    CHALLENGE_DETAIL,
    LabLiveWorkspace,
    ModelEntry,
    ModelRegistry,
    create_lab_http_server,
    detect_wild_cell_size,
    ensure_server_token_file,
    fit_wild_palette,
)
from pixelarter.models.factory import build_model


def _save_tiny_weights(path: Path, seed: int) -> None:
    torch.manual_seed(seed)
    net = build_model(ModelConfig(name="residual_cnn", base_channels=8, num_blocks=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": net.state_dict()}, path)


def _make_upscaled_png_bytes(grid_w: int = 16, grid_h: int = 16, scale: int = 4) -> bytes:
    grid = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)
    grid[4:12, 4:12] = [50, 180, 90]
    grid[6, 6] = [245, 25, 35]  # rare high-contrast 1px accent
    upscaled = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)
    buf = io.BytesIO()
    Image.fromarray(upscaled, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _setup_live_lab(tmp_path: Path) -> tuple[Path, LabLiveWorkspace]:
    lab_dir = tmp_path / "lab"
    w_a = tmp_path / "weights" / "model_a.pth"
    w_b = tmp_path / "weights" / "model_b.pth"
    w_c = tmp_path / "weights" / "model_c.pth"
    _save_tiny_weights(w_a, seed=11)
    _save_tiny_weights(w_b, seed=22)
    _save_tiny_weights(w_c, seed=33)

    reg = ModelRegistry()
    for alias, role, wpath, jid in [
        ("stage6-base", "champion", w_a, "11111111-1111-4111-8111-111111111111"),
        ("stage7-cand", "candidate", w_b, "22222222-2222-4222-8222-222222222222"),
        ("stage5-arch", "baseline", w_c, "33333333-3333-4333-8333-333333333333"),
    ]:
        reg.upsert(
            ModelEntry(
                alias=alias,
                job_id=jid,
                role=role,
                architecture="residual_cnn",
                base_channels=8,
                num_blocks=1,
                input_size=16,
                target_size=8,
                weights_path=str(wpath),
            )
        )
    reg.set_ab_roles("stage6-base", "stage7-cand")
    reg.save(lab_dir / "models.json")
    return lab_dir, LabLiveWorkspace(lab_dir, device="cpu", batch_size=4)


def test_detect_wild_cell_size_and_accent_palette_rescue() -> None:
    png_bytes = _make_upscaled_png_bytes(grid_w=16, grid_h=16, scale=4)
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    assert detect_wild_cell_size(rgb) == 4

    # Construct 20 noisy background shades + 1 rare high-contrast red accent cell
    rng = np.random.default_rng(42)
    cells = rng.integers(20, 60, size=(256, 3), dtype=np.uint8)
    cells[0] = [250, 20, 30]
    sampled = cells.reshape(16, 16, 3)
    pal = np.asarray(fit_wild_palette(sampled, sampled, limit=8), dtype=np.float32)
    min_dist_to_red = float(np.sqrt(((pal - np.array([250.0, 20.0, 30.0])) ** 2).sum(axis=1)).min())
    assert min_dist_to_red == 0.0


def test_http_server_security_allow_and_deny_controls(tmp_path: Path) -> None:
    lab_dir, workspace = _setup_live_lab(tmp_path)
    _, token = ensure_server_token_file(lab_dir, port=0)

    with create_lab_http_server(workspace, host="127.0.0.1", port=0, token=token) as httpd:
        port = httpd.server_port
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            def req(
                method: str,
                path: str,
                body: bytes | None = None,
                headers: dict[str, str] | None = None,
            ) -> tuple[int, dict[str, str], bytes]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request(method, path, body=body, headers=headers or {})
                    resp = conn.getresponse()
                    raw = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                    return resp.status, hdrs, raw
                finally:
                    conn.close()

            # DENY 1: Unauthenticated status returns exact 401 challenge
            st, _, raw = req("GET", "/api/lab/status")
            assert st == 401
            assert json.loads(raw) == {"detail": CHALLENGE_DETAIL}

            # DENY 2: Wrong token returns 401
            st, _, _ = req("GET", "/api/lab/status", headers={"X-Local-Lab-Token": "wrong-token-123456"})
            assert st == 401

            # DENY 3: DNS-rebinding Host header returns 403
            st, _, _ = req(
                "GET",
                "/api/lab/status",
                headers={"Host": "evil.rebind.invalid", "X-Local-Lab-Token": token},
            )
            assert st == 403

            # DENY 4: Cross-origin POST returns 403 even with token
            st, _, _ = req(
                "POST",
                "/api/lab/delete",
                body=b'{"upload_id":"u_12345678"}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://evil.example",
                    "X-Local-Lab-Token": token,
                },
            )
            assert st == 403

            # DENY 5: Query-string token is rejected on mutating POST
            st, _, _ = req(
                "POST",
                "/api/lab/delete?" + urlencode({"token": token}),
                body=b'{"upload_id":"u_12345678"}',
                headers={"Content-Type": "application/json"},
            )
            assert st == 401

            # ALLOW 1: GET /?token=<valid> serves HTML and sets HttpOnly SameSite=Strict cookie
            st, hdrs, html_bytes = req("GET", "/?" + urlencode({"token": token}))
            assert st == 200
            assert b"Pixelarter Lab" in html_bytes
            cookie_hdr = hdrs.get("set-cookie", "")
            assert "HttpOnly" in cookie_hdr and "SameSite=Strict" in cookie_hdr
            cookie_kv = cookie_hdr.split(";", 1)[0]

            # DENY 6: Cookie POST without X-Requested-With custom header is rejected (form CSRF guard)
            st, _, _ = req(
                "POST",
                "/api/lab/delete",
                body=b'{"upload_id":"u_12345678"}',
                headers={"Content-Type": "application/json", "Cookie": cookie_kv},
            )
            assert st == 401

            # DENY 7: Path traversal upload_id is rejected with 400
            st, _, _ = req(
                "POST",
                "/api/lab/delete",
                body=b'{"upload_id":"../models"}',
                headers={
                    "Content-Type": "application/json",
                    "Cookie": cookie_kv,
                    "X-Requested-With": "PixelarterLab",
                },
            )
            assert st == 400

            # ALLOW 2: Upload PNG via cookie + X-Requested-With, auto-detects cell_size=4
            png_bytes = _make_upscaled_png_bytes(grid_w=16, grid_h=16, scale=4)
            st, _, up_raw = req(
                "POST",
                "/api/lab/upload?filename=hero_sprite.png",
                body=png_bytes,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Cookie": cookie_kv,
                    "X-Requested-With": "PixelarterLab",
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            assert st == 200
            up_data = json.loads(up_raw)
            work = up_data["work"]
            uid = work["id"]
            assert work["is_upload"] is True
            assert work["cell_size"] == 4
            assert work["sample_side"] == 2
            assert (work["grid_width"], work["grid_height"]) == (16, 16)
            assert "stage6-base" in work["modes"]["medoid"]["models"]
            assert "stage7-cand" in work["modes"]["medoid"]["models"]

            # Recompute palette_limit change hits raw_pred cache for 1st pass
            raw_hits_before = workspace.runner.cache.raw_hits
            st, _, rec_raw = req(
                "POST",
                "/api/lab/recompute",
                body=json.dumps(
                    {
                        "upload_id": uid,
                        "cell_size": 4,
                        "sample_side": 2,
                        "palette_limit": 12,
                        "model_a": "stage6-base",
                        "model_b": "stage7-cand",
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Local-Lab-Token": token,
                },
            )
            assert st == 200
            rec_work = json.loads(rec_raw)["work"]
            assert rec_work["palette_limit"] == 12
            assert workspace.runner.cache.raw_hits > raw_hits_before

            # Promote upload into permanent wild_suite.json and lab-data.js
            st, _, prom_raw = req(
                "POST",
                "/api/lab/promote",
                body=json.dumps(
                    {
                        "upload_id": uid,
                        "title": "Герой · Боевой тест",
                        "bookmark": {"label": "Глаз героя", "x": 2, "y": 2, "size": 8},
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Local-Lab-Token": token,
                },
            )
            assert st == 200
            prom = json.loads(prom_raw)
            assert prom["deleted_upload_id"] == uid
            assert prom["promoted_work"]["title"] == "Герой · Боевой тест"
            # All 3 registered models were evaluated on promotion
            assert set(prom["promoted_work"]["modes"]["medoid"]["models"]) == {
                "stage6-base",
                "stage7-cand",
                "stage5-arch",
            }
            assert (lab_dir / "wild_suite.json").is_file()
            assert (lab_dir / "lab-data.js").is_file()

            # Upload and delete throwaway item
            st, _, up2_raw = req(
                "POST",
                "/api/lab/upload?filename=temp.png",
                body=png_bytes,
                headers={"Content-Type": "application/octet-stream", "X-Local-Lab-Token": token},
            )
            assert st == 200
            uid2 = json.loads(up2_raw)["work"]["id"]
            st, _, del_raw = req(
                "POST",
                "/api/lab/delete",
                body=json.dumps({"upload_id": uid2}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Local-Lab-Token": token},
            )
            assert st == 200
            assert json.loads(del_raw) == {"deleted": uid2}
            assert not (lab_dir / "uploads" / uid2).exists()
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
