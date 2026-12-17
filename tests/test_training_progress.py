"""No GPU, network, work names or dataset contents in progress messages."""

import json
from pathlib import Path

from pixelarter.training import progress


def test_opt_in_and_completed_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(progress, "_sweep", 0)
    monkeypatch.delenv("PIXELARTER_PROGRESS", raising=False)
    progress.report_progress("cache", 1, 37)
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("PIXELARTER_PROGRESS", "1")
    path = Path(".pixelarter-progress.json")
    for sweep, phase in enumerate(("cache", "steps", "refresh", "steps"), 1):
        for done in range(1, 38):
            progress.report_progress(phase, done, 37)
            if done == 1 or done % 16 == 0 or done == 37:
                last = done
            assert json.loads(path.read_text()) == {
                "phase": phase,
                "sweep": sweep,
                "completed": last,
                "total": 37,
            }
    assert list(Path().iterdir()) == [path]


def test_invalid_counter_or_unwritable_sink(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIXELARTER_PROGRESS", "1")
    monkeypatch.setattr(progress, "_sweep", 0)
    progress.report_progress("cache", 0, 1035)
    progress.report_progress("steps", 314, 313)
    assert not list(tmp_path.iterdir())
    Path(".pixelarter-progress.tmp").mkdir()
    progress.report_progress("cache", 1, 1035)
    assert not Path(".pixelarter-progress.json").exists()
