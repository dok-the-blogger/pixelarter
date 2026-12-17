"""Optional local progress for the matrix runner. A timer never counts as work."""

import json
import os
from pathlib import Path
from typing import Literal

_sweep = 0


def report_progress(phase: Literal["cache", "refresh", "steps"], done: int, total: int) -> None:
    """Call once per finished item from the training process, starting at one."""
    global _sweep
    if os.environ.get("PIXELARTER_PROGRESS") != "1" or not 1 <= done <= total:
        return
    if done == 1:
        _sweep += 1
    if done not in (1, total) and done % 16:
        return
    # The runner gives each arm its own private working directory.
    target = Path(".pixelarter-progress.json")
    temporary = target.with_suffix(".tmp")
    data = {"phase": phase, "completed": done, "total": total, "sweep": _sweep}
    try:
        with temporary.open("x", encoding="ascii") as stream:
            json.dump(data, stream)
        temporary.replace(target)
    except OSError:
        # A telemetry failure must not invalidate a trained checkpoint.
        return
