"""Choose the checkpoint clock or the training duration supplied by the caller."""

import math


def number(value):
    return type(value) in (int, float) and 0 <= value < 1e30 and math.isfinite(value)


def complete_checkpoint(raw, epoch):
    if not isinstance(raw, dict) or not number(raw.get("cumulative_train_seconds")):
        return False
    history = raw.get("epoch_history")
    if history is None:
        return raw.get("resumed_from_epoch", 0) == 0
    return type(epoch) is int and epoch > 0 and len(history) == epoch and history[0]["epoch"] == 1


def duration(seconds=None, source="unavailable"):
    return {"cumulative_train_seconds": seconds, "training_time_source": source}


def evaluation_duration(raw, epoch, receipt):
    if complete_checkpoint(raw, epoch):
        return duration(raw["cumulative_train_seconds"], "checkpoint_timing")
    return receipt or duration()
