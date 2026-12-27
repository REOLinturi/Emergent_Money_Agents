"""Restart-safe lab checkpoints for selected, not imposed, address books.

A complete directory is a private experimental artifact, not a production
checkpoint. Use a generation per save and only publish it after validation.
"""
import json
from hashlib import sha256
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import array_fields
from emergent_money.long_run import save_checkpoint, load_checkpoint, _atomic_write_json


def fingerprint(values):
    return sha256(memoryview(np.ascontiguousarray(values)).cast("B")).hexdigest()


def validate(e):
    if getattr(e, "_receiver_trial", False):
        raise ValueError("Receiver memory is an isolated trial, not a resumable state")
    if not getattr(e, "_day_full", True):
        raise ValueError("A partial GPU report is not a checkpoint")
    c = e.config
    scores = getattr(e, "_desk_scores", None)
    if (getattr(e, "_desk_mode", None) not in ("Own", "Both") or
            getattr(e, "_desk_day", None) != e.cycle-1 or
            not isinstance(scores, np.ndarray) or scores.dtype != np.float64 or
            scores.shape != (c.population*c.acquaintances,) or not np.isfinite(scores).all()):
        raise ValueError("Missing or stale private contact record")
    return scores


def save(e, root):
    data = validate(e)
    dest = Path(root)
    dest.mkdir(parents=True, exist_ok=True)
    tag = f"day_{e.cycle:07d}"
    out = dest/tag
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=dest, prefix="writing_") as folder:
        work = Path(folder)
        save_checkpoint(e, work, compressed=False)
        np.save(work/"benefit.npy", data, allow_pickle=False)
        receipt = dict(version=1, mode=e._desk_mode, cycle=e.cycle,
                       contact=fingerprint(e.state.friend_id), values=fingerprint(data))
        _atomic_write_json(work/"address_book.json", receipt)
        # Keep the temporary directory itself in place for automatic cleanup.
        out.mkdir()
        for file in ("checkpoint_latest.npz", "checkpoint_latest.json", "benefit.npy", "address_book.json"):
            (work/file).rename(out/file)
    return out


def restore(root):
    root = Path(root)
    receipt = json.loads((root/"address_book.json").read_text(encoding="utf-8"))
    if receipt["version"] != 1:
        raise ValueError("Address book format")
    e = load_checkpoint(root)
    data = np.load(root/"benefit.npy", allow_pickle=False)
    if (receipt["cycle"] != e.cycle or fingerprint(data) != receipt["values"]
            or fingerprint(e.state.friend_id) != receipt["contact"]):
        raise ValueError("Private book does not belong to this day or agent order")
    e._desk_scores = data
    e._desk_mode = receipt["mode"]
    e._desk_day = e.cycle-1
    e._day_full = True
    validate(e)
    return e


def verify(e, other):
    if (e.history != other.history or e.config != other.config or e.cycle != other.cycle or
            e._desk_mode != other._desk_mode or not np.array_equal(validate(e), validate(other))):
        raise AssertionError("Private checkpoint metadata changed")
    old, new = (dict(array_fields(m.state)) for m in (e, other))
    if old.keys() != new.keys():
        raise AssertionError("Array names changed")
    for key, x in old.items():
        y = new[key]
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            raise AssertionError(f"Different {key} after reload")
    return len(old)
