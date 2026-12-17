"""Opt-in put nudge (mission_info `put_nudge`, default OFF; put_place probe 2026-12-10, written for 1-8_107).

A fixed xyz offset (metres) added to the target of the plain `put` skill on the named destination, whatever the run's
flags. `subtask_offset` entries act only with --manually_set_offset 1, so a no-preference run with the SK / NAIVE flags
cannot get a per-mission put correction; this key can. Measured need (1-8_107 no-preference, roll-8 pick): the cheese is
released 1.2-1.7 cm -x and 0.3-0.8 cm -y of the bowl centre (open-loop put, controller lag) and the bowl then rests 3.5-5.3 deg
tilted. The offset adds to subtask_offset where that also acts (WITH runs with S3): set the WITH entry to old - nudge to keep
the WITH put where it was.
Config:
  put_nudge:
    akita_black_bowl_1: [0.014, 0.006, 0.0]
Off (no `put_nudge` key) or another destination: nudge() returns the offset it was given (same object).
"""
import numpy as np

_CFG = None


def set_put_nudge(cfg):
    global _CFG
    if not cfg:
        _CFG = None
        return
    if not isinstance(cfg, dict):
        raise ValueError(f"put_nudge must be a mapping, got {type(cfg).__name__}")
    out = {}
    for name, v in cfg.items():
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or np.abs(a).max() > 0.05:
            raise ValueError(f"put_nudge.{name} must be [dx, dy, dz] with |.| <= 0.05 m, got {v}")
        out[str(name)] = a
    _CFG = out


def put_nudge_enabled():
    return _CFG is not None


def nudge(target, offset):
    """offset of the put (array-like of 3) -> offset + the configured nudge for this destination, else the same object."""
    if _CFG is None:
        return offset
    a = _CFG.get(str(target).replace("_main", ""))
    if a is None:
        return offset
    return [float(offset[i]) + float(a[i]) for i in range(3)]
