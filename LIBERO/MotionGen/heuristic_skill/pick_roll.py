"""Opt-in pick roll (mission_info `pick_roll`, default OFF; put_place probe 2026-12-10, written for the cream cheese of
1-8_107 / 4-12_107, whose bowl stands 10-16 cm off along the finger axis: the hand's end (it reaches 10 cm along the
finger axis, its bottom 3 cm above the eef) hits the bowl rim at the bottom of a level top grasp in about half of the
layouts).
The top grasp of the named object (heuristic.pick, geometric path only) is rolled by `deg` about the horizontal axis
perpendicular to the finger axis, so that the hand's end on the side of `away_from` rises (deg 6 lifts it ~0.9 cm at
8.6 cm). Bench (bench_pick_roll.py): deg 6 -> no bowl contact on the touching layouts, cheese held, yaw unchanged.
Config:
  pick_roll:
    cream_cheese_1: {deg: 6, away_from: akita_black_bowl_1}
Off (no `pick_roll` key): adjust() returns the angle it was given (same object), nothing else runs.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

_CFG = None


def set_pick_roll(cfg):
    global _CFG
    if not cfg:
        _CFG = None
        return
    if not isinstance(cfg, dict):
        raise ValueError(f"pick_roll must be a mapping, got {type(cfg).__name__}")
    out = {}
    for name, c in cfg.items():
        if not isinstance(c, dict) or set(c) != {"deg", "away_from"}:
            raise ValueError(f"pick_roll.{name} must be {{deg: <float>, away_from: <object>}}, got {c}")
        deg = float(c["deg"])
        if not np.isfinite(deg) or abs(deg) > 30:
            raise ValueError(f"pick_roll.{name}.deg must be finite and |deg| <= 30")
        out[str(name)] = dict(deg=deg, away_from=str(c["away_from"]))
    _CFG = out


def pick_roll_enabled():
    return _CFG is not None


def adjust(env, target_name, angle):
    """angle (euler XYZ of the top grasp) -> rolled angle for a configured object, else the same angle object."""
    if _CFG is None:
        return angle
    c = _CFG.get(str(target_name).replace("_main", ""))
    if c is None:
        return angle
    r0 = R.from_euler("XYZ", angle)
    f = r0.apply([1.0, 0.0, 0.0])                     # finger axis (eef local x)
    f[2] = 0.0
    f = f / np.linalg.norm(f)
    h = np.cross([0.0, 0.0, 1.0], f)                  # roll axis; +theta moves the +f end down
    d = float((env.sim.data.get_body_xpos(c["away_from"] + "_main") - env.sim.data.get_body_xpos(target_name)) @ f)
    theta = -np.sign(d if d != 0 else 1.0) * c["deg"]  # lift the end on the away_from side
    return (R.from_rotvec(h * np.radians(theta)) * r0).as_euler("XYZ").tolist()
