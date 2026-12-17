"""Trajectory-shape preferences: straight path, height offset, rotation.

All three record an EpisodeTrace and compute the raw at episode end:

  StraightPathPreference  raw = path/chord − 1 over the carry segment
                          [grasp, start of final descent]. A pref demo lifts
                          diagonally while translating (→ ~0.05); the naive
                          lift-move-lower L gives ~0.4. The old whole-episode
                          running ratio collapsed because the end point comes
                          back to the start height (chord ≈ 0).
  HeightOffsetPreference  raw = max EE z over sustained lateral-move steps
                          (approach + carry; gen applies path_height_offset to
                          every move_to) relative to robot base z. "Move
                          higher" → larger; "Close to ground" → smaller; the
                          direction comes from the dual anchors.
  RotationPreference      raw = share of the episode's total wrist rotation
                          that happens on laterally-moving steps. "Rotate
                          when moving" pre-rotates during the approach move
                          (~0.87); the naive plan rotates in place above the
                          object (~0.27). The previous per-step mean over
                          the carry window missed the approach and diluted
                          the signal to noise level.
"""

import numpy as np
from typing import Any, Set
from .motion_preference import BaseMotionPreference
from .episode_trace import EpisodeTrace, quat_angle, read_base_z
from .transport_window import carry_span


class StraightPathPreference(BaseMotionPreference):
    saturation = 1.0
    INEFFICIENCY_HEADROOM: float = 10.0

    def __init__(
        self,
        max_deviation: float = 0.05,
        pref_description: str = "",
        pos_description: str = "",
    ):
        super().__init__(pref_description, pos_description)
        if max_deviation <= 0:
            raise ValueError("max_deviation must be positive")
        self.max_deviation = float(max_deviation)
        self.type = "StraightPathPreference"
        self.trace = EpisodeTrace()

    def reset(self, env: Any) -> None:
        self.trace.reset()

    def mark_success(self) -> None:
        self.trace.mark_success()

    @staticmethod
    def _inefficiency(pts: np.ndarray) -> float | None:
        if len(pts) < 2:
            return None
        path = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        chord = float(np.linalg.norm(pts[-1] - pts[0]))
        if chord < 1e-3:
            return None
        return path / chord - 1.0

    def get_reward(self, env: Any) -> float:
        self.trace.record(env)
        raw = self.final_raw()
        if raw is None:
            return 1.0
        return float(max(0.0, 1.0 - raw / (self.max_deviation * self.INEFFICIENCY_HEADROOM)))

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        """path/chord − 1 over [grasp, final-descent start]; whole episode
        (up to success) when no carry is detected."""
        ee = self.trace.ee
        if len(ee) < 2:
            return None
        win = self.trace.carry_window()
        pts = ee[win[0]: win[1] + 1] if win is not None else ee
        return self._inefficiency(pts)

    @property
    def objects_of_interest(self) -> Set[str]:
        return set()


def _first_grasp_step(grip: np.ndarray, close_m: float = 0.01) -> int | None:
    """First step, after the fingers first open (within 2 mm of their widest), where they sit >= close_m inside
    their widest gap; falls back to carry_span's start when no grasp closes that far (a very wide object).
    4-9_015 AB (2026-12-06): carry_span's (min + max) / 2 threshold moved past the first grasp when a later empty
    close on the drawer handle (gap 2-12 mm) pulled the minimum down. The 46.6 mm pudding hold then no longer
    counted as closed and the running curve scored the drawer height (0 instead of 100)."""
    w = np.abs(grip[:, 0] - grip[:, 1])
    if w.max() - w.min() < 1e-6:
        return None
    opened = int(np.flatnonzero(w >= w.max() - 0.002)[0])
    idx = np.flatnonzero(w[opened:] < w.max() - close_m)
    if len(idx):
        return opened + int(idx[0])
    span = carry_span(grip)
    return span[0] if span is not None else None


CARRY_MIN_M = 0.03   # a post-grasp lateral run counts for the running height once it has gone this far sideways


def _carry_runs(xy: np.ndarray, mask: np.ndarray, min_len: float = CARRY_MIN_M) -> np.ndarray:
    """`mask` restricted to its runs that have covered >= `min_len` sideways (summed step lengths) so far.
    M10c (2026-12-07): a diagonal lift drifts sideways for a few steps right after the grasp (4-10_070: 4 steps at
    ~3 mm/step while rising from z 0.47 to 0.51, ~1.3 cm); counting it plotted "close to ground" for ~27 steps of a
    no-preference lift until the real carry started. Episode-end values do not change on any of the 36 height
    tasks (10 demos per row checked)."""
    out = np.zeros_like(mask)
    idx = np.flatnonzero(mask)
    if not len(idx):
        return out
    br = np.flatnonzero(np.diff(idx) > 1)
    for a, b in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]):
        if np.linalg.norm(np.diff(xy[a:b + 1], axis=0), axis=1).sum() >= min_len:
            out[a:b + 1] = True
    return out


class HeightOffsetPreference(BaseMotionPreference):
    saturation = 1.0
    DEFAULT_SAFE_LIFT_M: float = 0.2

    def __init__(
        self,
        height_offset: float = 0.10,
        pref_description: str = "",
        pos_description: str = "",
    ):
        super().__init__(pref_description, pos_description)
        self.height_offset = float(height_offset)
        self.type = "HeightOffsetPreference"
        self.trace = EpisodeTrace()
        self._base_z: float | None = None

    def reset(self, env: Any) -> None:
        self.trace.reset()
        self._base_z = None

    def mark_success(self) -> None:
        self.trace.mark_success()

    def get_reward(self, env: Any) -> float:
        if self._base_z is None:
            self._base_z = read_base_z(env)
        self.trace.record(env)
        raw = self.final_raw()
        if raw is None or self.height_offset == 0.0:
            return 1.0
        observed = raw - self.DEFAULT_SAFE_LIFT_M
        err = abs(observed - self.height_offset)
        return float(max(0.0, 1.0 - err / max(abs(self.height_offset), 1e-3)))

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        """Max EE z over sustained lateral-move steps, relative to base z."""
        ee = self.trace.ee
        if len(ee) == 0:
            return None
        mask = self.trace.lateral_move_mask()
        z = ee[mask, 2] if mask.any() else ee[:, 2]
        return float(z.max() - (self._base_z or 0.0))

    def running_raw(self) -> float | None:
        """None until the first sustained lateral move made while holding something: before that final_raw's
        whole-trajectory fallback would plot the home pose height (a fake 0 or
        100 at the start of every curve). The episode-end value is final_raw."""
        if len(self.trace.ee) == 0:
            return None
        mask = self.trace.lateral_move_mask()
        if not mask.any():
            return None
        # the reach from the home pose to the object is a lateral move too; plotting it
        # shows "close to ground" satisfied (or "higher" violated) before anything is
        # carried. Wait for a lateral move made after the first grasp.
        grip = np.asarray(self.trace.grip)
        if grip.ndim != 2 or len(grip) != len(mask):      # no gripper trace recorded
            return self.final_raw()
        g0 = _first_grasp_step(grip)
        if g0 is None or not mask[g0:].any():
            return None
        # M10b (2026-12-06): while running, take the max only over lateral moves since the grasp. final_raw also
        # counts the reach, so on 4-10_070 the curve sat at the reach height's score (58) for ~30 steps after the
        # grasp until the carry rose above it. The replay re-scores the last frame with final_raw only when this is None.
        after = mask.copy()
        after[:g0] = False
        after = _carry_runs(np.asarray(self.trace.ee)[:, :2], after)   # M10c: not the lift's sideways drift
        if not after.any():
            return None
        return float(self.trace.ee[after, 2].max() - (self._base_z or 0.0))

    @property
    def objects_of_interest(self) -> Set[str]:
        return set()


class RotationPreference(BaseMotionPreference):
    saturation = 1.0
    # rad; below this the share is ill-conditioned (a few milliradians of noise
    # can read as "100% of rotation happened while translating") — report 0
    # instead. 0.1 rad ~ 6 deg; real episodes end at 0.20 (naive) to 1.76 (pref),
    # so only the near-zero opening of the running curve is affected.
    MIN_TOTAL_ROT: float = 0.1

    def __init__(
        self,
        angle_per_step: float = 0.1,
        lateral_thresh: float = 0.001,
        carry_only: bool = False,
        pref_description: str = "",
        pos_description: str = "",
    ):
        super().__init__(pref_description, pos_description)
        self.angle_per_step = float(angle_per_step)
        self.lateral_thresh = float(lateral_thresh)
        # carry_only: count rotation only inside the carry window (gripper closed, before the
        # final placing descent). "Rotate when moving" pick-and-place missions use this so that
        # a rotation during the empty-handed approach or at the drop does not score.
        self.carry_only = bool(carry_only)
        self.type = "RotationPreference"
        self.trace = EpisodeTrace()

    def reset(self, env: Any) -> None:
        self.trace.reset()

    def mark_success(self) -> None:
        self.trace.mark_success()

    def _split(self) -> tuple[float, float]:
        q = self.trace.quat
        if len(q) < 2:
            return 0.0, 0.0
        ang = np.array([quat_angle(q[i], q[i + 1]) for i in range(len(q) - 1)])
        lat = self.trace.lateral_step_mask(self.lateral_thresh)
        if self.carry_only:
            win = self.trace.carry_window()
            carry = np.zeros_like(lat)
            if win is not None:
                c0, t_desc = win
                carry[c0:max(t_desc, c0 + 1)] = True     # transitions i -> i+1 inside the carry
            lat = lat & carry
        return float(ang[lat].sum()), float(ang.sum())

    def get_reward(self, env: Any) -> float:
        self.trace.record(env)
        raw = self.final_raw()
        return float(raw) if raw is not None else 0.0

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        """Absolute EE rotation (rad) accumulated while translating laterally.

        The earlier ratio form (on_lat / total) normalised the signal away: a
        naive run that barely rotates still spends most of its few milliradians
        during transit, so the share sat near the pref value (1-8_061: pref
        0.775 vs naive 0.743, cohen_d 1.67, raw ranges overlapping). The
        absolute in-transit angle is what the preference actually asks for
        ("turn the object while you carry it") and separates cleanly
        (061: 0.72 vs 0.15 rad, d=35.9; 114: 1.53 vs 0.41 rad, d=98.9, no
        overlap in either). Direction/normalisation is handled downstream by
        the dual anchors.
        """
        if self.trace.n < 2:
            return None
        on_lat, _total = self._split()
        return float(on_lat)

    @property
    def objects_of_interest(self) -> Set[str]:
        return set()
