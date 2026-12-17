"""
Given a env, return the distance to certain object\area at that time step
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Set, Dict, Any, Tuple

from Utility.tool_func import to_sim_env_name
from .motion_preference import BaseMotionPreference


def _resolve_from(env, spec):
	if isinstance(spec, str):
		if spec in ("gripper", "eef"):
			try:
				eef_name = getattr(env.robots[0], "eef_name", "gripper0_eef")
				return env.sim.data.body_xpos[env.sim.model.body_name2id(eef_name)]
			except Exception:
				# Fallback: try as site name
				return env.sim.data.get_site_xpos(eef_name)
	# Default: use spec as a position
	return np.array(spec, dtype=float)


def _resolve_to(env, spec):
	# Dict spec with explicit type
    if isinstance(spec, dict):
        type_ = spec.get("type")
        name = spec.get("name")
        name=to_sim_env_name(name)
        if type_ == "site":
            return env.sim.data.get_site_xpos(name)
        elif type_ in ("body", "object"):
            try:
                bid = env.sim.model.body_name2id(name)
                return env.sim.data.body_xpos[bid]
            except Exception:
                # Fallback to logical object id mapping if available
                bid = env.obj_body_id[name]
                return env.sim.data.body_xpos[bid]
        else:
            raise ValueError(f"Unsupported to.type '{type_}'")
    # String: try site, then body, then obj_body_id
    name = spec
    try:
        return env.sim.data.get_site_xpos(name)
    except Exception:
        pass
    try:
        bid = env.sim.model.body_name2id(name)
        return env.sim.data.body_xpos[bid]
    except Exception:
        # logical object mapping
        bid = env.obj_body_id[name]
        return env.sim.data.body_xpos[bid]


# TODO, please define required parameters first
def distance_to_object():
    """
    Calculates a reward based on the distance between the gripper and a target object.
    The reward is shaped by a metric ('less_than' or 'greater_than') and a threshold.
    """
    def reward(env, params):
        target_name = params.get("target")
        metric = params.get("metric", "less_than")


        threshold = params.get("threshold", 0.05)

        if not target_name:
            raise ValueError("params['target'] is required for distance_to_object")

        # Resolve gripper and target positions

        gripper_pos = _resolve_from(env, "gripper")
        special_obj=["ground_1"]
        if target_name not in special_obj:
            target_pos = _resolve_to(env, {"type": "object", "name": target_name})
        else:
            target_pos=gripper_pos.copy()
            target_pos [2] = 0.0

        
        if gripper_pos is None or target_pos is None:
            return 0.0 # Cannot compute reward if positions are invalid

        # Calculate Euclidean distance
        dist = np.linalg.norm(np.asarray(gripper_pos, dtype=float) - np.asarray(target_pos, dtype=float))

        # Calculate reward based on the metric
        if metric == "less_than":
            # Reward is 1.0 if distance is less than threshold, falls off otherwise
            if dist < threshold:
                return 1.0
            return 1.0 / (1.0 + (dist - threshold))
        elif metric == "greater_than":
            # Reward is 1.0 if distance is greater than threshold, falls off otherwise
            if dist > threshold:
                return 1.0
            return dist / threshold
        else:
            # Default to simple inverse distance for backward compatibility or unknown metrics
            return 1.0 / (1.0 + dist)

    return reward


# "Keep away from X" 讲的是绕开, 不是从上方飞过。EE 在搬运段一律抬到 base+0.2 m 以上,
# 3D 距离里 z 差就占了 0.15-0.25 m, 把水平绕行淹没掉 (1-4_034: 3D ratio 1.06x, 水平 1.36x)。
AVOID_HORIZONTAL_ONLY = True


def _planar(a, b) -> float:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    return float(np.linalg.norm((a - b)[:2] if AVOID_HORIZONTAL_ONLY else (a - b)))


def _gripper_object_distance(env: Any, target_name: str) -> float | None:
    """Gripper→object distance in meters (horizontal when AVOID_HORIZONTAL_ONLY);
    None if unresolvable. Mirrors the position resolution inside distance_to_object()."""
    try:
        gripper_pos = _resolve_from(env, "gripper")
        if target_name == "ground_1":
            target_pos = np.asarray(gripper_pos, dtype=float).copy()
            target_pos[2] = 0.0
        else:
            target_pos = _resolve_to(env, {"type": "object", "name": target_name})
    except Exception:
        return None
    if gripper_pos is None or target_pos is None:
        return None
    return _planar(gripper_pos, target_pos)


class ApproachToObjectPreference(BaseMotionPreference):
    saturation = 0.2325

    def __init__(
        self,
        target_obj: str,
        threshold: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_obj = target_obj
        self.threshold = threshold
        self._reward_func = distance_to_object()
        self.type="ApproachToObjectPreference"

    def get_reward(self, env: Any) -> float:
        params = {
            "target": self.target_obj,
            "metric": "less_than",
            "threshold": self.threshold,
        }
        return self._reward_func(env, params)

    @property
    def objects_of_interest(self) -> Set[str]:
        return {self.target_obj}



class AvoidToObjectPreference(BaseMotionPreference):
    # M12 (2026-12-06): the raw is the DETOUR (see final_raw), in metres; with no
    # anchors a 15 cm detour reads 100. MEASURE = "clearance" keeps the old raw
    # (max over the carry of min(EE, carried obj) -> target distance), which the
    # grasp point and the route decided: on 4-8 compose the "pick from the left
    # edge" demos (no avoidance) read as high as the avoiding ones.
    saturation = 0.15
    MEASURE: str = "detour"
    # load_motion_prefs ignores anchors whose calibration block has another
    # `measure` (anchors in the old unit would map the detour onto a wrong scale)
    MEASURE_TAG_REQUIRED: bool = True
    DETOUR_MIN_CHORD_M: float = 0.03   # grasp -> place shorter than this: no line to deviate from
    RELEASE_SUSTAIN: int = 3           # gripper open this many steps in a row = the carried object was let go
    # A step is "transport" when the EE is farther than this from every task
    # object — approaches mandated by the task itself (reach the bowl, reach
    # the drawer) are excluded so the avoid raw only reflects path choice.
    TRANSPORT_TASK_ZONE_M: float = 0.15

    def __init__(
        self,
        target_obj: str,
        threshold: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_obj = target_obj
        self.threshold = threshold
        self._reward_func = distance_to_object()
        self.type="AvoidToObjectPreference"
        # Task-plan objects (set via set_task_context): transport gating
        # fallback + candidates for "the object currently carried".
        self.task_objects: list[str] = []
        from .episode_trace import EpisodeTrace
        self.trace = EpisodeTrace()
        # Per-step closest approach to the avoid target: EE, and the carried
        # task object (a task object within HELD_ZONE_M of the EE), if any.
        self._d_ee: list[float] = []
        self._d_obj: list[float] = []
        self._zone_ok: list[bool] = []   # legacy task-zone transport gate
        self._obst: list = []            # per-step xy of the avoid target (None if unresolvable)

    HELD_ZONE_M: float = 0.06   # task object this close to the EE counts as carried

    def set_task_context(self, task_objects) -> None:
        """Inject task_plan objects (from mission_info) for transport gating."""
        self.task_objects = [o for o in (task_objects or []) if o and o != self.target_obj]

    def reset(self, env: Any) -> None:
        self.trace.reset()
        self._d_ee, self._d_obj, self._zone_ok, self._obst = [], [], [], []

    def mark_success(self) -> None:
        self.trace.mark_success()

    def _in_transport(self, env: Any) -> bool:
        """Legacy gate: EE outside every task object's mandated-approach zone."""
        for obj in self.task_objects:
            d = _gripper_object_distance(env, obj)
            if d is not None and d <= self.TRANSPORT_TASK_ZONE_M:
                return False
        return True

    def _carried_object_distance(self, env: Any) -> float:
        """Distance from the carried task object (if any) to the avoid target."""
        best = float("inf")
        for obj in self.task_objects:
            d_ee = _gripper_object_distance(env, obj)
            if d_ee is None or d_ee > self.HELD_ZONE_M:
                continue
            try:
                p_obj = _resolve_to(env, {"type": "object", "name": obj})
                p_tgt = _resolve_to(env, {"type": "object", "name": self.target_obj})
                d = _planar(p_obj, p_tgt)
                best = min(best, d)
            except Exception:
                continue
        return best

    def get_reward(self, env: Any) -> float:
        self.trace.record(env)
        dist = _gripper_object_distance(env, self.target_obj)
        self._d_ee.append(dist if dist is not None else float("inf"))
        self._d_obj.append(self._carried_object_distance(env))
        self._zone_ok.append(self._in_transport(env))
        try:
            b = _resolve_to(env, {"type": "object", "name": self.target_obj})
            self._obst.append(None if b is None else np.array(b, dtype=float)[:2])
        except Exception:
            self._obst.append(None)
        params = {
            "target": self.target_obj,
            "metric": "greater_than",
            "threshold": self.threshold,
        }
        return self._reward_func(env, params)

    def _obstacle_xy(self, t: int):
        """xy of the avoid target at step t (the first resolvable step if t is not)."""
        if 0 <= t < len(self._obst) and self._obst[t] is not None:
            return self._obst[t]
        return next((b for b in self._obst if b is not None), None)

    def _carry_span(self) -> tuple[int, int] | None:
        """[grasp, release] of the first carry, or None if nothing was picked up.

        Grasp = carry_window's start (first closed step after the fingers first
        opened). Release = last step before the gripper stays open
        RELEASE_SUSTAIN steps (the trace end while still holding). Not
        carry_window's end, the start of the final descent: a path that lowers
        while it travels starts that descent mid-carry (1-4_053: the detour
        read 2-4 cm instead of 29-31). Not carry_span's last closed step either:
        closing the drawer afterwards (4-8) closes the gripper again."""
        win = self.trace.carry_window()
        if win is None:
            return None
        c0 = win[0]
        g = self.trace.grip
        w = np.abs(g[:, 0] - g[:, 1])
        is_open = w >= (w.min() + w.max()) / 2
        k = self.RELEASE_SUSTAIN
        for t in range(c0 + 1, len(w) - k + 1):
            if is_open[t: t + k].all():
                return c0, t - 1
        return c0, len(w) - 1

    def _detour(self, c0: int, c1: int, online: bool = False) -> float | None:
        """Largest sideways deviation (m) of the gripper's xy path over the carry
        [c0, c1] from the straight line grasp point -> release point, counted
        on the side where the path passes the obstacle.

        The side: where the path crosses the obstacle's position along the line,
        is it to the left or the right of the obstacle? A path that swings out
        on that side keeps away; bulging the other way (toward the obstacle)
        counts 0. When the obstacle is not between the two ends, the side away
        from it counts. A straight carry reads ~0 whatever its endpoints.

        Line shorter than DETOUR_MIN_CHORD_M: online -> None (no reading yet);
        at the end -> how far the carry moved away from the obstacle."""
        ee = self.trace.ee[:, :2]
        p0 = ee[c0]
        path = ee[c0: c1 + 1] - p0
        chord = ee[c1] - p0
        L = float(np.linalg.norm(chord))
        b = self._obstacle_xy(c0)
        if L < self.DETOUR_MIN_CHORD_M:
            if online:
                return None
            if b is None or float(np.linalg.norm(p0 - b)) < 1e-9:
                return 0.0
            a = (p0 - b) / float(np.linalg.norm(p0 - b))
            return float(max(0.0, float((path @ a).max())))
        u = chord / L
        nrm = np.array([-u[1], u[0]])
        off = path @ nrm
        if b is None:
            return float(np.abs(off).max())
        s_b, t_b = float((b - p0) @ nrm), float((b - p0) @ u)
        if 0.0 <= t_b <= L:
            k = int(np.argmin(np.abs(path @ u - t_b)))
            d = float(off[k]) - s_b
            side = np.sign(d) if abs(d) > 1e-9 else (-np.sign(s_b) or 1.0)
        else:
            side = -np.sign(s_b)
            if side == 0:
                return float(np.abs(off).max())
        return float(max(0.0, float((off * side).max())))

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        """M12: raw = detour (m) of the carry [grasp, release] (_carry_span), see
        _detour; no carry detected -> 0 (nothing was carried around anything).
        MEASURE = "clearance" -> the old raw (_clearance_raw)."""
        if self.MEASURE == "clearance":
            return self._clearance_raw(mean_reward)
        if self.trace.t_end == 0:
            return mean_reward
        span = self._carry_span()
        return 0.0 if span is None else self._detour(*span)

    def _clearance_raw(self, mean_reward: float | None = None) -> float | None:
        """(before M12) Raw = MAX of min(EE→target, carried_obj→target) over the carry
        segment [grasp, final-descent start]: how far the transport swings
        away from the avoid target.

        Why max, not min: in the SinglePref layouts the grasp point and the
        place point are both closer to the obstacle than any clearance the
        detour can achieve (1-4_034: bowl 0.23 m, cabinet 0.17 m from the
        bottle), so the min is pinned at the endpoints for pref and naive
        alike (0.20 vs 0.21). The excursion separates them (0.37 vs 0.31,
        AUROC 0.98 on 100 vs 10 demos). Fallbacks: legacy task-zone
        transport gate → ungated minimum (no carry detected)."""
        n = self.trace.t_end
        if n == 0:
            return mean_reward
        d = np.minimum(np.asarray(self._d_ee[:n]), np.asarray(self._d_obj[:n]))
        finite = np.isfinite(d)
        if not finite.any():
            return mean_reward
        win = self.trace.carry_window()
        if win is not None:
            c0, c1 = win[0], min(win[1], n - 1)
            seg_ok = finite[c0:c1 + 1]
            if seg_ok.any():
                return float(d[c0:c1 + 1][seg_ok].max())
        zone = np.asarray(self._zone_ok[:n], dtype=bool)
        if (zone & finite).any():
            return float(d[zone & finite].min())
        return float(d[finite].min())

    def running_raw(self) -> float | None:
        """M12: None until the carry has moved DETOUR_MIN_CHORD_M; then the detour
        of the carry so far, measured from the line grasp point -> current
        position (-> release point once released). A path that swings out and comes back only shows its detour once it
        turns back toward the goal, so the curve can rise late and is not
        monotone; the episode-end value is final_raw.

        (clearance) None until the carry starts (first gripper-closed step). Before that
        final_raw falls through to its task-zone / ungated-minimum fallbacks, which
        plots a value unrelated to the transport (1-4_070: 0.30 at steps 96-98, then
        0.14 once the bowl is held). The episode-end value is final_raw, unchanged."""
        if self.trace.t_end == 0 or self.trace.carry_window() is None:
            return None
        if self.MEASURE == "clearance":
            return self._clearance_raw()
        span = self._carry_span()
        return None if span is None else self._detour(*span, online=True)

    @property
    def objects_of_interest(self) -> Set[str]:
        return {self.target_obj}
