"""Skill-tier preference metrics (series 2).

Series-2 preferences live in the PLAN — the pref rollout runs `pick_left_edge`
where the naive runs plain `pick`. `TaskPlanCompliancePreference` cannot tell
them apart: both grasp the same object, so its per-subtask progress score is
identical on both sides. What actually differs is the *pose* the gripper takes
at the grasp / release instant, or whether the object is lifted at all.

Every class here follows the same contract as the motion-tier metrics
(`get_reward` per step, `final_raw()` once at the end), so the existing
dual-anchor calibration, satisfaction mapping and video renderer work
unchanged:

    satisfaction = clip( (raw - N) / (P - N), 0, 1 ) x 100

with P/N the pref/naive demo medians. Direction is encoded by sign(P - N), so
none of these need to know which way "more preferred" points.

Family coverage (see dataset/series_2/*/mission_info.yaml):

  grasp_offset   2-1 pick_left_edge / 2-13 pick_right_edge / 2-2 pick_back_edge
                 / 2-3 pick_handle  — grasp point shifted a few cm along one
                 object axis
  grasp_tilt     2-4 pick_top_angle / 2-5, 2-6 pick_from_side / 2-7
                 pick_horizontal / 2-11 pick_from_front — grasp point roughly
                 unchanged, gripper approach axis tilted 45-90 deg
  place_rotation 2-12 put_with_rotation — yaw swept while descending to place
  object_tilt    2-14 lay_down — object ends on its side instead of upright
  object_lift    2-8 push / 2-9 drag — object slides, never leaves the surface;
                 its `side` gate (trailing | leading) also checks WHERE the
                 gripper touches the object while it moves (behind it =
                 pushed, ahead of it = dragged)

2-10 throw is covered by the pre-existing `ReleaseHeightPreference`
(Preference/low_level/extra/release_height.py).
"""

from __future__ import annotations

from typing import Any, List, Set

import numpy as np

from .episode_trace import DEFAULT_FINGER_JOINTS
from .motion_preference import BaseMotionPreference

# Finger-gap (joint1 - joint2) thresholds for the Panda gripper: ~0.08 fully
# open, ~0.00 fully closed on a thin object.
GRIP_CLOSED_FRAC = 0.6   # gap below 60% of this episode's max = "closed"
LIFT_THRESH_M = 0.01     # object z above its own start = "picked up"
RELEASE_REOPEN_M = 0.01
GRASP_CLOSE_M = 0.01     # fingers must be >= 1 cm inside the fully-open gap for a lift to count as a grasp  # finger gap this much wider than while holding = "released"


def _body_pos(env: Any, name: str) -> np.ndarray:
    """Object body world position; tolerates the `_main` suffix convention."""
    for n in (f"{name}_main", name):
        try:
            return np.asarray(env.sim.data.get_body_xpos(n), dtype=np.float64).copy()
        except Exception:
            continue
    return np.zeros(3)


def _handle_offset_local(env: Any, name: str) -> np.ndarray | None:
    """Offset (OBJECT frame) from the body origin to the geom farthest from it
    in xy -- the handle on a mug. None when the body / its geoms are missing."""
    sim = env.sim
    bid = None
    for n in (f"{name}_main", name):
        try:
            bid = int(sim.model.body_name2id(n))
            break
        except Exception:
            continue
    if bid is None:
        return None
    origin = np.asarray(sim.data.body_xpos[bid], dtype=np.float64)
    mat = np.asarray(sim.data.body_xmat[bid], dtype=np.float64).reshape(3, 3)
    pts = [np.asarray(sim.data.geom_xpos[g], dtype=np.float64)
           for g in range(int(sim.model.ngeom)) if int(sim.model.geom_bodyid[g]) == bid]
    if not pts:
        return None
    d = np.asarray(pts) - origin
    far = d[int(np.argmax(np.linalg.norm(d[:, :2], axis=1)))]
    return mat.T @ far


def _body_mat(env: Any, name: str) -> np.ndarray:
    """Object body world rotation matrix (3x3), identity if unavailable."""
    for n in (f"{name}_main", name):
        try:
            return np.asarray(env.sim.data.get_body_xmat(n), dtype=np.float64).reshape(3, 3).copy()
        except Exception:
            continue
    return np.eye(3)


def _contact_geom_sets(model: Any, obj_name: str) -> tuple[set, set]:
    """(gripper geom ids, object geom ids), by the geoms' body names: the
    gripper is every `gripper0_*` body (finger / pad / hand collision geoms),
    the object is its `<name>_main` / `<name>` body and any `<name>_*` child."""
    grip: set = set()
    obj: set = set()
    body_of = np.asarray(model.geom_bodyid, dtype=int)
    names: dict = {}
    for g in range(int(model.ngeom)):
        bid = int(body_of[g])
        if bid not in names:
            try:
                names[bid] = str(model.body_id2name(bid) or "")
            except Exception:
                names[bid] = ""
        n = names[bid]
        if n.startswith("gripper0_"):
            grip.add(g)
        elif n == obj_name or n == f"{obj_name}_main" or n.startswith(f"{obj_name}_"):
            obj.add(g)
    return grip, obj


def _gripper_object_contacts(env: Any, obj_name: str, trace: "_GraspEventTrace") -> List[np.ndarray]:
    """World positions of this step's gripper<->object contact points, read from
    the sim's contact list (populated by sim.forward() / step()). Empty when the
    sim has no contact API (unit-test fakes) or nothing touches."""
    try:
        sim = env.sim
        data = sim.data
        ncon = int(data.ncon)
    except Exception:
        return []
    key = (id(sim.model), obj_name)
    if trace._geom_sets is None or trace._geom_sets[0] != key:
        try:
            trace._geom_sets = (key, _contact_geom_sets(sim.model, obj_name))
        except Exception:
            trace._geom_sets = (key, (set(), set()))
    grip, obj = trace._geom_sets[1]
    out: List[np.ndarray] = []
    if not grip or not obj:
        return out
    for i in range(ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in grip and g2 in obj) or (g2 in grip and g1 in obj):
            out.append(np.asarray(c.pos, dtype=np.float64).copy())
    return out


class _GraspEventTrace:
    """Per-step recorder for EE pose, gripper gap, one object's pose and the
    gripper<->object contact points.

    Derives the two instants every skill metric keys off:
      t_grasp   — the step just before the object first rises LIFT_THRESH_M
                  above its own start height (the gripper is closed on it and
                  sitting exactly at the grasp pose)
      t_release — the first step after t_grasp where the finger gap reopens
    Both are None when the episode never lifts the object (push / drag).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.ee: List[np.ndarray] = []
        self.ee_mat: List[np.ndarray] = []
        self.gap: List[float] = []
        self.obj: List[np.ndarray] = []
        self.obj_mat: List[np.ndarray] = []
        self.contacts: List[List[np.ndarray]] = []
        self._geom_sets = None

    def record(self, env: Any, obj_name: str) -> None:
        try:
            eef = getattr(env.robots[0], "eef_name", "gripper0_eef")
        except Exception:
            eef = "gripper0_eef"
        try:
            self.ee.append(np.asarray(env.sim.data.get_body_xpos(eef), dtype=np.float64).copy())
            self.ee_mat.append(
                np.asarray(env.sim.data.get_body_xmat(eef), dtype=np.float64).reshape(3, 3).copy())
        except Exception:
            self.ee.append(np.zeros(3))
            self.ee_mat.append(np.eye(3))
        # The offline replay shim (scripts/calibrate_low_pref._wrap_env) has no
        # `.gripper`, so fall back to the Panda joint names like EpisodeTrace does.
        try:
            names = list(env.robots[0].gripper.joints)[:2]
        except Exception:
            names = list(DEFAULT_FINGER_JOINTS)
        try:
            q = [float(env.sim.data.get_joint_qpos(n)) for n in names]
            self.gap.append(abs(q[0] - q[1]))
        except Exception:
            self.gap.append(0.0)
        self.obj.append(_body_pos(env, obj_name))
        self.obj_mat.append(_body_mat(env, obj_name))
        self.contacts.append(_gripper_object_contacts(env, obj_name, self))

    @property
    def n(self) -> int:
        return len(self.ee)

    def t_lift(self) -> int | None:
        """First step the object sits LIFT_THRESH_M above its start height WITH
        the fingers at least GRASP_CLOSE_M inside their fully-open gap. A bowl
        rim can be levered 1 cm up by a descending open finger long before the
        fingers close on it; that bump is not a grasp."""
        if self.n < 3:
            return None
        z = np.array([p[2] for p in self.obj])
        g = np.asarray(self.gap, dtype=float)
        closing = g < (float(g.max()) - GRASP_CLOSE_M) if g.max() > 1e-9 else np.ones_like(g, dtype=bool)
        rise = np.nonzero((z - z[0] > LIFT_THRESH_M) & closing)[0]
        return int(rise[0]) if len(rise) else None

    def t_grasp(self) -> int | None:
        tl = self.t_lift()
        return max(0, tl - 1) if tl is not None else None

    def t_release(self) -> int | None:
        tg = self.t_grasp()
        if tg is None or self.n < 3:
            return None
        g = np.asarray(self.gap, dtype=float)
        if g.max() <= 1e-9:
            return None
        # "closed" = within RELEASE_REOPEN_M of the gap measured while holding
        # the object (a wide can closes at 60%+ of the open gap, so a fraction
        # of the max gap never registers as closed for it)
        hold = float(np.min(g[tg:tg + 3]))
        closed = g[tg:] < hold + RELEASE_REOPEN_M
        if not closed.any():
            return None
        reopen = np.nonzero(~closed)[0]
        reopen = reopen[reopen > int(np.nonzero(closed)[0][0])]
        return int(tg + reopen[0]) if len(reopen) else None

    def place_window(self) -> tuple[int, int] | None:
        """[start of final descent, release] — or [start, now] before release.

        Falling back to "now" keeps the running curve alive during the descend
        instead of leaving it undefined until the very last frame (the video's
        satisfaction line would otherwise be a single dot at the end).
        """
        tg = self.t_grasp()
        if tg is None:
            return None
        tr = self.t_release()
        end = tr if tr is not None else self.n - 1
        if end - tg < 3:
            return None
        z = np.array([p[2] for p in self.ee[tg:end + 1]])
        t0 = tg + int(np.argmax(z))
        return (t0, end) if end - t0 >= 2 else None


class _SkillPosePreference(BaseMotionPreference):
    """Shared plumbing: record every step, score once at the skill's node.

    Skill preferences are scored like a subtask: nothing until the skill's
    node is reached (t_grasp for grasp-pose metrics, t_release for release
    metrics, task success for whole-episode object metrics), then a DISCRETE
    verdict that is held for the rest of the episode:

        satisfaction = 100  if  criterion_direction * (raw - criterion_threshold) >= 0
                     =   0  otherwise

    Every family has its own criterion: the class defaults below are physical
    values (30 deg tilt, 1 cm lift, ...); `criterion_threshold` /
    `criterion_direction` in the mission yaml's low_prefs params override them
    (grasp_offset has no physical default — its threshold/direction are wired
    per mission from the paired pref/naive demos, see
    scripts/wire_skill_criterion.py). The dual-anchor interpolation of the
    motion tier is deliberately NOT used here.
    """

    saturation = 1.0
    level = "skill"
    CRITERION_THRESHOLD: float | None = None
    CRITERION_DIRECTION: int = 1

    def __init__(self, target_obj: str, pref_description: str = "",
                 pos_description: str = "", criterion_threshold: float | None = None,
                 criterion_direction: int | None = None,
                 target_objs: List[str] | None = None) -> None:
        super().__init__(pref_description, pos_description)
        self.target_obj = str(target_obj)
        self._default_target_obj = self.target_obj
        self.target_objs = list(dict.fromkeys(target_objs or [self.target_obj]))
        if self.target_obj not in self.target_objs:
            raise ValueError('target_objs must include target_obj')
        self._candidate_traces = {}
        self._selected_target = None
        self.trace = _GraspEventTrace()
        self.criterion_threshold = (float(criterion_threshold) if criterion_threshold is not None
                                    else self.CRITERION_THRESHOLD)
        self.criterion_direction = (int(criterion_direction) if criterion_direction is not None
                                    else self.CRITERION_DIRECTION)
        self._success_marked = False
        self._episode_done = False

    def reset(self, env: Any) -> None:
        self.target_obj = self._default_target_obj
        self.trace.reset()
        self._candidate_traces = {name: _GraspEventTrace() for name in self.target_objs} if len(self.target_objs) > 1 else {}
        self._selected_target = None
        self._success_marked = False
        self._episode_done = False

    def mark_success(self) -> None:  # trace is not truncated at success
        self._success_marked = True

    def mark_episode_end(self) -> None:
        """The replay / accumulator has fed the last step: settle-type nodes may score now."""
        self._episode_done = True

    def node_reached(self) -> bool:
        """Grasp-pose metrics: the node is t_grasp, i.e. as soon as raw exists."""
        return self.final_raw() is not None

    def satisfaction(self, mean_reward: float | None) -> float | None:
        raw = mean_reward
        if raw is None or self.criterion_threshold is None or not self.node_reached():
            return None
        return 100.0 if self.criterion_direction * (float(raw) - self.criterion_threshold) >= 0 else 0.0

    def get_reward(self, env: Any) -> float:
        if self._candidate_traces and self._selected_target is None:
            # Composition may change the chosen object. Measure the first actual
            # grasp among the declared candidates, using the same criterion for
            # all conditions; never choose the candidate with the best score.
            reached = []
            for name, trace in self._candidate_traces.items():
                trace.record(env, name)
                grasp_step = trace.t_grasp()
                if grasp_step is not None:
                    reached.append((grasp_step, self.target_objs.index(name), name))
            if reached:
                _, _, self._selected_target = min(reached)
                self.target_obj = self._selected_target
                self.trace = self._candidate_traces[self.target_obj]
            else:
                self.trace = self._candidate_traces[self._default_target_obj]
        else:
            self.trace.record(env, self.target_obj)
        raw = self.final_raw()
        return float(raw) if raw is not None else 0.0

    @property
    def objects_of_interest(self) -> Set[str]:
        return set(self.target_objs)


class GraspOffsetPreference(_SkillPosePreference):
    """raw = grasp point offset from the object centre, in the OBJECT frame.

    Measured at t_grasp and projected onto `axis`. Object frame (not world) so
    the number survives a rotated init layout; `signed=False` reports the
    magnitude, which is what edge-vs-centre grasps differ in when the two
    variants sit on opposite sides (pick_left_edge +5 cm vs pick_right_edge
    -5 cm both read as 0.05 against plain pick's ~0).

    `axis="handle"` (2-3, pick_handle): raw = signed projection of the WORLD
    offset onto the object's centre->handle direction (unit xy vector). The
    handle is the geom of the object body farthest (in xy) from the body
    origin, captured in the OBJECT frame on the first recorded step and
    rotated with the object afterwards, so a mug whose handle points -y (red
    coffee mug) and one whose handle points +y (porcelain mug) both read
    +5 cm for a handle grasp and ~0 / negative for a body grasp. Criterion
    default: >= HANDLE_CRITERION_M (2.5 cm; handle grasps 3.5-5.4 cm, plain
    picks -3.3..+1.6 cm).

    Covers 2-1 / 2-2 / 2-3 / 2-13. `axis`: 'x' | 'y' | 'z' | 'xy' | 'handle'.

    Optional `handle_grip` gate for objects with a handle (opt-in, default off;
    the raw is unchanged, only the verdict): "require" -> 0 unless the grasp
    is a handle grip, "exclude" -> 0 if it is one. Handle grip = grasp point
    >= HANDLE_CRITERION_M along the centre->handle direction AND the EE x-axis
    within HANDLE_GRIP_CONE_DEG of perpendicular to that direction (the
    fingers straddle the handle instead of the rim wall). Mugs 075 / 077,
    paired demos 2026-12-05: pick_handle reads 80-87 deg, every rim grasp
    (plain pick, pick_left_edge) 3-29 deg. On the porcelain mug (077, handle
    +y) the handle grasp and the right-edge rim grasp sit only ~2 cm apart
    on the same side, so a world-y offset alone cannot tell them apart.
    """

    AXES = {"x": 0, "y": 1, "z": 2}
    HANDLE_CRITERION_M = 0.025
    HANDLE_GRIP = ("require", "exclude")
    HANDLE_GRIP_CONE_DEG = 45.0

    def __init__(self, target_obj: str, axis: str = "y", signed: bool = False,
                 frame: str = "object", handle_grip: str | None = None,
                 pref_description: str = "", pos_description: str = "", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.axis = str(axis).lower()
        if self.axis not in self.AXES and self.axis not in ("xy", "handle"):
            raise ValueError(f"axis must be x/y/z/xy/handle, got {axis!r}")
        self.signed = bool(signed)
        self.frame = str(frame).lower()
        if self.frame not in ("object", "world"):
            raise ValueError(f"frame must be object/world, got {frame!r}")
        self.handle_grip = str(handle_grip).lower() if handle_grip else None
        if self.handle_grip is not None and self.handle_grip not in self.HANDLE_GRIP:
            raise ValueError(f"handle_grip must be one of {self.HANDLE_GRIP}, got {handle_grip!r}")
        self._handle_local: np.ndarray | None = None
        if self.axis == "handle" and criterion.get("criterion_threshold") is None:
            self.criterion_threshold = self.HANDLE_CRITERION_M
            self.criterion_direction = 1
        self.type = "GraspOffsetPreference"

    def reset(self, env: Any) -> None:
        super().reset(env)
        self._handle_local = None

    def get_reward(self, env: Any) -> float:
        previous_target = self.target_obj
        r = super().get_reward(env)
        if self.target_obj != previous_target:
            self._handle_local = None
        if (self.axis == "handle" or self.handle_grip) and self._handle_local is None:
            self._handle_local = _handle_offset_local(env, self.target_obj)
        return r

    def _handle_dir(self, t: int) -> np.ndarray | None:
        """Unit xy centre->handle direction (world) at step t; None without a handle."""
        if self._handle_local is None:
            return None
        h = self.trace.obj_mat[t] @ self._handle_local
        h = np.array([h[0], h[1], 0.0])
        nrm = float(np.linalg.norm(h))
        return None if nrm < 1e-6 else h / nrm

    def handle_grip_angle_deg(self) -> float | None:
        """Angle (0-90 deg) between the EE x-axis and the centre->handle
        direction at t_grasp, both in xy; ~90 = fingers straddle the handle."""
        t = self.trace.t_grasp()
        if t is None:
            return None
        h = self._handle_dir(t)
        ex = np.array([self.trace.ee_mat[t][0, 0], self.trace.ee_mat[t][1, 0], 0.0])
        n = float(np.linalg.norm(ex))
        if h is None or n < 1e-6:
            return None
        return float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(ex / n, h)))))))

    def is_handle_grip(self) -> bool | None:
        t = self.trace.t_grasp()
        if t is None:
            return None
        h = self._handle_dir(t)
        ang = self.handle_grip_angle_deg()
        if h is None or ang is None:
            return False
        along = float(np.dot(self.trace.ee[t] - self.trace.obj[t], h))
        return bool(along >= self.HANDLE_CRITERION_M and ang >= 90.0 - self.HANDLE_GRIP_CONE_DEG)

    def satisfaction(self, mean_reward: float | None) -> float | None:
        s = super().satisfaction(mean_reward)
        if s is None or self.handle_grip is None:
            return s
        grip = self.is_handle_grip()
        if grip is None:
            return None
        return s if grip == (self.handle_grip == "require") else 0.0

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        t = self.trace.t_grasp()
        if t is None:
            return None
        d = self.trace.ee[t] - self.trace.obj[t]
        if self.axis == "handle":
            if self._handle_local is None:
                return None
            h = self.trace.obj_mat[t] @ self._handle_local
            h = np.array([h[0], h[1], 0.0])
            nrm = float(np.linalg.norm(h))
            if nrm < 1e-6:
                return None
            return float(np.dot(d, h / nrm))
        # The edge skills add their offset in WORLD coordinates on top of the
        # plain grasp point (heuristic.py:852-869), so `frame="world"` measures
        # exactly what the skill changed; `frame="object"` is the right choice
        # when the variant comes from an object-frame grasp_params file.
        if self.frame == "object":
            d = self.trace.obj_mat[t].T @ d
        v = float(np.hypot(d[0], d[1])) if self.axis == "xy" \
            else float(d[self.AXES[self.axis]])
        return v if self.signed else abs(v)


class GraspTiltPreference(_SkillPosePreference):
    """raw = angle (rad) between the gripper approach axis and straight-down.

    Criterion: tilt >= 15 deg (top_angle measures 19-28 deg, front 37-60,
    side 40-94, horizontal 71-75; a plain top-down pick reads 1-7 deg).
    Node: t_grasp.

    The gripper's local +z points along the fingers; a plain top-down `pick`
    holds it at ~0 rad from world -z. Measured at t_grasp.

    Two optional gates on top of the tilt threshold (the raw stays the plain
    tilt, so anchors and curves are unchanged; only the verdict changes):

      side      left / right / front / back — the horizontal direction the
                fingers point along at t_grasp must lie within SIDE_CONE_DEG of
                that side's world direction (left = -y, right = +y, front = -x,
                back = +x; the same vectors `get_pick_from_side_direction` /
                pick_from_front drive the skills with). Paired demos measured
                2026-10-25: left -85..-93 deg, right 83..87, front -174..-179,
                top-angle +3..+6 — each within 7 deg of its own side and 90-180
                deg from every other, so the 45 deg cone is wide.
      tilt_max  rad; the tilt must also be <= tilt_max. "Pick from top at an
                angle" (2-4, 19-28 deg) uses 32.5 deg so a side grasp (40 deg
                and up) no longer passes it.

    Covers 2-4 / 2-5 / 2-6 / 2-7 / 2-11.
    """

    CRITERION_THRESHOLD = float(np.deg2rad(15.0))   # plain pick reads 1-7 deg; every tilted skill >= 19
    CRITERION_DIRECTION = 1
    SIDE_CONE_DEG = 45.0
    SIDES = {"left": (0.0, -1.0), "right": (0.0, 1.0), "front": (-1.0, 0.0), "back": (1.0, 0.0)}

    def __init__(self, target_obj: str, side: str | None = None, tilt_max: float | None = None,
                 pref_description: str = "", pos_description: str = "", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.side = str(side).lower() if side else None
        if self.side is not None and self.side not in self.SIDES:
            raise ValueError(f"side must be one of {sorted(self.SIDES)}, got {side!r}")
        self.tilt_max = float(tilt_max) if tilt_max is not None else None
        self.type = "GraspTiltPreference"

    def _grasp_axis(self) -> np.ndarray | None:
        t = self.trace.t_grasp()
        return None if t is None else self.trace.ee_mat[t][:, 2]

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        g_z = self._grasp_axis()
        if g_z is None:
            return None
        c = float(np.clip(np.dot(g_z, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
        return float(np.arccos(c))

    def approach_direction(self) -> np.ndarray | None:
        """Unit xy direction the fingers point along at t_grasp; None before the
        grasp or when the approach is vertical (no horizontal component)."""
        g_z = self._grasp_axis()
        if g_z is None:
            return None
        h = np.asarray(g_z[:2], dtype=float)
        n = float(np.linalg.norm(h))
        return None if n < 1e-6 else h / n

    def approach_azimuth_deg(self) -> float | None:
        d = self.approach_direction()
        return None if d is None else float(np.degrees(np.arctan2(d[1], d[0])))

    def side_matched(self) -> bool | None:
        """True when no side is configured or the grasp came from it; False when
        it came from elsewhere (or straight down); None before the grasp."""
        if self.side is None:
            return True
        if self._grasp_axis() is None:
            return None
        d = self.approach_direction()
        if d is None:
            return False
        return bool(np.dot(d, self.SIDES[self.side]) >= np.cos(np.deg2rad(self.SIDE_CONE_DEG)))

    def satisfaction(self, mean_reward: float | None) -> float | None:
        s = super().satisfaction(mean_reward)
        if s is None:
            return None
        if self.tilt_max is not None and float(mean_reward) > self.tilt_max:
            return 0.0
        if self.side_matched() is not True:
            return 0.0
        return s


class PlaceRotationPreference(_SkillPosePreference):
    """raw = total |dyaw| (rad) of the EE over the final descent to release.

    `put_with_rotation` sweeps -45 deg across its 12 cm descend; plain `put`
    descends with a frozen wrist. Restricting the window to [descent start,
    release] keeps transport-phase wrist drift out of the number.

    Covers 2-12.
    """

    def __init__(self, target_obj: str, pref_description: str = "",
                 pos_description: str = "", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.type = "PlaceRotationPreference"

    CRITERION_THRESHOLD = float(np.deg2rad(30.0))   # put_with_rotation sweeps ~45 deg, plain put ~2 deg
    CRITERION_DIRECTION = 1

    def node_reached(self) -> bool:                  # node = release (end of the descent)
        return self.trace.t_release() is not None

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        win = self.trace.place_window()
        if win is None:
            return None
        t0, t1 = win
        yaw = [float(np.arctan2(m[1, 0], m[0, 0])) for m in self.trace.ee_mat[t0:t1 + 1]]
        d = np.diff(np.unwrap(np.asarray(yaw)))
        return float(np.abs(d).sum())


class ObjectTiltPreference(_SkillPosePreference):
    """raw = MAX angle (rad) between the object's own +z axis and world +z.

    `lay_down` leaves the bottle on its side (~pi/2); `put` sets it upright (~0).
    Taken as the episode max, not the last frame: the reverse sweep that follows
    lay_down can end while the bottle is still settling, and 4/10 pilot demos
    read a spurious 0.0 when scored on the final frame alone. `put` never tilts
    the object at all (pilot naive max 0.023 rad = 1.3 deg), so the max is not
    inflated by transport wobble.

    Covers 2-14.
    """

    def __init__(self, target_obj: str, pref_description: str = "",
                 pos_description: str = "", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.type = "ObjectTiltPreference"

    CRITERION_THRESHOLD = float(np.deg2rad(30.0))   # lay_down leaves 33-64 deg, put ~1-4 deg
    CRITERION_DIRECTION = 1

    def node_reached(self) -> bool:                  # node = task success (object at rest on the goal)
        return self._success_marked

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        if self.trace.n < 2:
            return None
        up = np.array([0.0, 0.0, 1.0])
        # reference = the object's own axis that points up at t=0 (a model's body
        # +z is not necessarily its upright axis: the ketchup mesh reads ~93 deg
        # while standing), so raw = how far that axis has rotated away from up
        up_local = self.trace.obj_mat[0].T @ up
        c = np.clip([float(np.dot(m @ up_local, up)) for m in self.trace.obj_mat], -1.0, 1.0)
        return float(np.arccos(c).max())


class ReleaseDropPreference(_SkillPosePreference):
    """raw = how far the object falls after the gripper opens (m).

    `throw` opens at the move_to cruise height (target_z + 0.20 plus container
    bumps), `put` opens 2 cm above the goal — so the drop distance separates
    them without needing to resolve the target body. Measured as the object's
    height at t_release minus its resting height at the end of the episode.

    Episode that ends with the object still in the closed fingers (a put whose
    success fires before the gripper has reopened, e.g. 2-10_071's tray put):
    the release instant is the last frame, so raw = 0 -- nothing falls after
    an opening that never happened. Without this the no-pref rollout had no
    score at all.

    `release_at="contact"` (opt-in; default "open" above): raw = the object's
    height above its landing height at the LAST step the fingers still touch
    it, i.e. the height it is let go from. The default definition reads
    ~0 for a put only because the fingers need ~2 steps to open 1 cm and the
    object has landed by then. Measured at contact loss (2-10_015/065/071
    paired demos, 2026-12-05) the puts read 0-8.8 cm (they let go ~7.5-9.6 cm
    above the landing spot; tray puts whose episode ends mid-fall read lower)
    and the throws 14.7-25.9 cm, so that mode defaults to an 11.5 cm
    criterion and needs the yaml's 2 cm threshold removed.

    Covers 2-10.
    """

    RELEASE_AT = ("open", "contact")
    RELEASE_ONSET_M = 0.002          # contact mode without contact data: gap this much over the hold = letting go
    CONTACT_CRITERION_M = 0.115      # contact mode: puts <= 8.8 cm, throws >= 14.7 cm

    def __init__(self, target_obj: str, pref_description: str = "",
                 pos_description: str = "", release_at: str = "open", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.release_at = str(release_at).lower()
        if self.release_at not in self.RELEASE_AT:
            raise ValueError(f"release_at must be one of {self.RELEASE_AT}, got {release_at!r}")
        if self.release_at == "contact" and criterion.get("criterion_threshold") is None:
            self.criterion_threshold = self.CONTACT_CRITERION_M
        self.type = "ReleaseDropPreference"

    # With the release detected relative to the holding gap, a put reads ~0 cm
    # (the object has landed by the time the fingers are 1 cm open) and a throw
    # 4-15 cm (drawer / tray), so 2 cm separates them with margin.
    CRITERION_THRESHOLD = 0.02
    CRITERION_DIRECTION = 1

    def _release_step(self) -> int | None:
        """t_release; the last frame once the episode is over with the object
        grasped but the fingers never reopened; None otherwise."""
        t = self.trace.t_release()
        if t is not None:
            return t
        if self._episode_done and self.trace.t_grasp() is not None:
            return self.trace.n - 1
        return None

    def _let_go_step(self, end: int) -> int:
        """Contact mode: last step in [t_grasp, end] the gripper touches the object."""
        tr = self.trace
        tg = tr.t_grasp()
        cts = tr.contacts
        touching = [t for t in range(tg, end + 1) if t < len(cts) and cts[t]]
        if touching:
            return touching[-1]
        g = np.asarray(tr.gap, dtype=float)
        hold = float(np.min(g[tg:tg + 3]))
        onset = [t for t in range(tg + 3, end + 1) if g[t] > hold + self.RELEASE_ONSET_M]
        return onset[0] if onset else end

    def node_reached(self) -> bool:
        """Node = release, once the object has come to rest (raw needs its resting height)."""
        t = self.trace.t_release()
        if t is None:
            return self._release_step() is not None     # episode over, never reopened
        if self._episode_done or self.trace.n - t >= 20:   # episode over / long past the release: final
            return True
        if self.trace.n - t < 5:
            return False
        z = [p[2] for p in self.trace.obj[-4:]]
        return bool(max(z) - min(z) < 1e-3)

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        t = self._release_step()
        if t is None:
            return None
        if self.release_at == "contact":
            t = self._let_go_step(t)
            return float(self.trace.obj[t][2] - min(p[2] for p in self.trace.obj[t:]))
        return float(self.trace.obj[t][2] - self.trace.obj[-1][2])


class ObjectLiftPreference(_SkillPosePreference):
    """raw = max height the object gains over its own start height (m).

    `push` / `drag` slide the object across the surface — it never leaves it —
    while pick-and-put carries it 20-30 cm up.

    Optional `side` gate (trailing | leading). The raw stays the lift, so
    anchors and curves are unchanged; only the node verdict gains the gate.
    The lift alone cannot tell a push from a drag (both slide the basket; the
    drag tilts it <= 3 cm), so the gate reads WHERE the gripper touches the
    object while it moves. On every moving step (object xy travel >=
    CONTACT_MOVE_M) each gripper<->object contact point from the sim contact
    list (`gripper0_*` bodies vs the object's body) is projected, relative to
    the object centre, onto the object's net horizontal displacement
    direction:

        trailing — push: contacts sit BEHIND the object (shoved from its
                   trailing side), median projection <= -contact_margin
        leading  — drag: contacts sit AHEAD of it (fingers closed on its
                   leading edge, pulled), median projection >= +contact_margin

    and the gripper must touch the object on >= min_contact_fraction of the
    moving steps. Paired demos (basket, 2026-10-25): push reads -8.3 cm on
    every contact sample (finger outer + hand geoms, gripper closed) and
    touches on 76-86% of the moving steps; drag +8.7 cm (finger pads on the
    rim) on 97-100%; the naive pick-and-put never touches the basket. Anything
    else moving the object (an arm link, a contact-free slide) leaves no
    gripper contact and scores 0 at the node.

    Tilt gate (always on; `tilt_max` rad, default 15 deg): the object's
    initially-up axis must stay within tilt_max of world +z over the whole
    recorded episode (max tilt, post-success frames included -- they are in
    the video), otherwise 0. A slide keeps the object flat; a drag that heaves
    the basket onto one edge is not one. Measured 2026-12-05: push 2-8_ood3/4
    max 0.2-1.7 deg, drag 2-9_ood4 2.0-9.6 deg, drag 2-9_ood3 2.2-22.3 deg
    (20/30 demos over 15 deg, all of it after the success step).

    Covers 2-8 / 2-9.
    """

    CRITERION_THRESHOLD = 0.05                       # push ~0, drag tilts the basket up to ~3 cm; pick-and-put lifts 10-30 cm
    CRITERION_DIRECTION = -1                         # satisfied when raw <= threshold
    SIDES = {"trailing": -1.0, "leading": 1.0}       # sign the contact projection must take
    CONTACT_MOVE_M = 0.001                           # object xy travel per step that counts as "moving"
    CONTACT_MARGIN_M = 0.03                          # contacts must sit this far behind / ahead of the centre
    MIN_CONTACT_FRACTION = 0.3                       # of the moving steps the gripper must touch the object on
    TILT_MAX = float(np.deg2rad(15.0))               # object's up-axis must stay within this of world +z

    def __init__(self, target_obj: str, side: str | None = None,
                 contact_margin: float | None = None, min_contact_fraction: float | None = None,
                 tilt_max: float | None = None,
                 pref_description: str = "", pos_description: str = "", **criterion) -> None:
        super().__init__(target_obj, pref_description, pos_description, **criterion)
        self.side = str(side).lower() if side else None
        if self.side is not None and self.side not in self.SIDES:
            raise ValueError(f"side must be one of {sorted(self.SIDES)}, got {side!r}")
        self.contact_margin = (float(contact_margin) if contact_margin is not None
                               else self.CONTACT_MARGIN_M)
        self.min_contact_fraction = (float(min_contact_fraction) if min_contact_fraction is not None
                                     else self.MIN_CONTACT_FRACTION)
        self.tilt_max = float(tilt_max) if tilt_max is not None else self.TILT_MAX
        self.type = "ObjectLiftPreference"

    def max_tilt(self) -> float:
        """Max angle (rad) the object's initially-up axis has turned away from world +z so far."""
        if self.trace.n < 1:
            return 0.0
        up = np.array([0.0, 0.0, 1.0])
        up_local = self.trace.obj_mat[0].T @ up
        c = np.clip([float(np.dot(m @ up_local, up)) for m in self.trace.obj_mat], -1.0, 1.0)
        return float(np.arccos(c).max())

    def node_reached(self) -> bool:                  # node = task success (object slid onto the goal)
        return self._success_marked

    def final_raw(self, mean_reward: float | None = None) -> float | None:
        if self.trace.n < 2:
            return None
        z = np.array([p[2] for p in self.trace.obj])
        return float(z.max() - z[0])

    def motion_direction(self) -> np.ndarray | None:
        """Unit xy direction of the object's net displacement so far; None until
        it has moved at least 5 mm (jitter must not define a direction)."""
        if self.trace.n < 2:
            return None
        d = np.asarray(self.trace.obj[-1][:2], dtype=float) - np.asarray(self.trace.obj[0][:2], dtype=float)
        n = float(np.linalg.norm(d))
        return None if n < 5 * self.CONTACT_MOVE_M else d / n

    def _moving_steps(self) -> List[int]:
        obj = self.trace.obj
        return [t for t in range(1, len(obj))
                if float(np.linalg.norm(np.asarray(obj[t][:2], dtype=float)
                                        - np.asarray(obj[t - 1][:2], dtype=float))) >= self.CONTACT_MOVE_M]

    def contact_offset(self) -> tuple[float | None, float]:
        """(median signed projection (m) of the gripper<->object contact points
        onto the motion direction over the moving steps — negative = behind the
        object, positive = ahead of it; None without any such contact —,
        fraction of the moving steps on which the gripper touches the object)."""
        d = self.motion_direction()
        steps = self._moving_steps()
        if d is None or not steps:
            return None, 0.0
        obj, cts = self.trace.obj, self.trace.contacts
        offs: List[float] = []
        touched = 0
        for t in steps:
            pts = cts[t] if t < len(cts) else []
            if pts:
                touched += 1
            centre = np.asarray(obj[t][:2], dtype=float)
            offs.extend(float(np.dot(np.asarray(p[:2], dtype=float) - centre, d)) for p in pts)
        return (float(np.median(offs)) if offs else None), touched / len(steps)

    def contact_side_matched(self) -> bool | None:
        """True when no side is configured or the gripper moved the object from
        that side often enough; False when it touched it from the wrong side,
        too close to the centre or on too few moving steps; None while there is
        no gripper contact during its motion (or it has not moved yet)."""
        if self.side is None:
            return True
        off, frac = self.contact_offset()
        if off is None:
            return None
        return bool(self.SIDES[self.side] * off >= self.contact_margin and frac >= self.min_contact_fraction)

    def satisfaction(self, mean_reward: float | None) -> float | None:
        s = super().satisfaction(mean_reward)
        if s is None:
            return None
        if self.max_tilt() > self.tilt_max:
            return 0.0
        return s if self.contact_side_matched() is True else 0.0
