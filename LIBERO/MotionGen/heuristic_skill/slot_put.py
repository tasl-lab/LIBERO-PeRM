"""Opt-in slot put (mission_info `slot_put`, default OFF; put_place probe 2026-12-10, written for 2-12_009).

Puts a held box-shaped object (a book) into a narrow compartment (the caddy's back compartment) and leaves it leaning
on the compartment's divider: the compartment's goal region starts ~3.5 mm above the floor for the book's origin (its
bottom face), so a book standing upright on the floor never satisfies In(); a book leaning ~17-20 deg with its
bottom-back edge at the back wall does, and stays there at rest and after the hand leaves (teleport tests and
prototype, .local/demo_fix_20261210/probes/put_place/).

Phases, each planned from the CURRENT state (closed loop between phases; each is one queued plan step):
  rise   (first step, skill `put_with_rotation` or `put`): eef over the final eef xy.
           mode "with" (put_with_rotation): object keeps its current yaw, lowest corner `above_cm` over the fixture top.
           mode "naive" (plain put): object turned to its slot yaw WHILE rising to the episode's highest eef z +
           `peak_margin_cm`, so the turn ends at the carry's highest point (PlaceRotationPreference reads the yaw from
           the highest eef point after the grasp to the release; a plain put must not rotate there).
  (sub-step names start with "put" so that tools reading roles from meta/segments see the destination)
  put_slot_peak   "naive" only: rise `peak_step_cm` more at the slot yaw (the controller finishes the turn before the
                  highest point).
  put_slot_turn   "with": turn to the slot yaw while descending to `turn_above_cm` over the fixture top;
                  "naive": descend there without turning.
  put_slot_align  same target again (corrects the controller lag of the turn).
  put_slot_lean   one move to the lean pose (object leaned `lean_deg` about the slot's long axis, top toward the
                  divider, back-most corner `wall_gap_cm` off the back wall's inner face, lowest corner `drop_cm` over
                  the floor geom's top), then release (open `open_steps` steps lifting `open_lift_mm`/step) and retreat
                  (`retreat_steps` x `retreat_mm` up).
Config (yaml dict, names of the scene's bodies / geoms / sites; numbers have defaults below):
  slot_put:
    with_targets: [desk_caddy_1_back, desk_caddy_1_back_contain_region]   # step targets of put_with_rotation that use
                                          # the slot put, as the dispatch sees them (a region target arrives resolved
                                          # to its site name, so list both)
    naive_targets: [desk_caddy_1]         # plan targets of put that use it (no-preference plan)
    object_body: black_book_1_main
    object_geom: black_book_1_g1          # box geom giving the object's corners and axes
    region_site: desk_caddy_1_back_contain_region
    back_wall_geom: desk_caddy_1_g4
    floor_geom: desk_caddy_1_g1
    fixture_body: desk_caddy_1_main       # its highest collision-geom top = "fixture top"
Off (no `slot_put` key): set_slot_put(None), applies() is False for every step, nothing here runs.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from MotionGen.heuristic_skill.heuristic import fine_tune_pos, finalize_non_ompl_actions

_REQUIRED = ("with_targets", "naive_targets", "object_body", "object_geom", "region_site", "back_wall_geom",
             "floor_geom", "fixture_body")
_OPTIONAL = ("front_wall_geom",)   # keep mode: centre the object between the back wall and this wall (else on the site)
DEFAULTS = dict(lean_deg=25.0, wall_gap_cm=0.15, drop_cm=1.8, above_cm=2.0, turn_above_cm=1.0, turn_deg=-90.0,
                turn_steps=28, align_steps=10, lean_steps=24, rise_steps=8, open_steps=10, open_lift_mm=1.0,
                retreat_steps=12, retreat_mm=5.0, peak_margin_cm=2.0, peak_step_cm=1.0, v_offset_cm=0.0,
                naive_turn=1.0)
# naive_turn (2026-12-11, owner decision on 2-12_085 / 093): 0 -> the no-preference put keeps the carried yaw the whole
# way (no turn, no rise to the carry peak) and follows the "with" phases otherwise: over the fixture top, down to
# turn_above_cm, release at the same lowest-corner height (drop_cm over the floor), the object stood upright at its
# carried yaw and centred along u between the back wall and `front_wall_geom` (or on the region site without it); for a
# slot that takes the object either way round. 1 (default) -> the behaviour above (turn while rising).
SUBSTEPS = ("put_slot_peak", "put_slot_turn", "put_slot_align", "put_slot_lean")

_CFG = None
_STATE = {}


def set_slot_put(cfg):
    """mission_info `slot_put` (dict) -> on; None / missing / empty -> off."""
    global _CFG, _STATE
    _STATE = {}
    if not cfg:
        _CFG = None
        return
    if not isinstance(cfg, dict):
        raise ValueError(f"slot_put must be a mapping, got {type(cfg).__name__}")
    miss = [k for k in _REQUIRED if k not in cfg]
    unknown = [k for k in cfg if k not in _REQUIRED and k not in DEFAULTS and k not in _OPTIONAL]
    if miss or unknown:
        raise ValueError(f"slot_put: missing keys {miss}, unknown keys {unknown}")
    c = dict(DEFAULTS)
    c.update(cfg)
    for k in DEFAULTS:
        c[k] = float(c[k])
        if not np.isfinite(c[k]):
            raise ValueError(f"slot_put: {k} must be finite")
    c["with_targets"] = [str(x) for x in (c["with_targets"] or [])]
    c["naive_targets"] = [str(x) for x in (c["naive_targets"] or [])]
    c["front_wall_geom"] = str(cfg["front_wall_geom"]) if cfg.get("front_wall_geom") else None
    _CFG = c


def slot_put_enabled():
    return _CFG is not None


def applies(skill, target):
    """True only with the switch on: the first step (put_with_rotation / put on a configured plan target) or a queued
    put_slot_* step."""
    if _CFG is None:
        return False
    if skill in SUBSTEPS:
        return True
    t = str(target)
    return (skill == "put_with_rotation" and t in _CFG["with_targets"]) or (skill == "put" and t in _CFG["naive_targets"])


def _aabb(sim, g):
    M = np.asarray(sim.data.geom_xmat[g]).reshape(3, 3)
    half = np.abs(M) @ np.asarray(sim.model.geom_size[g])
    c = np.asarray(sim.data.geom_xpos[g])
    return c - half, c + half


def _pose(sim, body):
    m = sim.model
    i = m.body_name2id(body)
    q = np.asarray(sim.data.body_xquat[i])
    return np.asarray(sim.data.body_xpos[i]).copy(), R.from_quat([q[1], q[2], q[3], q[0]])


def _scene(sim):
    m, c = sim.model, _CFG
    reg = np.asarray(sim.data.site_xpos[m.site_name2id(c["region_site"])]).copy()
    lo, hi = _aabb(sim, m.geom_name2id(c["back_wall_geom"]))
    ax = int(np.argmin((hi - lo)[:2]))                    # the wall's thin horizontal axis = its normal
    sgn = 1.0 if reg[ax] > 0.5 * (lo[ax] + hi[ax]) else -1.0
    u = np.zeros(3)
    u[ax] = sgn                                           # from the back wall toward the compartment
    wall_u = float((hi if sgn > 0 else lo)[ax] * sgn)     # inner face, as a coordinate along u
    v = np.cross([0.0, 0.0, 1.0], u)
    floor = float(_aabb(sim, m.geom_name2id(c["floor_geom"]))[1][2])
    root = m.body_rootid[m.body_name2id(c["fixture_body"])]
    top = max(float(_aabb(sim, g)[1][2]) for g in range(m.ngeom)
              if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_contype[g])
    return reg, u, v, wall_u, floor, top


def _object_local(sim):
    """corners of the object's box geom and its axes (thin / long), in the object body frame."""
    m, c = sim.model, _CFG
    g = m.geom_name2id(c["object_geom"])
    pb, rb = _pose(sim, c["object_body"])
    M = np.asarray(sim.data.geom_xmat[g]).reshape(3, 3)
    s = np.asarray(m.geom_size[g])
    sg = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], dtype=float)
    wc = np.asarray(sim.data.geom_xpos[g]) + (sg * s) @ M.T
    loc = rb.inv().apply(wc - pb)
    ax_local = rb.inv().apply(M.T)                        # rows: the geom's axes in the body frame
    return loc, ax_local[int(np.argmin(s))], ax_local[int(np.argmax(s))]


def _target_rot(rb, thin, tall, u):
    """object rotation with its tall axis up and its thin axis along +-u; the sign whose yaw change is closest to
    turn_deg."""
    up = 1.0 if rb.apply(tall)[2] >= 0 else -1.0
    best = None
    for sg in (1.0, -1.0):
        rot, _ = R.align_vectors([[0.0, 0.0, 1.0], list(u)], [list(up * tall), list(sg * thin)])
        rel = (rot * rb.inv()).as_matrix()
        yaw = np.degrees(np.arctan2(rel[1, 0], rel[0, 0]))
        err = abs((yaw - _CFG["turn_deg"] + 180.0) % 360.0 - 180.0)
        if best is None or err < best[0]:
            best = (err, rot)
    return best[1]


def _upright_keep_yaw(rb, thin, tall):
    """keep mode: the object stood upright (tall axis up) with its thin axis keeping its current horizontal direction,
    i.e. any tilt it hangs with in the grasp is taken out and its yaw is not changed."""
    up = 1.0 if rb.apply(tall)[2] >= 0 else -1.0
    h = rb.apply(thin).copy()
    h[2] = 0.0
    h /= np.linalg.norm(h)
    rot, _ = R.align_vectors([[0.0, 0.0, 1.0], list(h)], [list(up * tall), list(thin)])
    return rot


def _book_pos(rot, loc, u, v, a_u, a_v, a_z, wall):
    wc = rot.apply(loc)
    pu = (wc @ u).min() if wall else (wc @ u).mean()
    return u * (a_u - pu) + v * (a_v - (wc @ v).mean()) + np.array([0.0, 0.0, a_z - wc[:, 2].min()])


def plan(env, skill, speed_scale=1.0, z_peak=None):
    """Actions of one slot-put phase, planned from the current state. skill: put_with_rotation | put (first phase) |
    put_slot_turn | put_slot_align | put_slot_lean. Returns (actions, next steps to queue, released)."""
    c = _CFG
    sim = env.sim
    first = skill in ("put_with_rotation", "put")
    if first:
        _STATE.clear()
        _STATE["mode"] = "with" if skill == "put_with_rotation" else ("naive" if c["naive_turn"] else "keep")
    reg, u, v, wall_u, floor, top = _scene(sim)
    loc, thin, tall = _object_local(sim)
    pb, rb = _pose(sim, c["object_body"])
    pe, re_ = _pose(sim, "gripper0_eef")
    xr = re_.inv() * rb                                   # object in the eef frame, measured now
    xp = re_.inv().apply(pb - pe)
    if first:
        _STATE["rot"] = _upright_keep_yaw(rb, thin, tall) if _STATE["mode"] == "keep" else _target_rot(rb, thin, tall, u)
    rot = _STATE["rot"]
    lean = R.from_rotvec(v * np.radians(c["lean_deg"])) * rot          # top toward +u (onto the divider)
    a_v = float(reg @ v) + c["v_offset_cm"] / 100.0
    if _STATE["mode"] == "keep":                          # centred along u between the walls (or on the region site)
        a_u = float(reg @ u)
        if c.get("front_wall_geom"):
            flo, fhi = _aabb(sim, sim.model.geom_name2id(c["front_wall_geom"]))
            ax = int(np.flatnonzero(np.abs(u) > 0.5)[0])
            front_u = float((flo if u[ax] > 0 else fhi)[ax] * u[ax])
            a_u = 0.5 * (wall_u + front_u)
        lp = _book_pos(lean, loc, u, v, a_u, a_v, floor + c["drop_cm"] / 100.0, False)
    else:
        lp = _book_pos(lean, loc, u, v, wall_u + c["wall_gap_cm"] / 100.0, a_v, floor + c["drop_cm"] / 100.0, True)
    le = lp - (lean * xr.inv()).apply(xp)                 # eef position holding the lean pose

    def eef_upright(r_obj, h_cm, z_min=None):
        er = r_obj * xr.inv()
        b0 = le + er.apply(xp)
        low = (b0 + r_obj.apply(loc))[:, 2].min()
        ep = le + np.array([0.0, 0.0, top + h_cm / 100.0 - low])
        if z_min is not None and ep[2] < z_min:
            ep[2] = z_min
        return ep, er

    def move(ep, er, steps, grip=1.0):
        return fine_tune_pos(env, ep, er.as_euler("XYZ"), gripper_state=grip, speed_scale=speed_scale,
                             min_steps=int(steps))

    mode = _STATE["mode"]
    if first and mode in ("with", "keep"):
        acts = move(*eef_upright(rb, c["above_cm"]), c["rise_steps"])
        return finalize_non_ompl_actions(acts), ["put_slot_turn", "put_slot_align", "put_slot_lean"], False
    if first:                                             # naive: turn while rising to the carry's highest point
        zp = None if z_peak is None else float(z_peak) + c["peak_margin_cm"] / 100.0
        ep, er = eef_upright(rot, c["above_cm"], z_min=zp)
        _STATE["z1"] = float(ep[2])
        acts = move(ep, er, c["turn_steps"])
        return finalize_non_ompl_actions(acts), ["put_slot_peak", "put_slot_turn", "put_slot_align", "put_slot_lean"], False
    if skill == "put_slot_peak":                          # naive: finish the turn (controller lag) while still rising
        ep, er = eef_upright(rot, c["above_cm"])
        ep[2] = _STATE["z1"] + c["peak_step_cm"] / 100.0
        acts = move(ep, er, c["align_steps"])
        return finalize_non_ompl_actions(acts), [], False
    if skill == "put_slot_turn":
        acts = move(*eef_upright(rot, c["turn_above_cm"]), c["turn_steps"] if mode in ("with", "keep") else c["rise_steps"])
        return finalize_non_ompl_actions(acts), [], False
    if skill == "put_slot_align":
        acts = move(*eef_upright(rot, c["turn_above_cm"]), c["align_steps"])
        return finalize_non_ompl_actions(acts), [], False
    if skill == "put_slot_lean":
        acts = move(le, lean * xr.inv(), c["lean_steps"])
        for _ in range(int(c["open_steps"])):
            a = np.zeros(7)
            a[2] = c["open_lift_mm"] / 1000.0 / 0.012
            a[6] = -1.0
            acts.append(a)
        for _ in range(int(c["retreat_steps"])):
            a = np.zeros(7)
            a[2] = c["retreat_mm"] / 1000.0 / 0.012
            a[6] = -1.0
            acts.append(a)
        _STATE.clear()
        return finalize_non_ompl_actions(acts), [], True
    raise ValueError(f"slot_put: unknown phase {skill}")
