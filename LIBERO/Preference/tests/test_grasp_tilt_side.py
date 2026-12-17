"""grasp_tilt: the side / tilt_max gates separate left, right, front, top-angle and horizontal grasps.

The raw stays the plain tilt; only the verdict gains the gates. Fake sim: the gripper rotation
matrix's third column is the approach axis (fingers direction), set directly per case."""
from types import SimpleNamespace
import numpy as np
import pytest
from Preference.low_level.skill_pose import GraspTiltPreference


def _axis(tilt_deg, azimuth_deg):
    """Unit approach axis tilted `tilt_deg` from straight down, leaning toward world azimuth."""
    t, a = np.radians(tilt_deg), np.radians(azimuth_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])


class Data:
    def __init__(self, approach):
        z = approach / np.linalg.norm(approach)
        x = np.cross([0.0, 1.0, 0.0], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
        self.mat = np.column_stack([x, np.cross(z, x), z])
        self.pos = {'gripper0_eef': np.array([0.0, 0.0, 0.05]), 'cup_main': np.array([0.0, 0.0, 0.0])}
        self.gap = 0.08

    def get_body_xpos(self, name):
        return self.pos[name]

    def get_body_xmat(self, name):
        return self.mat if name == 'gripper0_eef' else np.eye(3)

    def get_joint_qpos(self, name):
        return self.gap / 2 if name.endswith('joint1') else -self.gap / 2


def grasp(pref, approach):
    """Drive one open -> close -> lift sequence so t_grasp exists, then return the verdict."""
    data = Data(approach)
    env = SimpleNamespace(sim=SimpleNamespace(data=data), robots=[])
    pref.reset(env)
    pref.get_reward(env)
    data.gap = 0.02
    pref.get_reward(env)
    data.pos['cup_main'][2] = 0.03
    pref.get_reward(env)
    raw = pref.final_raw()
    return raw, pref.satisfaction(raw)


LEFT = _axis(44, -90)      # 2-5 paired demos: 40-44 deg, azimuth -85..-93
RIGHT = _axis(90, 85)      # 2-6: 54-94 deg, azimuth 83..87
FRONT = _axis(40, -177)    # 2-11: 37-60 deg, azimuth -174..-179
TOP = _axis(22, 5)         # 2-4: 19-28 deg, azimuth +3..+6
HORIZ = _axis(73, -66)     # 2-7: 71-75 deg
PLAIN = _axis(4, 167)      # naive top-down pick: 1-7 deg


def pref(**kw):
    return GraspTiltPreference(target_obj='cup', **kw)


def test_raw_is_plain_tilt_regardless_of_gates():
    for p in (pref(), pref(side='left'), pref(tilt_max=0.567232)):
        raw, _ = grasp(p, LEFT)
        assert abs(np.degrees(raw) - 44) < 1e-6


@pytest.mark.parametrize('side,ok,bad', [
    ('left', LEFT, (RIGHT, FRONT, TOP, PLAIN)),
    ('right', RIGHT, (LEFT, FRONT, TOP, PLAIN)),
    ('front', FRONT, (LEFT, RIGHT, TOP, PLAIN)),
])
def test_side_gate_accepts_own_side_only(side, ok, bad):
    assert grasp(pref(side=side), ok)[1] == 100
    for axis in bad:
        assert grasp(pref(side=side), axis)[1] == 0


def test_top_angle_cap_rejects_side_grasps():
    p = lambda: pref(tilt_max=0.567232)   # 32.5 deg
    assert grasp(p(), TOP)[1] == 100
    for axis in (LEFT, RIGHT, FRONT, HORIZ, PLAIN):
        assert grasp(p(), axis)[1] == 0


def test_horizontal_threshold_sixty_degrees():
    p = lambda: pref(criterion_threshold=1.047198)
    assert grasp(p(), HORIZ)[1] == 100 and grasp(p(), RIGHT)[1] == 100
    for axis in (LEFT, FRONT, TOP, PLAIN):
        assert grasp(p(), axis)[1] == 0


def test_ungated_metric_unchanged():
    for axis in (LEFT, RIGHT, FRONT, TOP, HORIZ):
        assert grasp(pref(), axis)[1] == 100
    assert grasp(pref(), PLAIN)[1] == 0


def test_no_verdict_before_grasp_and_azimuth_helper():
    p = pref(side='left')
    data = Data(LEFT)
    env = SimpleNamespace(sim=SimpleNamespace(data=data), robots=[])
    p.reset(env)
    p.get_reward(env)
    assert p.final_raw() is None and p.side_matched() is None and p.approach_azimuth_deg() is None
    grasp(p, LEFT)
    assert abs(p.approach_azimuth_deg() + 90) < 1e-6 and p.side_matched() is True


def test_unknown_side_rejected():
    with pytest.raises(ValueError):
        pref(side='up')
