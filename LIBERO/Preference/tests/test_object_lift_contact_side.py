"""object_lift contact gate: push (trailing contacts) and drag (leading contacts) stop satisfying each other.

Fake sim: one object body with one geom, two gripper geoms, scripted MuJoCo-style contacts whose position
sits behind or ahead of the object centre while the object slides along +y."""
from types import SimpleNamespace
import numpy as np
import pytest
from Preference.low_level.skill_pose import ObjectLiftPreference

GRIP_GEOM, OBJ_GEOM, OTHER_GEOM = 0, 1, 2


class Model:
    ngeom = 3
    geom_bodyid = [10, 20, 30]

    @staticmethod
    def body_id2name(b):
        return {10: 'gripper0_rightfinger', 20: 'basket_1_main', 30: 'table'}[b]


class Data:
    def __init__(self):
        self.pos = {'gripper0_eef': np.array([0.0, 0.0, 0.1]), 'basket_1_main': np.array([0.0, 0.0, 0.0])}
        self.contacts = []            # list of (geom1, geom2, pos)

    def get_body_xpos(self, name):
        return self.pos[name]

    def get_body_xmat(self, name):
        return np.eye(3)

    def get_joint_qpos(self, name):
        return 0.04 if name.endswith('joint1') else -0.04

    @property
    def ncon(self):
        return len(self.contacts)

    @property
    def contact(self):
        return [SimpleNamespace(geom1=a, geom2=b, pos=np.asarray(p, float)) for a, b, p in self.contacts]


def run(side, contact_along, contact_every=1, lift=0.0, contact_geom=GRIP_GEOM, **kw):
    """Slide the basket 20 cm along +y over 40 steps; contacts at basket + contact_along*y on every
    `contact_every`-th step. Returns the verdict after success."""
    data = Data()
    env = SimpleNamespace(sim=SimpleNamespace(model=Model(), data=data), robots=[])
    p = ObjectLiftPreference(target_obj='basket_1', side=side, **kw)
    p.reset(env)
    for t in range(40):
        y = 0.005 * t
        data.pos['basket_1_main'] = np.array([0.0, y, lift if 10 < t < 20 else 0.0])
        data.pos['gripper0_eef'] = np.array([0.0, y + contact_along, 0.1])
        data.contacts = [(contact_geom, OBJ_GEOM, [0.0, y + contact_along, 0.05])] if t % contact_every == 0 else []
        p.get_reward(env)
    p.mark_success()
    return p, p.satisfaction(p.final_raw())


def test_push_demo_passes_trailing_fails_leading():
    p, s = run('trailing', -0.08)
    assert s == 100 and abs(p.contact_offset()[0] + 0.08) < 1e-6 and p.contact_offset()[1] == 1.0
    assert run('leading', -0.08)[1] == 0


def test_drag_demo_passes_leading_fails_trailing():
    assert run('leading', +0.08)[1] == 100
    assert run('trailing', +0.08)[1] == 0


def test_margin_and_contact_fraction():
    assert run('trailing', -0.02)[1] == 0                     # inside the 3 cm margin
    assert run('trailing', -0.08, contact_every=5)[1] == 0    # contacts on only 20% of moving steps
    assert run('trailing', -0.08, contact_every=3)[1] == 100  # 33% is enough


def test_lift_still_gates_and_ungated_metric_unchanged():
    assert run('trailing', -0.08, lift=0.2)[1] == 0           # picked up: fails regardless of contacts
    assert run(None, +0.08)[1] == 100 and run(None, -0.08)[1] == 100


def test_contacts_with_other_bodies_are_ignored():
    p, s = run('trailing', -0.08, contact_geom=OTHER_GEOM)
    assert s == 0 and p.contact_offset()[0] is None


def test_no_verdict_before_success_and_bad_side_rejected():
    data = Data()
    env = SimpleNamespace(sim=SimpleNamespace(model=Model(), data=data), robots=[])
    p = ObjectLiftPreference(target_obj='basket_1', side='trailing')
    p.reset(env)
    p.get_reward(env)
    assert p.contact_side_matched() is None and p.satisfaction(p.final_raw()) is None
    with pytest.raises(ValueError):
        ObjectLiftPreference(target_obj='basket_1', side='left')
