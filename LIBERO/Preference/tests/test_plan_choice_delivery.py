"""plan_choice delivery mode: every (object -> target) pair must be delivered; lifting the extra object is not enough."""
from types import SimpleNamespace
import numpy as np
import pytest
from Preference.high_level.plan_choice import PlanChoicePreference, plan_branch


class Model:
    """two plates (mesh geom radius 0.097 + a small box) and two mugs (no geoms needed)."""
    body_names = ['plate_1_main', 'plate_2_main', 'mug_a_main', 'mug_b_main']
    ngeom = 4
    geom_bodyid = [0, 0, 1, 1]
    geom_rbound = [0.097, 0.03, 0.097, 0.03]

    def body_name2id(self, n):
        return self.body_names.index(n)


class Data:
    def __init__(self):
        self.pos = {'plate_1_main': np.array([0.0, 0.0, 0.9]), 'plate_2_main': np.array([0.4, 0.0, 0.9]),
                    'mug_a_main': np.array([-0.3, 0.3, 0.92]), 'mug_b_main': np.array([-0.3, -0.3, 0.92])}

    @property
    def geom_xpos(self):
        return np.array([self.pos['plate_1_main'], self.pos['plate_1_main'], self.pos['plate_2_main'], self.pos['plate_2_main']])

    def get_body_xpos(self, n):
        return self.pos[n]


def make():
    data = Data()
    env = SimpleNamespace(sim=SimpleNamespace(model=Model(), data=data), robots=[])
    p = PlanChoicePreference(mode='delivery', pairs=[['mug_a', 'plate_1'], ['mug_b', 'plate_2']])
    p.reset(env)
    return data, env, p


def step(p, env, n=1):
    for _ in range(n):
        p.get_reward(env)


def test_both_delivered_scores_100_and_holds():
    data, env, p = make()
    step(p, env, 3)
    assert p.final_raw() is None and p.satisfaction(p.final_raw()) is None
    data.pos['mug_a_main'] = np.array([0.02, -0.01, 0.95])          # on plate 1
    step(p, env, 2)
    assert p.final_raw() is None                                    # only one portion so far
    data.pos['mug_b_main'] = np.array([0.43, 0.02, 0.95])           # on plate 2
    step(p, env)
    assert p.satisfaction(p.final_raw()) == 100 and p.node_step() == 5 and p.delivered_pairs() == [True, True]
    data.pos['mug_b_main'] = np.array([0.0, 0.5, 1.2])              # verdict is held afterwards
    step(p, env)
    assert p.satisfaction(p.final_raw()) == 100


def test_lifted_but_not_delivered_is_zero_at_end():
    data, env, p = make()
    data.pos['mug_a_main'] = np.array([0.0, 0.0, 0.95])
    data.pos['mug_b_main'] = np.array([0.4, 0.0, 1.25])             # held 35 cm above plate 2: not resting
    step(p, env, 4)
    assert p.final_raw() is None
    p.mark_episode_end()
    assert p.satisfaction(p.final_raw()) == 0 and p.delivered_pairs() == [True, False]


def test_outside_footprint_fails():
    data, env, p = make()
    data.pos['mug_a_main'] = np.array([0.0, 0.0, 0.95])
    data.pos['mug_b_main'] = np.array([0.4 + 0.097 + 0.03, 0.0, 0.95])   # 1 cm beyond radius + margin
    step(p, env)
    p.mark_episode_end()
    assert p.satisfaction(p.final_raw()) == 0


def test_plan_branch_detects_pure_addition():
    pref = [['pick', 'mug_a'], ['put', 'plate_1'], ['pick', 'mug_b'], ['put', 'plate_2']]
    naive = [['pick', 'mug_a'], ['put', 'plate_1']]
    assert plan_branch(pref, naive) == {'mode': 'delivery', 'pairs': [['mug_a', 'plate_1'], ['mug_b', 'plate_2']]}
    swap = [['pick', 'green_1'], ['put', 'basket_1']]
    assert plan_branch(swap, [['pick', 'red_1'], ['put', 'basket_1']])['mode'] == 'object'


def test_delivery_needs_pairs():
    with pytest.raises(ValueError):
        PlanChoicePreference(mode='delivery')
