"""SpeedRangePreference: cumulative per-subtask dual anchor (pref median -> 100, no-pref median -> 0)."""
import pytest

from Preference.low_level.speed import SpeedRangePreference


def make(pref, naive, durations, max_speed=2.0):
    p = SpeedRangePreference(min_speed=max_speed, max_speed=max_speed)
    p.MEASURE = "steps"                       # these cases cover the old per-subtask step-count raw
    p._subtasks = [("pick", "a"), ("put", "b")] * (len(pref) // 2)
    p.subtask_pref_anchor, p.subtask_naive_anchor = pref, naive
    t = 0
    for d in durations:                       # subtask i finished after d more steps
        t += d
        p._done_steps.append(t)
    p._cur = len(durations)
    return p


P, N = [40.0, 70.0], [43.0, 96.0]            # the pick barely changes with speed, the carry does


def test_pref_pace_scores_100_and_nopref_pace_scores_0():
    assert make(P, N, [40, 70]).satisfaction(110.0) == pytest.approx(100.0)
    assert make(P, N, [43, 96]).satisfaction(139.0) == pytest.approx(0.0)


def test_halfway_between_the_anchors():
    assert make(P, N, [41.5, 83]).satisfaction(124.5) == pytest.approx(50.0)


def test_clipped_outside_the_anchors():
    assert make(P, N, [30, 50]).satisfaction(80.0) == pytest.approx(100.0)
    assert make(P, N, [60, 120]).satisfaction(180.0) == pytest.approx(0.0)


def test_slow_down_uses_the_sign_of_the_anchor_gap():
    slow_p, slow_n = [45.0, 140.0], [43.0, 96.0]
    assert make(slow_p, slow_n, [45, 140], max_speed=0.5).satisfaction(185.0) == pytest.approx(100.0)
    assert make(slow_p, slow_n, [43, 96], max_speed=0.5).satisfaction(139.0) == pytest.approx(0.0)


def test_no_point_until_the_anchors_separate():
    p = make(P, N, [41])                      # only the pick is done: 3 steps of gap on 40 is noise
    assert p._dual_score(1) is None
    assert p.subtask_points() is None
    pts = make(P, N, [40, 70]).subtask_points()
    assert [t for t, _ in pts] == [110] and pts[0][1] == pytest.approx(100.0)


def test_without_nopref_anchor_falls_back_to_the_pref_ratio():
    p = make(P, None, [40, 70])
    assert p.satisfaction(110.0) == pytest.approx(100.0)
    q = make(P, None, [80, 140])              # twice as slow as the preference demos
    assert q.satisfaction(220.0) == pytest.approx(50.0)


# ---- ee_speed (2026-12-06): raw = mean moving EE speed, dual anchor on it ----
import numpy as np


def drive(speeds, pref=None, naive=None):
    p = SpeedRangePreference(min_speed=2.0, max_speed=2.0)
    p.pref_anchor, p.naive_anchor = pref, naive
    for row in np.cumsum(np.c_[np.r_[0.0, speeds], np.zeros((len(speeds) + 1, 2))], axis=0):
        p.trace.record_arrays(row)
    return p


def test_ee_speed_raw_ignores_the_still_steps():
    p = drive([0.01] * 20 + [0.0] * 30 + [0.01] * 20)
    assert p.final_raw() == pytest.approx(0.01)


def test_ee_speed_dual_anchor():
    assert drive([0.010] * 30, 0.010, 0.0076).satisfaction(0.010) == pytest.approx(100.0)
    assert drive([0.0076] * 30, 0.010, 0.0076).satisfaction(0.0076) == pytest.approx(0.0)
    assert drive([0.0088] * 30, 0.010, 0.0076).satisfaction(0.0088) == pytest.approx(50.0)


def test_ee_speed_slow_down_and_nominal_naive():
    assert drive([0.004] * 30, 0.004, 0.0076).satisfaction(0.004) == pytest.approx(100.0)
    assert drive([0.0076] * 30, 0.004, 0.0076).satisfaction(0.0076) == pytest.approx(0.0)
    assert drive([0.010] * 30, 0.010, None).satisfaction(0.010) == pytest.approx(100.0)


def test_ee_speed_stale_step_anchors_do_not_score():
    assert drive([0.010] * 30, 134.0, 159.5).satisfaction(0.010) is None


def test_ee_speed_needs_a_few_moving_steps():
    assert drive([0.01] * 3 + [0.0] * 10).final_raw() is None


def test_ee_speed_curve_points_end_on_the_episode_value():
    p = drive([0.01] * 40 + [0.005] * 40, 0.010, 0.0076)
    p._subtasks = [("pick", "a"), ("put", "b")]
    p._done_steps = [40, 70]
    p.subtask_pref_anchor, p.subtask_naive_anchor = [0.010, 0.009], [0.0076, 0.0076]
    pts = p.subtask_points()
    assert [t for t, _ in pts] == [40, 70, 81]
    assert pts[0][1] == pytest.approx(100.0)
    p.subtask_pref_anchor = [0.0078, 0.009]                  # pick not sped up: no point at the pick
    assert [t for t, _ in p.subtask_points()] == [70, 81]
    assert pts[-1][1] == pytest.approx(p.satisfaction(p.final_raw()))
