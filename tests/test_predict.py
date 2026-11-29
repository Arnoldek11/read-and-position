import numpy as np
import pandas as pd
import pytest

from readpos.predict import baselines, frame_metrics, group_softmax


def _pred(p, label, lead=0.0):
    n = len(p)
    return pd.DataFrame({"match_id": 1, "sample_id": 0, "cand_id": range(n), "label": label,
                         "lead_s": lead, "p": p})


def test_group_softmax_sums_to_one_per_group():
    s = np.array([0.0, 1.0, 2.0, 5.0, 5.0])
    g = np.array([0, 0, 0, 1, 1])
    p = group_softmax(s, g)
    assert p[:3].sum() == pytest.approx(1) and p[3:].tolist() == pytest.approx([0.5, 0.5])


def test_frame_metrics_known_values():
    fm = frame_metrics(_pred([0.7, 0.2, 0.1], [0, 1, 0]), "p")
    assert fm.logloss[0] == pytest.approx(-np.log(0.2))
    assert fm.top1[0] == 0
    assert fm.brier[0] == pytest.approx(0.49 + 0.64 + 0.01)


def test_ties_give_fractional_top1():
    fm = frame_metrics(_pred([0.5, 0.5], [1, 0]), "p")
    assert fm.top1[0] == pytest.approx(0.5)


def test_nearest_baseline_is_a_distribution():
    t = pd.DataFrame({"match_id": 1, "sample_id": [0, 0, 0], "n_candidates": 3,
                      "dist_rank": [2, 1, 3]})
    b = baselines(t)
    assert b.p_nearest.sum() == pytest.approx(1) and b.p_nearest.idxmax() == 1
