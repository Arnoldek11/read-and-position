"""Next-action model (Layer 1). Milestones M2 (tracking-only) and M3 (tracking + pose).

Conditional-logit style ranking: LightGBM on (frame, candidate) rows, softmax per frame.
Validation is leave-one-match-out only; metrics are log-loss, top-1, Brier and calibration as
a function of time before release (-2.0 s ... 0 s). Baselines: nearest teammate, highest
SkillCorner xThreat, tracking-only model.
"""

from __future__ import annotations

import pandas as pd


def predict_actions(match, model=None) -> pd.DataFrame:
    """P(candidate | frame) for every sampled frame of `match`."""
    raise NotImplementedError("M2: next-action model")
