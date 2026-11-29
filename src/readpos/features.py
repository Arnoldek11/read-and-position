"""(frame, candidate) feature table for the next-action model (Layer 1). Milestone M2.

Unit: every k-th frame t inside a `player_possession` (open play). Candidates at t:
  * passing options live at t (Game Intelligence `passing_option`, linked by `possession_id`),
  * `carry` (keep the ball),
  * `shot` (if within range).
Target: the candidate executed at the possession's `frame_end`.

Leakage rule (tested): a feature at frame t may only use tracking/pose at frames <= t.
SkillCorner option values (`sc_xthreat`, `sc_xpass`) are one value per option over its whole
window, so they are flagged as "possibly forward-looking" and only used in a separate variant.
"""

from __future__ import annotations

import pandas as pd


def build_feature_table(match, every_k: int = 2, with_pose: bool = False) -> pd.DataFrame:
    raise NotImplementedError("M2: feature table")
