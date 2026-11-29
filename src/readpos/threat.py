"""Expected threat conceded (Layer 2). Milestone M4.

ETC(t) = sum_c P(c | t) * P(success_c | defenders at t) * value(c)
The completion term makes ETC depend on where the defenders are, which Layer 3 needs.
value(c): SkillCorner xThreat where available, else a documented xT grid fit on the open data.
"""

from __future__ import annotations

import pandas as pd


def threat_conceded(match, probs: pd.DataFrame | None = None) -> pd.DataFrame:
    raise NotImplementedError("M4: expected threat conceded")
