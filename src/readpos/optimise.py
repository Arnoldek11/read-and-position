"""Ghost defender and Positioning Value Lost (Layer 3). Milestone M5.

For defender d at frame t: grid-search p* over the reachable set (readpos.reach) minimising ETC
with everyone else fixed. PVL = ETC(actual) - ETC(p*).
Split: PVL_unseen = PVL(no perception cost) - PVL(with perception cost); PVL_misplaced = rest.
"""

from __future__ import annotations

import pandas as pd


def optimal_position(match, frame: int, defender_id: int, **kw) -> dict:
    raise NotImplementedError("M5: ghost defender")


def pvl(match, **kw) -> pd.DataFrame:
    raise NotImplementedError("M5: positioning value lost")
