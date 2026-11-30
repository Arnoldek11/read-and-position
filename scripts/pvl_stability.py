"""Is PVL a stable defender trait? Split-half reliability across matches.

    python scripts/pvl_stability.py      (reads reports/pvl_tracking.parquet)

Defender-match means of PVL (raw, and residual after subtracting the mean PVL of the same
location x threat cell, so centre-backs are not rewarded/penalised merely for standing where
threat is high). Matches are split alternately per defender (>= 150 defender-frames per match);
Spearman correlation between halves, 90% bootstrap CI over defenders.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from readpos.paths import reports_dir


def split_half(R: pd.DataFrame, col: str, n_boot: int = 500) -> dict:
    g = R.groupby(["defender_id", "match_id"])[col].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= 150]
    g["half"] = g.groupby("defender_id").cumcount() % 2
    w = g.pivot_table(index="defender_id", columns="half", values="mean").dropna()
    r = w.corr(method="spearman").iloc[0, 1]
    bs = [w.sample(len(w), replace=True, random_state=i).corr(method="spearman").iloc[0, 1]
          for i in range(n_boot)]
    lo, hi = np.quantile(bs, [0.05, 0.95])
    return {"n_defenders": len(w), "spearman": float(r), "ci90": [float(lo), float(hi)]}


def main() -> None:
    rep = reports_dir()
    R = pd.read_parquet(rep / "pvl_tracking.parquet")
    cells = [pd.cut(R.actual_x, np.arange(-55, 56, 5)),
             pd.cut(R.actual_y.abs(), [0, 6, 12, 20, 40]),
             pd.cut(R.etc_actual, [-1, 0.003, 0.01, 0.03, 1])]
    R["pvl_resid"] = R.pvl - R.groupby(cells, observed=True).pvl.transform("mean")
    out = {"raw": split_half(R, "pvl"), "location_adjusted": split_half(R, "pvl_resid")}
    (rep / "pvl_stability.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
