"""Layer 1 evaluation: leave-one-match-out next-action models + baselines.

    python scripts/run_predict.py [--matches ...]

Writes reports/predict_metrics.csv (by lead time), reports/predict_reliability.csv,
reports/predict_summary.json and caches the LOMO predictions in reports/predict_lomo.parquet.
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from readpos.features import FEATURES, GI_FEATURES
from readpos.io import available_matches
from readpos.paths import reports_dir
from readpos.predict import (
    ModelConfig,
    baselines,
    feature_table,
    frame_metrics,
    lomo,
    metrics_by_lead,
    reliability,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", type=int)
    a = ap.parse_args()
    mids = a.matches or available_matches()
    t0 = time.time()
    T = feature_table(mids)
    print(f"table {T.shape}, {T.match_id.nunique()} matches ({time.time() - t0:.0f} s)")

    pred = T[["match_id", "sample_id", "cand_id", "label", "lead_s", "is_shot"]].copy()
    pred = pred.join(baselines(T))
    for name, feats in [("tracking", FEATURES), ("tracking_gi", FEATURES + GI_FEATURES)]:
        t = time.time()
        pred[f"p_{name}"] = lomo(T, ModelConfig(features=feats), name)
        print(f"{name}: LOMO done ({time.time() - t:.0f} s)")

    cols = [c for c in pred if c.startswith("p_")]
    rep = reports_dir()
    rep.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(rep / "predict_lomo.parquet")
    by_lead = metrics_by_lead(pred, cols)
    by_lead.to_csv(rep / "predict_metrics.csv", index=False)
    rel = pd.concat({c: reliability(pred, c) for c in ("p_tracking", "p_tracking_gi")})
    rel.to_csv(rep / "predict_reliability.csv")

    summary = {}
    for c in cols:
        fm = frame_metrics(pred, c)
        summary[c] = {m: round(float(fm[m].mean()), 4) for m in ("logloss", "top1", "brier")}
    (rep / "predict_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(summary).T.to_string())
    piv = by_lead.pivot(index="lead_s", columns="model", values="top1").round(3)
    print("\ntop-1 by lead time\n", piv.to_string())


if __name__ == "__main__":
    main()
