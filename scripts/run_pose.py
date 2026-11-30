"""Layer 1 with body pose: does the carrier's pose tell us the next action earlier?

Design (DECISIONS D-006), two pose matches A, B:
  1. base   = tracking-only LightGBM trained on the 18 non-pose matches (out of sample for A, B)
  2. stage 2 trained on A on top of the base logit (init_score), tested on B, and vice versa:
       recal     : is_shot only            (recalibration to the pose match)
       trk_refit : tracking features       (same extra capacity, no pose)
       pose      : tracking + pose features
     pose vs trk_refit isolates what pose adds beyond refitting on the pose match.
Bootstrap over possessions (paired). Writes reports/pose_*.csv / .json.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from readpos.features import FEATURES, POSE_FEATURES, add_pose_features
from readpos.io import POSE_MATCHES, available_matches, load_match
from readpos.paths import reports_dir
from readpos.predict import (
    ModelConfig,
    feature_table,
    fit,
    frame_key,
    frame_metrics,
    group_softmax,
    lead_time_gain,
    metrics_by_lead,
)

STAGE2 = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              verbose=-1, random_state=20261130)
VARIANTS = {"recal": ["is_shot"], "trk_refit": FEATURES, "pose": FEATURES + POSE_FEATURES}


def main() -> None:
    t0 = time.time()
    others = [m for m in available_matches() if m not in POSE_MATCHES]
    base = fit(feature_table(others), ModelConfig())
    print(f"base model on {len(others)} matches ({time.time() - t0:.0f} s)")

    tabs = {}
    for mid in POSE_MATCHES:
        m = load_match(mid, pose=True)
        T = feature_table([mid])
        T = add_pose_features(T, m.pose, m.meta.pitch_length)
        T["base_logit"] = base.predict(T[FEATURES], raw_score=True)
        tabs[mid] = T
        print(mid, T.shape, "carrier pose at t:",
              round(T.groupby("sample_id").pose_ok.first().mean(), 3))

    preds = []
    for test in POSE_MATCHES:
        train = next(m for m in POSE_MATCHES if m != test)
        A, B = tabs[train], tabs[test]
        out = B[["match_id", "sample_id", "possession_id", "cand_id", "label", "lead_s",
                 "is_shot", "pose_ok"]].copy()
        out["p_base"] = group_softmax(B.base_logit.to_numpy(), frame_key(B))
        for name, feats in VARIANTS.items():
            mdl = lgb.LGBMClassifier(**STAGE2)
            mdl.fit(A[feats], A.label, init_score=A.base_logit)
            logit = B.base_logit.to_numpy() + mdl.predict(B[feats], raw_score=True)
            out[f"p_{name}"] = group_softmax(logit, frame_key(B))
        preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    P["poss"] = P.match_id.astype(str) + "_" + P.possession_id.astype(str)

    cols = ["p_base", "p_recal", "p_trk_refit", "p_pose"]
    rep = reports_dir()
    P.to_parquet(rep / "pose_lomo.parquet")
    summary = {}
    for subset, D in (("all", P), ("carrier_pose_at_t", P[P.pose_ok == 1])):
        by = metrics_by_lead(D, cols, cluster="poss", n_boot=500)
        by.to_csv(rep / f"pose_metrics_{subset}.csv", index=False)
        top1 = by.pivot(index="lead_s", columns="model", values="top1")
        ll = by.pivot(index="lead_s", columns="model", values="logloss")
        gain = lead_time_gain(top1["trk_refit"], top1["pose"])
        summary[subset] = {
            "n_frames": int(D.groupby(["match_id", "sample_id"]).ngroups),
            "overall": {c: {k: round(float(frame_metrics(D, c)[k].mean()), 4)
                            for k in ("logloss", "top1", "brier")} for c in cols},
            "lead_gain_s_vs_trk_refit": {str(k): (None if np.isnan(v) else round(float(v), 3))
                                         for k, v in gain.items()},
            "mean_lead_gain_ms": (None if gain.isna().all()
                                  else round(float(gain.mean()) * 1000)),
        }
        print(f"\n== {subset}: {summary[subset]['n_frames']} frames")
        print(pd.DataFrame(summary[subset]["overall"]).T.to_string())
        print("top-1 by lead\n", top1.round(3).to_string())
        print("log-loss by lead\n", ll.round(3).to_string())
        print("lead gain (s) pose vs trk_refit:", gain.round(2).to_dict(),
              "| mean ms:", summary[subset]["mean_lead_gain_ms"])
    (rep / "pose_summary.json").write_text(json.dumps(summary, indent=2))

    # feature importance of the pose stage-2 model trained on both pose matches (descriptive)
    both = pd.concat(tabs.values(), ignore_index=True)
    mdl = lgb.LGBMClassifier(**STAGE2).fit(both[VARIANTS["pose"]], both.label,
                                           init_score=both.base_logit)
    imp = pd.Series(mdl.booster_.feature_importance("gain"), index=VARIANTS["pose"])
    imp = (imp / imp.sum()).sort_values(ascending=False)
    imp.to_csv(rep / "pose_importance.csv", header=["gain_share"])
    print("\nstage-2 gain share, top 12\n", imp.head(12).round(3).to_string())
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
