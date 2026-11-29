# Layer 1 results: next-action model (tracking-only)

`python scripts/run_predict.py` · leave-one-match-out over 20 matches · 96,526 sampled frames
(every 2nd frame, last 2.0 s before release, open play, pass-to-target or shot) · ~10
candidates per frame (all teammates + shot when ≤ 35 m). Design: DECISIONS D-005.

## Overall (mean per frame)

| Model | Top-1 | Log-loss | Brier |
|---|---|---|---|
| Uniform | 0.099 | 2.317 | 0.901 |
| Nearest teammate | 0.219 | 4.080 | 1.479 |
| SkillCorner highest live xThreat | 0.376 | 3.134 | 1.137 |
| **Tracking-only LightGBM** | **0.453** | **1.528** | **0.688** |
| Tracking + SkillCorner option values ⚠️ | 0.595 | 0.906 | 0.507 |

⚠️ **Upper bound, not a fair model.** Candidates that are not a live SkillCorner option at *t*
are almost never the target (observed rate 0.0000–0.0001 in the 6 lowest reliability bins), so
the option list encodes knowledge of the eventual pass (38.6% of option windows start after
their possession starts). Not used downstream.

## Top-1 by time before release

| lead (s) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 | 1.8 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tracking-only | .491 | .516 | .506 | .490 | .464 | .439 | .408 | .383 | .363 | .350 | .334 |
| Nearest | .261 | .242 | .231 | .218 | .205 | .197 | .194 | .191 | .195 | .194 | .197 |

The dip at 0.0 s vs 0.2 s is likely the release frame itself (ball already leaving, carrier
geometry changing); to inspect. Bootstrap 90% intervals (over matches) per bin are in
`reports/predict_metrics.csv`.

## Calibration (tracking-only, decile bins of all candidate probabilities)

| mean predicted | .001 | .005 | .010 | .016 | .027 | .042 | .069 | .116 | .213 | .487 |
|---|---|---|---|---|---|---|---|---|---|---|
| observed rate | .001 | .005 | .010 | .017 | .027 | .047 | .077 | .124 | .215 | .463 |

Well calibrated; slight over-confidence in the top decile.

## Quick mode
`reproduce.py --mode quick` trains once on 19 matches and tests on 1925299: top-1 0.440,
log-loss 1.576 (35 s).
