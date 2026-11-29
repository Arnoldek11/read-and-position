# Read & Position — Project Spec (Analytics Cup 2.0, Football)

> Original brief, kept as the reference. Status and changes live in ROADMAP.md / DECISIONS.md.

## 1. One-line thesis

**Predict what the attack is about to do, then measure how well each defender is positioned for
it — accounting for what that defender can actually see.**

Output metric per defender and per moment: **Positioning Value Lost (PVL)**, split into:
- **Misplaced** — a reachable position existed that would have reduced expected threat.
- **Unseen** — the threat was outside the defender's field of view (body pose), so the reaction
  cost made the better position unreachable.

## 2. Hard constraints (competition rules)

- Use **only** SkillCorner data provided for the Analytics Cup (A-League 2024/25). No video, no
  external matches, no external event data → disqualification.
- Fully reproducible with open-source tools only (Python). No Excel/Tableau/PowerBI.
- Public GitHub repo, open-source licence (MIT), `LICENSE.md` at root. Must run out of the box.
- Final `README.md`: **≤ 1000 words, max 2 figures/tables combined.** Longer material in `docs/`
  and notebooks.
- Substantial new work; disclose any reused libraries (kloppy, etc.).
- Deadline (unconfirmed, from participant repos): **18 Dec 2026**. Verify on the submission page.
- Verify whether team (2-person) submissions are allowed in 2.0 (edition 1 was individual-only).

## 3. Data

| Source | Content | Use |
|---|---|---|
| `github.com/SkillCorner/opendata` → `matches/{id}/` | `{id}_match.json` (lineups, pitch size), `{id}_tracking_extrapolated.jsonl` (players + ball, 10 fps), `{id}_dynamic_events.csv` (Game Intelligence), `{id}_phases_of_play.csv` | Core |
| `huggingface.co/datasets/SkillCorner/opendata-bodypose` | 3D body pose, 29 joints/player, 25 fps, per-joint predicted error | Matches **1925299** and **1996435** only |
| `opendata/aggregates/` | Season Physical, Off-Ball Runs, Passing aggregates (175 games) | Optional player priors (e.g. top speed for reachability) |

Notes:
- Tracking files use **Git LFS**. `scripts/download_data.py` fetches only what is needed.
- Pose is 25 fps, tracking 10 fps → resample pose to the 10 fps tracking clock and join on
  `(match_id, frame, player_id)`. Verify frame alignment on a few known events.
- Normalise attacking direction (always left→right for the team in possession).
- First task: `notebooks/00_schema_audit.ipynb` printing every file's columns, dtypes, frame
  rates, coordinate system, and counts of event types. Findings in `docs/data_notes.md`.

## 4. Pipeline (3 layers)

### Layer 1 — PREDICT: next-action model
**Unit:** each frame *t* during a `player_possession` (every frame or every 2–3 frames).
**Candidates:** the passing options listed by Game Intelligence for that possession + `carry` +
`shot` (if in range).
**Target:** which candidate is actually executed at the end of the possession.
**Features per (frame, candidate):**
- Geometry: distance/angle carrier→target, target's distance to nearest defender, number of
  defenders in the lane, target speed & direction, target position (x, y), offside line.
- SkillCorner-provided option values if present (xThreat, pass completion probability).
- Time-remaining features are **forbidden** (leakage). Use only info available at *t*.
- **Pose features (pose matches only):** carrier hip orientation, shoulder orientation, head
  (neck→nose) direction, their angle to each candidate, angular velocity over last 0.5 s,
  plant-foot proxy (ankle positions), trunk lean.

**Model:** conditional-logit style ranking — gradient boosting (LightGBM/XGBoost) on (frame,
candidate) rows with softmax normalisation per frame. Optional stretch: small GNN.
**Two variants:** `tracking_only` and `tracking_plus_pose`.
**Validation:**
- Pose model: leave-one-match-out (train 1925299 → test 1996435 and vice versa). Never random
  frame splits.
- Tracking-only: leave-one-match-out across the dynamic-event matches.
- Metrics: log-loss, top-1 accuracy, Brier, **calibration plot**, all as a function of **time
  before release** (−2.0 s … 0 s).
- Baselines: nearest teammate; highest-xThreat option; tracking-only model.

**Headline result:** *lead-time gain* — how many ms earlier pose reaches the same accuracy as
tracking-only.

### Layer 2 — EVALUATE: expected threat conceded
`ETC(t) = Σ_candidates P(action | t) × value(action)`
- `value(action)` = threat of the resulting state. Prefer SkillCorner's xThreat if available;
  otherwise fit a simple xT grid (document it).
- Weight by completion probability given defender positions, so ETC is sensitive to defenders'
  locations — **required** for Layer 3.

### Layer 3 — COUNTERFACTUAL: optimal reachable position
For each defender *d* at frame *t*:
1. **Reachable set** R_d within horizon h (default 1.0 s): physics model with max
   speed/acceleration (player priors from physical aggregates, fallback league defaults)
   starting from current velocity.
2. **Perception cost (pose matches):** field of view from head + shoulder direction (default
   ±60° high-attention, ±100° peripheral). If the threatening candidate/ball-carrier is outside
   the cone, apply a reaction delay (default 0.3–0.4 s, sensitivity analysis required) → shrinks
   R_d.
3. **Optimise:** find p* ∈ R_d minimising ETC with all other players fixed (grid search;
   simulated annealing optional for joint moves).
4. **PVL** = ETC(actual) − ETC(p*). Split: PVL_unseen = PVL(without perception cost) −
   PVL(with perception cost); PVL_misplaced = the remainder.

**Tracking-only fallback:** approximate orientation from velocity direction; quantify the error
vs true pose on the 2 pose matches.

## 5. Outputs

- Per defender: total PVL, PVL per 90, % unseen vs misplaced, top-5 worst moments with frame ids.
- Per team: PVL by phase of play (`phases_of_play`), by pitch zone.
- **Hero figure (README figure 1):** freeze frame — attackers, defenders, ball carrier with
  pose-based facing arrow, candidate options coloured by predicted probability, the real
  defender, the **ghost optimal defender** (dashed), their vision cone, and PVL annotated.
- **README figure 2:** accuracy vs time-before-release, tracking-only vs tracking+pose (CI bands).
- Interactive (docs only): HTML replay of a possession with probabilities and ghost defender.

## 6. Repository layout

```
read-and-position/
├── LICENSE.md, README.md, pyproject.toml, reproduce.py
├── scripts/download_data.py
├── src/readpos/  io, frames, pose, features, predict, threat, reach, optimise, viz
├── notebooks/    00_schema_audit, 01_predict, 02_threat_and_pvl, 03_results
├── docs/
└── tests/        orientation sign, joins, leakage check, reach model
```

Public API: `from readpos import load_match, predict_actions, threat_conceded, optimal_position, pvl`

## 7. Quality checks (must pass)

- **Leakage test:** features at frame *t* use no data from frames > *t*.
- **Orientation sanity test:** shoulder-normal vector points roughly toward velocity during
  sprints (if ~180° off, the sign is inverted).
- **Pose/tracking join test:** pelvis XY ≈ tracking XY (report median error).
- Calibration of the predict model reported, not just accuracy.
- Sensitivity analysis of PVL to horizon h, FOV angles and reaction delay.
- `python reproduce.py --mode quick` runs in < 10 min on a laptop from a fresh clone.

## 8. Limitations to state honestly in README

- Pose for only 2 matches → pose results are a proof of concept; tracking-only is what scales.
- One-defender-at-a-time counterfactual ignores teammates' adjustments.
- Reaction-delay and FOV parameters are assumptions → sensitivity analysis.
- Broadcast tracking: off-camera players are extrapolated; filter or flag low-confidence frames
  (`is_detected`, pose predicted error).
