# Read & Position

**Predict what the attack is about to do, then measure how well each defender is positioned for
it, accounting for what that defender could actually see.**

SkillCorner × PySport Analytics Cup 2.0 · Football · Defensive Positioning. Only SkillCorner open
data (A-League 2024/25, 20 matches): tracking, dynamic events, phases of play, body pose.

![Hero frame](reports/final/fig1_hero.png)

*Figure 1. 0.6 s before a pass. Blue lines: probability of each next action from the pose model.
The ringed defender could have stepped 1.6 m into the most likely lane (dashed ring, the
"ghost"), cutting expected threat from 32.0 to 19.9 mxG. One second earlier the ball was outside
the defender's field of view (shaded cone, from head yaw), so the whole 12.2 mxG loss is
counted as **unseen** rather than misplaced.*

## The metric

**Positioning Value Lost (PVL)**: for each defender and moment, expected threat conceded at the
actual position minus the lowest expected threat at any position the defender could have reached
from where they were 1 s earlier. Three layers:

1. **Predict.** For each frame of an open-play possession, a probability over the next action:
   pass to each teammate, or shot. LightGBM on per-candidate features (distance, angle, passing
   lane, pressure, offside line, carrier speed...) with a per-frame softmax. Validated
   leave-one-match-out over 20 matches. On the two matches with **body pose**, a stacked second
   stage adds carrier head, torso, hip, lean and foot orientation.
2. **Evaluate.** Expected threat conceded, ETC = Σ P(action) × P(success | defenders) ×
   value(action), in expected goals. Pass success comes from a logistic model on defender
   time-to-intercept margins (AUC 0.86); the value of a pass is a smoothed grid of the xG the team
   generates in the next 10 s from the reception spot; shots use a simple xG with blockers
   (AUC 0.74). Because pass success depends on where defenders stand, moving one defender
   changes ETC.
3. **Counterfactual.** The ghost defender: from position, velocity and orientation at t − 1 s,
   a kinematic reach model (reaction 0.2 s, 7 m/s, 4 m/s²) defines every spot reachable by t on
   a 0.5 m grid. PVL = ETC(actual) − min over that set. If the ball was outside the defender's
   field of view (±100° from head yaw), reaction is 0.35 s slower; the part of PVL only
   reachable with that head start is **PVL_unseen**, the rest is **PVL_misplaced**.

## Results

**Pose sees passes coming earlier.** Tracking alone picks the next action 45% of the time (20
matches; nearest teammate 22%, SkillCorner's xThreat ranking 38%) and is well calibrated. On the
pose matches, adding the carrier's body raises top-1 accuracy from 49% to 59% at 0.4 s before
release and from 48% to 56% at 0.6 s, the window in which a defender can still react. Head
direction carries a third of the gain. The advantage fades beyond about 1.2 s.

![Accuracy vs lead time](reports/final/fig2_lead_time.png)

*Figure 2. Top-1 accuracy of the next-action model by time before the pass or shot, with 90%
bootstrap bands over possessions (2 pose matches, 10,727 frames; each match tested with a model
trained without it).*

**Where positioning costs goals.** Over 150,350 defender-frames (20 matches), the mean ETC is
9.9 mxG per frame and the mean PVL 0.21 mxG; 27% of defender-frames are already optimal. PVL is
twelve times higher in the defensive third than in midfield, and highest at set plays (0.81),
quick breaks (0.63) and in a low block (0.52), against 0.02 in a high block.

**Is it a skill?** Split by match, a defender's mean PVL correlates at 0.70 between halves, but
mostly because of role: centre-backs simply stand where threat is high. After subtracting the
average PVL of the same location and threat level, the correlation is **0.38** (90% CI
0.21–0.53, 111 defenders). There is a real individual signal, too weak to rank players from a
few matches.

**Seeing vs being in the wrong place.** Direction of travel is a poor proxy for where a
defender looks: median 36° from the pose head yaw, more than 90° off in 13% of frames (defenders
backpedal and check over the shoulder). With direction of travel, 12% of defender-frames are
"unseen", carrying 10% of PVL; with pose, only **3.5%, carrying 2%**. Most lost value is plain
misplacement; tracking alone would overstate the vision cost about threefold. The 2–6% unseen share holds across a sensitivity grid (horizon 0.5–1.5 s, field of view
±80–120°, extra delay 0.2–0.5 s); absolute PVL scales with the horizon.

Details: [results_predict](docs/results_predict.md), [results_pose](docs/results_pose.md),
[results_pvl](docs/results_pvl.md), [design decisions](docs/DECISIONS.md),
[data audit](docs/data_notes.md).

## Limitations

- **Pose exists for two matches**, so the vision results are a proof of concept; the 20-match
  table uses the direction-of-travel proxy, which is shown here to be biased.
- Next-action probabilities are held fixed when the ghost moves; a real carrier would adapt.
- One defender is moved at a time (no joint team optimum); pass physics are static and failed
  passes are worth zero (no counter-attack value).
- "Seen" is a cone around head yaw; eye movement and scanning rhythm are not observed.
- Pose lowers accuracy slightly at 1.8–2.0 s before release (the stage-2 model over-trusts the
  carrier's body far from the pass).
- Carries are not predicted: each sample is labelled by the pass or shot that ends the
  possession.

## Reproduce

```bash
uv sync                                   # Python 3.11–3.12; or: pip install -e .
python scripts/download_data.py           # SkillCorner open data + pose (git-lfs, ~3.5 GB)
python reproduce.py --mode quick          # one match end to end, a few minutes
python reproduce.py --mode full           # all 20 matches (slow: LOMO + PVL ≈ 2 h)
```

Set `READPOS_DATA_DIR` to keep the data outside the repository. Outputs go to `reports/`. Tests:
`pytest` (50 tests, no data needed). Code: `src/readpos/`.

**Libraries reused:** numpy, pandas, pyarrow, scipy, scikit-learn, LightGBM, matplotlib,
mplsoccer, orjson. Pitch drawing is from mplsoccer; all models and metrics are implemented here.

MIT licence, see [LICENSE.md](LICENSE.md).
