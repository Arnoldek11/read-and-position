# Read & Position

**Predict what the attack is about to do, then measure how well each defender is positioned for
it, accounting for what that defender could actually see.**

SkillCorner × PySport Analytics Cup 2.0 · Football · Defensive Positioning. SkillCorner open
data only (A-League 2024/25, 20 matches).

![Two ways a defender loses value](reports/final/fig1_hero.png)

*Figure 1. Two defenders (green), 0.6 s before a pass. %: probability each pass is the next
action (pose model). Dashed ring: the ghost, best spot reachable in 1 s. Cone: field of view
1 s earlier. A could have cut 12.2 mxG (1 mxG = 0.001 xG, [glossary](docs/glossary.md)), but the ball was behind
them: **unseen**. B saw the ball, stood 4.6 m from a spot worth 14.2 mxG: **misplaced**.*

## The metric

**Positioning Value Lost (PVL)**: for each defender and moment, expected threat conceded at the
actual position minus the lowest expected threat at any position the defender could have reached
from where they were 1 s earlier. Three layers:

1. **Predict.** For each frame of an open-play possession, a probability over the next action:
   pass to each teammate, or shot. LightGBM on per-candidate tracking features (lanes,
   pressure, offside line) with a per-frame softmax. Validated
   leave-one-match-out over 20 matches. On the two matches with **body pose**, a stacked second
   stage adds carrier head, torso, hip, lean and foot orientation.
2. **Evaluate.** Expected threat conceded, ETC = Σ P(action) × P(success | defenders) ×
   value(action), in expected goals. Pass success: logistic model on defender time-to-intercept
   margins (AUC 0.86). Pass value: smoothed grid of the xG generated in the next 10 s from the
   reception spot. Shots: simple xG with blockers (AUC 0.74). Pass success depends on where
   defenders stand, so moving one defender changes ETC.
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
direction carries a third of the gain. The advantage fades beyond about 1.2 s (Figure 2A).

**Teams.** Over 150,350 defender-frames, PVL is twelve times higher in the defensive third
than in midfield. Counting only the most misplaced defender at each moment, one better-placed
defender would have removed **9.6%** of the threat a team faces at decision moments: 15% against
direct play, 11% in transition, 6.5% in a high block. Centre-backs hold half of it, but the mix
differs: full-backs carry 35% at Wellington, forwards 25% at Perth. Teams range from 8.4%
(Melbourne City) to 11.6% (Newcastle), mostly within each other's intervals. The threat measure
itself tracks reality: per team-match it correlates 0.77 with shots conceded.

![Results](reports/final/fig2_results.png)

*Figure 2. A: top-1 accuracy by time before release, 90% bands (2 pose matches, each tested
with a model trained without it). B: threat one better-placed defender would have removed, per
team, 90% CI.*

**Is it a skill?** A defender's PVL correlates 0.70 between halves of their matches, mostly
through role (centre-backs stand where threat is high). Adjusted for location and threat level:
**0.38** (90% CI 0.21–0.53, 111 defenders), a real individual signal, too weak to rank players
from a few matches.

**Seeing vs being in the wrong place.** Direction of travel is a poor proxy for where a
defender looks: median 36° from the pose head yaw, more than 90° off in 13% of frames (defenders
backpedal and check over the shoulder). With direction of travel, 12% of defender-frames are
"unseen", carrying 10% of PVL; with pose, only **3.5%, carrying 2%**. Most lost value is plain
misplacement; tracking alone overstates the vision cost three to five times. The unseen share
stays at 2–6% across a sensitivity grid (horizon, field of view, delay).

**Using it.** For a coach, PVL is a review list: the moments where one defender's 1–5 m move
would have removed most threat, tagged *unseen* (a scanning problem) or *misplaced* (a starting
position problem), grouped by phase and line. For analysts, ETC is a frame-level exposure
measure that agrees with shots conceded.

Details: [results_predict](docs/results_predict.md), [results_pose](docs/results_pose.md),
[results_pvl](docs/results_pvl.md), [results_teams](docs/results_teams.md),
[more charts](docs/gallery.md), [design decisions](docs/DECISIONS.md),
[data audit](docs/data_notes.md).

## Limitations

- **Pose exists for two matches**, so the vision results are a proof of concept; the 20-match
  table uses the direction-of-travel proxy, which is shown here to be biased.
- Next-action probabilities are held fixed when the ghost moves; a real carrier would adapt.
- One defender is moved at a time (no joint team optimum); pass physics are static and failed
  passes are worth zero (no counter-attack value).
- "Seen" is a cone around head yaw; eye movement and scanning rhythm are not observed.
- Pose slightly lowers accuracy 1.8–2.0 s before release.
- Carries are not predicted: each sample is labelled by the pass or shot that ends the
  possession.

## Reproduce

```bash
uv sync                                   # Python 3.11–3.12; or: pip install -e .
python scripts/download_data.py           # SkillCorner open data + pose (git-lfs, ~3.5 GB)
python reproduce.py --mode quick          # one match end to end, a few minutes
python reproduce.py --mode full           # all 20 matches (slow: LOMO + PVL ≈ 2 h)
```

Set `READPOS_DATA_DIR` to keep the data outside the repository. Tests: `pytest` (no data
needed).

**Libraries reused:** numpy, pandas, pyarrow, scipy, scikit-learn, LightGBM, matplotlib,
mplsoccer (pitch drawing), orjson; Barlow font (SIL OFL). All models and metrics are implemented
here.

MIT licence, see [LICENSE.md](LICENSE.md).
