# Read & Position

Arnold Pienczykowski & Michel Dascaleac · SkillCorner × PySport Analytics Cup 2.0 · Football ·
Defensive positioning · **Video:** [3 minutes on YouTube](https://youtu.be/e9uRNjc7HUs)

## What we did

For every defender at every moment of open play, we ask: *was this the best place to stand,
given what the attack was about to do and what the defender could see?* The answer is a metric,
**Positioning Value Lost (PVL)**, in mxG: thousandths of an expected goal
([glossary](docs/glossary.md)). We use only the SkillCorner open data: A-League 2024/25, 20
matches, body pose for two of them.

![Two ways a defender loses value](reports/final/fig1_hero.png)

*Figure 1. Top: two defenders (green); %: probability each pass is next; dashed ring:
the ghost, best spot reachable in 1 s; cone: field of view 1 s earlier. Bottom: 1 s earlier in
3D, looking towards the ball. A could cut 12.2 mxG, but the ball was in their blind spot:
**unseen**. B, Vriends before a Sydney FC goal, watched the ball while Klimala (#9) was out of
view; a reachable 3.5 m step cuts 24.1 mxG: **misplaced**.*

## Why this problem

Defending is judged through events: tackles, interceptions, clearances. Good positioning often means nothing happens, so it leaves no trace. Tracking
shows where everyone stood, not whether it was the right place. And a defender can only react
to what they saw: a coach treats "didn't scan" very differently from "started in the wrong
place". We wanted one number that separates the two.

## How we solved it

Three layers, all in expected goals:

1. **Predict.** For each frame, a probability for every possible pass and the shot. LightGBM on
   tracking features per candidate (passing lane, pressure, offside line), softmax per frame,
   tested leave-one-match-out over 20 matches. On the two pose matches, a second stage adds the
   carrier's head, torso, hip, lean and foot orientation.
2. **Evaluate.** Expected threat conceded, ETC = Σ P(action) × P(success | defenders) ×
   value(action). Pass success: logistic model on how much time defenders need to intercept
   (AUC 0.86). Pass value: the xG created in the next 10 s from the reception spot. Shots:
   simple xG with blockers (AUC 0.74).
3. **The ghost.** From the defender's position, speed and orientation 1 s earlier, a reach
   model (0.2 s reaction, 7 m/s, 4 m/s²) gives every spot they could reach. PVL = ETC now −
   the lowest ETC over those spots. If the ball was outside their field of view (±100° from
   head direction), they react 0.35 s later. The part of PVL only reachable with that head
   start is **unseen**, the rest **misplaced**.

## Results

**The body gives the pass away.** Tracking alone picks the next action 45% of the time (nearest
teammate: 22%; SkillCorner's xThreat ranking: 38%). Adding the carrier's pose raises it from 49%
to 59% at 0.4 s before the pass and from 48% to 56% at 0.6 s, when a defender can still react.
Head direction carries a third of the gain; the advantage fades after about 1.2 s (Figure 2A).

**Teams.** PVL is twelve times higher in the defensive third than in midfield. Taking the most
misplaced defender at each moment, one better-placed defender would have removed **9.6%** of
the threat a team faces: 15% against direct play, 11% in transition, 6.5% in a high block.
Centre-backs hold half of it. Teams range from 8.4% (Melbourne City) to 11.6% (Newcastle), mostly within each
other's intervals. Per team-match, threat conceded correlates 0.77 with shots
conceded.

![Results](reports/final/fig2_results.png)

*Figure 2. A: top-1 accuracy by time before the pass, 90% bands (2 pose matches, each held out). B: threat one better-placed defender would have removed, per
team, 90% CI.*

**Is it a skill?** A defender's PVL correlates 0.70 between the two halves of their matches,
mostly because of role (centre-backs stand where threat is high). Adjusted for location and
threat level it is **0.38** (90% CI 0.21–0.53, 111 defenders): a real individual signal, but
too weak to rank players from a few matches.

**Not seeing vs standing wrong.** Direction of travel is a poor stand-in for where a defender
looks: a median 36° from the pose head direction, more than 90° off in 13% of frames. With it, 12% of defender-frames count as
"unseen", carrying 10% of PVL; with pose, only **3.5%, carrying 2%**. Most lost value is plain
misplacement, and tracking alone overstates the vision cost three to five times.

More: [prediction](docs/results_predict.md), [pose](docs/results_pose.md),
[PVL](docs/results_pvl.md), [teams](docs/results_teams.md), [charts](docs/gallery.md).

## Implications and open-source potential

- **Coaches** get a review list: the moments where a 1–5 m move by one defender would have
  removed most threat, tagged *unseen* (a scanning problem) or *misplaced* (a starting position
  problem), by phase and line.
- **Analysts** get ETC, a frame-level exposure measure that agrees with shots conceded.
- **Open source** (MIT): the reach model, the field-of-view model and the ghost search are
  separate modules (`reach.py`, `pose.py`, `optimise.py`), as is a 3D view of what a defender
  could see (`view3d.py`), reusable with other tracking data; one command rebuilds every
  number and chart. With more pose matches, the vision split could support scouting and
  player development.

## Limitations

- Pose exists for two matches, so the vision results are a proof of concept; the 20-match
  numbers use direction of travel, shown above to be biased.
- The attack does not react when the ghost moves; one defender moves at a time.
- Pass physics are static; failed passes are worth zero.
- Carries are not predicted.

## Reproduce

Needs Python 3.11–3.12, [uv](https://docs.astral.sh/uv/) and [git-lfs](https://git-lfs.com).

```bash
uv sync
uv run python scripts/download_data.py    # SkillCorner open data + pose, ~3.5 GB
uv run python reproduce.py --mode quick   # one match, ~3 min
uv run python reproduce.py --mode full    # all 20 matches, ~2 h
uv run pytest                             # tests, no data needed
```

Set `READPOS_DATA_DIR` to store the data elsewhere.

**Libraries reused:** numpy, pandas, pyarrow, scipy, scikit-learn, LightGBM, matplotlib,
mplsoccer, orjson; Barlow font (SIL OFL). All models and metrics are our own code. Licence:
[MIT](LICENSE.md).
