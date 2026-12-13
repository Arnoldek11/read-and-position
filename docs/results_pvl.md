# Layers 2 + 3: threat conceded and Positioning Value Lost

`python scripts/run_pvl.py --sensitivity` (79 min) · `python scripts/pvl_stability.py` ·
definitions in DECISIONS D-007 · units: mxG = 0.001 expected goals.

## Main run: 20 matches, tracking-only probabilities, velocity orientation

15,035 frames (one per open-play possession, lead ≈ 0.6 s) × outfield defenders = 150,350
defender-frames.

| | value |
|---|---|
| ETC per frame, mean | 9.9 mxG |
| PVL per defender-frame, mean / p90 | 0.21 / 0.33 mxG |
| Defender-frames with PVL = 0 (already optimal) | 27% |
| Unseen (ball outside ±100° at t − 1 s) | 11.8% of defender-frames, 9.7% of PVL |

**Where PVL lives.** Defensive third 0.53 mxG vs middle 0.04 and attacking third 0.01: a metre
matters only where the ball can become a shot. By the defending team's phase:

| Phase | PVL mean (mxG) |
|---|---|
| set play | 0.81 |
| quick break | 0.63 |
| low block | 0.52 |
| transition | 0.35 |
| direct | 0.13 |
| chaotic | 0.10 |
| medium block | 0.06 |
| high block | 0.02 |

**By role** (`reports/pvl_defenders.csv`, ≥ 60 tracked min): centre-backs highest
(LCB 0.20, CB 0.20, RCB 0.17 mxG per 90 tracked min), full-backs 0.12, forwards 0.03–0.05.

## Is it a trait? (split-half over matches, 111 defenders with ≥ 2 matches)

| PVL definition | Spearman between halves | 90% CI |
|---|---|---|
| raw | 0.70 | [0.59, 0.79] |
| minus mean PVL of the same location × threat cell | **0.38** | [0.21, 0.53] |

Most of the raw stability is role and location (centre-backs stand where threat is high). After
removing that, a real but modest individual component remains. Rankings in the defender table
are therefore descriptive; they should be read with the role in mind and are not a scouting
verdict from 1–4 matches.

## Pose matches: does the body change the perception split?

Same frames, pose-model probabilities. Orientation from pose head yaw (72% of defender-frames),
torso (2%), velocity fallback (22%), unknown (4%).

| Orientation used | Unseen defender-frames | Share of PVL that is unseen |
|---|---|---|
| direction of travel | 11.8% | 9.6% |
| **pose (head)** | **3.5%** | **1.9%** |

Agreement on seen/unseen where both exist: 86%. Direction of travel is a poor proxy for gaze:
median 36° off the head yaw, more than 90° off in 13% of 937k defender-frames (defenders
backpedal, recover towards goal and check over the shoulder). **Without pose, the perception
cost is overstated about 3×.** The unseen component is real but small; most PVL is plain
misplacement.

## Sensitivity (pose matches, 300 possessions each, pose orientation)

| Variant | PVL mean (mxG) | Unseen share | Unseen PVL share |
|---|---|---|---|
| base (h 1.0 s, ±100°, +0.35 s) | 0.18 | 3.6% | 2.8% |
| horizon 0.5 s | 0.03 | 3.4% | 2.1% |
| horizon 1.5 s | 0.37 | 3.7% | 1.6% |
| peripheral ±80° | 0.18 | 6.8% | 3.8% |
| peripheral ±120° | 0.18 | 1.9% | 2.1% |
| unseen delay +0.2 s | 0.18 | 3.6% | 2.1% |
| unseen delay +0.5 s | 0.18 | 3.6% | 5.5% |

PVL scales with the horizon (a larger reachable set), so absolute values only compare at a fixed
h. The unseen share stays in 2–6% of PVL across the whole grid: the qualitative conclusion holds.

## Hero frames (README fig. 1)

- **A, unseen:** 1925299, frame 412, defender 51043. ETC 32.0 mxG; the best reachable spot
  (1.6 m away) gives 19.9 mxG, so PVL = 12.2 mxG, all of it unseen: at t − 1 s the ball was
  outside the defender's field of view (pose head yaw). Largest unseen-only PVL of the pose run.
- **B, misplaced:** 1996435, frame 21242, defender 26766 (Vriends), the pass before Sydney FC's
  goal against Adelaide (35'). ETC 38.1 mxG; PVL 24.1 mxG for a 3.5 m move towards Klimala, the
  55% receiver. At t − 1 s the ball was 11° from his head direction (in view), so none of it is
  unseen. Klimala was 4.8 m away at 128°, in his blind spot: he watched the ball and lost the
  runner. The split is decided by the ball, so this counts as misplaced. Chosen because the
  possession ends in a goal.
- **3D row:** both moments at t − 1 s, rebuilt from tracking and head yaw with
  `readpos.view3d` (camera behind the defender, looking towards the ball).

## Limitations

- Layer 1 probabilities are held fixed; the carrier would react to a moved defender.
- Static pass physics; failed passes worth 0 (no counter-attack value).
- One defender moved at a time (no joint team optimum).
- Perception is a cone on head yaw; eyes and scanning frequency are not observed.
- Only 2 matches have pose; the 20-match table uses the velocity proxy that the pose analysis
  shows overstates "unseen".
