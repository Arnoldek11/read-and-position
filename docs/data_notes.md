# Data notes

What the SkillCorner open data actually contains, verified on the files (not assumed).
Facts marked *(sightline audit)* were established on 16 Nov 2026 in the earlier sightline project
by the same author, on the same data snapshot, and are re-checked by `reproduce.py` where cheap.

## Matches

- **20 matches** with `tracking_extrapolated.jsonl` (git-LFS, ~97 MB each) **and**
  `dynamic_events.csv`. The website's "10 matches with dynamic events" is out of date.
  Ids: 1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435, 1996436,
  2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213, 2016236, 2017461.
  *(sightline audit)*
- **Pose:** 1925299 and 1996435 only, both covered by dynamic events.

## Coordinates and clocks

- Tracking: 10 fps, metres, origin at the pitch centre. Direction per period from
  `home_team_side` in the match sheet.
- **Event x/y are rotated 180°** into the attacking frame of the event's team
  (`attacking_side`). Pitch frame = event × (+1 if `left_to_right` else −1). Check: carrier
  tracking XY vs `player_possession` start, median 0.06 m (5 matches, n = 5,023). Before the
  rotation the median was 7.5 m. *(sightline audit)*
- `readpos.frames.normalise_direction` uses the same 180° rotation, so normalised tracking and
  event coordinates share one frame (team in possession attacks +x).
- Tracking `possession.group` values: `home team`, `away team`, or null (~27% of frames in
  1925299).

## Body pose

- 25 fps, 29 joints: nose, l/rEye, l/rEar, neck, l/rShoulder, l/rElbow, l/rWrist, l/rThumb,
  l/rPinky, midHip, l/rHip, l/rKnee, l/rAnkle, l/rHeel, l/rBigToe, l/rSmallToe.
  Joint x/y in pitch metres; z is centroid-relative (dropped). Per-joint `p90_mae_cm`.
- **Clock:** `pose_frame = 2.5 × tracking_frame`; matched as `floor(2.5 t)` (≤ 0.02 s off).
  Player ids are shared with tracking.
- **Join quality** (midHip vs tracking XY, full matches): median 0.22 / 0.20 m, > 1 m on
  3.5% / 1.6% of rows (1925299 / 1996435). Rows > 1 m are flagged `sync_ok = False`.
  *(sightline audit)*
- Coverage: ~31–36% of player-frames carry joints, but the **ball carrier has usable head pose at
  release in 87–90% of passes** (the camera follows the ball). Off-ball defenders far from the
  ball will often have no pose: this limits the perception term in Layer 3. *(sightline audit)*
- Pose error is temporally smooth (frame-to-frame head-yaw noise ≈ 2°), so it behaves like a slow
  bias, not white noise. *(sightline audit)*

## Dynamic events (1925299)

| event_type | rows |
|---|---|
| passing_option | 2,734 |
| player_possession | 1,054 |
| on_ball_engagement | 936 |
| off_ball_run | 498 |

### How `passing_option` links to `player_possession` (Layer 1 candidates)

- `associated_player_possession_event_id` (100% filled) = the possession's `event_id`.
  `associated_player_possession_frame_start` is also filled; `..._frame_end` / `..._end_type`
  are empty on options, so take those from the possession row.
- Each option has its own live window `[frame_start, frame_end]` inside the possession, so the
  candidate set at frame *t* = options whose window contains *t*.
- Per-option fields include `xthreat`, `xpass_completion`, `passing_option_score`, `dangerous`,
  `targeted`, `received`, `passing_option_at_pass_moment`, `predicted_passing_option`,
  `n_simultaneous_passing_options`, and line-break / separation descriptors.
- **Leakage caution:** `xthreat` / `xpass_completion` are one value per option (not per frame),
  and `targeted` / `received` are outcomes. Only geometry from frames ≤ *t* goes into the
  tracking-only model; SkillCorner values are tested as a separate variant.
- To check in M2: share of executed passes whose receiver appears as a passing option
  (SkillCorner lists only the options it detected, not every teammate).

## Open questions

- [ ] Coverage of targeted receiver among listed passing options (M2).
- [ ] How `on_ball_engagement` (pressing) can serve as a defender-side sanity check for PVL.
- [ ] Player physical priors (top speed) from `opendata/aggregates/`: confirm that they are
      allowed (same competition data) and how they map to `player_id`.
