# Decisions

Short log of choices with their reason. Defaults are fixed a priori and varied in the
sensitivity analysis, never tuned on final PVL results.

## D-001 (29 Nov 2026): new repo, reuse sightline's data layer
Read & Position replaces the earlier sightline project (github.com/Arnoldek11/sightline, kept
and archived, not deleted). Reused with adaptation, same author: SkillCorner loaders, pose
streaming, pose↔tracking sync, head/torso yaw with Monte Carlo error, Savitzky–Golay kinematics,
and their unit tests. New here: direction normalisation, causal velocity, passing-option table,
field-of-view zones, reach model and everything in Layers 1–3.

## D-002 (29 Nov 2026): data outside the repo
Data lives in `$READPOS_DATA_DIR` (locally the sightline data folder, shared, no second
download). `./data` is the default for a clean clone. Parsed tables are cached as parquet in
`<data>/cache-readpos/<match_id>/`.

## D-003 (29 Nov 2026): two velocity estimates
`vx, vy` (centred Savitzky–Golay, uses t+3) are fine for describing what happened and for the
reach model's current velocity. Anything feeding the next-action model uses `cvx, cvy`
(backward difference over 0.3 s) so features at *t* never see frames > *t*. Tested.

## D-004 (29 Nov 2026): default perception and reach parameters
FOV focus ±60°, peripheral ±100°; reaction 0.2 s when seen, +0.35 s when unseen;
v_max 7 m/s, a_max 4 m/s², horizon 1.0 s. Taken from the spec and the pitch-control literature,
not fitted. Sensitivity grid: horizon {0.5, 1.0, 1.5} s, focus cone {45, 60, 90}°, unseen delay
{0.2, 0.35, 0.5} s.

## D-005 (29 Nov 2026): Layer 1 candidates = all teammates + shot; carry is not a label
*Deviation from the spec, which proposed Game Intelligence options + carry + shot.*
- **Candidates at t:** every teammate on the pitch, plus `shot` when the carrier is ≤ 35 m from
  goal. Reasons: (1) SkillCorner's option list is built over the whole possession (an option's
  window may start after t, so listing it at t leaks the future); (2) it misses the actual
  receiver in 5.7% of passes (all 20 matches). GI values (`gi_live`, `sc_xthreat`, `sc_xpass`)
  are kept as a separate model variant and as the "highest xThreat" baseline.
- **No carry label:** a `player_possession` always ends in a pass, shot, loss, clearance or foul,
  so "carry" is never the executed action. Training set = open-play possessions ending in a
  pass to a known target or a shot (16,072 passes + 526 shots before the open-play filter).
  The carrier keeping the ball is valued in Layer 2 instead.
- **Sampling:** every 2nd frame over the last 2.0 s before release (frame_end).
  Median possession is 1.2 s, so long lead times have fewer frames; counts are reported per bin.

## D-006 (30 Nov 2026): pose evaluation by stacking, not a from-scratch 2-match model
*Refines the spec's "train 1925299 → test 1996435 and vice versa".* Training a model from scratch
on one match (~5k frames) would weaken the tracking part too and confuse "pose helps" with
"less data hurts". Instead:
1. **Base:** tracking-only LightGBM trained on the 18 non-pose matches (out of sample for both).
2. **Stage 2** on pose match A with the base logit as offset (`init_score`), tested on B, and
   vice versa. Three variants with identical capacity (150 trees, 7 leaves): `recal` (is_shot
   only), `trk_refit` (tracking features), `pose` (tracking + pose features).
3. **Pose effect = `pose` − `trk_refit`.** Lead-time gain: for each lead L, how much earlier the
   pose model reaches `trk_refit`'s accuracy at L (interpolated, leads ≥ 0.2 s).
Intervals: paired bootstrap over possessions (two matches only). Results are reported on all
frames and on frames where the carrier has pose at t.
Pose features (carrier only, frames t and t − 0.5 s): off-axis angle of head / torso / hip to each
candidate, turning toward it, head–torso difference, angular speed, trunk lean toward it, min
foot (heel→toe) angle, ankle offset toward it.
