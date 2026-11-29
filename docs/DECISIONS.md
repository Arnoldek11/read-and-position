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
