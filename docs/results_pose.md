# Layer 1 with body pose: lead-time gain

`python scripts/run_pose.py` (46 s) · design in DECISIONS D-006 · two pose matches, each tested
with a stage-2 model trained on the other · 10,727 sampled frames, 1,700 possessions ·
carrier has usable pose at t in 91% of frames.

## Overall (all frames)

| Model | Top-1 | Log-loss | Brier |
|---|---|---|---|
| base (tracking, 18 other matches) | 0.443 | 1.563 | 0.699 |
| recal (stage 2: is_shot only) | 0.443 | 1.563 | 0.700 |
| trk_refit (stage 2: tracking features) | 0.433 | 1.581 | 0.706 |
| **pose (stage 2: tracking + pose)** | **0.500** | **1.422** | **0.646** |

Same direction in both folds: 1925299 0.438 → 0.507, 1996435 0.427 → 0.494 (top-1, trk_refit →
pose). Refitting tracking features on one match slightly *hurts* (overfitting), so the pose gain
is not extra capacity.

## Pose effect by time before release (pose − trk_refit, paired bootstrap over possessions)

| lead (s) | Δ top-1 | 90% CI | Δ log-loss | 90% CI | lead gain (s) |
|---|---|---|---|---|---|
| 0.0 | +0.114 | [0.098, 0.128] | −0.254 | [−0.270, −0.238] | (skipped) |
| 0.2 | +0.139 | [0.123, 0.157] | −0.301 | [−0.320, −0.284] | 0.60 |
| 0.4 | +0.111 | [0.093, 0.129] | −0.263 | [−0.280, −0.245] | 0.46 |
| 0.6 | +0.093 | [0.074, 0.111] | −0.214 | [−0.234, −0.194] | 0.33 |
| 0.8 | +0.045 | [0.026, 0.062] | −0.150 | [−0.174, −0.128] | 0.24 |
| 1.0 | +0.042 | [0.020, 0.062] | −0.103 | [−0.129, −0.076] | 0.18 |
| 1.2 | +0.028 | [0.006, 0.048] | −0.066 | [−0.095, −0.039] | 0.13 |
| 1.4 | +0.007 | [−0.014, 0.028] | −0.031 | [−0.063, 0.001] | 0.15 |
| 1.6 | −0.002 | [−0.024, 0.022] | −0.003 | [−0.041, 0.037] | −0.03 |
| 1.8 | −0.026 | [−0.050, −0.002] | +0.051 | [0.010, 0.093] | −0.16 |
| 2.0 | −0.004 | [−0.028, 0.021] | +0.055 | [0.007, 0.100] | −0.21 |

**Reading:** pose clearly helps up to ~1.2 s before release and reaches the tracking model's
accuracy **0.2–0.6 s earlier** in that range (mean over 0.2–1.4 s ≈ 0.30 s). Beyond ~1.5 s the
carrier's body says little about the eventual pass, and the stage-2 model slightly over-trusts
it (log-loss worse at 1.8–2.0 s). Lead time cannot be a feature (it is time remaining), so this
is reported, not fixed. Frames with lead ≥ 1.4 s are also fewer (long possessions only).

Caveat: at 0.0–0.2 s the carrier is already in the passing motion; the gain that matters for a
defender's reaction is at ≥ 0.4 s, where it is still +4 to +11 points.

## What carries the signal (stage-2 gain share, model on both matches)

head_off 0.353 · torso_off 0.098 · lean_toward 0.073 · ankle_toward 0.050 · torso_turn 0.043 ·
hip_off 0.037 · then tracking features. **Head direction dominates.**
