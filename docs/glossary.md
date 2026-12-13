# Glossary

## mxG (milli-expected-goals)

All threat numbers in this project are in **mxG: thousandths of an expected goal.**

| mxG | xG | Chance of a goal |
|---|---|---|
| 1 | 0.001 | 0.1% |
| 10 | 0.01 | 1% |
| 100 | 0.1 | 10% |

Values for a single moment are small in xG (0.0122), so they are shown ×1000 (12.2 mxG) to be
easier to read and compare.

**Reading Figure 1:**
- *"Threat conceded 32.0 mxG"* means that, given where everyone stands and what the attack is
  likely to do next, the defending team concedes about a 3.2% chance of a goal from this moment.
- *"A 1.6 m move cuts 12.2 mxG"* means that with the highlighted defender at the ghost
  position, 1.6 m away, the chance drops by 1.22 percentage points, to about 2.0%.
- *The 3D row* shows the same scene 1 s before, the moment the model checks what the defender
  could see, from a camera behind them looking towards the ball. It is rebuilt from tracking
  (positions) and pose (head direction): the lit area on the grass is their field of view, the
  dark area their blind spot. A's ball is in the blind spot (**unseen**). B saw the ball, but
  Klimala (#9), the 55% pass target 4.8 m away, was in the blind spot: B was watching the ball
  and lost the runner. Because the ball was in view, the model treats the better position as
  reachable in time, so the loss counts as **misplaced**, a starting-position problem.

## Other terms

- **% on a pass line (Figure 1):** the probability that this pass is the next action of the
  ball carrier, from the next-action model. On the pose matches, the model also uses the
  carrier's body orientation. The percentages of all options (passes and shot) add up to 100%.
- **ETC (expected threat conceded):** Σ over the possible next actions of
  P(action) × P(success | where the defenders stand) × value(action), in mxG. It is the
  threat at one moment.
- **Ghost:** the best position the defender could have reached in 1 s from where they were,
  given their speed, direction and reaction time.
- **PVL (Positioning Value Lost):** the ETC with the defender where they really are, minus
  the ETC with the defender at the ghost position. It is in mxG, and 0 means already at the
  best reachable spot.
- **PVL_unseen / PVL_misplaced:** the part of PVL that was out of reach because the ball was
  outside the defender's field of view (±100° from head direction), versus the part that was
  reachable even so. The split is decided by the ball, not by other players: a defender who
  watches the ball and loses a runner (Figure 1 B) is misplaced.
- **Recoverable share (teams):** Σ over frames of the best single-defender PVL / Σ ETC. It is
  the share of the threat conceded that one better-placed defender would have removed.
