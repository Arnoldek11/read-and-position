# Team view: how much conceded threat is down to positioning?

`python scripts/run_teams.py` (reads `reports/pvl_tracking.parquet`; 20 matches, 13 teams,
40 team-matches, 15,035 frames = one per opponent open-play possession at lead ≈ 0.6 s).

**Recoverable threat** at a frame = the largest PVL over the outfield defenders, i.e. the threat
removed by the single best move of one defender. Taking the maximum (not the sum) avoids double
counting, since defenders are moved one at a time. **Recoverable share** = Σ recoverable / Σ ETC
over a team's frames. ETC is summed over overlapping decision moments, so totals per match are
not match xG; only the share is interpreted.

## Does ETC track reality?

Per team-match, ETC summed over frames vs what was actually conceded (Spearman, n = 40):
**shots conceded 0.77**, goals conceded 0.49. Layer 2 ranks defensive exposure sensibly.

## League

One better-placed defender would have removed **9.6%** of the threat present at decision
moments; 10% of that recoverable part is unseen (velocity orientation, see results_pvl.md).

| Defending phase | Recoverable share |
|---|---|
| defending direct (long balls) | 15.5% |
| transition | 11.2% |
| low block | 10.2% |
| set play | 8.9% |
| quick break | 8.8% |
| chaotic | 8.2% |
| medium block | 8.1% |
| high block | 6.5% |

Who holds it (share of recoverable threat by the line of the responsible defender):
centre-backs 51%, full-backs 19%, midfield 19%, forwards 11%.

## Teams

| Team | Matches | Recoverable share | 90% CI | of which unseen | Goals conceded / match |
|---|---|---|---|---|---|
| Newcastle | 1 | 11.6% | [9.7, 13.7] | 5% | 2.00 |
| Melbourne V FC | 4 | 10.6% | [9.6, 11.4] | 7% | 1.75 |
| Brisbane FC | 3 | 10.2% | [9.2, 11.3] | 9% | 1.67 |
| Adelaide United | 3 | 10.0% | [9.1, 10.9] | 9% | 3.00 |
| Western United | 4 | 9.9% | [9.0, 10.9] | 11% | 1.75 |
| Macarthur FC | 2 | 9.9% | [8.9, 11.0] | 8% | 2.00 |
| Perth Glory | 2 | 9.9% | [9.0, 10.8] | 8% | 1.50 |
| Sydney FC | 2 | 9.6% | [8.4, 10.9] | 9% | 1.00 |
| Auckland FC | 7 | 9.5% | [8.7, 10.1] | 12% | 1.14 |
| Western Sydney | 2 | 9.4% | [8.2, 10.6] | 8% | 1.00 |
| CC Mariners | 4 | 9.0% | [8.3, 9.7] | 12% | 1.75 |
| Wellington P FC | 3 | 8.6% | [8.0, 9.4] | 16% | 3.00 |
| Melbourne City | 3 | 8.4% | [7.1, 10.1] | 15% | 0.33 |

Intervals: bootstrap over the team's frames (they ignore between-match variation, so they are
optimistic for teams with few matches). Differences between teams are small and mostly within
the intervals; only the extremes separate (e.g. Melbourne V FC vs Wellington P FC / CC Mariners).
Team share vs goals conceded per match: Spearman 0.40 over 13 teams (not significant). Melbourne
City concede by far the least threat in absolute terms (they keep the ball); the share is relative
to what each team faces.

**Where it sits differs by team** (`reports/teams_line.csv`): centre-backs hold 59–60% at
Melbourne V FC and CC Mariners, but full-backs carry 35% at Wellington P FC and forwards 25% at
Perth Glory.
Low block is 62–73% of each team's recoverable threat simply because it is where most
dangerous frames occur (`reports/teams_phase.csv`).

## Limitations

Same as results_pvl.md, plus: 1–7 matches per team, opponents differ, and one-defender moves
understate what a coordinated team shift could recover.
