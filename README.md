# Read & Position

**Predict what the attack is about to do, then measure how well each defender is positioned for
it, accounting for what that defender can actually see.**

Submission for the SkillCorner × PySport Analytics Cup 2.0 (Football, theme: Defensive
Positioning). Uses only the SkillCorner open data (A-League 2024/25): tracking, dynamic events,
phases of play and body pose.

> 🚧 Work in progress. See [docs/ROADMAP.md](docs/ROADMAP.md) for status.

## Idea

Output metric per defender and per moment: **Positioning Value Lost (PVL)**, the drop in
expected threat conceded if the defender had stood at the best position they could reach. PVL
is split into:

- **Misplaced**: a better reachable position existed.
- **Unseen**: the threat was outside the defender's field of view (body pose), so the reaction
  cost made the better position unreachable.

Pipeline: **Predict** the next action (pass to option *i*, carry, shot) → **Evaluate** expected
threat conceded → **Counterfactual**: the ghost defender at the best reachable position.

## Quick start

```bash
uv sync                                   # or: pip install -e .
python scripts/download_data.py           # needs git + git-lfs; ~3.5 GB
python reproduce.py --mode quick          # one match, < 10 min
```

Set `READPOS_DATA_DIR` to keep the data outside the repo (recommended).

## Licence

MIT, see [LICENSE.md](LICENSE.md).
