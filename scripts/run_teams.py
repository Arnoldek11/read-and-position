"""Team view of PVL: how much of the threat a team concedes is down to positioning?

    python scripts/run_teams.py      (reads reports/pvl_tracking.parquet from run_pvl.py)

Per sampled frame (one per opponent open-play possession, lead ~0.6 s):
  ETC         threat conceded at that moment (mxG);
  recoverable max over outfield defenders of PVL = threat removed by the single best move of
              one defender (no double counting across defenders, who are moved one at a time).
Per team: per-match totals, recoverable share = recoverable / ETC, where it happens (phase of
the defending team, line of the defender responsible). Validation: ETC per team-match vs shots
and goals actually conceded (Spearman).
Outputs: reports/teams.csv, teams_phase.csv, teams_line.csv, teams_validation.json.
"""

from __future__ import annotations

import json

import numpy as np
import orjson
import pandas as pd

from readpos.io import load_match, match_dir
from readpos.paths import reports_dir

LINES = {"CB": "centre-back", "LCB": "centre-back", "RCB": "centre-back",
         "LB": "full-back", "RB": "full-back", "LWB": "full-back", "RWB": "full-back",
         "LW": "forward", "RW": "forward", "CF": "forward", "LF": "forward", "RF": "forward"}


def team_names(match_ids) -> dict[int, str]:
    out = {}
    for mid in match_ids:
        d = orjson.loads((match_dir(mid) / f"{mid}_match.json").read_bytes())
        for side in ("home_team", "away_team"):
            out[d[side]["id"]] = d[side]["short_name"]
    return out


def conceded(match_ids) -> pd.DataFrame:
    """Shots and goals conceded per (match, defending team)."""
    rows = []
    for mid in match_ids:
        d = orjson.loads((match_dir(mid) / f"{mid}_match.json").read_bytes())
        h, a = d["home_team"]["id"], d["away_team"]["id"]
        pos = load_match(mid).possessions()
        shots = pos[pos.end_type == "shot"].groupby("team_id").size()
        rows += [{"match_id": mid, "team_id": h, "shots_conceded": int(shots.get(a, 0)),
                  "goals_conceded": d["away_team_score"]},
                 {"match_id": mid, "team_id": a, "shots_conceded": int(shots.get(h, 0)),
                  "goals_conceded": d["home_team_score"]}]
    return pd.DataFrame(rows)


def main() -> None:
    rep = reports_dir()
    R = pd.read_parquet(rep / "pvl_tracking.parquet")
    mids = sorted(R.match_id.unique())
    roles = pd.concat([load_match(m).meta.players[["player_id", "role"]] for m in mids])
    roles = roles.drop_duplicates("player_id").set_index("player_id").role
    R["line"] = R.defender_id.map(roles).map(LINES).fillna("midfield")

    # one row per frame: ETC and the single best defender move
    i = R.groupby(["match_id", "sample_id"]).pvl.idxmax()
    F = R.loc[i, ["match_id", "sample_id", "team_id", "phase", "etc_actual", "pvl",
                  "pvl_unseen", "line"]].rename(columns={"pvl": "recoverable",
                                                         "pvl_unseen": "recoverable_unseen"})
    for c in ("etc_actual", "recoverable", "recoverable_unseen"):
        F[c] *= 1000  # mxG

    tm = F.groupby(["team_id", "match_id"]).agg(
        frames=("sample_id", "size"), etc=("etc_actual", "sum"),
        recoverable=("recoverable", "sum"), unseen=("recoverable_unseen", "sum")).reset_index()
    tm = tm.merge(conceded(mids), on=["match_id", "team_id"], how="left")
    names = team_names(mids)

    T = tm.groupby("team_id").agg(matches=("match_id", "nunique"), etc=("etc", "mean"),
                                  recoverable=("recoverable", "mean"),
                                  unseen=("unseen", "mean"),
                                  shots_conceded=("shots_conceded", "mean"),
                                  goals_conceded=("goals_conceded", "mean"))
    T["recoverable_share"] = T.recoverable / T.etc
    T["unseen_share"] = T.unseen / T.recoverable
    # 90% bootstrap CI of the recoverable share over the team's frames
    rng = np.random.default_rng(0)
    ci = {}
    for tid, g in F.groupby("team_id"):
        e, r = g.etc_actual.to_numpy(), g.recoverable.to_numpy()
        b = [(lambda k: r[k].sum() / e[k].sum())(rng.integers(0, len(g), len(g)))
             for _ in range(500)]
        ci[tid] = np.quantile(b, [0.05, 0.95])
    T["share_lo"] = [ci[t][0] for t in T.index]
    T["share_hi"] = [ci[t][1] for t in T.index]
    T.insert(0, "team", T.index.map(names))
    T = T.sort_values("recoverable_share", ascending=False)
    T.round(4).to_csv(rep / "teams.csv")

    # where: phase and line, as share of each team's recoverable threat
    ph = F.groupby(["team_id", "phase"]).agg(etc=("etc_actual", "sum"),
                                            recoverable=("recoverable", "sum"))
    ph["recoverable_share"] = ph.recoverable / ph.etc
    ph["share_of_team_recoverable"] = ph.recoverable / ph.groupby(level=0).recoverable.transform(
        "sum")
    ph.round(4).to_csv(rep / "teams_phase.csv")
    ln = F.groupby(["team_id", "line"]).recoverable.sum()
    ln = (ln / ln.groupby(level=0).transform("sum")).unstack(fill_value=0)
    ln.insert(0, "team", ln.index.map(names))
    ln.round(3).to_csv(rep / "teams_line.csv")

    league = {
        "frames": len(F), "team_matches": len(tm),
        "etc_per_match_mxG": float(tm.etc.mean()),
        "recoverable_per_match_mxG": float(tm.recoverable.mean()),
        "recoverable_share": float(F.recoverable.sum() / F.etc_actual.sum()),
        "unseen_share_of_recoverable": float(F.recoverable_unseen.sum() / F.recoverable.sum()),
        "recoverable_share_by_phase": (F.groupby("phase").recoverable.sum()
                                       / F.groupby("phase").etc_actual.sum()).round(3).to_dict(),
        "recoverable_by_line": (F.groupby("line").recoverable.sum()
                                / F.recoverable.sum()).round(3).to_dict(),
        "spearman_etc_vs_shots_conceded": float(tm.etc.corr(tm.shots_conceded, "spearman")),
        "spearman_etc_vs_goals_conceded": float(tm.etc.corr(tm.goals_conceded, "spearman")),
        "spearman_team_recoverable_share_vs_goals_conceded_per_match": float(
            T.recoverable_share.corr(T.goals_conceded, "spearman")),
    }
    (rep / "teams_validation.json").write_text(json.dumps(league, indent=2))
    print(json.dumps(league, indent=1))
    print(T[["team", "matches", "etc", "recoverable", "recoverable_share", "share_lo",
             "share_hi", "unseen_share", "goals_conceded"]].round(3).to_string())
    print(ln.round(2).to_string())


if __name__ == "__main__":
    main()
