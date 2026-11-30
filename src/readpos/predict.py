"""Next-action model (Layer 1).

Conditional-logit style: LightGBM binary scores on (frame, candidate) rows, turned into one
distribution per frame by a softmax over the candidates' log-odds. Validation is
leave-one-match-out (LOMO) only. Metrics by time before release: log-loss, top-1, Brier,
plus a reliability table. Baselines: uniform, nearest teammate, and SkillCorner's
highest-xThreat live option.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from readpos.features import FEATURES, build_feature_table
from readpos.io import available_matches, load_match
from readpos.paths import cache_dir


@dataclass
class ModelConfig:
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    params: dict = field(default_factory=lambda: dict(
        n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
        random_state=20261129))


def feature_table(match_ids, use_cache: bool = True) -> pd.DataFrame:
    """Feature tables for several matches (cached per match)."""
    parts = []
    for mid in match_ids:
        cp = cache_dir(mid) / "features.parquet"
        if use_cache and cp.exists():
            parts.append(pd.read_parquet(cp))
            continue
        f = build_feature_table(load_match(mid, pose=False))
        if use_cache:
            cp.parent.mkdir(parents=True, exist_ok=True)
            f.to_parquet(cp)
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def frame_key(df: pd.DataFrame) -> np.ndarray:
    """Unique id of a sampled frame across matches."""
    return (df.match_id.astype(np.int64) * 10_000_000 + df.sample_id).to_numpy()


def group_softmax(score: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Softmax of `score` within each group (the candidates of one frame)."""
    z = np.exp(score - pd.Series(score).groupby(group).transform("max").to_numpy())
    return z / pd.Series(z).groupby(group).transform("sum").to_numpy()


def fit(train: pd.DataFrame, cfg: ModelConfig | None = None) -> lgb.LGBMClassifier:
    cfg = cfg or ModelConfig()
    m = lgb.LGBMClassifier(**cfg.params)
    m.fit(train[cfg.features], train.label)
    return m


def predict(model: lgb.LGBMClassifier, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return group_softmax(model.predict(df[features], raw_score=True), frame_key(df))


def predict_actions(match, model: lgb.LGBMClassifier | None = None,
                    cfg: ModelConfig | None = None) -> pd.DataFrame:
    """P(candidate | frame) for every sampled frame of `match`.

    Without a model, one is trained on every *other* available match (never on this one).
    """
    cfg = cfg or ModelConfig()
    rows = build_feature_table(match)
    rows.insert(0, "match_id", rows.pop("match_id"))
    if model is None:
        others = [m for m in available_matches() if m != match.match_id]
        model = fit(feature_table(others), cfg)
    rows["p"] = predict(model, rows, cfg.features)
    return rows


def lomo(table: pd.DataFrame, cfg: ModelConfig | None = None, name: str = "model",
         matches=None) -> pd.Series:
    """Leave-one-match-out probabilities for every row of `table` (NaN outside `matches`)."""
    cfg = cfg or ModelConfig()
    out = pd.Series(np.nan, index=table.index, name=f"p_{name}")
    for mid in (matches if matches is not None else sorted(table.match_id.unique())):
        te = (table.match_id == mid).to_numpy()
        model = fit(table[~te], cfg)
        out[te] = predict(model, table[te], cfg.features)
    return out


def _smooth_onehot(pick: np.ndarray, key: np.ndarray, eps: float = 0.05) -> np.ndarray:
    """Turn a top-1 rule into probabilities (mass 1 - eps on the pick) so log-loss is finite."""
    s = pd.Series(pick)
    n = s.groupby(key).transform("size").to_numpy()
    k = s.groupby(key).transform("sum").to_numpy()
    on = np.where(k > 0, (1 - eps) / np.maximum(k, 1), 1.0 / n)
    off = np.where(k > 0, eps / np.maximum(n - k, 1), 1.0 / n)
    return np.where(pick > 0, on, off)


def baselines(table: pd.DataFrame) -> pd.DataFrame:
    """Probability columns for simple rule baselines."""
    k = frame_key(table)
    out = pd.DataFrame(index=table.index)
    out["p_uniform"] = 1.0 / table.n_candidates.to_numpy()
    out["p_nearest"] = _smooth_onehot((table.dist_rank == 1).to_numpy(float), k)
    if "sc_xthreat" in table:
        xt = np.where(table.gi_live == 1, table.sc_xthreat.fillna(-1), -1.0)
        best = pd.Series(xt).groupby(k).transform("max").to_numpy()
        out["p_sc_xthreat"] = _smooth_onehot(((xt == best) & (xt >= 0)).astype(float), k)
    return out


def frame_metrics(pred: pd.DataFrame, col: str, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Per-frame log-loss, top-1 hit (ties count fractionally) and multiclass Brier."""
    k = frame_key(pred)
    p, y = pred[col].to_numpy(), pred.label.to_numpy()
    df = pd.DataFrame({"key": k, "p": p, "y": y, "sq": (p - y) ** 2})
    g = df.groupby("key", sort=False)
    is_max = (p == g.p.transform("max").to_numpy()).astype(float)
    df["hit"] = is_max * y
    df["n_max"] = is_max
    agg = df.assign(py=p * y).groupby("key", sort=False).agg(
        py=("py", "sum"), hit=("hit", "sum"), n_max=("n_max", "sum"), brier=("sq", "sum"))
    first = pred.assign(key=k).groupby("key", sort=False)[
        ["match_id", "lead_s", *extra]].first()
    return pd.DataFrame({
        **{c: first[c].to_numpy() for c in extra},
        "match_id": first.match_id.to_numpy(),
        "lead_s": first.lead_s.round(1).to_numpy(),
        "logloss": -np.log(np.clip(agg.py.to_numpy(), 1e-12, 1)),
        "top1": (agg.hit / agg.n_max).to_numpy(),
        "brier": agg.brier.to_numpy(),
    })


def metrics_by_lead(pred: pd.DataFrame, cols: list[str], n_boot: int = 300, seed: int = 0,
                    cluster: str = "match_id") -> pd.DataFrame:
    """Mean metrics per lead-time bin, with cluster-bootstrap 90% intervals.

    `cluster` is the resampling unit: matches for the 20-match evaluation, possessions when
    only two matches exist (pose). The same resample is used for every model (paired).
    """
    rows = []
    extra = () if cluster == "match_id" else (cluster,)
    for col in cols:
        rng = np.random.default_rng(seed)  # paired across models
        fm = frame_metrics(pred, col, extra)
        for lead, g in fm.groupby("lead_s"):
            pm = g.groupby(cluster)[["logloss", "top1", "brier"]].agg(["sum", "count"])
            idx = rng.integers(0, len(pm), (n_boot, len(pm)))
            r = {"model": col.removeprefix("p_"), "lead_s": lead, "n": len(g)}
            for met in ("logloss", "top1", "brier"):
                s, c = pm[(met, "sum")].to_numpy(), pm[(met, "count")].to_numpy()
                r[met] = s.sum() / c.sum()
                bs = s[idx].sum(axis=1) / c[idx].sum(axis=1)
                r[f"{met}_lo"], r[f"{met}_hi"] = np.quantile(bs, [0.05, 0.95])
            rows.append(r)
    return pd.DataFrame(rows)


def reliability(pred: pd.DataFrame, col: str, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table over all candidate probabilities (quantile bins)."""
    p, y = pred[col].to_numpy(), pred.label.to_numpy()
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": b, "p": p, "y": y})
    return df.groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))


def lead_time_gain(ref: pd.Series, new: pd.Series, min_lead: float = 0.2) -> pd.Series:
    """How much earlier (s) `new` reaches the accuracy `ref` has at each lead time.

    `ref` / `new`: top-1 indexed by lead_s (larger = earlier). For each lead L, find L' with
    new(L') = ref(L) by linear interpolation on `new`; gain = L' - L (> 0: `new` is earlier).
    Leads below `min_lead` are skipped (release-frame dip). NaN outside `new`'s range.
    """
    ref = ref[ref.index >= min_lead].sort_index()
    new = new[new.index >= min_lead].sort_index()
    x, y = new.index.to_numpy(float), new.to_numpy(float)
    order = np.argsort(y)  # interpolate lead as a function of accuracy
    ys, xs = y[order], x[order]
    out = {}
    for L, acc in ref.items():
        out[L] = (np.interp(acc, ys, xs) - L) if ys[0] <= acc <= ys[-1] else np.nan
    return pd.Series(out, name="gain_s")
