"""Domain-independent early-warning KRI: does the morning tell you the rest of the day will be bad?

Input: one row per event with `time` (local) and `value`; `known` is when the value became observable.
  indicator(day) = mean (or count) of values known before the cut-off hour, as a z-score against the
                   previous `window` days
  outcome(day)   = the same statistic over events from the cut-off hour on, above the training-period
                   quantile `bad_q`
The alert threshold is chosen on training days only, under an alert budget, then frozen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_table(events: pd.DataFrame, cutoff_h: int = 12, agg: str = "mean", window: int = 28) -> pd.DataFrame:
    day = events["time"].dt.normalize()
    cut = day + pd.Timedelta(hours=cutoff_h)
    early = events[(events["time"] < cut) & (events["known"] < cut)]
    late = events[events["time"] >= cut]
    t = pd.DataFrame({"early": early.groupby(day[early.index])["value"].agg(agg),
                      "late": late.groupby(day[late.index])["value"].agg(agg)}).dropna().sort_index()
    past = t["early"].shift(1).rolling(window, min_periods=7)
    t["z"] = (t["early"] - past.mean()) / past.std().replace(0, np.nan)
    return t.dropna()


def _score(alert: np.ndarray, bad: np.ndarray) -> dict:
    tp = int((alert & bad).sum())
    return {"alert_rate": float(alert.mean()), "precision": tp / alert.sum() if alert.sum() else float("nan"),
            "recall": tp / bad.sum() if bad.sum() else float("nan"), "base_rate": float(bad.mean()),
            "alerts": int(alert.sum()), "bad_days": int(bad.sum()), "days": int(len(bad))}


def fit(train: pd.DataFrame, bad_q: float = 0.8, budget: float = 0.15) -> dict:
    bad_level = float(train["late"].quantile(bad_q))
    return {"bad_level": bad_level, "z": float(train["z"].quantile(1 - budget)), "budget": budget, "bad_q": bad_q}


def evaluate(test: pd.DataFrame, rule: dict, n_boot: int = 1000, block: int = 7, seed: int = 42) -> dict:
    """Test-period precision/recall with a moving-block bootstrap, against a 'yesterday was bad' baseline."""
    bad = (test["late"] > rule["bad_level"]).to_numpy()
    alert = (test["z"] > rule["z"]).to_numpy()
    base = np.concatenate([[False], bad[:-1]])
    res = _score(alert, bad)
    res["baseline_yesterday"] = _score(base, bad)
    rng = np.random.default_rng(seed)
    n, b = len(bad), min(block, len(bad))
    lifts, prec, rec = [], [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n - b + 1, int(np.ceil(n / b)))
        i = (starts[:, None] + np.arange(b)).ravel()[:n]
        s = _score(alert[i], bad[i])
        prec.append(s["precision"]); rec.append(s["recall"]); lifts.append(s["precision"] - s["base_rate"])
    for key, vals in (("precision_ci", prec), ("recall_ci", rec), ("precision_minus_base_ci", lifts)):
        res[key] = [float(x) for x in np.nanpercentile(vals, [2.5, 97.5])]
    return res
