"""External and out-of-time validation. Writes outputs/validation/validation.json and VALIDATION.md.

    pip install -r requirements-validation.txt
    python run_validation.py            # all stages, about 10 minutes on one core
    python run_validation.py 2013       # or one stage at a time: 2013, 2023, cross, incidents
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from src import analysis, data_management as dm, external, kpis, kri, lags, real_data
from src.config import Paths, load_config

SEED, N_BOOT = 42, 300
OUT = Paths().outputs / "validation"


def clean_year(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    path = external.CACHE / "tmp_raw.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path, index=False)                       # same round trip as the pipeline
    clean, _ = dm.clean_flights(dm.load_raw(path), cfg["kpi"]["otp_threshold_min"], hub=cfg["data"]["hub"],
                                peak_hours=cfg["data"]["peak_hours"], quality=cfg["quality"],
                                rotations=False, time_check=cfg["time_check"])
    path.unlink()
    op = kpis.operated(clean).sort_values(["flight_date", "scheduled_dep"]).reset_index(drop=True)
    return op


def _boot_auc(y, p, p_ref, days):
    """AUC and AUC minus reference AUC, resampling whole days."""
    by_day = [np.flatnonzero(days == d) for d in np.unique(days)]
    rng = np.random.default_rng(SEED)
    a, d = [], []
    for _ in range(N_BOOT):
        i = np.concatenate([by_day[k] for k in rng.integers(0, len(by_day), len(by_day))])
        a.append(roc_auc_score(y[i], p[i]))
        d.append(a[-1] - roc_auc_score(y[i], p_ref[i]))
    pct = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]   # noqa: E731
    return pct(a), pct(d)


def ablation(op: pd.DataFrame) -> dict:
    """Time split (last 25% of days): shipped features vs. shipped + recent-state features by horizon."""
    days = np.array(sorted(op["flight_date"].unique()))
    cut = days[int(len(days) * 0.75)]
    tr = (op["flight_date"] < cut).to_numpy()
    te = ~tr
    y = (~op["is_ontime"].astype(bool)).astype(int).to_numpy()
    top = list(op.loc[tr, "carrier"].value_counts().head(12).index)
    X0 = analysis._features(op, True, top)
    d_te = op.loc[te, "flight_date"].astype(str).to_numpy()
    res, p_ref = {}, None
    for name, h in (("shipped", None), ("lags_h0", 0), ("lags_h2", 2), ("lags_h4", 4)):
        X = X0 if h is None else pd.concat([X0, lags.lag_features(op, h)], axis=1)
        sc, m = analysis._fit(X[tr], y[tr])
        p = m.predict_proba(sc.transform(X[te]))[:, 1]
        p_ref = p if p_ref is None else p_ref
        ci, dci = _boot_auc(y[te], p, p_ref, d_te)
        brier0 = brier_score_loss(y[te], np.full(te.sum(), y[tr].mean()))
        gbm = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=300, random_state=SEED,
                                             validation_fraction=0.15, early_stopping=True)
        gbm.fit(X[tr].to_numpy(float), y[tr])
        res[name] = {"auc": float(roc_auc_score(y[te], p)), "auc_ci": ci, "auc_gain_ci": dci,
                     "brier_skill": float(1 - brier_score_loss(y[te], p) / brier0),
                     "gbm_auc": float(roc_auc_score(y[te], gbm.predict_proba(X[te].to_numpy(float))[:, 1]))}
    return res


def transfer(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Fit on 2013 only, score 2023. No carrier, month or aircraft dummies: those do not carry across."""
    def x(op, h):
        X = analysis._features(op, True, None)
        X = X[[c for c in X.columns if not c.startswith(("month_", "cat_"))]]
        return X if h is None else pd.concat([X, lags.lag_features(op, h)], axis=1)
    res = {}
    for name, h in (("shipped", None), ("lags_h0", 0), ("lags_h2", 2)):
        Xa, Xb = x(a, h), x(b, h)
        ya = (~a["is_ontime"].astype(bool)).astype(int).to_numpy()
        yb = (~b["is_ontime"].astype(bool)).astype(int).to_numpy()
        sc, m = analysis._fit(Xa, ya)
        p = m.predict_proba(sc.transform(Xb[Xa.columns]))[:, 1]
        res[name] = {"auc": float(roc_auc_score(yb, p)), "mean_predicted": float(p.mean()), "observed": float(yb.mean())}
    return res


def flight_events(op: pd.DataFrame) -> pd.DataFrame:
    local = op["flight_date"].astype("datetime64[ns]") + pd.to_timedelta(op["hour"], unit="h")
    late = op["dep_delay_min"] > 15
    lag = pd.to_datetime(op["actual_dep"]) - pd.to_datetime(op["scheduled_dep"])
    return pd.DataFrame({"time": local, "value": late.astype(float),
                         "known": local + lag.clip(lower=pd.Timedelta(0))})


def kri_flights(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    ta, tb = kri.daily_table(flight_events(a)), kri.daily_table(flight_events(b))
    rule = kri.fit(ta)
    return {"rule_from_2013": rule, "test_2023": kri.evaluate(tb, rule)}


def kri_incidents() -> dict:
    """Second domain, same code: does morning incident volume warn of a heavy rest of day?"""
    d = external.load_incidents()
    ev = pd.DataFrame({"time": d["opened"], "known": d["opened"], "value": 1.0})
    t = kri.daily_table(ev, agg="sum")
    weekdays = t[(t.index.dayofweek < 5)]
    per_day = d.groupby(d["opened"].dt.normalize()).size()
    dense = per_day[per_day >= 50]
    t = weekdays[(weekdays.index >= dense.index.min()) & (weekdays.index <= dense.index.max())]
    cut = len(t) // 2
    rule = kri.fit(t.iloc[:cut])
    return {"period": [str(t.index.min().date()), str(t.index.max().date())], "train_days": cut,
            "rule": rule, "test": kri.evaluate(t.iloc[cut:], rule)}


def report(r: dict) -> str:
    f = lambda v: "n/a" if v != v else f"{v:.0%}"               # noqa: E731
    ci = lambda c, fmt="{:.3f}": " to ".join(fmt.format(x) for x in c)   # noqa: E731
    lines = ["# External and out-of-time validation", "", "Generated by `python run_validation.py`.", "",
             "## Delay-risk model: last quarter of each year held out", "",
             "| Year | Features | AUC (95%, days resampled) | Gain over shipped | Brier skill | Boosted AUC |",
             "|---|---|---|---|---|---|"]
    for year in ("2013", "2023"):
        for n, v in r["ablation"][year].items():
            gain = "-" if n == "shipped" else ci(v["auc_gain_ci"], "{:+.3f}")
            lines.append(f"| {year} | {n} | {v['auc']:.3f} ({ci(v['auc_ci'])}) | {gain} | {v['brier_skill']:+.1%} | {v['gbm_auc']:.3f} |")
    lines += ["", "`lags_hN` uses only departures that had left N hours before scheduled departure.", "",
              "## Fitted on 2013, scored on 2023", "", "| Features | AUC | Mean predicted | Observed |", "|---|---|---|---|"]
    for n, v in r["transfer"].items():
        lines.append(f"| {n} | {v['auc']:.3f} | {v['mean_predicted']:.1%} | {v['observed']:.1%} |")
    lines += ["", "## Noon early-warning KRI (threshold frozen on training days, 15% alert budget)", "",
              "| Test set | Days | Alert rate | Precision (95%) | Recall (95%) | Base rate | 'Yesterday was bad' precision / recall |",
              "|---|---|---|---|---|---|---|"]
    for label, t in (("Flights 2023, rule from 2013", r["kri_flights"]["test_2023"]),
                     ("IT incidents, later half", r["kri_incidents"]["test"])):
        y = t["baseline_yesterday"]
        lines.append(f"| {label} | {t['days']} | {f(t['alert_rate'])} | {f(t['precision'])} ({ci(t['precision_ci'], '{:.0%}')}) | "
                     f"{f(t['recall'])} ({ci(t['recall_ci'], '{:.0%}')}) | {f(t['base_rate'])} | {f(y['precision'])} / {f(y['recall'])} |")
    return "\n".join(lines) + "\n"


def main(stages: list[str] | None = None) -> dict:
    """Stages: 2013, 2023, cross (transfer + flight KRI), incidents. Each merges into validation.json."""
    stages = stages or ["2013", "2023", "cross", "incidents"]
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "validation.json"
    r = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    builders = {"2013": real_data.build_raw, "2023": external.build_raw_2023}
    frames = {}

    def year(y):
        if y not in frames:
            frames[y] = clean_year(builders[y](), cfg)
        return frames[y]

    def save():
        path.write_text(json.dumps(r, indent=2), encoding="utf-8")

    for s in stages:
        if s in builders:
            r.setdefault("flights", {})[s] = len(year(s))
            r.setdefault("ablation", {})[s] = ablation(year(s))
        elif s == "cross":
            r["transfer"], r["kri_flights"] = transfer(year("2013"), year("2023")), kri_flights(year("2013"), year("2023"))
        elif s == "incidents":
            r["kri_incidents"] = kri_incidents()
        else:
            raise ValueError(f"unknown stage {s!r}")
        save()
    if {"ablation", "transfer", "kri_incidents"} <= r.keys() and {"2013", "2023"} <= r["ablation"].keys():
        (OUT / "VALIDATION.md").write_text(report(r), encoding="utf-8")
        print((OUT / "VALIDATION.md").read_text(encoding="utf-8"))
    return r


if __name__ == "__main__":
    main(sys.argv[1:])
