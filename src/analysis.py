"""Structured delay analysis: statistics, a delay-risk model and figures.

Statistical stance: flights are NOT independent (same aircraft, same day, same weather), and the
daily series is autocorrelated. Classical p-values ignore this and are optimistic, so every
headline effect is also given with a day-level (cluster) bootstrap interval.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import hotspots, kpis, opportunity
from .costs import load_rates, with_uncosted
from .data_management import WEEKDAYS

NAN = float("nan")


# --------------------------------------------------------------------------------------
# Peak vs off-peak
# --------------------------------------------------------------------------------------
def peak_vs_offpeak_test(df: pd.DataFrame, n_boot: int = 300, seed: int = 42) -> dict:
    """Is OTP different in peak hours?

    Returns the classical chi-square test (flights treated as independent, so optimistic), the
    crude difference with a day-cluster bootstrap interval, and a difference standardised over
    airport x aircraft-category strata (peak flights are not spread evenly over airports/categories).
    """
    op = kpis.operated(df)
    late = ~op["is_ontime"].astype(bool)
    n_peak, n_off = int(op["is_peak"].sum()), int((~op["is_peak"]).sum())
    res = {
        "otp_peak": NAN, "otp_offpeak": NAN, "chi2": NAN, "p_value": NAN, "n_peak": n_peak, "n_offpeak": n_off,
        "diff_pts": NAN, "diff_ci_lo": NAN, "diff_ci_hi": NAN,
        "adjusted_diff_pts": NAN, "adjusted_ci_lo": NAN, "adjusted_ci_hi": NAN,
        "significant_after_adjustment": False,
    }
    if n_peak == 0 or n_off == 0:
        return res
    table = pd.crosstab(op["is_peak"], late).reindex(index=[False, True], columns=[False, True], fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(table.values)
    res.update(otp_peak=float(1 - late[op["is_peak"]].mean()), otp_offpeak=float(1 - late[~op["is_peak"]].mean()),
               chi2=float(chi2), p_value=float(p))

    agg = (
        op.assign(late=late.astype(int))
        .groupby(["flight_date", "airport", "aircraft_category", "is_peak"])
        .agg(n=("late", "size"), late=("late", "sum"))
        .reset_index()
    )
    day = agg["flight_date"].astype("category").cat.codes.to_numpy()
    n_days = int(day.max()) + 1
    strat = agg.groupby(["airport", "aircraft_category"]).ngroup().to_numpy()
    n_s = int(strat.max()) + 1
    peak = agg["is_peak"].to_numpy().astype(int)
    cell = strat * 2 + peak
    n_arr, late_arr = agg["n"].to_numpy(float), agg["late"].to_numpy(float)

    def effects(w_day: np.ndarray) -> tuple[float, float]:
        w = w_day[day]
        N = np.bincount(cell, weights=n_arr * w, minlength=2 * n_s).reshape(n_s, 2)
        L = np.bincount(cell, weights=late_arr * w, minlength=2 * n_s).reshape(n_s, 2)
        if N[:, 1].sum() == 0 or N[:, 0].sum() == 0:
            return NAN, NAN
        crude = (1 - L[:, 1].sum() / N[:, 1].sum()) - (1 - L[:, 0].sum() / N[:, 0].sum())
        ok = (N[:, 0] > 0) & (N[:, 1] > 0)
        if not ok.any():
            return crude, NAN
        diff_s = (1 - L[ok, 1] / N[ok, 1]) - (1 - L[ok, 0] / N[ok, 0])
        wts = N[ok].sum(axis=1)
        return crude, float((diff_s * wts).sum() / wts.sum())

    crude, adj = effects(np.ones(n_days))
    rng = np.random.default_rng(seed)
    boots = np.array([effects(np.bincount(rng.integers(0, n_days, n_days), minlength=n_days).astype(float)) for _ in range(n_boot)])
    ci_c = np.nanpercentile(boots[:, 0], [2.5, 97.5]) * 100
    ci_a = np.nanpercentile(boots[:, 1], [2.5, 97.5]) * 100 if not np.isnan(boots[:, 1]).all() else (NAN, NAN)
    res.update(
        diff_pts=float(crude * 100), diff_ci_lo=float(ci_c[0]), diff_ci_hi=float(ci_c[1]),
        adjusted_diff_pts=float(adj * 100), adjusted_ci_lo=float(ci_a[0]), adjusted_ci_hi=float(ci_a[1]),
        significant_after_adjustment=bool(ci_a[0] > 0 or ci_a[1] < 0),
    )
    return res


# --------------------------------------------------------------------------------------
# Trend
# --------------------------------------------------------------------------------------
def otp_trend(daily: pd.DataFrame, n_boot: int = 300, block: int = 7, seed: int = 42) -> dict:
    """Linear OTP trend (points per 30 days) with a residual moving-block bootstrap interval.

    The naive OLS p-value ignores autocorrelation; the interval is the figure to trust.
    """
    d = daily.reset_index(drop=True)
    d = d[d["otp"].notna() & (d["flights"] >= 1)]
    out = {"slope_pts_per_30d": NAN, "p_value": NAN, "r2": NAN, "slope_ci_lo": NAN, "slope_ci_hi": NAN,
           "lag1_autocorr": NAN, "significant": False, "n_days": int(len(d))}
    if len(d) < 14:
        return out
    x = d.index.to_numpy(float)                # calendar position, so gaps are respected
    y = d["otp"].to_numpy(float)
    fit = stats.linregress(x, y)
    resid = y - (fit.intercept + fit.slope * x)
    out.update(slope_pts_per_30d=float(fit.slope * 30 * 100), p_value=float(fit.pvalue), r2=float(fit.rvalue**2))
    if len(resid) > 2 and resid.std() > 0:
        out["lag1_autocorr"] = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    rng = np.random.default_rng(seed)
    n, L = len(y), max(1, min(block, len(y) // 2))
    slopes = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, int(np.ceil(n / L)))
        idx = np.concatenate([(np.arange(s, s + L)) % n for s in starts])[:n]
        slopes.append(stats.linregress(x, fit.intercept + fit.slope * x + resid[idx]).slope)
    lo, hi = np.percentile(slopes, [2.5, 97.5]) * 30 * 100
    out.update(slope_ci_lo=float(lo), slope_ci_hi=float(hi), significant=bool(lo > 0 or hi < 0))
    return out


# --------------------------------------------------------------------------------------
# Delay-risk model
# --------------------------------------------------------------------------------------
WEATHER_FEATURES = ["visibility_mi", "precip_in", "wind_speed_kt", "wind_gust_kt", "temp_f"]


def _features(op: pd.DataFrame, include_weather: bool = True, top_carriers: list[str] | None = None) -> pd.DataFrame:
    """Features known (or forecastable) before departure. Weather is the OBSERVED value at the scheduled hour:
    a real deployment would need a forecast, so weather's contribution here is an upper bound."""
    X = pd.DataFrame(index=op.index)
    X["peak_hour"] = op["is_peak"].astype(int)
    X["weekend"] = op["weekday_num"].isin([5, 6]).astype(int)
    X["origin_hour_load"] = op["origin_hour_load"] if "origin_hour_load" in op else 0
    if "distance_mi" in op:
        X["log_distance"] = np.log1p(pd.to_numeric(op["distance_mi"], errors="coerce").fillna(op["distance_mi"].median()))
    if include_weather:
        for c in WEATHER_FEATURES:
            if c in op:
                v = pd.to_numeric(op[c], errors="coerce")
                if c == "wind_gust_kt":
                    X["gusting"] = v.notna().astype(int)          # most hours have no gust reported
                    v = v.fillna(0)
                X[c] = v.fillna(v.median())
        if "weather_warning" in op and "visibility_mi" not in op:
            X["weather_warning"] = op["weather_warning"].astype(int)
    if "prev_arr_delay_min" in op:
        X["inbound_delay_min"] = op["prev_arr_delay_min"]
        X["leg_index"] = op["leg_index"]
    parts = [X,
             pd.get_dummies(op["hour_band"], prefix="band", drop_first=True, dtype=int),
             pd.get_dummies(op["aircraft_category"], prefix="cat", drop_first=True, dtype=int),
             pd.get_dummies(op["month"], prefix="month", drop_first=True, dtype=int)]
    if op["origin"].nunique() > 1:
        parts.append(pd.get_dummies(op["origin"], prefix="origin", drop_first=True, dtype=int))
    if "carrier" in op and top_carriers:
        car = op["carrier"].where(op["carrier"].isin(top_carriers), "other")
        parts.append(pd.get_dummies(car, prefix="carrier", drop_first=False, dtype=int).drop(columns="carrier_other", errors="ignore"))
    return pd.concat(parts, axis=1)


def _fit(X: pd.DataFrame, y: pd.Series) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(max_iter=2000).fit(sc.transform(X), y)


def _unavailable(reason: str) -> dict:
    return {
        "available": False, "reason": reason,
        "effects": pd.DataFrame(columns=["feature", "odds_ratio_per_sd", "or_ci_lo", "or_ci_hi"]),
        "calibration": pd.DataFrame(columns=["bin", "n", "mean_predicted", "observed_rate"]),
    }


def _cluster_or_ci(Xs: np.ndarray, y: np.ndarray, model: LogisticRegression, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Odds-ratio 95% intervals from the day-clustered sandwich covariance of the fitted logistic regression
    (a closed-form stand-in for a day bootstrap, which would refit a 250k-row model hundreds of times)."""
    A = np.hstack([np.ones((len(Xs), 1)), Xs])
    beta = np.concatenate([model.intercept_, model.coef_[0]])
    p = 1 / (1 + np.exp(-(A @ beta)))
    pen = np.eye(A.shape[1]) / model.C
    pen[0, 0] = 0.0                                          # the intercept is not penalised
    H = A.T @ (A * (p * (1 - p))[:, None]) + pen
    score = A * (y - p)[:, None]
    codes = pd.factorize(clusters)[0]
    G = codes.max() + 1
    S = np.zeros((G, A.shape[1]))
    np.add.at(S, codes, score)
    Hinv = np.linalg.inv(H)
    cov = Hinv @ (S.T @ S) @ Hinv * G / max(G - 1, 1)
    se = np.sqrt(np.diag(cov))[1:]
    b = model.coef_[0]
    return np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)


def _gbm_challenger(X, y, tr, te, by_day, n_boot, seed, brier_base) -> dict:
    """Gradient-boosted trees on the same features and the same time split, with calibration and a day-bootstrap AUC.

    Reported next to the logistic model: the logistic model explains (odds ratios), the boosted model shows how
    much predictive skill a non-linear model adds. Early stopping uses a random validation slice of the TRAINING
    days only (the test period is never touched).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    y_te = y[te].to_numpy()
    m = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=1000, early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=20, random_state=seed)
    m.fit(X[tr].to_numpy(float), y[tr].to_numpy())
    p = m.predict_proba(X[te].to_numpy(float))[:, 1]
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([by_day[i] for i in rng.integers(0, len(by_day), len(by_day))])
        if len(np.unique(y_te[idx])) == 2:
            aucs.append(roc_auc_score(y_te[idx], p[idx]))
    lo, hi = (np.percentile(aucs, [2.5, 97.5]) if aucs else (NAN, NAN))
    cal = pd.DataFrame({"p": p, "y": y_te})
    cal["bin"] = pd.qcut(cal["p"], 5, duplicates="drop", labels=False)
    calib = cal.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index()
    brier = float(brier_score_loss(y_te, p))
    return {"auc_test": float(roc_auc_score(y_te, p)), "auc_ci_lo": float(lo), "auc_ci_hi": float(hi),
            "brier_skill": float(1 - brier / brier_base),
            "calibration_error": float((calib["n"] * (calib["mean_predicted"] - calib["observed_rate"]).abs()).sum() / calib["n"].sum()),
            "calibration": calib, "iterations": int(m.n_iter_)}


def delay_risk_model(df: pd.DataFrame, seed: int = 42, test_fraction: float = 0.25, folds: int = 4, n_boot: int = 300) -> dict:
    """Logistic regression for P(arrival delay > threshold) from pre-departure information.

    Evaluation is TIME-BASED: the last `test_fraction` of days is held out. Also reported: Brier score vs a
    prevalence-only baseline, AUC without the weather features, forward-chaining CV, a calibration table, a
    day-cluster bootstrap interval for the AUC and day-clustered (sandwich) intervals for the odds ratios.
    """
    op = kpis.operated(df).sort_values(["flight_date", "scheduled_dep"]).reset_index(drop=True)
    days = np.array(sorted(op["flight_date"].unique()))
    if len(op) < 300 or len(days) < 20:
        return _unavailable(f"too little data for a time-based evaluation ({len(op)} flights over {len(days)} days)")
    cut = days[int(len(days) * (1 - test_fraction))]
    tr, te = (op["flight_date"] < cut).to_numpy(), (op["flight_date"] >= cut).to_numpy()
    top = list(op.loc[tr, "carrier"].value_counts().head(12).index) if "carrier" in op else None
    X = _features(op, True, top)
    y = (~op["is_ontime"].astype(bool)).astype(int)
    if y[tr].nunique() < 2 or y[te].nunique() < 2:
        return _unavailable("train or test period contains only one outcome class")

    sc, model = _fit(X[tr], y[tr])
    p_te = model.predict_proba(sc.transform(X[te]))[:, 1]
    y_te = y[te].to_numpy()
    auc = float(roc_auc_score(y_te, p_te))
    brier = float(brier_score_loss(y_te, p_te))
    brier_base = float(brier_score_loss(y_te, np.full(len(y_te), y[tr].mean())))
    X_nw = _features(op, False, top)
    sc_nw, m_nw = _fit(X_nw[tr], y[tr])
    auc_no_weather = float(roc_auc_score(y_te, m_nw.predict_proba(sc_nw.transform(X_nw[te]))[:, 1]))

    rng = np.random.default_rng(seed)
    te_days = op.loc[te, "flight_date"].to_numpy()
    by_day = [np.flatnonzero(te_days == d) for d in np.unique(te_days)]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([by_day[i] for i in rng.integers(0, len(by_day), len(by_day))])
        if len(np.unique(y_te[idx])) == 2:
            aucs.append(roc_auc_score(y_te[idx], p_te[idx]))
    auc_lo, auc_hi = (np.percentile(aucs, [2.5, 97.5]) if aucs else (NAN, NAN))

    cal = pd.DataFrame({"p": p_te, "y": y_te})
    cal["bin"] = pd.qcut(cal["p"], 5, duplicates="drop", labels=False)
    calib = cal.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index()
    ece = float((calib["n"] * (calib["mean_predicted"] - calib["observed_rate"]).abs()).sum() / calib["n"].sum())

    edges = np.array_split(days, folds + 1)
    cv = []
    for k in range(1, folds + 1):
        trk = op["flight_date"].isin(np.concatenate(edges[:k])).to_numpy()
        tek = op["flight_date"].isin(edges[k]).to_numpy()
        if y[trk].nunique() == 2 and y[tek].nunique() == 2:
            s_, m_ = _fit(X[trk], y[trk])
            cv.append(roc_auc_score(y[tek], m_.predict_proba(s_.transform(X[tek]))[:, 1]))

    Xtr_s = sc.transform(X[tr])
    lo, hi = _cluster_or_ci(Xtr_s, y[tr].to_numpy(float), model, op.loc[tr, "flight_date"].to_numpy())
    effects = pd.DataFrame({"feature": X.columns, "odds_ratio_per_sd": np.exp(model.coef_[0]), "or_ci_lo": lo, "or_ci_hi": hi})
    effects = effects.sort_values("odds_ratio_per_sd", ascending=False).reset_index(drop=True)

    gbm = _gbm_challenger(X, y, tr, te, by_day, n_boot, seed, brier_base)

    return {
        "available": True, "gbm": gbm,
        "auc_test": auc, "auc_ci_lo": float(auc_lo), "auc_ci_hi": float(auc_hi),
        "auc_without_weather": auc_no_weather,
        "brier": brier, "brier_baseline": brier_base, "brier_skill": float(1 - brier / brier_base),
        "calibration_error": ece,
        "cv_auc_mean": float(np.mean(cv)) if cv else NAN, "cv_auc_sd": float(np.std(cv)) if cv else NAN, "cv_folds_used": len(cv),
        "n_train": int(tr.sum()), "n_test": int(te.sum()), "split_date": str(cut),
        "effects": effects, "calibration": calib,
    }


# --------------------------------------------------------------------------------------
def run_analysis(df: pd.DataFrame, cfg: dict, with_power_study: bool = True) -> dict:
    rates = with_uncosted(load_rates(cfg), cfg)
    an = cfg.get("analysis", {})
    k = cfg["kpi"]
    n_boot, seed = an.get("bootstrap_n", 300), cfg["seed"]
    min_seg = k.get("min_segment_flights", kpis.DEFAULT_MIN_SEGMENT)
    daily = kpis.daily_kpis(df, rates)
    op = kpis.operated(df).copy()
    stage = kpis.stage_minutes(op)
    op["pos_delay"], op["delay_departure_stage"], op["delay_enroute_stage"] = op["arr_delay_min"].clip(lower=0), stage["departure"], stage["enroute"]
    hcfg = cfg.get("hotspots", {"min_flights": 150, "min_ratio": 1.25, "fdr_alpha": 0.05})
    hot = {}
    for name, col in (("arrival", "pos_delay"), ("departure_stage", "delay_departure_stage"), ("enroute_stage", "delay_enroute_stage")):
        h = hotspots.find_hotspots(op, col, hcfg)
        h.insert(0, "outcome", name)
        hot[name] = h
    span = (max(df["flight_date"]) - min(df["flight_date"])).days + 1
    opp = opportunity.run_opportunity(df, rates, cfg["opportunity"], seed)
    return {
        "rates": rates,
        "overall": kpis.overall_kpis(df, rates),
        "daily": daily,
        "routes": kpis.route_kpis(df, rates, min_seg),
        "hourly": kpis.hourly_kpis(df, rates, min_seg),
        "categories": kpis.category_kpis(df, rates, min_seg),
        "carriers": kpis.carrier_kpis(df, rates, min_seg) if "carrier" in df else pd.DataFrame(),
        "weather": kpis.weather_table(df, rates, min_seg),
        "stages": kpis.stage_table(df, rates),
        "heatmap": kpis.heatmap_table(df, k.get("min_cell_flights", 20)),
        "heatmap_counts": kpis.heatmap_counts(df),
        "peak_test": peak_vs_offpeak_test(df, n_boot, seed),
        "trend": otp_trend(daily, n_boot, an.get("block_days", 7), seed),
        "model": delay_risk_model(df, seed, an.get("test_fraction", 0.25), an.get("cv_folds", 4), n_boot),
        "opportunity_raw": opp,
        "opportunity": opportunity.opportunity_table(opp, span, cfg["opportunity"].get("min_days_for_annualisation", 300)),
        "hotspots": hot,
        "hotspot_power": hotspots.power_study(op, hcfg, seed) if with_power_study else None,
    }


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_tables(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"daily": "daily_kpis.csv", "routes": "routes_kpis.csv", "hourly": "hourly_kpis.csv", "categories": "categories_kpis.csv",
             "carriers": "carriers_kpis.csv", "weather": "weather_kpis.csv", "stages": "delay_stages.csv", "opportunity": "opportunity_gap.csv"}
    for key, fname in names.items():
        if len(result[key]):
            result[key].to_csv(out_dir / fname, index=False)
    result["heatmap"].to_csv(out_dir / "otp_weekday_hour.csv")
    result["heatmap_counts"].to_csv(out_dir / "otp_weekday_hour_counts.csv")
    result["model"]["effects"].to_csv(out_dir / "delay_risk_odds_ratios.csv", index=False)
    result["model"]["calibration"].to_csv(out_dir / "delay_risk_calibration.csv", index=False)
    if result["model"].get("gbm"):
        result["model"]["gbm"]["calibration"].to_csv(out_dir / "delay_risk_calibration_gbm.csv", index=False)
    pd.concat(result["hotspots"].values(), ignore_index=True).to_csv(out_dir / "hotspots.csv", index=False)
    ents = [v["entities"].rename(columns={v["lever"].entity: "entity"}).assign(lever=k) for k, v in result["opportunity_raw"].items()]
    if ents:
        pd.concat(ents, ignore_index=True).to_csv(out_dir / "opportunity_entities.csv", index=False)
    hp = result.get("hotspot_power")
    if hp:
        hp["table"].to_csv(out_dir / "hotspot_power.csv", index=False)
    summary = {k: _jsonable(result[k]) for k in ("overall", "peak_test", "trend", "model")}
    if hp:
        summary["hotspot_power"] = {"null_rejection_rate": hp["null_rejection_rate"], "segments": hp["n_segments"], "dimension": hp["dimension"]}
    (out_dir / "statistics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def make_figures(result: dict, cfg: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = cfg["kpi"]["otp_target"]
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    d = result["daily"]
    dates = pd.to_datetime(d["flight_date"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(dates, d["otp"] * 100, color="#b8c4d6", lw=1, label="Daily OTP")
    ax.plot(dates, d["otp_7d"] * 100, color="#1f4e8c", lw=2, label="7-day pooled OTP")
    ax.axhline(target * 100, color="#c0392b", ls="--", lw=1, label=f"Reference line ({target:.0%})")
    ax.set(ylabel="On-time performance (%)", title="On-time performance trend")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "otp_trend.png")
    plt.close(fig)

    o = result["opportunity"]
    if len(o):
        act = o[o["actionable"]].copy()
        ctx = o[~o["actionable"]]
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        show = pd.concat([act, ctx])
        y = np.arange(len(show))[::-1]
        err = np.vstack([(show["gap_usd_low_bound"] - show["gap_usd_low_bound_lo"]) / 1e6, (show["gap_usd_low_bound_hi"] - show["gap_usd_low_bound"]) / 1e6])
        ax.barh(y, show["gap_usd_low_bound"] / 1e6, xerr=err, color=["#1f4e8c" if a else "#9aa5b5" for a in show["actionable"]], ecolor="#333", capsize=3)
        ax.scatter(show["gap_usd_high_bound"] / 1e6, y, marker="|", s=220, color="#c0392b", zorder=3, label="at published TOTAL cost per block minute")
        ax.set_yticks(y, show["label"])
        ax.set(xlabel="Million USD over the period. Bar = published variable cost, whisker = 95% interval",
               title="Measured gap to the best-quartile peers (grey = context, not an action)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "opportunity_gap.png")
        plt.close(fig)

    st = result["stages"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(st["label"][::-1], st["cost_usd"][::-1] / 1e6, color="#1f4e8c")
    ax.set(xlabel="Delay cost, published variable rate (million USD)", title="Where delay arises: stages add up to total cost")
    fig.tight_layout()
    fig.savefig(out_dir / "delay_stages.png")
    plt.close(fig)

    h = result["heatmap"]
    vals = h.to_numpy(float) * 100
    lo = float(np.nanmin(vals)) if np.isfinite(vals).any() else 50.0
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap = cmap.with_extremes(bad="#dddddd")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(np.ma.masked_invalid(vals), aspect="auto", cmap=cmap, vmin=min(lo, 50), vmax=100)
    ax.set_xticks(range(len(h.columns)), [f"{int(x):02d}" for x in h.columns])
    ax.set_yticks(range(len(h.index)), [WEEKDAYS[int(i)] for i in h.index])
    ax.set(xlabel="Scheduled departure hour (origin local time)", title=f"OTP (%) by weekday and hour (grey = fewer than {cfg['kpi'].get('min_cell_flights', 20)} flights)")
    fig.colorbar(im, ax=ax, label="OTP (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "otp_weekday_hour_heatmap.png")
    plt.close(fig)

    r = result["routes"][~result["routes"]["low_sample"]].nlargest(25, "flights").sort_values("otp").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    err = np.vstack([(r["otp"] - r["otp_ci_lo"]) * 100, (r["otp_ci_hi"] - r["otp"]) * 100])
    ax.barh(r["airport"], r["otp"] * 100, xerr=err, color="#1f4e8c", ecolor="#555555", capsize=2)
    ax.axvline(target * 100, color="#c0392b", ls="--", lw=1)
    ax.set(xlabel="OTP (%), bars = 95% Wilson interval", title="OTP by destination airport (25 busiest)")
    ax.set_xlim(max(0, float((r["otp_ci_lo"].min() * 100) - 5)), min(100, float(r["otp_ci_hi"].max() * 100 + 3)))
    fig.tight_layout()
    fig.savefig(out_dir / "otp_by_airport.png")
    plt.close(fig)

    hp = result.get("hotspot_power")
    if hp:
        t = hp["table"]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for m, lab, col in (("legacy", "Earlier test (signed-rank on daily contrasts)", "#999999"), ("fe", "Day-matched, cluster-robust test", "#1f4e8c")):
            s = t[t["method"] == m]
            ax.plot(s["delta_min"], s["power"] * 100, marker="o", label=lab, color=col)
        ax.set(xlabel="Extra delay injected into one destination airport (min/flight)", ylabel="Detected (%)",
               title="Hotspot-test power on real flights (shuffled-label base)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "hotspot_power.png")
        plt.close(fig)

    m = result["model"]
    if m.get("available") and len(m["calibration"]):
        cal = m["calibration"]
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
        ax.plot(cal["mean_predicted"], cal["observed_rate"], marker="o", color="#1f4e8c")
        ax.set(xlabel="Predicted P(late)", ylabel="Observed share late", title="Calibration, held-out final days",
               xlim=(0, max(0.6, float(cal["mean_predicted"].max()) + 0.05)), ylim=(0, max(0.6, float(cal["observed_rate"].max()) + 0.05)))
        fig.tight_layout()
        fig.savefig(out_dir / "delay_risk_calibration.png")
        plt.close(fig)
