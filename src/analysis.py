"""Structured delay analysis: statistics, a simple delay-risk model and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import kpis


def peak_vs_offpeak_test(df: pd.DataFrame) -> dict:
    """Chi-square test: is OTP different in peak hours (07-09h, 16-18h)?"""
    op = kpis.operated(df)
    late = ~op["is_ontime"].astype(bool)
    table = pd.crosstab(op["is_peak"], late).reindex(index=[False, True], columns=[False, True], fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(table.values)
    return {
        "otp_peak": float(1 - late[op["is_peak"]].mean()),
        "otp_offpeak": float(1 - late[~op["is_peak"]].mean()),
        "chi2": float(chi2),
        "p_value": float(p),
        "n_peak": int(op["is_peak"].sum()),
        "n_offpeak": int((~op["is_peak"]).sum()),
    }


def otp_trend(daily: pd.DataFrame) -> dict:
    """Linear trend of daily OTP (percentage points per 30 days)."""
    x = np.arange(len(daily))
    res = stats.linregress(x, daily["otp"].to_numpy())
    return {"slope_pts_per_30d": float(res.slope * 30 * 100), "p_value": float(res.pvalue), "r2": float(res.rvalue**2)}


def delay_risk_model(df: pd.DataFrame, seed: int = 42) -> dict:
    """Logistic regression for P(arrival delay > 15 min) from information known before departure.

    Features: hour band, aircraft category, Fri/Sun flag, weather warning, position in the
    aircraft's day and inbound delay of the previous leg. Coefficients are reported as
    odds ratios per 1 standard deviation (all features standardised).
    """
    op = kpis.operated(df).copy()
    X = pd.DataFrame(
        {
            "weather_warning": op["weather_warning"].astype(int),
            "fri_or_sun": op["weekday_num"].isin([4, 6]).astype(int),
            "inbound_delay_min": op["prev_arr_delay_min"],
            "leg_index": op["leg_index"],
        }
    )
    X = pd.concat(
        [
            X,
            pd.get_dummies(op["hour_band"], prefix="band", drop_first=True, dtype=int),
            pd.get_dummies(op["aircraft_category"], prefix="cat", drop_first=True, dtype=int),
        ],
        axis=1,
    )
    y = (~op["is_ontime"].astype(bool)).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X_tr), y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(scaler.transform(X_te))[:, 1])
    effects = (
        pd.DataFrame({"feature": X.columns, "odds_ratio_per_sd": np.exp(model.coef_[0])})
        .sort_values("odds_ratio_per_sd", ascending=False)
        .reset_index(drop=True)
    )
    return {"auc_test": float(auc), "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "effects": effects}


def run_analysis(df: pd.DataFrame, cfg: dict) -> dict:
    cost = cfg["cost"]["per_delay_minute_eur"]
    daily = kpis.daily_kpis(df, cost)
    return {
        "overall": kpis.overall_kpis(df, cost),
        "daily": daily,
        "routes": kpis.route_kpis(df, cost),
        "hourly": kpis.hourly_kpis(df, cost),
        "categories": kpis.category_kpis(df, cost),
        "heatmap": kpis.heatmap_table(df),
        "causes": kpis.cause_table(df, cost),
        "peak_test": peak_vs_offpeak_test(df),
        "trend": otp_trend(daily),
        "model": delay_risk_model(df, cfg["seed"]),
    }


def save_tables(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("daily", "routes", "hourly", "categories", "causes"):
        result[name].to_csv(out_dir / f"{name}_kpis.csv" if name != "causes" else out_dir / "delay_causes.csv", index=False)
    result["heatmap"].to_csv(out_dir / "otp_weekday_hour.csv")
    result["model"]["effects"].to_csv(out_dir / "delay_risk_odds_ratios.csv", index=False)


def make_figures(result: dict, cfg: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = cfg["kpi"]["otp_target"]
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

    d = result["daily"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(pd.to_datetime(d["flight_date"]), d["otp"] * 100, color="#b8c4d6", lw=1, label="Daily OTP")
    ax.plot(pd.to_datetime(d["flight_date"]), d["otp_7d"] * 100, color="#1f4e8c", lw=2, label="7-day average")
    ax.axhline(target * 100, color="#c0392b", ls="--", lw=1, label=f"Illustrative target ({target:.0%})")
    ax.set(ylabel="On-time performance (%)", title="On-time performance trend")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "otp_trend.png")
    plt.close(fig)

    c = result["causes"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(c["label"], c["cost_eur"] / 1000, color="#1f4e8c")
    ax.set(ylabel="Estimated delay cost (k EUR)", title="Delay causes, Pareto of estimated cost")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax2 = ax.twinx()
    ax2.plot(c["label"], c["cumulative_share_cost"] * 100, color="#c0392b", marker="o")
    ax2.set(ylabel="Cumulative share (%)", ylim=(0, 105))
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "delay_causes_pareto.png")
    plt.close(fig)

    h = result["heatmap"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(h.to_numpy() * 100, aspect="auto", cmap="RdYlGn", vmin=50, vmax=100)
    ax.set_xticks(range(len(h.columns)), [f"{int(x):02d}" for x in h.columns])
    ax.set_yticks(range(len(h.index)), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(h.index)])
    ax.set(xlabel="Scheduled departure hour", title="OTP (%) by weekday and hour")
    fig.colorbar(im, ax=ax, label="OTP (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "otp_weekday_hour_heatmap.png")
    plt.close(fig)

    r = result["routes"].sort_values("otp")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(r["airport"], r["otp"] * 100, color="#1f4e8c")
    ax.axvline(target * 100, color="#c0392b", ls="--", lw=1)
    ax.set(xlabel="OTP (%)", title="OTP by destination/origin airport", xlim=(50, 100))
    fig.tight_layout()
    fig.savefig(out_dir / "otp_by_airport.png")
    plt.close(fig)
