"""KPI definitions and summary tables.

Definitions (also documented in the README):
  * Operated flight: not cancelled and passing every data-quality check.
  * On-time performance (OTP): share of OPERATED flights with arrival delay <= threshold.
    Reported with a Wilson 95% interval and with best/worst-case bounds that account for
    flights excluded for data-quality reasons.
  * Completion factor: operated / (operated + cancelled), among rows with a trustworthy status.
  * Delay cost: positive arrival-delay minutes x PUBLISHED cost per block minute of the aircraft category
    (src/costs.py). Two published bounds are always carried: `low` = variable cost, `high` = total cost.
    Flights of categories without a published cost count in minutes and OTP but not in dollars; the
    share of delay minutes left out is reported (`cost_coverage`).
  * Delay stages: the arrival delay of a flight is the delay it had at departure plus what it gained or
    lost between departure and arrival. Each flight's cost is split between the two stages in proportion
    to their positive parts, so the stages add up exactly to the total delay cost. The source has no
    delay-cause codes, so this split says WHERE delay arose (ground vs. en route/arrival), not WHY.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import rate_series

STAGE_LABELS = {
    "departure": "Departure delay (before pushback)",
    "enroute": "En route / arrival (taxi, airborne, ATC, gate)",
}

DEFAULT_MIN_SEGMENT = 30


def wilson_ci(k, n, z: float = 1.96):
    """Wilson score interval for a proportion; works on scalars or arrays."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def day_clustered_otp_ci(op: pd.DataFrame, by: str | None = None, z: float = 1.96, min_days: int = 5) -> pd.DataFrame:
    """95% interval for OTP that respects the day as the unit of independence.

    Flights on one day share weather and congestion, so treating 300k flights as independent (Wilson) makes the
    interval far too narrow. Here OTP of a group is the ratio estimator sum(on-time) / sum(flights) over days, and
    its standard error uses the day-level residuals (cluster-robust, with the G/(G-1) correction and a t quantile
    with G-1 degrees of freedom). Groups seen on fewer than `min_days` days fall back to Wilson and say so.
    Returns one row per group (index `g`, a single row 0 when `by` is None) with lo, hi, method.
    """
    from scipy import stats as _st

    k = op["is_ontime"].astype(float).to_numpy()
    t = pd.DataFrame({"g": op[by].to_numpy() if by else 0, "d": op["flight_date"].to_numpy(), "k": k})
    s = t.groupby(["g", "d"], observed=True).agg(k=("k", "sum"), n=("k", "size")).reset_index()
    tot = s.groupby("g", observed=True).agg(K=("k", "sum"), N=("n", "sum"), G=("d", "nunique"))
    s = s.join(tot, on="g")
    s["r2"] = (s["k"] - s["K"] / s["N"] * s["n"]) ** 2
    v = s.groupby("g", observed=True)["r2"].sum()
    out = tot.copy()
    out["p"] = out["K"] / out["N"]
    g_ = out["G"].astype(float)
    se = np.sqrt(g_ / (g_ - 1).where(g_ > 1) * v) / out["N"]
    crit = pd.Series(_st.t.ppf(0.975, (g_ - 1).clip(lower=1)) * (z / 1.96), index=out.index)
    lo, hi = (out["p"] - crit * se).clip(0, 1), (out["p"] + crit * se).clip(0, 1)
    wlo, whi = wilson_ci(out["K"].to_numpy(), out["N"].to_numpy())
    use_wilson = (out["G"] < min_days) | ~np.isfinite(se) | (se <= 0)
    out["lo"] = np.where(use_wilson, wlo, lo)
    out["hi"] = np.where(use_wilson, whi, hi)
    out["method"] = np.where(use_wilson, "wilson", "day-clustered")
    return out[["lo", "hi", "method"]]


def operated(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["operated"]]


def otp(df: pd.DataFrame) -> float:
    op = operated(df)
    return float(op["is_ontime"].astype(float).mean()) if len(op) else float("nan")


def completion_factor(df: pd.DataFrame) -> float:
    """Operated / (operated + cancelled), ignoring rows excluded for data-quality reasons."""
    valid = df[df["valid_for_kpi"]]
    n = len(valid)
    return float(valid["operated"].sum() / n) if n else float("nan")


def delay_cost(df: pd.DataFrame, rates: dict, which: str = "low") -> pd.Series:
    """Per-flight cost of arrival delay in USD (0 for non-operated flights, NaN-free; uncosted categories count 0)."""
    pos = df["arr_delay_min"].clip(lower=0).fillna(0)
    return pos * rate_series(df, rates, which).fillna(0)


def cost_coverage(df: pd.DataFrame, rates: dict) -> float:
    """Share of positive arrival-delay minutes that belong to flights with a published cost."""
    op = operated(df)
    pos = op["arr_delay_min"].clip(lower=0)
    tot = float(pos.sum())
    return float(pos[rate_series(op, rates).notna()].sum() / tot) if tot > 0 else float("nan")


def overall_kpis(df: pd.DataFrame, rates: dict) -> dict:
    op = operated(df)
    n_op = len(op)
    n_on = int(op["is_ontime"].astype(float).sum()) if n_op else 0
    wlo, whi = wilson_ci(n_on, n_op) if n_op else (np.nan, np.nan)
    if n_op:
        ci = day_clustered_otp_ci(op).iloc[0]
        lo, hi, method = float(ci["lo"]), float(ci["hi"]), str(ci["method"])
    else:
        lo, hi, method = float("nan"), float("nan"), "n/a"
    excluded = int((~df["valid_for_kpi"]).sum())
    denom = n_op + excluded
    return {
        "flights_scheduled": int(len(df)),
        "flights_operated": int(n_op),
        "cancelled": int(df["cancelled"].sum()),
        "excluded_for_dq": excluded,
        "completion_factor": completion_factor(df),
        "otp": otp(df),
        # Headline interval: day-clustered (flights on one day are not independent). The flight-level Wilson interval is
        # kept for reference only; it is far too narrow. A single day (daily review) falls back to Wilson.
        "otp_ci_lo": float(lo),
        "otp_ci_hi": float(hi),
        "otp_ci_method": method,
        "otp_ci_wilson_lo": float(wlo),
        "otp_ci_wilson_hi": float(whi),
        # If every excluded flight had been late (worst) or on time (best):
        "otp_worst_case": float(n_on / denom) if denom else float("nan"),
        "otp_best_case": float((n_on + excluded) / denom) if denom else float("nan"),
        "avg_arr_delay_min": float(op["arr_delay_min"].clip(lower=0).mean()) if n_op else float("nan"),
        "p90_arr_delay_min": float(op["arr_delay_min"].quantile(0.9)) if n_op else float("nan"),
        "delay_cost_usd": float(delay_cost(op, rates, "low").sum()),
        "delay_cost_usd_high": float(delay_cost(op, rates, "high").sum()),
        "cost_coverage": cost_coverage(df, rates),
    }


def _group_kpis(op: pd.DataFrame, by, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    tmp = op.assign(
        delay_cost_usd=delay_cost(op, rates, "low"),
        delay_cost_usd_high=delay_cost(op, rates, "high"),
        ontime=op["is_ontime"].astype(float),
        pos_delay=op["arr_delay_min"].clip(lower=0),
    )
    out = (
        tmp.groupby(by)
        .agg(
            flights=("ontime", "size"),
            n_ontime=("ontime", "sum"),
            avg_arr_delay_min=("pos_delay", "mean"),
            p90_arr_delay_min=("arr_delay_min", lambda s: s.quantile(0.9)),
            delay_cost_usd=("delay_cost_usd", "sum"),
            delay_cost_usd_high=("delay_cost_usd_high", "sum"),
        )
        .reset_index()
    )
    out["otp"] = out["n_ontime"] / out["flights"]
    out["otp_ci_lo"], out["otp_ci_hi"] = wilson_ci(out["n_ontime"], out["flights"])
    out["otp_ci_method"] = "wilson"
    if by != "flight_date" and "flight_date" in op.columns and len(op):
        ci = day_clustered_otp_ci(op, by)
        out["otp_ci_wilson_lo"], out["otp_ci_wilson_hi"] = out["otp_ci_lo"], out["otp_ci_hi"]
        out["otp_ci_lo"] = out[by].map(ci["lo"]).astype(float)
        out["otp_ci_hi"] = out[by].map(ci["hi"]).astype(float)
        out["otp_ci_method"] = out[by].map(ci["method"])
    out["low_sample"] = out["flights"] < min_flights
    return out


def daily_kpis(df: pd.DataFrame, rates: dict) -> pd.DataFrame:
    """One row per CALENDAR day between the first and last date (days without operated flights stay).

    `otp_7d` is pooled: on-time flights over the last 7 calendar days divided by operated flights
    over the same days (not an average of daily percentages), shown once >= 3 of those days had flights.
    """
    cal = pd.date_range(min(df["flight_date"]), max(df["flight_date"]), freq="D").date
    g = _group_kpis(operated(df), "flight_date", rates).set_index("flight_date")
    base = pd.DataFrame(index=pd.Index(cal, name="flight_date"))
    base["flights_scheduled"] = df.groupby("flight_date").size().reindex(cal).fillna(0).astype(int)
    base["cancelled"] = df.groupby("flight_date")["cancelled"].sum().reindex(cal).fillna(0).astype(int)
    out = base.join(g[["flights", "n_ontime", "otp", "otp_ci_lo", "otp_ci_hi", "avg_arr_delay_min",
                       "p90_arr_delay_min", "delay_cost_usd", "delay_cost_usd_high", "low_sample"]])
    out["flights"] = out["flights"].fillna(0).astype(int)
    out["n_ontime"] = out["n_ontime"].fillna(0)
    out["delay_cost_usd"] = out["delay_cost_usd"].fillna(0.0)
    out["delay_cost_usd_high"] = out["delay_cost_usd_high"].fillna(0.0)
    out["low_sample"] = out["low_sample"].fillna(True).astype(bool)
    roll_on = out["n_ontime"].rolling(7, min_periods=1).sum()
    roll_n = out["flights"].rolling(7, min_periods=1).sum()
    days_ok = (out["flights"] > 0).astype(int).rolling(7, min_periods=1).sum()
    out["otp_7d"] = (roll_on / roll_n).where(days_ok >= 3)
    return out.reset_index()


def route_kpis(df: pd.DataFrame, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    return _group_kpis(operated(df), "airport", rates, min_flights).sort_values("delay_cost_usd", ascending=False)


def hourly_kpis(df: pd.DataFrame, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    return _group_kpis(operated(df), "hour", rates, min_flights)


def category_kpis(df: pd.DataFrame, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    return _group_kpis(operated(df), "aircraft_category", rates, min_flights)


def heatmap_table(df: pd.DataFrame, min_cell: int = 0) -> pd.DataFrame:
    """OTP by weekday (0-6, always all seven rows) and hour; cells with fewer than min_cell flights are NaN."""
    op = operated(df).assign(ontime=lambda d: d["is_ontime"].astype(float))
    rate = op.pivot_table(index="weekday_num", columns="hour", values="ontime", aggfunc="mean")
    counts = heatmap_counts(df).reindex(index=rate.index, columns=rate.columns)
    rate = rate.reindex(range(7))
    return rate.where(counts.reindex(rate.index).fillna(0) >= max(min_cell, 1))


def heatmap_counts(df: pd.DataFrame) -> pd.DataFrame:
    op = operated(df)
    return op.pivot_table(index="weekday_num", columns="hour", values="is_ontime", aggfunc="size").reindex(range(7)).fillna(0)


def carrier_kpis(df: pd.DataFrame, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    return _group_kpis(operated(df), "carrier", rates, min_flights).sort_values("delay_cost_usd", ascending=False)


def stage_minutes(op: pd.DataFrame) -> pd.DataFrame:
    """Positive arrival-delay minutes of every flight split into departure and en-route/arrival stage.

    departure part = max(departure delay, 0); en-route part = max(arrival delay - departure delay, 0).
    The two columns sum to max(arrival delay, 0) exactly (when arrival delay > 0 at least one part is > 0).
    """
    pos = op["arr_delay_min"].clip(lower=0)
    g = op["dep_delay_min"].clip(lower=0)
    e = (op["arr_delay_min"] - op["dep_delay_min"]).clip(lower=0)
    tot = (g + e).where((g + e) > 0)
    share_g = (g / tot).fillna(0.0)
    return pd.DataFrame({"departure": pos * share_g, "enroute": pos * (1 - share_g)}, index=op.index)


def stage_table(df: pd.DataFrame, rates: dict) -> pd.DataFrame:
    op = operated(df)
    mins = stage_minutes(op)
    rate_low, rate_high = rate_series(op, rates, "low").fillna(0), rate_series(op, rates, "high").fillna(0)
    rows = []
    for key in mins.columns:
        rows.append({
            "stage": key, "label": STAGE_LABELS[key], "delay_minutes": float(mins[key].sum()),
            "cost_usd": float((mins[key] * rate_low).sum()), "cost_usd_high": float((mins[key] * rate_high).sum()),
        })
    tbl = pd.DataFrame(rows)
    tot_m, tot_c = tbl["delay_minutes"].sum(), tbl["cost_usd"].sum()
    tbl["share_of_minutes"] = tbl["delay_minutes"] / tot_m if tot_m > 0 else 0.0
    tbl["share_of_cost"] = tbl["cost_usd"] / tot_c if tot_c > 0 else 0.0
    return tbl.sort_values("cost_usd", ascending=False).reset_index(drop=True)


def weather_table(df: pd.DataFrame, rates: dict, min_flights: int = DEFAULT_MIN_SEGMENT) -> pd.DataFrame:
    """KPIs by observed weather state at the origin (real hourly observation)."""
    return _group_kpis(operated(df), "weather_state", rates, min_flights).sort_values("delay_cost_usd", ascending=False)
