"""KPI definitions and summary tables.

Definitions (also documented in the README):
  * On-time performance (OTP): share of OPERATED flights with arrival delay <= threshold.
  * Completion factor: operated flights / scheduled flights.
  * Delay cost: positive arrival-delay minutes x assumed cost per minute (by aircraft category).
  * Cause cost: attributed delay minutes x assumed cost per minute (by aircraft category).
"""
from __future__ import annotations

import pandas as pd

from .data_management import CAUSE_COLS

CAUSE_LABELS = {
    "pax_baggage": "Passenger & baggage",
    "aircraft_ramp": "Aircraft & ramp handling",
    "technical": "Technical",
    "crew_flight_ops": "Crew & flight operations",
    "weather": "Weather",
    "atc_airport": "ATC & airport",
    "reactionary": "Reactionary (late inbound aircraft)",
}


def operated(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["operated"]]


def otp(df: pd.DataFrame) -> float:
    op = operated(df)
    return float(op["is_ontime"].astype(float).mean()) if len(op) else float("nan")


def completion_factor(df: pd.DataFrame) -> float:
    return float(df["operated"].sum() / max(len(df[~df["dq_issue"].eq("missing_actual_time")]), 1))


def delay_cost(df: pd.DataFrame, cost_per_min: dict) -> pd.Series:
    """Per-flight cost of arrival delay in EUR (0 for non-operated flights)."""
    pos = df["arr_delay_min"].clip(lower=0).fillna(0)
    return pos * df["aircraft_category"].map(cost_per_min).fillna(0)


def overall_kpis(df: pd.DataFrame, cost_per_min: dict) -> dict:
    op = operated(df)
    return {
        "flights_scheduled": int(len(df)),
        "flights_operated": int(len(op)),
        "cancelled": int(df["cancelled"].sum()),
        "otp": otp(df),
        "avg_arr_delay_min": float(op["arr_delay_min"].clip(lower=0).mean()),
        "p90_arr_delay_min": float(op["arr_delay_min"].quantile(0.9)),
        "delay_cost_eur": float(delay_cost(op, cost_per_min).sum()),
    }


def _group_kpis(op: pd.DataFrame, by, cost_per_min: dict) -> pd.DataFrame:
    tmp = op.assign(delay_cost_eur=delay_cost(op, cost_per_min), late=op["arr_delay_min"] > 15)
    return (
        tmp.groupby(by)
        .agg(
            flights=("arr_delay_min", "size"),
            otp=("is_ontime", lambda s: s.astype(float).mean()),
            avg_arr_delay_min=("arr_delay_min", lambda s: s.clip(lower=0).mean()),
            p90_arr_delay_min=("arr_delay_min", lambda s: s.quantile(0.9)),
            delay_cost_eur=("delay_cost_eur", "sum"),
        )
        .reset_index()
    )


def daily_kpis(df: pd.DataFrame, cost_per_min: dict) -> pd.DataFrame:
    out = _group_kpis(operated(df), "flight_date", cost_per_min)
    sched = df.groupby("flight_date").size().rename("flights_scheduled")
    canc = df.groupby("flight_date")["cancelled"].sum().rename("cancelled")
    out = out.merge(sched, on="flight_date").merge(canc, on="flight_date")
    out["otp_7d"] = out["otp"].rolling(7, min_periods=3).mean()
    return out


def route_kpis(df: pd.DataFrame, cost_per_min: dict) -> pd.DataFrame:
    return _group_kpis(operated(df), "airport", cost_per_min).sort_values("delay_cost_eur", ascending=False)


def hourly_kpis(df: pd.DataFrame, cost_per_min: dict) -> pd.DataFrame:
    return _group_kpis(operated(df), "hour", cost_per_min)


def category_kpis(df: pd.DataFrame, cost_per_min: dict) -> pd.DataFrame:
    return _group_kpis(operated(df), "aircraft_category", cost_per_min)


def heatmap_table(df: pd.DataFrame) -> pd.DataFrame:
    op = operated(df).assign(ontime=lambda d: d["is_ontime"].astype(float))
    return op.pivot_table(index="weekday_num", columns="hour", values="ontime", aggfunc="mean")


def cause_table(df: pd.DataFrame, cost_per_min: dict) -> pd.DataFrame:
    op = operated(df)
    rate = op["aircraft_category"].map(cost_per_min).fillna(0)
    rows = []
    for col in CAUSE_COLS:
        key = col.replace("delay_min_", "")
        rows.append(
            {
                "cause": key,
                "label": CAUSE_LABELS[key],
                "delay_minutes": float(op[col].sum()),
                "flights_affected": int((op[col] > 0).sum()),
                "cost_eur": float((op[col] * rate).sum()),
            }
        )
    tbl = pd.DataFrame(rows)
    tbl["share_of_minutes"] = tbl["delay_minutes"] / tbl["delay_minutes"].sum()
    tbl = tbl.sort_values("cost_eur", ascending=False).reset_index(drop=True)
    tbl["cumulative_share_cost"] = tbl["cost_eur"].cumsum() / tbl["cost_eur"].sum()
    return tbl
