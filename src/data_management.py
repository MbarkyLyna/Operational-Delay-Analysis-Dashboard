"""Data management: parsing, validation, de-duplication and derived fields."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CAUSES = ["pax_baggage", "aircraft_ramp", "technical", "crew_flight_ops", "weather", "atc_airport", "reactionary"]
CAUSE_COLS = [f"delay_min_{c}" for c in CAUSES]
TIME_COLS = ["scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"]
PEAK_HOURS = set(range(7, 10)) | set(range(16, 19))
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

REQUIRED_COLUMNS = [
    "flight_date", "flight_no", "tail", "aircraft_category", "origin", "destination",
    *TIME_COLS, "cancelled", "weather_warning", *CAUSE_COLS,
]


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input file is missing required columns: {missing}")
    return df


def _hour_band(hour: int) -> str:
    if hour < 9:
        return "Early (<09h)"
    if hour < 16:
        return "Midday (09-15h)"
    return "Evening (16h+)"


def clean_flights(raw: pd.DataFrame, otp_threshold_min: float = 15) -> tuple[pd.DataFrame, dict]:
    """Return (clean table, data-quality report).

    Rows with data-quality problems are kept but flagged (`dq_issue`) and excluded
    from KPIs through `valid_for_kpi`, so nothing is silently dropped.
    """
    report: dict = {"rows_raw": int(len(raw))}
    df = raw.copy()

    for col in ("flight_no", "tail", "aircraft_category", "origin", "destination"):
        df[col] = df[col].astype(str).str.strip()
    df["flight_no"] = df["flight_no"].str.replace(r"\s+", "", regex=True).str.upper()
    for col in ("origin", "destination", "tail"):
        df[col] = df[col].str.upper()
    for col in TIME_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["cancelled"] = df["cancelled"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["weather_warning"] = df["weather_warning"].astype(str).str.lower().isin(["true", "1", "yes"])
    for col in CAUSE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    bad_sched = df[["scheduled_dep", "scheduled_arr"]].isna().any(axis=1)
    report["unparseable_scheduled_times_removed"] = int(bad_sched.sum())
    df = df[~bad_sched]

    before = len(df)
    df = df.drop_duplicates(subset=["flight_date", "flight_no", "tail", "scheduled_dep"], keep="first")
    report["duplicates_removed"] = int(before - len(df))

    df["dq_issue"] = ""
    missing_actual = ~df["cancelled"] & df[["actual_dep", "actual_arr"]].isna().any(axis=1)
    df.loc[missing_actual, "dq_issue"] = "missing_actual_time"
    inconsistent = ~df["cancelled"] & ~missing_actual & (df["actual_arr"] <= df["actual_dep"])
    df.loc[inconsistent, "dq_issue"] = "arrival_not_after_departure"
    df["valid_for_kpi"] = df["dq_issue"] == ""
    df["operated"] = df["valid_for_kpi"] & ~df["cancelled"]

    # Derived fields ---------------------------------------------------------
    df["dep_delay_min"] = (df["actual_dep"] - df["scheduled_dep"]).dt.total_seconds() / 60
    df["arr_delay_min"] = (df["actual_arr"] - df["scheduled_arr"]).dt.total_seconds() / 60
    df.loc[~df["operated"], ["dep_delay_min", "arr_delay_min"]] = np.nan
    df["is_ontime"] = np.where(df["operated"], df["arr_delay_min"] <= otp_threshold_min, np.nan)
    df["sched_block_min"] = (df["scheduled_arr"] - df["scheduled_dep"]).dt.total_seconds() / 60
    df["hour"] = df["scheduled_dep"].dt.hour
    df["hour_band"] = df["hour"].map(_hour_band)
    df["is_peak"] = df["hour"].isin(PEAK_HOURS)
    df["weekday_num"] = df["scheduled_dep"].dt.weekday
    df["weekday"] = df["weekday_num"].map(dict(enumerate(WEEKDAYS)))
    df["airport"] = np.where(df["origin"] == "LUX", df["destination"], df["origin"])
    df["direction"] = np.where(df["origin"] == "LUX", "Outbound", "Inbound")
    df["flight_date"] = pd.to_datetime(df["flight_date"]).dt.date

    # Rotation context: position in the aircraft's day and inbound delay.
    df = df.sort_values(["tail", "scheduled_dep"]).reset_index(drop=True)
    grp = df.groupby(["flight_date", "tail"])
    df["leg_index"] = grp.cumcount() + 1
    df["prev_arr_delay_min"] = grp["arr_delay_min"].shift(1).fillna(0).clip(lower=0)
    df["attributed_delay_min"] = df[CAUSE_COLS].sum(axis=1)

    report.update(
        cancelled=int(df["cancelled"].sum()),
        missing_actual_time=int((df["dq_issue"] == "missing_actual_time").sum()),
        arrival_not_after_departure=int((df["dq_issue"] == "arrival_not_after_departure").sum()),
        rows_clean_total=int(len(df)),
        rows_used_for_kpis=int(df["operated"].sum()),
        share_rows_used_for_kpis=round(float(df["operated"].mean()), 4),
    )
    return df, report


def save_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


def load_clean(path: str | Path) -> pd.DataFrame:
    """Read the processed file back with correct dtypes (used by the dashboard)."""
    df = pd.read_csv(path, parse_dates=TIME_COLS)
    df["flight_date"] = pd.to_datetime(df["flight_date"]).dt.date
    for col in ("cancelled", "valid_for_kpi", "operated", "is_peak", "weather_warning"):
        df[col] = df[col].astype(bool)
    df["dq_issue"] = df["dq_issue"].fillna("")
    return df
