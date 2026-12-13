"""Data management: parsing, validation, de-duplication and derived fields.

Design rule: a row is never silently dropped. Problems are flagged in `dq_issue`,
excluded from KPIs through `valid_for_kpi`, and counted in the data-quality report.
The only rows physically removed are exact duplicates (same flight, tail and
scheduled departure), and those are counted too.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .timecheck import check_time_consistency
from .tztools import utc_to_local

TIME_COLS = ["scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"]
ID_COLS = ["flight_no", "aircraft_category", "origin", "destination"]      # `tail` is added when rotations are used
DEFAULT_PEAK_HOURS = (7, 8, 9, 16, 17, 18)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DEFAULT_QUALITY = {"max_abs_delay_min": 1440, "max_block_min": 1440}
DISTANCE_BANDS = [(0, 500, "Short (<500 mi)"), (500, 1500, "Medium (500-1500 mi)"), (1500, 10**9, "Long (>1500 mi)")]

# Columns every extract needs. Optional columns unlock more analysis:
#   tail (rotations), carrier, weather_warning / visibility_mi / precip_in, distance_mi, air_time_min,
#   origin_tz / dest_tz (IANA zones; timestamps are UTC), and the time-zone anchor columns (see timecheck.py).
REQUIRED_COLUMNS = [
    "flight_date", "flight_no", "aircraft_category", "origin", "destination", *TIME_COLS, "cancelled",
]

_TRUE = {"true", "1", "1.0", "yes", "y", "t"}
_FALSE = {"false", "0", "0.0", "no", "n", "f"}


def check_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    check_columns(df)
    return df


def validate_categories(df: pd.DataFrame, rates: dict, uncosted: set[str] | None = None) -> None:
    """Fail loudly when a category has neither a published cost nor an explicit 'uncosted' declaration."""
    cats = set(df["aircraft_category"].dropna().astype(str).str.strip())
    cats.discard("")
    unknown = sorted(cats - set(rates["low"]) - set(uncosted or ()))
    if unknown:
        raise ValueError(
            f"Aircraft categories without a published cost in config.yaml: {unknown}. "
            "Add them under cost.form41_2018_per_block_hour or list them under cost.uncosted_categories."
        )


def _parse_bool(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (value, unrecognised). Unrecognised tokens (including NaN) are never guessed."""
    s = series.astype(str).str.strip().str.lower()
    is_true, is_false = s.isin(_TRUE), s.isin(_FALSE)
    return is_true, ~(is_true | is_false)


def _hour_band(hour) -> str:
    if pd.isna(hour):
        return "Unknown"
    if hour < 9:
        return "Early (<09h)"
    if hour < 16:
        return "Midday (09-15h)"
    return "Evening (16h+)"


def _as_list(x) -> list[str]:
    if x is None:
        return []
    return [str(v).strip().upper() for v in (x if isinstance(x, (list, tuple, set)) else [x])]


def clean_flights(
    raw: pd.DataFrame,
    otp_threshold_min: float = 15,
    hub: str | list[str] | None = None,
    peak_hours=None,
    quality: dict | None = None,
    rotations: bool = True,
    time_check: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return (clean table, data-quality report).

    hub: airport code(s) every flight must touch. None -> inferred as the most frequent code.
    peak_hours: scheduled-departure hours (origin-local when `origin_tz` is given) counted as peak.
    quality: thresholds `max_abs_delay_min` and `max_block_min`.
    rotations: True when the extract holds complete aircraft rotations (needs `tail`); False for
        departures-only extracts, where chaining legs would be wrong.
    time_check: options for `timecheck.check_time_consistency` (set `strict: false` to only warn).
    """
    check_columns(raw)
    q = {**DEFAULT_QUALITY, **(quality or {})}
    peak = set(DEFAULT_PEAK_HOURS if peak_hours is None else peak_hours)
    id_cols = ID_COLS + (["tail"] if rotations else [])
    if rotations and "tail" not in raw.columns:
        raise ValueError("Input data is missing required columns: ['tail'] (needed because rotations are used)")
    report: dict = {"rows_raw": int(len(raw))}
    warnings: list[str] = []
    df = raw.copy()
    if "tail" not in df.columns:
        df["tail"] = ""
    if "carrier" not in df.columns:
        df["carrier"] = df["flight_no"].astype(str).str.strip().str.upper().str[:2]

    # --- normalise text ----------------------------------------------------------
    for col in ID_COLS + ["tail"]:
        df[col] = df[col].astype(str).str.strip()
    df["flight_no"] = df["flight_no"].str.replace(r"\s+", "", regex=True).str.upper()
    for col in ("origin", "destination", "tail"):
        df[col] = df[col].str.upper()
    for col in ID_COLS + ["tail"]:
        df.loc[df[col].str.upper().isin({"", "NAN", "NONE", "NULL", "<NA>"}), col] = ""

    # --- parse ------------------------------------------------------------------
    raw_dep_text = df["scheduled_dep"].astype(str)
    for col in TIME_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["_date_parsed"] = pd.to_datetime(df["flight_date"], errors="coerce")
    df["cancelled"], bad_cancel = _parse_bool(df["cancelled"])
    if "weather_warning" in df.columns:
        df["weather_warning"], bad_weather = _parse_bool(df["weather_warning"])
        n_unknown_weather = int(bad_weather.sum())
        df["weather_unknown"] = bad_weather
        df.loc[bad_weather, "weather_warning"] = False
    else:
        df["weather_warning"], df["weather_unknown"], n_unknown_weather = False, True, int(len(df))
    report["weather_flag_missing_or_unrecognised"] = n_unknown_weather
    for c in ("origin_tz", "dest_tz"):
        if c in df.columns:
            df[c] = df[c].astype("object").where(df[c].notna(), "")

    # --- time-zone consistency (before anything is derived from the timestamps) -----
    tc = check_time_consistency(df, time_check)
    report["time_check"] = tc
    if tc["failed"] and (time_check or {}).get("strict", True):
        raise ValueError("Time-zone consistency check FAILED: " + "; ".join(tc["failed"]) +
                         ". Block times and delays would be wrong. See report['time_check'] / outputs/data_quality_report.json.")
    if tc["failed"]:
        warnings.append("time-zone consistency check failed: " + "; ".join(tc["failed"]))
    if tc.get("warning"):
        warnings.append(tc["warning"])

    # --- de-duplicate (keep the most complete copy) -----------------------------
    key_dep = df["scheduled_dep"].dt.strftime("%Y-%m-%d %H:%M").fillna(raw_dep_text)
    df["_key_dep"] = key_dep
    key = ["flight_date", "flight_no", "tail", "_key_dep", "origin", "destination"]
    dup_all = df.duplicated(subset=key, keep=False)
    if dup_all.any():
        grp = df[dup_all].groupby(key, dropna=False)[["actual_dep", "actual_arr", "cancelled"]]
        report["conflicting_duplicate_groups"] = int(grp.nunique(dropna=False).gt(1).any(axis=1).sum())
    else:
        report["conflicting_duplicate_groups"] = 0
    completeness = df["actual_dep"].notna().astype(int) + df["actual_arr"].notna().astype(int)
    df = df.assign(_complete=completeness).sort_values("_complete", ascending=False, kind="mergesort")
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="first").drop(columns=["_complete"])
    report["duplicates_removed"] = int(before - len(df))
    bad_cancel = bad_cancel.reindex(df.index)

    # --- hub ----------------------------------------------------------------------
    hubs = _as_list(hub)
    if not hubs:
        counts = pd.concat([df["origin"], df["destination"]]).replace("", np.nan).value_counts()
        hubs = [str(counts.index[0])] if len(counts) else [""]
        warnings.append(f"hub not configured: inferred '{hubs[0]}' as the most frequent airport")
    report["hub_used"] = hubs

    # --- delays (needed by the plausibility checks) -----------------------------
    df["dep_delay_min"] = (df["actual_dep"] - df["scheduled_dep"]).dt.total_seconds() / 60
    df["arr_delay_min"] = (df["actual_arr"] - df["scheduled_arr"]).dt.total_seconds() / 60
    df["sched_block_min"] = (df["scheduled_arr"] - df["scheduled_dep"]).dt.total_seconds() / 60

    # --- validation: first matching rule becomes the row's dq_issue -------------
    has_actual = df[["actual_dep", "actual_arr"]].notna().any(axis=1)
    missing_actual = ~df["cancelled"] & df[["actual_dep", "actual_arr"]].isna().any(axis=1)
    touches_hub = df["origin"].isin(hubs) | df["destination"].isin(hubs)
    checks = [
        ("unparseable_date_or_scheduled_time", df[["scheduled_dep", "scheduled_arr", "_date_parsed"]].isna().any(axis=1)),
        ("missing_identifier", (df[id_cols] == "").any(axis=1)),
        ("invalid_cancelled_flag", bad_cancel),
        ("scheduled_arrival_not_after_departure", df["sched_block_min"] <= 0),
        ("implausible_block_time", df["sched_block_min"] > q["max_block_min"]),
        ("cancelled_with_actual_times", df["cancelled"] & has_actual),
        ("route_not_touching_hub", ~touches_hub),
        ("missing_actual_time", missing_actual),
        ("arrival_not_after_departure", ~df["cancelled"] & ~missing_actual & (df["actual_arr"] <= df["actual_dep"])),
        (
            "implausible_delay",
            ~df["cancelled"] & (
                (df["dep_delay_min"].abs() > q["max_abs_delay_min"]) | (df["arr_delay_min"].abs() > q["max_abs_delay_min"])
            ),
        ),
    ]
    df["dq_issue"] = ""
    for name, mask in checks:
        df.loc[mask.fillna(False) & (df["dq_issue"] == ""), "dq_issue"] = name
    df["valid_for_kpi"] = df["dq_issue"] == ""
    df["operated"] = df["valid_for_kpi"] & ~df["cancelled"]

    df.loc[~df["operated"], ["dep_delay_min", "arr_delay_min"]] = np.nan
    df["is_ontime"] = np.where(df["operated"], df["arr_delay_min"] <= otp_threshold_min, np.nan)

    # --- derived fields: airport-LOCAL calendar and clock ---------------------------
    local_dep = utc_to_local(df["scheduled_dep"], df["origin_tz"]) if "origin_tz" in df.columns else df["scheduled_dep"]
    df["hour"] = local_dep.dt.hour
    df["hour_band"] = df["hour"].map(_hour_band)
    df["is_peak"] = df["hour"].isin(peak)
    df["weekday_num"] = local_dep.dt.weekday
    df["weekday"] = df["weekday_num"].map(dict(enumerate(WEEKDAYS)))
    df["month"] = local_dep.dt.month
    df["quarter"] = (df["month"] - 1) // 3 + 1
    at_hub_origin = df["origin"].isin(hubs)
    df["airport"] = np.where(at_hub_origin, df["destination"], df["origin"])
    df["direction"] = np.where(at_hub_origin, "Outbound", "Inbound")
    report["flight_date_differs_from_local_scheduled_dep"] = int(
        (df["_date_parsed"].dt.date != local_dep.dt.date)[df["_date_parsed"].notna() & local_dep.notna()].sum()
    )
    df["flight_date"] = df["_date_parsed"].dt.date
    df = df.drop(columns=["_date_parsed", "_key_dep"])

    if "distance_mi" in df.columns:
        d = pd.to_numeric(df["distance_mi"], errors="coerce")
        df["distance_band"] = "Unknown"
        for lo, hi, name in DISTANCE_BANDS:
            df.loc[(d >= lo) & (d < hi), "distance_band"] = name
    else:
        df["distance_band"] = "Unknown"
    if "visibility_mi" in df.columns:
        vis = pd.to_numeric(df["visibility_mi"], errors="coerce")
        pre = pd.to_numeric(df.get("precip_in", pd.Series(np.nan, index=df.index)), errors="coerce")
        df["weather_state"] = np.select([vis.isna(), vis < 3, pre > 0], ["Unknown", "Low visibility (<3 mi)", "Precipitation"], "Normal")
    else:
        df["weather_state"] = np.where(df["weather_unknown"], "Unknown", np.where(df["weather_warning"], "Low visibility (<3 mi)", "Normal"))
    # schedule load: scheduled departures (any status) at the same origin in the same local hour of the same day
    load_key = [df["origin"], local_dep.dt.normalize(), local_dep.dt.hour]
    df["origin_hour_load"] = df.groupby(load_key)["origin"].transform("size")
    df["load_level"] = "Medium"
    for o, idx in df.groupby("origin").groups.items():
        lv = df.loc[idx, "origin_hour_load"]
        lo_c, hi_c = lv.quantile([1 / 3, 2 / 3])
        df.loc[idx, "load_level"] = np.select([lv <= lo_c, lv > hi_c], ["Low", "High"], "Medium")

    # --- rotation context (only when the extract holds whole rotations) ---------------
    df = df.sort_values(["tail", "scheduled_dep"]).reset_index(drop=True) if rotations else df.sort_values("scheduled_dep").reset_index(drop=True)
    if rotations:
        grp = df.groupby(["flight_date", "tail"], dropna=False)
        df["leg_index"] = grp.cumcount() + 1
        prev_arr = grp["arr_delay_min"].shift(1)
        df["prev_leg_known"] = prev_arr.notna()
        df["prev_arr_delay_min"] = prev_arr.fillna(0).clip(lower=0)  # unknown previous leg counts as 0 (see prev_leg_known)
        df["rotation_break"] = (df["leg_index"] > 1) & (grp["destination"].shift(1) != df["origin"])
    report["rotations_used"] = bool(rotations)

    # --- report ---------------------------------------------------------------------
    counts = df.loc[df["dq_issue"] != "", "dq_issue"].value_counts().to_dict()
    excluded = int((~df["valid_for_kpi"]).sum())
    report.update(
        unparseable_scheduled_times_flagged=int(counts.get("unparseable_date_or_scheduled_time", 0)),
        cancelled=int(df["cancelled"].sum()),
        missing_actual_time=int(counts.get("missing_actual_time", 0)),
        departed_without_arrival_time=int((~df["cancelled"] & df["actual_dep"].notna() & df["actual_arr"].isna()).sum()),
        arrival_not_after_departure=int(counts.get("arrival_not_after_departure", 0)),
        dq_issue_counts={k: int(v) for k, v in counts.items()},
        rows_clean_total=int(len(df)),
        rows_excluded_for_dq=excluded,
        share_rows_excluded_for_dq=round(excluded / max(len(df), 1), 4),
        rows_used_for_kpis=int(df["operated"].sum()),
        share_rows_used_for_kpis=round(float(df["operated"].mean()) if len(df) else 0.0, 4),
        aircraft_category_counts={str(k): int(v) for k, v in df["aircraft_category"].value_counts().items()},
    )
    if rotations:
        report["rotation_breaks"] = int(df["rotation_break"].sum())
        if report["rotation_breaks"]:
            warnings.append(f"{report['rotation_breaks']} legs do not start where the previous leg of the aircraft ended")
    if report["share_rows_excluded_for_dq"] > 0.05:
        warnings.append(f"{report['share_rows_excluded_for_dq']:.1%} of rows excluded from KPIs for data-quality reasons")
    if report["flight_date_differs_from_local_scheduled_dep"]:
        warnings.append("flight_date differs from the airport-local scheduled departure date on some rows (check time zones / overnight flights)")
    if report["departed_without_arrival_time"]:
        warnings.append(f"{report['departed_without_arrival_time']} flights departed but have no arrival time (mostly diversions); they are excluded, not guessed")
    report["warnings"] = warnings
    return df, report


def save_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


def load_clean(path: str | Path) -> pd.DataFrame:
    """Read the processed file back with correct dtypes (used by the dashboard)."""
    df = pd.read_csv(path, parse_dates=TIME_COLS)
    df["flight_date"] = pd.to_datetime(df["flight_date"]).dt.date
    for col in ("cancelled", "valid_for_kpi", "operated", "is_peak", "weather_warning", "weather_unknown", "prev_leg_known", "rotation_break"):
        if col in df.columns:
            df[col] = df[col].astype(bool)
    df["dq_issue"] = df["dq_issue"].fillna("")
    for col in ("tail", "origin_tz", "dest_tz"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    return df
