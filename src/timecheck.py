"""Time-zone consistency checks.

Why this exists: block times and delays are differences of timestamps, so a wrong time zone silently
corrupts them. Plausibility filters (negative block time, |delay| > 12 h) cannot see an offset that
is the same on every row. This module therefore uses two kinds of evidence:

1. ANCHOR checks (definitive when the data has them). Independent clock readings that were NOT used to
   build the timestamps are compared with the timestamps converted back to local time:
     * `anchor_sched_dep_hour_utc`  an independent UTC hour for the scheduled departure,
     * `src_sched_dep_clock`, `src_dep_clock`   origin-local HHMM readings (needs `origin_tz`),
     * `src_arr_clock`  destination-local HHMM reading (needs `dest_tz`).
   A constant offset shows up as a dominant non-zero difference and is reported in minutes.

2. BLIND checks (no anchor needed, but with limited sensitivity, measured in the report):
     * implied taxi time = actual block time - air time must be physically plausible per destination
       (catches an offset on one airport or on arrivals only),
     * scheduled block time vs. distance (a destination's median residual near a multiple of 60 minutes
       is the signature of a wrong zone at that airport),
     * the quietest local hours of departures must fall at night (catches large whole-file shifts only).

A whole-file shift of a few hours with NO anchor columns passes the blind checks: the report says which
checks could run, and `sensitivity` lists which simulated shifts the blind checks would have caught on
THIS extract.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tztools import clock_diff_minutes, clock_hhmm, utc_to_local

DEFAULTS = {
    "anchor_min_match": 0.995,        # share of rows whose derived clock equals the source clock (to the minute)
    "max_anchor_rows": 400_000,
    "taxi_median_min": [3, 60],       # plausible median (actual block - air time) per destination, minutes
    "taxi_min_flights": 100,
    "block_residual_flag_min": 40,    # |median residual| (minutes) that flags a destination
    "quiet_hours": [0, 5],            # local hours in which the quietest 3 h window of departures should start
    "strict": True,                   # a failed check stops the pipeline
}


def _status(ok: bool, warn: bool = False) -> str:
    return "pass" if ok else ("warn" if warn else "fail")


def _anchor_checks(df: pd.DataFrame, cfg: dict) -> list[dict]:
    res: list[dict] = []
    thr = cfg["anchor_min_match"]

    def add(name: str, diff_min: pd.Series, note: str):
        d = diff_min.dropna()
        if d.empty:
            res.append({"check": name, "status": "not_run", "note": "no usable rows"})
            return
        match = float((d == 0).mean())
        nz = d[d != 0]
        mode = float(nz.mode().iloc[0]) if len(nz) else 0.0
        mode_share = float((d == mode).mean()) if len(nz) else 0.0
        res.append({
            "check": name, "status": _status(match >= thr), "rows": int(len(d)), "match_share": round(match, 6),
            "dominant_nonzero_offset_min": mode, "dominant_nonzero_offset_share": round(mode_share, 6),
            "note": note + (f" Dominant offset of {mode:+.0f} min on {mode_share:.1%} of rows: a constant time-zone error."
                            if mode_share > 0.5 else ""),
        })

    if "anchor_sched_dep_hour_utc" in df:
        anchor = pd.to_datetime(df["anchor_sched_dep_hour_utc"], errors="coerce")
        diff = (df["scheduled_dep"].dt.floor("h") - anchor).dt.total_seconds() / 60
        add("scheduled departure vs independent UTC hour", diff,
            "scheduled_dep floored to the hour equals the source's UTC hour.")
    if "origin_tz" in df:
        for col, src in (("scheduled_dep", "src_sched_dep_clock"), ("actual_dep", "src_dep_clock")):
            if src in df:
                clock = clock_hhmm(utc_to_local(df[col], df["origin_tz"]))
                add(f"{col} (origin-local clock) vs {src}", clock_diff_minutes(clock, df[src]),
                    f"{col} converted to the origin's local time equals the source clock reading.")
    if "dest_tz" in df and "src_arr_clock" in df:
        clock = clock_hhmm(utc_to_local(df["actual_arr"], df["dest_tz"]))
        add("actual_arr (destination-local clock) vs src_arr_clock", clock_diff_minutes(clock, df["src_arr_clock"]),
            "actual_arr converted to the DESTINATION's local time equals the source clock reading.")
    return res


def _blind_checks(df: pd.DataFrame, cfg: dict, hub_flag: pd.Series | None = None) -> list[dict]:
    res: list[dict] = []
    op = df[df["actual_dep"].notna() & df["actual_arr"].notna()]

    if "air_time_min" in df and len(op):
        block = (op["actual_arr"] - op["actual_dep"]).dt.total_seconds() / 60
        taxi = block - pd.to_numeric(op["air_time_min"], errors="coerce")
        dest = op["destination"] if "destination" in op else pd.Series("all", index=op.index)
        med = taxi.groupby(dest).agg(["median", "size"])
        med = med[med["size"] >= cfg["taxi_min_flights"]]
        lo, hi = cfg["taxi_median_min"]
        bad = med[(med["median"] < lo) | (med["median"] > hi)]
        res.append({
            "check": "implied taxi time (actual block - air time) per destination",
            "status": _status(bad.empty), "airports_tested": int(len(med)), "airports_flagged": sorted(bad.index.astype(str)),
            "overall_median_min": round(float(taxi.median()), 1),
            "note": f"A destination whose median implied taxi time is outside [{lo}, {hi}] min suggests a time-zone error on that airport's arrivals.",
        })
    else:
        res.append({"check": "implied taxi time", "status": "not_run", "note": "needs air_time_min"})

    if "distance_mi" in df and len(op):
        blk = (op["scheduled_arr"] - op["scheduled_dep"]).dt.total_seconds() / 60
        dist = pd.to_numeric(op["distance_mi"], errors="coerce")
        ok = dist.notna() & blk.notna()
        if ok.sum() > 100 and dist[ok].nunique() > 2:
            coef = np.polyfit(dist[ok], blk[ok], 1)          # block ~ a + b * distance (robust enough: medians below)
            resid = (blk - np.polyval(coef, dist))[ok]
            dest = op.loc[ok.index[ok], "destination"]
            by = resid.groupby(dest).agg(["median", "size"])
            by = by[by["size"] >= cfg["taxi_min_flights"]]
            flag = by[by["median"].abs() >= cfg["block_residual_flag_min"]]
            near60 = flag[((flag["median"].abs() + 30) % 60 - 30).abs() <= 15]
            res.append({
                "check": "scheduled block time vs distance, per destination",
                "status": _status(len(near60) == 0, warn=len(flag) > 0),
                "airports_tested": int(len(by)), "airports_flagged": sorted(flag.index.astype(str)),
                "airports_with_hour_signature": sorted(near60.index.astype(str)),
                "note": "A median residual close to a multiple of 60 min at one airport is the signature of a wrong zone there; other flagged airports are usually just unusual routes (check them).",
            })
    else:
        res.append({"check": "scheduled block time vs distance", "status": "not_run", "note": "needs distance_mi"})

    if "origin_tz" in df:
        local = utc_to_local(df["scheduled_dep"], df["origin_tz"])
    else:
        local = df["scheduled_dep"]
    hours = local.dt.hour.dropna().astype(int)
    if len(hours) > 1000:
        cnt = np.bincount(hours, minlength=24).astype(float)
        win = np.array([cnt[(h + np.arange(3)) % 24].sum() for h in range(24)])
        start = int(np.argmin(win))
        lo, hi = cfg["quiet_hours"]
        res.append({
            "check": "quietest 3-hour window of scheduled departures falls at night",
            "status": _status(lo <= start <= hi), "quietest_window_start_local_hour": start,
            "note": "Only a large whole-file shift moves this window out of the night.",
        })
    return res


def _sensitivity(df: pd.DataFrame, cfg: dict, shifts=(-6, -3, -2, -1, 1, 2, 3, 6)) -> list[dict]:
    """Which whole-file shifts of ALL four timestamps would the blind checks (alone) have caught on this extract?"""
    out = []
    for h in shifts:
        d = df.copy()
        for c in ("scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"):
            d[c] = d[c] + pd.Timedelta(hours=h)
        flags = [r["check"] for r in _blind_checks(d, cfg) if r["status"] == "fail"]
        out.append({"shift_hours": h, "caught_by_blind_checks": bool(flags), "by": flags})
    return out


def check_time_consistency(df: pd.DataFrame, cfg: dict | None = None, with_sensitivity: bool = True) -> dict:
    """Run all applicable checks on the PARSED table (naive-UTC datetime columns)."""
    c = {**DEFAULTS, **(cfg or {})}
    d = df
    if len(d) > c["max_anchor_rows"]:
        d = d.sample(c["max_anchor_rows"], random_state=0)
    anchors = _anchor_checks(d, c)
    blind = _blind_checks(d, c)
    checks = anchors + blind
    failed = [x["check"] for x in checks if x["status"] == "fail"]
    report = {
        "timestamps_are": "naive UTC",
        "anchor_checks_run": len([x for x in anchors if x["status"] != "not_run"]),
        "checks": checks,
        "failed": failed,
        "verdict": "fail" if failed else ("pass_with_anchor" if any(x["status"] == "pass" for x in anchors) else "pass_blind_only"),
    }
    if report["verdict"] == "pass_blind_only":
        report["warning"] = ("No anchor column was available: only large whole-file time-zone shifts can be detected. "
                             "Confirm the zone of your export yourself.")
    if with_sensitivity and len(d) > 1000:
        report["blind_check_sensitivity"] = _sensitivity(d, c)
    return report
