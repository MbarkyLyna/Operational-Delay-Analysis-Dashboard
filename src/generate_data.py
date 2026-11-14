"""Synthetic flight-operations data generator.

IMPORTANT: this produces SIMULATED data. It mimics the *structure* of an airline
operations dataset (scheduled/actual times, delay-cause minutes, rotations that
propagate delay) so the whole analysis pipeline can run end to end. It contains
no real airline information. Swap in a real extract with the same columns to
analyse real operations (see README, "Using real data").
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

# Simplified delay-cause groups (loosely inspired by IATA delay-code families).
CAUSES = ["pax_baggage", "aircraft_ramp", "technical", "crew_flight_ops", "weather", "atc_airport"]

# cause -> (base probability per leg, median delay minutes, lognormal sigma)
CAUSE_PARAMS = {
    "pax_baggage": (0.10, 12, 0.6),
    "aircraft_ramp": (0.07, 10, 0.5),
    "technical": (0.05, 30, 0.8),
    "crew_flight_ops": (0.05, 20, 0.7),
    "weather": (0.01, 25, 0.7),
    "atc_airport": (0.06, 18, 0.6),
}
TECH_FACTOR = {"Turboprop": 1.4, "Regional jet": 1.0, "Narrowbody": 0.9}
PEAK_HOURS = set(range(7, 10)) | set(range(16, 19))


def _bad_weather_probability(month: int) -> float:
    return {12: 0.20, 1: 0.20, 2: 0.20, 6: 0.12, 7: 0.12, 8: 0.12}.get(month, 0.07)


def generate_flights(cfg: dict, seed: int | None = None, days: int | None = None) -> pd.DataFrame:
    """Return a raw (deliberately imperfect) flight table."""
    g = cfg["data"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    n_days = days or g["days"]
    dates = pd.date_range(g["start_date"], periods=n_days, freq="D")
    congested = set(g["congested_airports"])
    all_dest = sorted({d for spec in g["fleet"].values() for d in spec["routes"]})

    rows = []
    for day in dates:
        warning = bool(rng.random() < _bad_weather_probability(day.month))
        base = day.to_pydatetime()
        for cat, spec in g["fleet"].items():
            for t in range(spec["tails"]):
                tail = f"{cat[:2].upper()}{t + 1:02d}"
                clock = 6 * 60 + int(rng.integers(0, 60))
                prev_sched_arr: int | None = None
                prev_arr_delay = 0.0
                for rot in range(spec["rotations"]):
                    dest = str(rng.choice(sorted(spec["routes"])))
                    block = spec["routes"][dest]
                    for direction in (0, 1):
                        orig, dst = ("LUX", dest) if direction == 0 else (dest, "LUX")
                        sched_dep = clock
                        sched_arr = sched_dep + block
                        clock = sched_arr + spec["sched_turn_min"] + int(rng.integers(0, 15))
                        hour = sched_dep // 60
                        peak = 1.5 if hour in PEAK_HOURS else 1.0
                        cong = 1.6 if (orig in congested or dst in congested) else 1.0
                        flight_no = f"OP{100 + all_dest.index(dest) * 10 + rot * 2 + direction}"

                        cancelled = bool(rng.random() < (0.04 if warning else 0.008))
                        minutes = {c: 0 for c in CAUSES}
                        react = 0
                        dep_delay = arr_delay = 0
                        if not cancelled:
                            for c, (p, med, sig) in CAUSE_PARAMS.items():
                                p_eff = p
                                if c == "pax_baggage" and day.weekday() in (4, 6):
                                    p_eff *= 1.4
                                if c == "technical":
                                    p_eff *= TECH_FACTOR[cat]
                                if c == "weather":
                                    p_eff = 0.35 if warning else 0.01
                                if c == "atc_airport":
                                    p_eff *= peak * cong
                                if rng.random() < min(p_eff, 0.9):
                                    minutes[c] = int(round(rng.lognormal(np.log(med), sig)))
                            if prev_sched_arr is not None:
                                slack = sched_dep - prev_sched_arr - spec["min_turn_min"]
                                react = int(round(max(0.0, prev_arr_delay - slack) * rng.uniform(0.8, 1.0)))
                            dep_delay = sum(minutes.values()) + react + int(rng.integers(-5, 2))
                            arr_delay = dep_delay + int(np.clip(rng.normal(-4, 4), -15, 12))

                        row = {
                            "flight_date": base.strftime("%Y-%m-%d"),
                            "flight_no": flight_no,
                            "tail": tail,
                            "aircraft_category": cat,
                            "origin": orig,
                            "destination": dst,
                            "scheduled_dep": base + timedelta(minutes=sched_dep),
                            "scheduled_arr": base + timedelta(minutes=sched_arr),
                            "actual_dep": pd.NaT if cancelled else base + timedelta(minutes=sched_dep + dep_delay),
                            "actual_arr": pd.NaT if cancelled else base + timedelta(minutes=sched_arr + arr_delay),
                            "cancelled": cancelled,
                            "weather_warning": warning,
                            **{f"delay_min_{c}": v for c, v in minutes.items()},
                            "delay_min_reactionary": react,
                        }
                        rows.append(row)
                        prev_sched_arr = sched_arr
                        prev_arr_delay = 0.0 if cancelled else float(arr_delay)

    df = pd.DataFrame(rows)
    return _inject_quality_issues(df, rng)


def _inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add the kind of defects real operational extracts contain."""
    df = df.copy().reset_index(drop=True)
    operated_idx = df.index[~df["cancelled"]].to_numpy()

    miss = rng.choice(operated_idx, size=int(0.005 * len(df)), replace=False)
    df.loc[miss, "actual_arr"] = pd.NaT

    swap = rng.choice(np.setdiff1d(operated_idx, miss), size=int(0.002 * len(df)), replace=False)
    df.loc[swap, "actual_arr"] = df.loc[swap, "actual_dep"] - pd.Timedelta(minutes=20)

    messy = rng.choice(df.index.to_numpy(), size=int(0.005 * len(df)), replace=False)
    df.loc[messy, "flight_no"] = df.loc[messy, "flight_no"].str.lower().str.replace("op", "op ", regex=False)

    dup = df.sample(n=int(0.003 * len(df)), random_state=int(rng.integers(0, 10_000)))
    df = pd.concat([df, dup], ignore_index=True)

    for col in ("scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"):
        df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M")
    return df.sample(frac=1, random_state=1).reset_index(drop=True)
