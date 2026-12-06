"""Test fixtures.

The fixture below is NOT analysis data: it is a tiny labelled generator with a KNOWN ground truth (planted
carrier / airport effects, day-level shocks) that unit tests need in order to check that the statistics
find what was planted and nothing else. The project itself analyses only real flight records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.tztools import clock_hhmm, utc_to_local

AIRPORTS = ["ATL", "ORD", "MIA", "DFW", "BOS", "DEN", "LAX", "SEA"]
CARRIERS = ["AA", "BB", "CC", "DD"]


def make_flights(days: int = 60, per_day: int = 320, seed: int = 0, carrier_extra: dict | None = None,
                 airport_extra: dict | None = None, day_shock_sd: float = 8.0) -> pd.DataFrame:
    """Raw-schema table, January 2013 (no DST change), origin JFK (UTC-5), destinations in America/Chicago (UTC-6)."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    carrier = rng.choice(CARRIERS, n)
    dest = rng.choice(AIRPORTS, n)
    hour = rng.integers(6, 22, n)
    minute = rng.integers(0, 60, n)
    base = pd.Timestamp("2013-01-01") + pd.to_timedelta(day, unit="D")
    dep_local = base + pd.to_timedelta(hour * 60 + minute, unit="m")
    sched_dep = dep_local + pd.Timedelta(hours=5)                      # naive UTC
    sched_arr = sched_dep + pd.Timedelta(minutes=150)
    shock = rng.normal(0, day_shock_sd, days)[day]
    extra = np.array([(carrier_extra or {}).get(c, 0.0) for c in carrier]) + np.array([(airport_extra or {}).get(a, 0.0) for a in dest])
    dep_delay = np.round(-3 + shock + extra + rng.exponential(9, n))
    en_route = np.round(rng.normal(0, 6, n))
    arr_delay = dep_delay + en_route
    cancelled = rng.random(n) < 0.02
    act_dep = sched_dep + pd.to_timedelta(dep_delay, unit="m")
    act_arr = sched_arr + pd.to_timedelta(arr_delay, unit="m")
    df = pd.DataFrame({
        "flight_date": base.strftime("%Y-%m-%d"), "flight_no": [f"{c}{i % 900 + 100}" for i, c in enumerate(carrier)],
        "carrier": carrier, "tail": [f"N{i % 5000:04d}" for i in range(n)],
        "aircraft_category": rng.choice(["Narrowbody", "Regional jet"], n, p=[0.7, 0.3]),
        "origin": "JFK", "destination": dest,
        "scheduled_dep": sched_dep, "scheduled_arr": sched_arr, "actual_dep": act_dep, "actual_arr": act_arr,
        "cancelled": cancelled, "origin_tz": "America/New_York", "dest_tz": "America/Chicago",
        "distance_mi": 800.0, "air_time_min": 110.0,
    })
    df.loc[cancelled, ["actual_dep", "actual_arr"]] = pd.NaT
    # independent anchors, as the real extract has them
    df["anchor_sched_dep_hour_utc"] = df["scheduled_dep"].dt.floor("h")
    df["src_sched_dep_clock"] = clock_hhmm(utc_to_local(df["scheduled_dep"], df["origin_tz"]))
    df["src_dep_clock"] = clock_hhmm(utc_to_local(df["actual_dep"], df["origin_tz"]))
    df["src_arr_clock"] = clock_hhmm(utc_to_local(df["actual_arr"], df["dest_tz"]))
    fmt = "%Y-%m-%d %H:%M"
    for c in ("scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr", "anchor_sched_dep_hour_utc"):
        df[c] = df[c].dt.strftime(fmt)
    return df


@pytest.fixture(scope="session")
def flights():
    return make_flights()


@pytest.fixture(scope="session")
def cfg():
    from src.config import load_config
    c = load_config()
    c["opportunity"] = {**c["opportunity"], "bootstrap_n": 40, "repeats": 2, "null_permutations": 2, "min_cell_flights": 20}
    return c


@pytest.fixture(scope="session")
def clean(flights):
    from src import data_management as dm
    df, rep = dm.clean_flights(flights, hub=["JFK"], rotations=False)
    return df, rep


@pytest.fixture(scope="session")
def rates(cfg):
    from src.costs import load_rates, with_uncosted
    return with_uncosted(load_rates(cfg), cfg)
