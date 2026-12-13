"""Build the raw flight table from REAL data: the `nycflights13` package.

Provenance (all real, none simulated):
  * flights   : U.S. Bureau of Transportation Statistics (BTS), Airline On-Time Performance Data.
                Every scheduled departure from JFK, LGA and EWR in calendar year 2013.
  * weather   : hourly surface observations (ASOS/METAR) at the three airports.
  * planes    : FAA aircraft registry (model of each tail number).
  * airports  : FAA airport list (IANA time zone of each airport).
The package is published on PyPI (`pip install nycflights13`); this module only reshapes it.

What the source does NOT contain (and this project therefore does not pretend to have):
  * delay-cause codes (carrier / weather / NAS / late-aircraft minutes),
  * the arriving legs into JFK/LGA/EWR, so rotations of an aircraft cannot be chained,
  * a cancelled-vs-diverted flag (a flight with no departure time is a cancellation; a flight that
    departed but has no arrival time is almost always a diversion and is flagged, not guessed).

Time handling: BTS publishes LOCAL clock times (the arrival in the DESTINATION's time zone).
Everything is converted to UTC here, and the source's own clock readings are kept
(`src_dep_clock`, `src_arr_clock`, `anchor_sched_dep_hour_utc`) so `src/timecheck.py` can verify the
conversion independently.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .tztools import hhmm_to_minutes as _hhmm_to_minutes
from .tztools import local_to_utc as _local_to_utc

# Time zones for the airports missing from the package's airport table (U.S. territories, fixed
# UTC-4 all year, IANA "America/Puerto_Rico"). This is a fact about those airports, not a tuning choice.
EXTRA_AIRPORT_TZ = {"BQN": "America/Puerto_Rico", "SJU": "America/Puerto_Rico",
                    "STT": "America/Puerto_Rico", "PSE": "America/Puerto_Rico"}

# FAA aircraft-model -> cost category used by the published Form 41 cost table (see config.yaml).
# Anything that is not an airliner family with a published cost row stays "Other".
_WIDEBODY = re.compile(r"^(74\d|76\d|77\d|78\d|A300|A310|A33\d|A34\d|A35\d|DC-10|MD-11|L-1011)", re.I)
_REGIONAL_JET = re.compile(r"^(EMB-1[3-9]\d|ERJ|EMBRAER|CL-600-2[BCDE]\d*|CRJ|RJ\d)", re.I)
_NARROWBODY = re.compile(r"^(717|73\d|75\d|A31\d|A32\d|BD-500|MD-8\d|MD-9\d|DC-9)", re.I)


def aircraft_category(model: pd.Series) -> pd.Series:
    m = model.fillna("").astype(str).str.strip()
    out = pd.Series("Other", index=m.index, dtype="object")
    out[m.str.match(_NARROWBODY)] = "Narrowbody"
    out[m.str.match(_WIDEBODY)] = "Widebody"
    out[m.str.match(_REGIONAL_JET)] = "Regional jet"
    out[m == ""] = "Unknown"          # tail number not in the FAA registry extract
    return out


def _load_package():
    """Read the package's CSV files directly. (`import nycflights13` needs `pkg_resources`, which recent
    setuptools releases no longer ship; the data files are all this project needs.)"""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    spec = importlib.util.find_spec("nycflights13")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("The real dataset comes from the `nycflights13` package: pip install nycflights13")
    data = Path(list(spec.submodule_search_locations)[0]) / "data"
    read = lambda name: pd.read_csv(data / name)       # noqa: E731
    return SimpleNamespace(flights=read("flights.csv.zip"), planes=read("planes.csv"),
                           airports=read("airports.csv"), weather=read("weather.csv"))


def build_raw(fetch_package=None) -> pd.DataFrame:
    """Return the raw flight table in the pipeline's schema (times in naive UTC, `YYYY-MM-DD HH:MM`)."""
    pkg = _load_package() if fetch_package is None else fetch_package
    f = pkg.flights.copy()
    planes = pkg.planes[["tailnum", "model"]].drop_duplicates("tailnum")
    ap = pkg.airports[["faa", "tzone"]].drop_duplicates("faa")
    tz_of = {**dict(zip(ap["faa"], ap["tzone"])), **EXTRA_AIRPORT_TZ}

    f = f.merge(planes, on="tailnum", how="left")
    date = pd.to_datetime(dict(year=f["year"], month=f["month"], day=f["day"]))
    f["origin_tz"] = f["origin"].map(tz_of)
    f["dest_tz"] = f["dest"].map(tz_of)
    if f["dest_tz"].isna().any():
        raise ValueError(f"No time zone for airports {sorted(f.loc[f['dest_tz'].isna(), 'dest'].unique())}")

    # Scheduled times: local wall clock -> UTC. The arrival date is not in the source: it is the first
    # local date for which the scheduled block time is positive (a flight never lasts a day or more).
    dep_local = date + pd.to_timedelta(_hhmm_to_minutes(f["sched_dep_time"]), unit="m")
    sched_dep = _local_to_utc(dep_local, f["origin_tz"])
    arr_min = _hhmm_to_minutes(f["sched_arr_time"])
    sched_arr = _local_to_utc(date + pd.to_timedelta(arr_min, unit="m"), f["dest_tz"])
    for _ in range(2):
        late = (sched_arr - sched_dep) <= pd.Timedelta(0)
        if not late.any():
            break
        shifted = _local_to_utc(date + pd.to_timedelta(arr_min, unit="m") + pd.Timedelta(days=1), f["dest_tz"])
        sched_arr = sched_arr.where(~late, shifted)

    cancelled = f["dep_time"].isna()
    # Actual times = scheduled + the BTS delay in minutes. BTS computes the delay on one airport's local
    # clock, so it is independent of the time zone; the UTC instants follow from it.
    actual_dep = sched_dep + pd.to_timedelta(f["dep_delay"], unit="m")
    actual_arr = sched_arr + pd.to_timedelta(f["arr_delay"], unit="m")
    actual_dep = actual_dep.where(~cancelled)
    actual_arr = actual_arr.where(~cancelled)

    # Real hourly weather at the origin (matched on the origin and the UTC hour of scheduled departure).
    w = pkg.weather[["origin", "time_hour", "temp", "wind_speed", "wind_gust", "precip", "visib", "pressure"]].copy()
    w["_hour"] = pd.to_datetime(w["time_hour"], utc=True).dt.tz_localize(None)
    w = w.drop_duplicates(["origin", "_hour"])
    f["_hour"] = pd.to_datetime(f["time_hour"], utc=True).dt.tz_localize(None)
    f = f.merge(w.drop(columns="time_hour"), on=["origin", "_hour"], how="left")

    fmt = "%Y-%m-%d %H:%M"
    out = pd.DataFrame(
        {
            "flight_date": date.dt.strftime("%Y-%m-%d"),          # local date at the origin
            "flight_no": f["carrier"].astype(str) + f["flight"].astype(str),
            "carrier": f["carrier"],
            "tail": f["tailnum"],
            "aircraft_model": f["model"],
            "aircraft_category": aircraft_category(f["model"]),
            "origin": f["origin"],
            "destination": f["dest"],
            "scheduled_dep": sched_dep.dt.strftime(fmt),
            "scheduled_arr": sched_arr.dt.strftime(fmt),
            "actual_dep": actual_dep.dt.strftime(fmt),
            "actual_arr": actual_arr.dt.strftime(fmt),
            "cancelled": cancelled,
            # FAA IFR visibility criterion: visibility below 3 statute miles at the origin that hour.
            "weather_warning": np.where(f["visib"].isna(), "", (f["visib"] < 3).map({True: "true", False: "false"})),
            "origin_tz": f["origin_tz"],
            "distance_mi": f["distance"],
            "air_time_min": f["air_time"],
            "visibility_mi": f["visib"], "precip_in": f["precip"], "wind_speed_kt": f["wind_speed"],
            "wind_gust_kt": f["wind_gust"], "temp_f": f["temp"], "pressure_mb": f["pressure"],
            # --- independent time anchors straight from the source (NOT used to build the times above)
            "src_dep_clock": f["dep_time"],                 # actual departure, origin-local HHMM
            "src_arr_clock": f["arr_time"],                 # actual arrival, DESTINATION-local HHMM
            "src_sched_dep_clock": f["sched_dep_time"],     # scheduled departure, origin-local HHMM
            "dest_tz": f["dest_tz"],
            "anchor_sched_dep_hour_utc": f["_hour"].dt.strftime(fmt),   # UTC hour published by the package
        }
    )
    return out
