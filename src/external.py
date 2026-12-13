"""Data this project did not author and did not see while it was built.

* nycflights23 (moderndive/nycflights23): the same three airports, calendar year 2023.
* IT service-desk incident log (ServiceNow extract, originally UCI dataset 498, CC BY 4.0,
  doi:10.24432/C57S4H; read from a third-party GitHub copy that lacks the SLA and resolution columns).

Both are downloaded from a PINNED commit into data/external/ (git-ignored) and verified by the loaders.
"""
from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import real_data
from .config import ROOT
from .tztools import hhmm_to_minutes, local_to_utc

CACHE = ROOT / "data" / "external"
N23_SHA = "ea09faf26385070c90d49c30fb016e3f2e87719f"
ITSM_SHA = "f30bd3247e4344c48076a76f93c445ce07ba256e"


def _fetch(repo: str, sha: str, wanted: list[str]) -> list[Path]:
    CACHE.mkdir(parents=True, exist_ok=True)
    out = [CACHE / Path(w).name for w in wanted]
    if all(p.exists() for p in out):
        return out
    tgz = CACHE / f"{sha}.tar.gz"
    urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{sha}", tgz)
    with tarfile.open(tgz) as tf:
        for member in tf.getmembers():
            for w, p in zip(wanted, out):
                if member.isfile() and member.name.endswith("/" + w):
                    p.write_bytes(tf.extractfile(member).read())
    tgz.unlink()
    missing = [p.name for p in out if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{repo}@{sha} does not contain {missing}")
    return out


def build_raw_2023() -> pd.DataFrame:
    """2023 flights in the pipeline's schema.

    This package does NOT follow the 2013 package's time convention: `flights.time_hour` is the LOCAL
    scheduled hour, while the hourly `weather` series behaves like UTC (mean temperature bottoms out at
    09:00 and peaks at 18:00-19:00, and the spring DST day has a 02:00 row). Joining the two on
    `time_hour`, as with 2013, would attach weather from 4-5 hours earlier. Here the join is on the UTC
    hour computed from the local scheduled time.
    """
    import pyreadr                                                    # only needed for this source

    names = ["flights", "weather", "planes", "airports"]
    files = _fetch("moderndive/nycflights23", N23_SHA, [f"data/{n}.rda" for n in names])
    t = {n: pyreadr.read_r(str(p))[n] for n, p in zip(names, files)}

    w = t["weather"].copy()
    utc = pd.to_datetime(w["time_hour"])
    coldest = int(w.groupby(utc.dt.hour)["temp"].mean().idxmin())
    if not 8 <= coldest <= 12:
        raise ValueError(f"weather time_hour no longer looks like UTC (coldest hour {coldest}); check the join")

    f = t["flights"].copy()
    tz = f["origin"].map(dict(zip(t["airports"]["faa"], t["airports"]["tzone"])))
    date = pd.to_datetime(dict(year=f["year"], month=f["month"], day=f["day"]))
    sched = local_to_utc(date + pd.to_timedelta(hhmm_to_minutes(f["sched_dep_time"]), unit="m"), tz)
    f["time_hour"] = sched.dt.floor("h")
    w["time_hour"] = utc
    for c in ("year", "month", "day"):
        f[c] = f[c].astype(int)
    pkg = SimpleNamespace(flights=f, weather=w, planes=t["planes"], airports=t["airports"])
    raw = real_data.build_raw(pkg)
    return raw.drop(columns="anchor_sched_dep_hour_utc")   # derived here, so not an independent anchor


def load_incidents() -> pd.DataFrame:
    """One row per incident: opening time, and whether it was ever handed to another group/analyst."""
    files = _fetch("heroorkrishna/Incident-Impact-Prediction", ITSM_SHA, ["train.csv.zip", "test.csv.zip"])
    d = pd.concat([pd.read_csv(p, usecols=["ID", "opened_time", "count_reassign"]) for p in files])
    g = d.groupby("ID").agg(opened=("opened_time", "first"), reassigned=("count_reassign", "max"))
    g["opened"] = pd.to_datetime(g["opened"], format="%d-%m-%Y %H:%M")
    return g.reset_index()
