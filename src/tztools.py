"""Time-zone helpers shared by the data builder, the cleaner and the consistency checks.

All pipeline timestamps are NAIVE UTC. Airport-local views are derived with IANA zones, which handle
daylight-saving time; ambiguous or non-existent local times become NaT instead of being guessed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _by_zone(values: pd.Series, tz: pd.Series):
    z = tz.where(tz.notna() & (tz.astype(str) != ""), "UTC")
    for zone, idx in z.groupby(z).groups.items():
        yield str(zone), idx


def local_to_utc(local_naive: pd.Series, tz: pd.Series) -> pd.Series:
    """Local wall clock -> naive UTC (per row zone). DST-ambiguous/non-existent times -> NaT."""
    out = pd.Series(pd.NaT, index=local_naive.index, dtype="datetime64[ns]")
    for zone, idx in _by_zone(local_naive, tz):
        loc = local_naive.loc[idx].dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        out.loc[idx] = loc.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    return out


def utc_to_local(utc_naive: pd.Series, tz: pd.Series) -> pd.Series:
    """Naive UTC -> naive local wall clock (per row zone)."""
    out = pd.Series(pd.NaT, index=utc_naive.index, dtype="datetime64[ns]")
    ok = utc_naive.notna()
    for zone, idx in _by_zone(utc_naive, tz):
        idx = idx.intersection(utc_naive.index[ok])
        if len(idx):
            out.loc[idx] = utc_naive.loc[idx].dt.tz_localize("UTC").dt.tz_convert(zone).dt.tz_localize(None).astype("datetime64[ns]")
    return out


def clock_hhmm(local_naive: pd.Series) -> pd.Series:
    """Local wall clock -> HHMM integer (midnight is 0). NaT -> NaN."""
    return (local_naive.dt.hour * 100 + local_naive.dt.minute).astype("float64")


def normalise_hhmm(s: pd.Series) -> pd.Series:
    """Source HHMM values: 2400 means midnight (0)."""
    v = pd.to_numeric(s, errors="coerce")
    return v.where(v != 2400, 0)


def hhmm_to_minutes(hhmm: pd.Series) -> pd.Series:
    v = pd.to_numeric(hhmm, errors="coerce")
    return (v // 100) * 60 + (v % 100)


def clock_diff_minutes(derived_hhmm: pd.Series, source_hhmm: pd.Series) -> pd.Series:
    """Signed difference derived - source on a 24 h clock, wrapped to (-720, 720] minutes."""
    d = hhmm_to_minutes(derived_hhmm) - hhmm_to_minutes(normalise_hhmm(source_hhmm))
    return ((d + 720) % 1440) - 720
