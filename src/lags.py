"""Recent-state features: how late were departures that had ALREADY left when the forecast is made.

For a flight scheduled at t and a horizon h, only departures with actual_dep < t - h are used.
`tests/test_validation.py` proves that changing anything at or after that instant cannot change a feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _window_mean(obs_t, obs_v, ask_t, window):
    """Mean of obs_v with obs_t in [ask_t - window, ask_t) and the count; obs_t must be sorted."""
    cum = np.concatenate([[0.0], np.cumsum(obs_v)])
    lo = np.searchsorted(obs_t, ask_t - window, side="left")
    hi = np.searchsorted(obs_t, ask_t, side="left")
    n = hi - lo
    return np.where(n > 0, (cum[hi] - cum[lo]) / np.maximum(n, 1), 0.0), n


def lag_features(op: pd.DataFrame, horizon_h: float = 0.0) -> pd.DataFrame:
    out = pd.DataFrame(index=op.index)
    minute = np.timedelta64(1, "m")
    epoch = np.datetime64("2000-01-01")
    dep = (pd.to_datetime(op["actual_dep"]).to_numpy() - epoch) / minute
    ask = (pd.to_datetime(op["scheduled_dep"]).to_numpy() - epoch) / minute - 60 * horizon_h
    delay = np.clip(op["dep_delay_min"].to_numpy(float), -30, 300)     # caps single extreme values
    specs = [("airport_60", ["origin"], 60), ("airport_180", ["origin"], 180),
             ("carrier_180", ["origin", "carrier"], 180)]
    for name, keys, window in specs:
        mean, count = np.zeros(len(op)), np.zeros(len(op))
        for idx in op.groupby(keys, sort=False).indices.values():
            obs = idx[~np.isnan(dep[idx]) & ~np.isnan(delay[idx])]
            obs = obs[np.argsort(dep[obs], kind="stable")]
            mean[idx], count[idx] = _window_mean(dep[obs], delay[obs], ask[idx], window)
        out[f"{name}_delay"] = mean
        out[f"{name}_n"] = np.log1p(count)
    return out
