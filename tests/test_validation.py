"""Leakage and threshold-freezing tests for the recent-state features and the early-warning KRI."""
import numpy as np
import pandas as pd
import pytest

from src import kri, lags


def _flights(n=600, seed=0):
    rng = np.random.default_rng(seed)
    sched = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 6000, n)), unit="m")
    delay = rng.normal(10, 30, n)
    return pd.DataFrame({"origin": rng.choice(["A", "B"], n), "carrier": rng.choice(["x", "y"], n),
                         "scheduled_dep": sched, "actual_dep": sched + pd.to_timedelta(delay, unit="m"),
                         "dep_delay_min": delay})


@pytest.mark.parametrize("horizon", [0, 2])
def test_lag_features_ignore_the_future(horizon):
    df = _flights()
    base = lags.lag_features(df, horizon)
    for i in (50, 300, 550):
        ask = df.loc[i, "scheduled_dep"] - pd.Timedelta(hours=horizon)
        changed = df.copy()
        future = changed["actual_dep"] >= ask
        changed.loc[future, "dep_delay_min"] = 9999.0
        pd.testing.assert_series_equal(lags.lag_features(changed, horizon).loc[i], base.loc[i])


def test_lag_window_matches_brute_force():
    df = _flights()
    got = lags.lag_features(df)["airport_60_delay"]
    for i in (10, 200, 599):
        t = df.loc[i, "scheduled_dep"]
        m = (df.origin == df.origin[i]) & (df.actual_dep < t) & (df.actual_dep >= t - pd.Timedelta(minutes=60))
        want = df.loc[m, "dep_delay_min"].clip(-30, 300).mean() if m.any() else 0.0
        assert got[i] == pytest.approx(want)


def _events(days=80, seed=1):
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2020-01-01")
    rows = [(base + pd.Timedelta(days=d, hours=h), float(rng.random())) for d in range(days) for h in (8, 10, 15, 18)]
    e = pd.DataFrame(rows, columns=["time", "value"])
    e["known"] = e["time"]
    return e


def test_kri_indicator_ignores_the_afternoon_and_late_knowledge():
    e = _events()
    a = kri.daily_table(e)
    f = e.copy()
    f.loc[f.time.dt.hour >= 12, "value"] += 100
    pd.testing.assert_series_equal(kri.daily_table(f)["z"], a["z"])
    late = e.copy()
    hidden = late.time.dt.hour == 10
    late.loc[hidden, "known"] += pd.Timedelta(hours=6)
    b = late.copy()
    b.loc[hidden, "value"] += 100
    pd.testing.assert_series_equal(kri.daily_table(b)["z"], kri.daily_table(late)["z"])


def test_rule_is_frozen_from_training_data():
    t = kri.daily_table(_events())
    rule = kri.fit(t.iloc[:40])
    shifted = t.iloc[40:].assign(late=lambda d: d["late"] + 10)
    assert kri.fit(t.iloc[:40]) == rule
    assert kri.evaluate(shifted, rule, n_boot=20)["base_rate"] == 1.0
