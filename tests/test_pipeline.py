from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_management as dm, hotspots, kpis, opportunity, timecheck
from src.costs import load_rates, rate_series, with_uncosted
from tests.conftest import make_flights


# ---------------------------------------------------------------- costs (published figures)
def test_rates_are_block_hour_weighted_published_values(cfg):
    r = load_rates(cfg)
    rj = cfg["cost"]["form41_2018_per_block_hour"]["Regional jet"]
    hours = sum(x["block_hours"] for x in rj)
    assert r["low"]["Regional jet"] == pytest.approx(sum(x["variable"] * x["block_hours"] for x in rj) / hours / 60 * r["price_factor"])
    assert r["low"]["Narrowbody"] < r["high"]["Narrowbody"] < r["high"]["Widebody"]
    assert 50 < r["low"]["Narrowbody"] < 65           # about USD 56 per block minute in 2013 dollars


def test_unknown_category_is_an_error_not_a_zero(cfg, rates):
    df = pd.DataFrame({"aircraft_category": ["Narrowbody", "Zeppelin"]})
    with pytest.raises(ValueError, match="Zeppelin"):
        rate_series(df, rates)
    with pytest.raises(ValueError, match="Zeppelin"):
        dm.validate_categories(df, rates, set())


def test_declared_uncosted_category_is_nan_not_error(rates):
    df = pd.DataFrame({"aircraft_category": ["Narrowbody", "Unknown"]})
    r = rate_series(df, rates)
    assert r.iloc[0] > 0 and np.isnan(r.iloc[1])


# ---------------------------------------------------------------- data management
def test_clean_keeps_all_rows_and_flags_nothing_in_good_data(clean):
    df, rep = clean
    assert rep["rows_raw"] == len(df)
    assert rep["rows_excluded_for_dq"] == 0
    assert df["operated"].sum() + df["cancelled"].sum() == len(df)


def test_missing_required_column_is_reported(flights):
    with pytest.raises(ValueError, match="missing required columns"):
        dm.clean_flights(flights.drop(columns=["actual_arr"]), hub=["JFK"], rotations=False)


def test_departed_without_arrival_is_flagged_not_guessed(flights):
    f = flights.copy()
    i = f.index[~f["cancelled"]][0]
    f.loc[i, "actual_arr"] = None
    df, rep = dm.clean_flights(f, hub=["JFK"], rotations=False)
    assert rep["departed_without_arrival_time"] == 1
    assert df.loc[(df["dq_issue"] == "missing_actual_time"), "operated"].sum() == 0


def test_local_hour_uses_origin_time_zone(clean):
    df, _ = clean
    assert df["hour"].min() >= 6 and df["hour"].max() <= 21            # fixture departs 06-21 local; UTC hour would be 11-02


def test_stage_minutes_add_up_exactly(clean):
    op = kpis.operated(clean[0])
    st = kpis.stage_minutes(op)
    assert np.allclose(st.sum(axis=1), op["arr_delay_min"].clip(lower=0))
    assert (st >= 0).all().all()


def test_stage_cost_adds_up_to_total_cost(clean, rates):
    df, _ = clean
    assert kpis.stage_table(df, rates)["cost_usd"].sum() == pytest.approx(kpis.overall_kpis(df, rates)["delay_cost_usd"])


# ---------------------------------------------------------------- time-zone checks
def _raw(n=15):
    return make_flights(days=n)


@pytest.mark.parametrize("hours", [-6, -1, 1, 3])
def test_constant_offset_on_every_timestamp_is_caught_by_anchors(hours):
    f = _raw()
    for c in ("scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"):
        f[c] = (pd.to_datetime(f[c]) + pd.Timedelta(hours=hours)).dt.strftime("%Y-%m-%d %H:%M")
    with pytest.raises(ValueError, match="Time-zone consistency check FAILED"):
        dm.clean_flights(f, hub=["JFK"], rotations=False)


def test_offset_is_quantified_in_minutes():
    f = _raw()
    f["actual_arr"] = (pd.to_datetime(f["actual_arr"]) + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M")
    _, rep = dm.clean_flights(f, hub=["JFK"], rotations=False, time_check={"strict": False})
    arr = next(c for c in rep["time_check"]["checks"] if "src_arr_clock" in c["check"])
    assert arr["status"] == "fail" and arr["dominant_nonzero_offset_min"] == 60
    assert rep["time_check"]["verdict"] == "fail"


def test_wrong_destination_zone_is_caught_by_arrival_anchor():
    f = _raw()
    f.loc[f["destination"] == "ATL", "dest_tz"] = "America/Los_Angeles"      # one airport labelled with the wrong zone
    with pytest.raises(ValueError, match="src_arr_clock"):
        dm.clean_flights(f, hub=["JFK"], rotations=False, time_check={"anchor_min_match": 0.99})


def test_blind_check_catches_one_airport_with_shifted_arrivals():
    f = _raw().drop(columns=["anchor_sched_dep_hour_utc", "src_sched_dep_clock", "src_dep_clock", "src_arr_clock"])
    m = f["destination"] == "ATL"
    f.loc[m, "actual_arr"] = (pd.to_datetime(f.loc[m, "actual_arr"]) + pd.Timedelta(hours=2)).dt.strftime("%Y-%m-%d %H:%M")
    with pytest.raises(ValueError, match="implied taxi time"):
        dm.clean_flights(f, hub=["JFK"], rotations=False)


def test_no_anchor_means_a_warning_and_a_stated_blind_spot():
    f = _raw().drop(columns=["anchor_sched_dep_hour_utc", "src_sched_dep_clock", "src_dep_clock", "src_arr_clock"])
    _, rep = dm.clean_flights(f, hub=["JFK"], rotations=False)
    assert rep["time_check"]["verdict"] == "pass_blind_only"
    assert any("anchor" in w for w in rep["warnings"])
    assert "blind_check_sensitivity" in rep["time_check"]


def test_clean_extract_passes_with_anchors(clean):
    assert clean[1]["time_check"]["verdict"] == "pass_with_anchor"
    assert clean[1]["time_check"]["anchor_checks_run"] == 4


# ---------------------------------------------------------------- opportunity (benchmark gap)
def _lever():
    return opportunity.Lever("carrier", "carrier", "carrier", ["origin", "hour_band", "distance_band"], None, owner="x", action="y")


def _gap(df_raw, cfg, rates):
    df, _ = dm.clean_flights(df_raw, hub=["JFK"], rotations=False)
    op = kpis.operated(df)
    return opportunity.lever_opportunity(op, _lever(), rates, cfg["opportunity"], seed=1)


def test_planted_carrier_effect_is_measured(cfg, rates):
    res = _gap(make_flights(days=120, carrier_extra={"DD": 12.0}), cfg, rates)
    assert res["ci_lo"][0] > 0
    top = res["entities"].iloc[0]
    assert top["carrier"] == "DD" and top["share_of_gap"] > 0.5


def test_identical_carriers_have_no_measurable_gap(cfg, rates):
    res = _gap(make_flights(days=120, seed=3), cfg, rates)
    total = res["total_minutes"]
    assert res["point"][0] < 0.02 * total                 # after the noise floor is removed
    assert res["gross"][0] > res["point"][0]              # the floor was real and was removed


def test_gap_is_costed_between_the_two_published_bounds(cfg, rates):
    res = _gap(make_flights(days=120, carrier_extra={"DD": 12.0}), cfg, rates)
    assert 0 < res["point"][1] < res["point"][2]


# ---------------------------------------------------------------- hotspots
def _op(df_raw):
    df, _ = dm.clean_flights(df_raw, hub=["JFK"], rotations=False)
    op = kpis.operated(df).copy()
    op["pos_delay"] = op["arr_delay_min"].clip(lower=0)
    return op


def test_planted_airport_hotspot_found_and_day_shock_is_not_one(cfg):
    op = _op(make_flights(days=120, airport_extra={"DEN": 10.0}, day_shock_sd=15.0))
    h = hotspots.find_hotspots(op, "pos_delay", cfg["hotspots"] | {"min_flights": 100})
    flagged = h[h["hotspot"]]
    assert "DEN" in set(flagged["segment"])
    assert not (set(flagged["segment"]) & {"ATL", "ORD", "MIA", "DFW", "BOS"})


def test_no_hotspots_when_nothing_is_planted(cfg):
    op = _op(make_flights(days=120, seed=11, day_shock_sd=15.0))
    h = hotspots.find_hotspots(op, "pos_delay", cfg["hotspots"] | {"min_flights": 100})
    assert h["hotspot"].sum() <= 1


def test_new_test_has_more_power_than_the_old_one_and_keeps_its_size(cfg):
    op = _op(make_flights(days=150, per_day=300))
    hc = {**cfg["hotspots"], "min_flights": 100, "power_study": {"deltas_min": [0, 3, 6], "n_targets": 8}}
    ps = hotspots.power_study(op, hc, seed=1, by="destination", n_null=3)
    t = ps["table"].pivot(index="delta_min", columns="method", values="power")
    assert t.loc[0].max() <= 0.25                                   # nothing injected: (almost) nothing found
    assert t.loc[3, "fe"] >= t.loc[3, "legacy"] and t.loc[6, "fe"] >= t.loc[6, "legacy"]
    assert t.loc[6, "fe"] >= 0.7
    assert ps["null_rejection_rate"]["fe"] < 0.10                   # nominal 5%


def test_bh_qvalues_monotone():
    q = hotspots.bh_qvalues(np.array([0.001, 0.01, 0.02, 0.5]))
    assert (np.diff(q[np.argsort([0.001, 0.01, 0.02, 0.5])]) >= 0).all() and q.max() <= 1


# ---------------------------------------------------------------- real data (needs the nycflights13 package)
@pytest.fixture(scope="module")
def real():
    from src import real_data
    try:
        return real_data.build_raw()
    except ImportError:
        pytest.skip("nycflights13 package not installed")


def test_real_extract_has_the_published_size(real):
    assert len(real) == 336_776
    assert real["cancelled"].sum() == 8_255
    assert set(real["origin"]) == {"JFK", "LGA", "EWR"}


def test_real_extract_passes_every_anchor_check(real):
    df, rep = dm.clean_flights(real, hub=["JFK", "LGA", "EWR"], rotations=False)
    tc = rep["time_check"]
    assert tc["verdict"] == "pass_with_anchor" and not tc["failed"]
    for c in tc["checks"]:
        if "match_share" in c:
            assert c["match_share"] >= 0.999, c
    assert rep["share_rows_excluded_for_dq"] < 0.01


def test_real_extract_whole_file_shift_is_caught(real):
    f = real.sample(30_000, random_state=0).copy()
    for c in ("scheduled_dep", "scheduled_arr", "actual_dep", "actual_arr"):
        f[c] = (pd.to_datetime(f[c]) + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M")
    with pytest.raises(ValueError, match="Time-zone consistency check FAILED"):
        dm.clean_flights(f, hub=["JFK", "LGA", "EWR"], rotations=False)


def test_real_costs_cover_most_delay_minutes(real, cfg, rates):
    df, _ = dm.clean_flights(real, hub=["JFK", "LGA", "EWR"], rotations=False)
    assert 0.8 < kpis.cost_coverage(df, rates) < 1.0


def test_pipeline_runs_end_to_end_on_real_data(real, tmp_path):
    import run_pipeline
    out = run_pipeline.main(["--base", str(tmp_path), "--days", "45", "--skip-power-study"])
    assert (tmp_path / "outputs" / "recommendations.md").exists()
    assert (tmp_path / "outputs" / "tables" / "opportunity_gap.csv").exists()
    assert out["report"]["time_check"]["verdict"] == "pass_with_anchor"
    text = (tmp_path / "outputs" / "recommendations.md").read_text()
    assert "SIMULATED" not in text and "EUR" not in text


# ---------------------------------------------------------------- price index
def test_costs_are_deflated_with_the_published_cpi_ratio(cfg):
    import copy
    nominal = copy.deepcopy(cfg)
    nominal["cost"]["price_index"]["target_year"] = None
    f = 232.957 / 251.107
    a, b = load_rates(cfg), load_rates(nominal)
    assert a["price_factor"] == pytest.approx(f, rel=1e-9) and b["price_factor"] == 1.0
    for cat in b["low"]:
        assert a["low"][cat] == pytest.approx(b["low"][cat] * f, rel=1e-9)
        assert a["high"][cat] == pytest.approx(b["high"][cat] * f, rel=1e-9)


# ---------------------------------------------------------------- tail (aircraft) clustering
def test_two_way_test_equals_day_clustered_test_when_every_flight_has_its_own_tail():
    r = np.random.default_rng(1)
    n = 20000
    day = r.integers(0, 60, n)
    x = r.random(n) < 0.1
    y = r.exponential(10, n) + (day % 7) + 3 * x
    tab = hotspots.DayTable(day, np.where(x, "a", "b"), y)
    d, w = tab.contrasts(0)
    tw = hotspots.TwoWay(day, np.array([f"t{i}" for i in range(n)]), y)
    assert tw.p(x) == pytest.approx(hotspots.fe_cluster_p(d, w), rel=1e-6)


def test_delay_habits_of_a_few_aircraft_are_not_mistaken_for_a_segment_effect():
    """A carrier that owns only 12 aircraft, each with its own persistent delay level: day-clustered errors call it
    a hotspot (thousands of flights), aircraft-clustered errors see only 12 independent units."""
    op = _op(make_flights(days=150, per_day=300, seed=5))
    r = np.random.default_rng(2)
    m = (op["carrier"] == "DD").to_numpy()
    tails = [f"X{i}" for i in range(12)]
    habit = dict(zip(tails, r.normal(2.0, 8.0, 12)))
    op.loc[m, "tail"] = r.choice(tails, m.sum())
    op.loc[m, "pos_delay"] = op.loc[m, "pos_delay"] + op.loc[m, "tail"].map(habit)
    hc = {**cfg_hot(), "min_flights": 100}
    day_only = hotspots.segment_table(op, "pos_delay", "carrier", "fe").set_index("segment").loc["DD"]
    two_way = hotspots.segment_table(op, "pos_delay", "carrier", "fe2").set_index("segment").loc["DD"]
    assert day_only["p"] < 1e-6          # thousands of flights: looks decisive when only days are clustered
    assert two_way["p"] > 0.05           # 12 aircraft: not distinguishable from their own habits


def cfg_hot():
    from src.config import load_config
    return load_config()["hotspots"]


# ---------------------------------------------------------------- fleet-confounded carrier gap
def test_gap_that_is_only_fleet_mix_shrinks_when_aircraft_category_is_held_constant(cfg, rates):
    df, _ = dm.clean_flights(make_flights(days=120, seed=4), hub=["JFK"], rotations=False)
    op = kpis.operated(df).copy()
    r = np.random.default_rng(0)
    rj = np.where(op["carrier"] == "DD", r.random(len(op)) < 0.9, r.random(len(op)) < 0.1)
    op["aircraft_category"] = np.where(rj, "Regional jet", "Narrowbody")
    op["arr_delay_min"] = op["arr_delay_min"] + 10.0 * rj            # regional jets are slower, whoever flies them
    base = ["origin", "hour_band", "distance_band"]
    lv = opportunity.Lever("carrier", "carrier", "carrier", base + ["aircraft_category"], None, owner="x", action="y",
                           ladder=[("without aircraft category", base), ("with aircraft category (headline)", base + ["aircraft_category"])])
    res = opportunity.lever_opportunity(op, lv, rates, cfg["opportunity"], seed=1)
    lad = res["strata_ladder"]
    assert lad["without aircraft category"]["gap"][0] > 3 * lad["with aircraft category (headline)"]["gap"][0]
    assert 0 < lad["with aircraft category (headline)"]["support"] <= 1


# ---------------------------------------------------------------- day-clustered OTP interval
def test_day_clustered_otp_interval_is_wider_than_wilson_when_days_share_conditions():
    df = make_flights(days=60, per_day=300, seed=3, day_shock_sd=12.0)
    clean_df, _ = dm.clean_flights(df, hub=["JFK"], rotations=False)
    op = kpis.operated(clean_df)
    ci = kpis.day_clustered_otp_ci(op).iloc[0]
    n_on, n = int(op["is_ontime"].astype(float).sum()), len(op)
    wlo, whi = kpis.wilson_ci(n_on, n)
    assert ci["method"] == "day-clustered"
    assert (ci["hi"] - ci["lo"]) > 3 * (whi - wlo)          # strong day shocks: clustering must widen it a lot
    assert ci["lo"] < n_on / n < ci["hi"]


def test_day_clustered_interval_matches_wilson_scale_when_there_is_no_day_effect():
    df = make_flights(days=60, per_day=300, seed=4, day_shock_sd=0.0)
    clean_df, _ = dm.clean_flights(df, hub=["JFK"], rotations=False)
    op = kpis.operated(clean_df)
    ci = kpis.day_clustered_otp_ci(op).iloc[0]
    n_on, n = int(op["is_ontime"].astype(float).sum()), len(op)
    wlo, whi = kpis.wilson_ci(n_on, n)
    ratio = (ci["hi"] - ci["lo"]) / (whi - wlo)
    assert 0.7 < ratio < 1.5


def test_interval_falls_back_to_wilson_and_says_so_with_few_days(rates):
    df = make_flights(days=3, per_day=300, seed=5)
    clean_df, _ = dm.clean_flights(df, hub=["JFK"], rotations=False)
    o = kpis.overall_kpis(clean_df, rates)
    assert o["otp_ci_method"] == "wilson"
    assert o["otp_ci_lo"] == pytest.approx(o["otp_ci_wilson_lo"])


def test_group_kpis_use_the_clustered_interval(clean, rates):
    tbl = kpis.carrier_kpis(clean[0], rates)
    assert (tbl["otp_ci_method"] == "day-clustered").all()
    assert ((tbl["otp_ci_hi"] - tbl["otp_ci_lo"]) >= (tbl["otp_ci_wilson_hi"] - tbl["otp_ci_wilson_lo"]) * 0.7).all()
