import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_pipeline import main
from src import data_management as dm
from src import generate_data, kpis
from src.config import load_config

COST = {"Turboprop": 10, "Regional jet": 20, "Narrowbody": 30}


def _raw(rows):
    base = dict(
        flight_date="2026-01-01", flight_no="OP100", tail="TU01", aircraft_category="Turboprop",
        origin="LUX", destination="FRA", scheduled_dep="2026-01-01 08:00", scheduled_arr="2026-01-01 09:00",
        actual_dep="2026-01-01 08:00", actual_arr="2026-01-01 09:00", cancelled=False, weather_warning=False,
    )
    base.update({c: 0 for c in dm.CAUSE_COLS})
    return pd.DataFrame([{**base, **r} for r in rows])


def test_on_time_threshold_is_inclusive():
    raw = _raw([
        {"flight_no": "OP1", "actual_arr": "2026-01-01 09:15"},   # +15 -> on time
        {"flight_no": "OP2", "actual_arr": "2026-01-01 09:16"},   # +16 -> late
    ])
    df, _ = dm.clean_flights(raw, 15)
    assert kpis.otp(df) == pytest.approx(0.5)


def test_cleaning_removes_duplicates_and_flags_bad_rows():
    raw = _raw([
        {"flight_no": "OP1"},
        {"flight_no": " op 1 "},                                        # same flight after normalisation? different time -> kept
        {"flight_no": "OP1"},                                           # exact duplicate of first
        {"flight_no": "OP3", "actual_arr": None},                       # missing time
        {"flight_no": "OP4", "actual_arr": "2026-01-01 07:00"},         # arrival before departure
        {"flight_no": "OP5", "cancelled": True, "actual_dep": None, "actual_arr": None},
    ])
    df, report = dm.clean_flights(raw, 15)
    assert report["duplicates_removed"] >= 1
    assert report["missing_actual_time"] == 1
    assert report["arrival_not_after_departure"] == 1
    assert df["operated"].sum() == df["valid_for_kpi"].sum() - df["cancelled"].sum()
    assert df.loc[df["cancelled"], "arr_delay_min"].isna().all()


def test_delay_cost_uses_positive_delay_and_category_rate():
    df, _ = dm.clean_flights(_raw([
        {"flight_no": "OP1", "actual_arr": "2026-01-01 09:30"},                          # +30 min
        {"flight_no": "OP2", "actual_arr": "2026-01-01 08:50"},                          # early -> no cost
    ]), 15)
    assert kpis.delay_cost(df, COST).sum() == pytest.approx(30 * 10)


def test_rotation_context_is_derived():
    raw = _raw([
        {"flight_no": "OP1", "actual_arr": "2026-01-01 09:40"},
        {"flight_no": "OP2", "scheduled_dep": "2026-01-01 10:00", "scheduled_arr": "2026-01-01 11:00",
         "actual_dep": "2026-01-01 10:40", "actual_arr": "2026-01-01 11:40"},
    ])
    df, _ = dm.clean_flights(raw, 15)
    second = df[df["flight_no"] == "OP2"].iloc[0]
    assert second["leg_index"] == 2
    assert second["prev_arr_delay_min"] == pytest.approx(40)


def test_generator_is_reproducible_and_complete():
    cfg = load_config()
    a = generate_data.generate_flights(cfg, days=3)
    b = generate_data.generate_flights(cfg, days=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(dm.REQUIRED_COLUMNS) <= set(a.columns)


def test_pipeline_end_to_end(tmp_path):
    out = main(["--days", "20", "--base", str(tmp_path)])
    assert 0.3 < out["result"]["overall"]["otp"] < 1.0
    assert (tmp_path / "outputs" / "recommendations.md").exists()
    assert (tmp_path / "outputs" / "figures" / "otp_trend.png").exists()
    assert len(list((tmp_path / "outputs").glob("daily_review_*.md"))) == 1
    assert len(out["recs"]) == 7
