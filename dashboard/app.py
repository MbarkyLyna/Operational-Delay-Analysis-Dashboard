"""Interactive dashboard. Run the pipeline first, then:  streamlit run dashboard/app.py

Optional environment variables:
    OPS_CONFIG   path to a config.yaml (default: the project one, same as run_pipeline.py --config)
    OPS_BASE     project root holding data/ and outputs/ (same as run_pipeline.py --base)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

# `width="stretch"` exists from Streamlit 1.49; older versions only know `use_container_width=True`
# (which newer versions deprecate), so pick the spelling the installed version supports.
_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _VER >= (1, 49) else {"use_container_width": True}

from src import analysis, daily_review, kpis
from src.config import Paths, load_config
from src.costs import load_rates, with_uncosted
from src.data_management import load_clean

st.set_page_config(page_title="Operational delay analysis", layout="wide")
cfg = load_config(os.environ.get("OPS_CONFIG"))
cost = with_uncosted(load_rates(cfg), cfg)
min_seg = cfg["kpi"].get("min_segment_flights", kpis.DEFAULT_MIN_SEGMENT)
paths = Paths(Path(os.environ["OPS_BASE"])) if os.environ.get("OPS_BASE") else Paths()

if not paths.clean.exists():
    st.error(f"No processed data found at {paths.clean}. Run `python run_pipeline.py` first.")
    st.stop()


@st.cache_data
def load(path: str, mtime: float) -> pd.DataFrame:
    """`mtime` is part of the cache key, so re-running the pipeline refreshes the dashboard."""
    return load_clean(path)


df_all = load(str(paths.clean), paths.clean.stat().st_mtime)
st.title("Operational delay analysis")
st.caption("Real BTS flight records (unless you ran your own extract). Costs are published FAA/Form 41 values in USD; opportunity figures are measured, not assumed.")

# Filters -------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    dmin, dmax = min(df_all["flight_date"]), max(df_all["flight_date"])
    date_range = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    all_cats, all_airports = sorted(df_all["aircraft_category"].unique()), sorted(df_all["airport"].unique())
    cats = st.multiselect("Aircraft category", all_cats, default=all_cats)
    airports = st.multiselect("Airport", all_airports, default=all_airports)

if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Select a start and an end date.")
    st.stop()
mask = (
    (df_all["flight_date"] >= date_range[0])
    & (df_all["flight_date"] <= date_range[1])
    & df_all["aircraft_category"].isin(cats)
    & df_all["airport"].isin(airports)
)
view = df_all[mask]
if view["operated"].sum() == 0:
    st.warning("No operated flights for this selection.")
    st.stop()

tab_overview, tab_causes, tab_routes, tab_daily, tab_recs, tab_dq = st.tabs(
    ["Overview", "Where delay arises", "Airports & hours", "Daily review", "Recommendations", "Data quality"]
)

with tab_overview:
    o = kpis.overall_kpis(view, cost)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("OTP", f"{o['otp']:.1%}", f"{(o['otp'] - cfg['kpi']['otp_target']) * 100:+.1f} pts vs target")
    c2.metric("Operated flights", f"{o['flights_operated']:,}")
    c3.metric("Cancelled", f"{o['cancelled']:,}")
    c4.metric("Avg arrival delay", f"{o['avg_arr_delay_min']:.1f} min")
    c5.metric("Delay cost (variable)", f"USD {o['delay_cost_usd']:,.0f}")
    st.caption(
        f"OTP 95% interval {o['otp_ci_lo']:.1%} to {o['otp_ci_hi']:.1%} ({'day-clustered' if o.get('otp_ci_method') == 'day-clustered' else 'flight-level, optimistic'}). Completion factor {o['completion_factor']:.1%}. "
        f"{o['excluded_for_dq']:,} flights excluded for data-quality reasons (OTP would be {o['otp_worst_case']:.1%} to {o['otp_best_case']:.1%} if counted)."
        + f" Delay cost runs from USD {o['delay_cost_usd']:,.0f} (published variable cost) to USD {o['delay_cost_usd_high']:,.0f} (published total cost); "
        f"{o['cost_coverage']:.0%} of delay minutes have a published cost. Cancellations are counted, not costed."
    )
    daily = kpis.daily_kpis(view, cost).set_index("flight_date")
    st.subheader("OTP trend")
    st.line_chart(daily[["otp", "otp_7d"]].rename(columns={"otp": "Daily", "otp_7d": "7-day pooled"}) * 100)
    st.subheader("Delay cost per day (USD, variable cost)")
    st.bar_chart(daily["delay_cost_usd"])

with tab_causes:
    stages = kpis.stage_table(view, cost)
    st.subheader("Where delay arises")
    st.caption("The source has no delay-cause codes. Each flight's delay is split between what it had at departure and what it gained or lost "
               "in the air and at arrival; the rows add up to the total delay cost.")
    st.bar_chart(stages.set_index("label")["cost_usd"])
    st.dataframe(stages.drop(columns=["stage"]).style.format(
        {"delay_minutes": "{:,.0f}", "cost_usd": "USD {:,.0f}", "cost_usd_high": "USD {:,.0f}", "share_of_cost": "{:.1%}", "share_of_minutes": "{:.1%}"}), **STRETCH)
    st.subheader("Observed weather at the origin")
    wt = kpis.weather_table(view, cost, min_seg)
    st.dataframe(wt[["weather_state", "flights", "otp", "avg_arr_delay_min", "delay_cost_usd"]].style.format(
        {"otp": "{:.1%}", "avg_arr_delay_min": "{:.1f}", "delay_cost_usd": "USD {:,.0f}"}), **STRETCH)
    opp_path = paths.tables / "opportunity_gap.csv"
    if opp_path.exists():
        st.subheader("Measured gap to the best-quartile peers (whole period, from the pipeline)")
        st.dataframe(pd.read_csv(opp_path)[["label", "actionable", "gap_minutes", "gap_minutes_lo", "gap_minutes_hi", "gap_usd_low_bound", "gap_usd_high_bound", "share_of_delay_minutes"]].style.format(
            {"gap_minutes": "{:,.0f}", "gap_minutes_lo": "{:,.0f}", "gap_minutes_hi": "{:,.0f}", "gap_usd_low_bound": "USD {:,.0f}", "gap_usd_high_bound": "USD {:,.0f}", "share_of_delay_minutes": "{:.1%}"}), **STRETCH)

with tab_routes:
    left, right = st.columns(2)
    fmt = {"otp": "{:.1%}", "otp_ci_lo": "{:.1%}", "otp_ci_hi": "{:.1%}", "avg_arr_delay_min": "{:.1f}",
           "p90_arr_delay_min": "{:.0f}", "delay_cost_usd": "USD {:,.0f}", "delay_cost_usd_high": "USD {:,.0f}"}
    with left:
        st.subheader("OTP by destination airport")
        r = kpis.route_kpis(view, cost, min_seg).sort_values("otp")
        if r["low_sample"].any():
            st.caption(f"Airports with fewer than {min_seg} flights are marked low_sample: their OTP is too noisy to rank.")
        st.bar_chart(r.set_index("airport")["otp"] * 100)
        st.dataframe(r.drop(columns=["n_ontime"]).style.format(fmt), **STRETCH)
    with right:
        st.subheader("OTP by scheduled departure hour")
        h = kpis.hourly_kpis(view, cost, min_seg).set_index("hour")
        st.bar_chart(h["otp"].where(~h["low_sample"]) * 100)
        if h["low_sample"].any():
            st.caption(f"Hours with fewer than {min_seg} flights are hidden from the chart.")
        st.subheader("Peak vs off-peak")
        t = analysis.peak_vs_offpeak_test(view, cfg.get("analysis", {}).get("bootstrap_n", 300), cfg["seed"])
        if t["p_value"] == t["p_value"]:
            st.write(
                f"Peak OTP **{t['otp_peak']:.1%}** vs off-peak **{t['otp_offpeak']:.1%}**: difference {t['diff_pts']:+.1f} pts "
                f"(95% interval {t['diff_ci_lo']:+.1f} to {t['diff_ci_hi']:+.1f}); standardised over airport x category "
                f"{t['adjusted_diff_pts']:+.1f} pts ({t['adjusted_ci_lo']:+.1f} to {t['adjusted_ci_hi']:+.1f})."
            )
            st.caption(f"Naive chi-square p = {t['p_value']:.2g} treats flights as independent and is optimistic; rely on the intervals.")
        else:
            st.info("Not enough peak and off-peak flights in this selection.")

with tab_daily:
    day = st.selectbox("Day", sorted(view["flight_date"].unique(), reverse=True))
    st.caption("The review is computed on the full dataset (not the sidebar filters) so the baseline is meaningful.")
    try:
        text, _ = daily_review.build_daily_review(df_all, cfg, day)
        st.markdown(text)
    except ValueError as exc:
        st.info(str(exc))
    d = view[view["flight_date"] == day]
    worst = kpis.operated(d).sort_values("arr_delay_min", ascending=False).head(10)
    st.subheader("Most delayed flights (filtered selection)")
    st.dataframe(worst[["flight_no", "origin", "destination", "tail", "scheduled_dep", "dep_delay_min", "arr_delay_min"]], **STRETCH)

with tab_recs:
    rec_path = paths.outputs / "recommendations.csv"
    if rec_path.exists():
        recs = pd.read_csv(rec_path)
        st.caption("Computed by the pipeline on ALL data (sidebar filters do not apply). Gaps are measured against the best-quartile peers; "
                   "they rank the actions, are not forecasts and overlap, so they are not additive.")
        for r in recs.itertuples():
            with st.expander(
                f"{r.rank}. {r.label}, priority: {r.priority}, measured gap USD {r.gap_usd_variable_cost:,} "
                f"(95% range {r.gap_usd_variable_cost_lo:,} to {r.gap_usd_variable_cost_hi:,}; USD {r.gap_usd_total_cost:,} at total cost)"
            ):
                st.write(r.finding)
                st.write(f"**Action:** {r.recommended_action}")
                st.write(f"**Owner:** {r.owner}")
                st.write(f"Ranked first in {r.prob_rank1:.0%} of bootstrap replicates.")
    else:
        st.info("Run the pipeline to generate recommendations.")

with tab_dq:
    rep_path = paths.outputs / "data_quality_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        for w in rep.get("warnings", []):
            st.warning(w)
        tc = rep.get("time_check", {})
        st.subheader(f"Time-zone check: {tc.get('verdict', 'n/a')}")
        if tc.get("checks"):
            st.dataframe(pd.DataFrame(tc["checks"])[["check", "status", "match_share", "note"]], **STRETCH)
        st.json({k: v for k, v in rep.items() if k != "time_check"})
    else:
        st.info("Run the pipeline to generate the data-quality report.")
    flagged = df_all[df_all["dq_issue"] != ""]
    st.subheader(f"Flagged rows ({len(flagged):,})")
    st.dataframe(flagged[["flight_date", "flight_no", "origin", "destination", "scheduled_dep", "dq_issue"]].head(500), **STRETCH)

st.download_button("Download filtered data (CSV)", view.to_csv(index=False), "flights_filtered.csv", mime="text/csv")
