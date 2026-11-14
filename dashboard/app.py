"""Interactive dashboard. Run the pipeline first, then:  streamlit run dashboard/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import analysis, kpis
from src.config import Paths, load_config
from src.data_management import load_clean

st.set_page_config(page_title="Operational delay analysis", layout="wide")
cfg = load_config()
cost = cfg["cost"]["per_delay_minute_eur"]
paths = Paths()

if not paths.clean.exists():
    st.error("No processed data found. Run `python run_pipeline.py` first.")
    st.stop()


@st.cache_data
def load() -> pd.DataFrame:
    return load_clean(paths.clean)


df = load()
st.title("Operational delay analysis")
st.caption("Simulated data. Costs are illustrative assumptions from config.yaml.")

# Filters -------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    dmin, dmax = min(df["flight_date"]), max(df["flight_date"])
    date_range = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    cats = st.multiselect("Aircraft category", sorted(df["aircraft_category"].unique()), default=sorted(df["aircraft_category"].unique()))
    airports = st.multiselect("Airport", sorted(df["airport"].unique()), default=sorted(df["airport"].unique()))

if len(date_range) != 2:
    st.info("Select a start and an end date.")
    st.stop()
mask = (
    (df["flight_date"] >= date_range[0])
    & (df["flight_date"] <= date_range[1])
    & df["aircraft_category"].isin(cats)
    & df["airport"].isin(airports)
)
view = df[mask]
if view["operated"].sum() == 0:
    st.warning("No operated flights for this selection.")
    st.stop()

tab_overview, tab_causes, tab_routes, tab_daily, tab_recs = st.tabs(
    ["Overview", "Causes", "Airports & hours", "Daily review", "Recommendations"]
)

with tab_overview:
    o = kpis.overall_kpis(view, cost)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("OTP", f"{o['otp']:.1%}", f"{(o['otp'] - cfg['kpi']['otp_target']) * 100:+.1f} pts vs target")
    c2.metric("Operated flights", f"{o['flights_operated']:,}")
    c3.metric("Cancelled", f"{o['cancelled']:,}")
    c4.metric("Avg arrival delay", f"{o['avg_arr_delay_min']:.1f} min")
    c5.metric("Est. delay cost", f"EUR {o['delay_cost_eur']:,.0f}")
    daily = kpis.daily_kpis(view, cost).set_index("flight_date")
    st.subheader("OTP trend")
    st.line_chart(daily[["otp", "otp_7d"]].rename(columns={"otp": "Daily", "otp_7d": "7-day average"}) * 100)
    st.subheader("Delay cost per day (EUR)")
    st.bar_chart(daily["delay_cost_eur"])

with tab_causes:
    causes = kpis.cause_table(view, cost)
    st.subheader("Delay causes (Pareto)")
    st.bar_chart(causes.set_index("label")["cost_eur"])
    st.dataframe(
        causes.drop(columns=["cause"]).style.format(
            {"delay_minutes": "{:,.0f}", "cost_eur": "EUR {:,.0f}", "share_of_minutes": "{:.1%}", "cumulative_share_cost": "{:.1%}"}
        ),
        width="stretch",
    )

with tab_routes:
    left, right = st.columns(2)
    with left:
        st.subheader("OTP by airport")
        r = kpis.route_kpis(view, cost).sort_values("otp")
        st.bar_chart(r.set_index("airport")["otp"] * 100)
        st.dataframe(r.style.format({"otp": "{:.1%}", "avg_arr_delay_min": "{:.1f}", "p90_arr_delay_min": "{:.0f}", "delay_cost_eur": "EUR {:,.0f}"}), width="stretch")
    with right:
        st.subheader("OTP by scheduled departure hour")
        h = kpis.hourly_kpis(view, cost).set_index("hour")
        st.bar_chart(h["otp"] * 100)
        st.subheader("Peak vs off-peak")
        t = analysis.peak_vs_offpeak_test(view)
        st.write(
            f"Peak OTP **{t['otp_peak']:.1%}** vs off-peak **{t['otp_offpeak']:.1%}** "
            f"(chi-square p = {t['p_value']:.2g})."
        )

with tab_daily:
    day = st.selectbox("Day", sorted(view["flight_date"].unique(), reverse=True))
    d = view[view["flight_date"] == day]
    do = kpis.overall_kpis(d, cost)
    a, b, c = st.columns(3)
    a.metric("OTP", f"{do['otp']:.1%}")
    b.metric("Operated / cancelled", f"{do['flights_operated']} / {do['cancelled']}")
    c.metric("Est. delay cost", f"EUR {do['delay_cost_eur']:,.0f}")
    worst = kpis.operated(d).sort_values("arr_delay_min", ascending=False).head(10)
    st.subheader("Most delayed flights")
    st.dataframe(worst[["flight_no", "origin", "destination", "tail", "scheduled_dep", "arr_delay_min", "attributed_delay_min"]], width="stretch")

with tab_recs:
    rec_path = paths.outputs / "recommendations.csv"
    if rec_path.exists():
        recs = pd.read_csv(rec_path)
        st.caption("Scenario savings rank the actions; they are not forecasts (see config.yaml assumptions).")
        for r in recs.itertuples():
            with st.expander(f"{r.rank}. {kpis.CAUSE_LABELS[r.cause]}, {r.priority} priority, scenario saving EUR {r.est_saving_period_eur:,}"):
                st.write(r.finding)
                st.write(f"**Action:** {r.recommended_action}")
                st.write(f"**Owner:** {r.owner}")
    else:
        st.info("Run the pipeline to generate recommendations.")

st.download_button("Download filtered data (CSV)", view.to_csv(index=False), "flights_filtered.csv")
