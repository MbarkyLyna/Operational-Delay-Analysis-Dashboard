"""Daily review of delays and operational performance (the 'morning check')."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import kpis
from .data_management import CAUSE_COLS


def _dominant_cause(row: pd.Series) -> str:
    vals = row[CAUSE_COLS]
    if vals.max() <= 0:
        return "no attributed cause"
    return kpis.CAUSE_LABELS[vals.idxmax().replace("delay_min_", "")]


def build_daily_review(df: pd.DataFrame, cfg: dict, review_date: date | None = None) -> tuple[str, dict]:
    cost = cfg["cost"]["per_delay_minute_eur"]
    rv = cfg["daily_review"]
    review_date = review_date or max(df["flight_date"])
    day = df[df["flight_date"] == review_date]
    if day.empty:
        raise ValueError(f"No flights on {review_date}")

    hist = df[(df["flight_date"] < review_date)]
    hist_daily = kpis.daily_kpis(hist, cost).tail(rv["history_days"])
    today = kpis.overall_kpis(day, cost)

    def z(value: float, series: pd.Series) -> float:
        return float((value - series.mean()) / series.std(ddof=1)) if series.std(ddof=1) > 0 else 0.0

    z_otp = z(today["otp"], hist_daily["otp"])
    z_cost = z(today["delay_cost_eur"], hist_daily["delay_cost_eur"])
    flag = lambda v, bad_if_high: ("ABNORMAL" if (v > rv["z_flag"] if bad_if_high else v < -rv["z_flag"]) else "normal")

    op = kpis.operated(day).copy()
    worst = op.sort_values("arr_delay_min", ascending=False).head(5)
    worst_rows = [
        {
            "flight": r["flight_no"],
            "route": f"{r['origin']}-{r['destination']}",
            "tail": r["tail"],
            "delay_min": int(r["arr_delay_min"]),
            "dominant_cause": _dominant_cause(r),
        }
        for _, r in worst.iterrows()
    ]
    causes = kpis.cause_table(day, cost)
    causes = causes[causes["delay_minutes"] > 0].head(4)

    routes = kpis.route_kpis(day, cost)
    watch = routes[(routes["flights"] >= rv["watchlist_min_flights"]) & (routes["otp"] < rv["watchlist_otp_below"])]

    lines = [
        f"# Daily operations review, {review_date:%A %d %B %Y}",
        "",
        "_Generated from SIMULATED data; see README._",
        "",
        "## Headline",
        f"- Flights: {today['flights_scheduled']} scheduled, {today['flights_operated']} operated, {today['cancelled']} cancelled",
        f"- OTP: **{today['otp']:.1%}** (28-day mean {hist_daily['otp'].mean():.1%}, z = {z_otp:+.2f}, {flag(z_otp, False)})",
        f"- Average arrival delay: {today['avg_arr_delay_min']:.1f} min, 90th percentile {today['p90_arr_delay_min']:.0f} min",
        f"- Estimated delay cost: EUR {today['delay_cost_eur']:,.0f} (28-day mean EUR {hist_daily['delay_cost_eur'].mean():,.0f}, z = {z_cost:+.2f}, {flag(z_cost, True)})",
        "",
        "## Five most delayed flights",
        "| Flight | Route | Tail | Arrival delay (min) | Dominant cause |",
        "|---|---|---|---|---|",
        *[f"| {w['flight']} | {w['route']} | {w['tail']} | {w['delay_min']} | {w['dominant_cause']} |" for w in worst_rows],
        "",
        "## Main delay causes today",
        *[f"- {r.label}: {r.delay_minutes:,.0f} min over {r.flights_affected} flights (EUR {r.cost_eur:,.0f})" for r in causes.itertuples()],
        "",
        "## Watch list",
    ]
    if watch.empty:
        lines.append(f"- No airport with >= {rv['watchlist_min_flights']} flights and OTP below {rv['watchlist_otp_below']:.0%}.")
    else:
        lines += [f"- {r.airport}: OTP {r.otp:.0%} over {r.flights} flights" for r in watch.itertuples()]
    return "\n".join(lines) + "\n", {"date": str(review_date), "otp": today["otp"], "z_otp": z_otp, "z_cost": z_cost}


def save_daily_review(text: str, review_date: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"daily_review_{review_date}.md"
    path.write_text(text, encoding="utf-8")
    return path
