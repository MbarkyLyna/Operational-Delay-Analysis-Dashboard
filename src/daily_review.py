"""Daily review of delays and operational performance (the 'morning check')."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import kpis
from .costs import load_rates, with_uncosted


def _as_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()


def _dominant_stage(row: pd.Series) -> str:
    """Where this flight's delay arose: before pushback or between departure and arrival."""
    g = max(row["dep_delay_min"], 0) if row["dep_delay_min"] == row["dep_delay_min"] else 0
    e = max(row["arr_delay_min"] - row["dep_delay_min"], 0) if row["dep_delay_min"] == row["dep_delay_min"] else 0
    if g <= 0 and e <= 0:
        return "none"
    return kpis.STAGE_LABELS["departure"] if g >= e else kpis.STAGE_LABELS["enroute"]


def _z(value: float, series: pd.Series) -> float | None:
    """z-score of today's value against the baseline days; None when it cannot be computed."""
    s = series.dropna()
    sd = s.std(ddof=1) if len(s) > 1 else 0.0
    if value != value or not sd or sd != sd:
        return None
    return float((value - s.mean()) / sd)


def _fmt_z(z: float | None) -> str:
    return "z = n/a" if z is None else f"z = {z:+.2f}"


def build_daily_review(df: pd.DataFrame, cfg: dict, review_date=None) -> tuple[str, dict]:
    cost = with_uncosted(load_rates(cfg), cfg)
    rv = cfg["daily_review"]
    z_flag = rv["z_flag"]
    review_date = _as_date(review_date) or max(df["flight_date"])
    day = df[df["flight_date"] == review_date]
    if day.empty:
        raise ValueError(f"No flights on {review_date}")

    # Baseline = the previous `history_days` CALENDAR days (not the previous N rows).
    start = review_date - timedelta(days=rv["history_days"])
    hist = df[(df["flight_date"] >= start) & (df["flight_date"] < review_date)]
    hist_daily = kpis.daily_kpis(hist, cost) if not hist.empty else pd.DataFrame(columns=["flight_date", "flights", "n_ontime", "otp", "delay_cost_usd", "flights_scheduled"])
    hist_daily = hist_daily[hist_daily["flights"] > 0]
    n_hist = len(hist_daily)
    enough = n_hist >= rv.get("min_history_days", 7)

    today = kpis.overall_kpis(day, cost)
    z_otp = _z(today["otp"], hist_daily["otp"]) if enough else None
    z_cost = _z(today["delay_cost_usd"], hist_daily["delay_cost_usd"]) if enough else None

    def flag(z: float | None, bad_if_high: bool) -> str:
        if z is None:
            return "no baseline"
        return "ABNORMAL" if (z > z_flag if bad_if_high else z < -z_flag) else "normal"

    # Binomial check: is today's on-time count unusual given the pooled baseline rate and today's volume?
    binom_p = None
    if enough and today["flights_operated"] > 0 and hist_daily["flights"].sum() > 0:
        p0 = float(hist_daily["n_ontime"].sum() / hist_daily["flights"].sum())
        k = int(round(today["otp"] * today["flights_operated"]))
        binom_p = float(stats.binomtest(k, today["flights_operated"], min(max(p0, 1e-9), 1 - 1e-9)).pvalue)

    same_wd = hist_daily[[d.weekday() == review_date.weekday() for d in hist_daily["flight_date"]]]
    warnings: list[str] = []
    if not enough:
        warnings.append(f"Only {n_hist} baseline day(s) with flights (minimum {rv.get('min_history_days', 7)}): no z-scores or abnormal flags.")
    med_sched = float(hist_daily["flights_scheduled"].median()) if n_hist else float("nan")
    if med_sched == med_sched and today["flights_scheduled"] < rv.get("incomplete_day_ratio", 0.5) * med_sched:
        warnings.append(
            f"Only {today['flights_scheduled']} flights scheduled vs a baseline median of {med_sched:.0f}: the extract for this day may be incomplete, treat the figures with caution."
        )
    if today["flights_operated"] == 0:
        warnings.append("No operated flight passed the data-quality checks today: no OTP can be computed.")
    if today["excluded_for_dq"]:
        warnings.append(f"{today['excluded_for_dq']} flight(s) excluded for data-quality reasons (OTP between {today['otp_worst_case']:.1%} and {today['otp_best_case']:.1%} if they are counted).")

    op = kpis.operated(day).copy()
    worst = op.sort_values(["arr_delay_min", "flight_no"], ascending=[False, True]).head(5)
    worst_rows = [
        {
            "flight": r["flight_no"],
            "route": f"{r['origin']}-{r['destination']}",
            "tail": r["tail"] if r.get("tail") else "n/a",
            "delay_min": int(round(r["arr_delay_min"])),
            "dominant_stage": _dominant_stage(r),
        }
        for _, r in worst.iterrows()
    ]
    stages = kpis.stage_table(day, cost)
    stages = stages[stages["cost_usd"] > 0]

    routes = kpis.route_kpis(day, cost)
    watch = routes[(routes["flights"] >= rv["watchlist_min_flights"]) & (routes["otp"] < rv["watchlist_otp_below"])]

    hd = rv["history_days"]
    otp_txt = f"**{today['otp']:.1%}**" if today["otp"] == today["otp"] else "n/a"
    base_txt = f"{hd}-day mean {hist_daily['otp'].mean():.1%} over {n_hist} days" if n_hist else "no baseline"
    lines = [
        f"# Daily operations review, {review_date:%A %d %B %Y}",
        "",
        "_Generated from the data extract named in the README (real BTS flights in the shipped configuration)._",
        "",
    ]
    if warnings:
        lines += ["## Warnings", *[f"- {w}" for w in warnings], ""]
    lines += [
        "## Headline",
        f"- Flights: {today['flights_scheduled']} scheduled, {today['flights_operated']} operated, {today['cancelled']} cancelled",
        f"- OTP: {otp_txt} ({base_txt}, {_fmt_z(z_otp)}, {flag(z_otp, False)})",
    ]
    if today["flights_operated"]:
        lines.append(f"  - 95% interval for today's OTP: {today['otp_ci_lo']:.1%} to {today['otp_ci_hi']:.1%} ({today['flights_operated']} flights; flight-level Wilson, optimistic because flights on one day share conditions)")
    if binom_p is not None:
        lines.append(f"  - Binomial check against the pooled baseline rate: p = {binom_p:.2g} (accounts for today's volume; the z-score does not)")
    if len(same_wd) >= 2:
        lines.append(f"  - Same weekday in the baseline: mean OTP {same_wd['otp'].mean():.1%} over {len(same_wd)} days")
    lines += [
        f"- Average arrival delay: {today['avg_arr_delay_min']:.1f} min, 90th percentile {today['p90_arr_delay_min']:.0f} min"
        if today["flights_operated"] else "- Average arrival delay: n/a",
        f"- Delay cost (published Form 41 rates, variable to total): USD {today['delay_cost_usd']:,.0f} to {today['delay_cost_usd_high']:,.0f} "
        f"({hd}-day mean of the variable bound USD {hist_daily['delay_cost_usd'].mean() if n_hist else float('nan'):,.0f}, {_fmt_z(z_cost)}, {flag(z_cost, True)}); "
        f"{today['cost_coverage']:.0%} of delay minutes have a published cost",
        "",
        "## Five most delayed flights",
        "| Flight | Route | Tail | Arrival delay (min) | Where the delay arose |",
        "|---|---|---|---|---|",
        *[f"| {w['flight']} | {w['route']} | {w['tail']} | {w['delay_min']} | {w['dominant_stage']} |" for w in worst_rows],
        "",
        "## Where today's delay arose (the source has no cause codes)",
        *[f"- {r.label}: USD {r.cost_usd:,.0f} ({r.delay_minutes:,.0f} min, {r.share_of_minutes:.0%} of delay minutes)" for r in stages.itertuples()],
        "",
        "## Watch list",
    ]
    if watch.empty:
        lines.append(f"- No airport with >= {rv['watchlist_min_flights']} flights and OTP below {rv['watchlist_otp_below']:.0%}.")
    else:
        lines += [f"- {r.airport}: OTP {r.otp:.0%} over {r.flights} flights" for r in watch.itertuples()]
    meta = {
        "date": str(review_date), "otp": today["otp"], "z_otp": z_otp, "z_cost": z_cost,
        "binomial_p": binom_p, "baseline_days": n_hist, "warnings": warnings,
    }
    return "\n".join(lines) + "\n", meta


def save_daily_review(text: str, review_date: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"daily_review_{review_date}.md"
    path.write_text(text, encoding="utf-8")
    return path
