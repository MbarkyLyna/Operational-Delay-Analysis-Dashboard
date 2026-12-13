"""Turn the measured findings into ranked, costed recommendations.

Nothing here rests on an assumed share. For every lever (see src/opportunity.py) the saving that can be
claimed is the MEASURED gap to the best-quartile peers, in minutes and in USD at the two published cost
bounds, with a day-bootstrap range, the noise floor already removed, and the probability that the lever
stays at the top of the ranking. Hotspots come from the day-matched, FDR-controlled test in
src/hotspots.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import hotspots as hs
from . import kpis

HOTSPOT_VIEW = {
    "carrier_normal": ("carrier", ["carrier"]),
    "carrier_adverse": ("arrival", ["carrier", "weather at origin"]),
    "schedule_load": ("arrival", ["schedule load", "time of day", "origin airport"]),
}


def _fmt_p(x: float) -> str:
    return "n/a" if x != x else f"{x:.2g}"


def _entity_text(ent: pd.DataFrame, name: str, top: int = 3) -> str:
    e = ent[ent["gap_minutes"] > 0].head(top)
    if e.empty:
        return "no single entity stands out"
    return ", ".join(f"{r[name]} ({r.share_of_gap:.0%})" for _, r in e.iterrows())


def build_recommendations(df: pd.DataFrame, result: dict, cfg: dict) -> pd.DataFrame:
    opp = result["opportunity"]
    raw = result["opportunity_raw"]
    n_days = kpis.operated(df)["flight_date"].nunique()
    avg_of = {"arrival": float(kpis.operated(df)["arr_delay_min"].clip(lower=0).mean())}
    rows = []
    for r in opp[opp["actionable"]].itertuples():
        lv = raw[r.lever]["lever"]
        ent = raw[r.lever]["entities"]
        gap_sig = r.gap_minutes_lo > 0
        hot_txt = ""
        if r.lever in HOTSPOT_VIEW:
            outcome, dims = HOTSPOT_VIEW[r.lever]
            outcome = "arrival"
            h = result["hotspots"][outcome]
            h = h[h["dimension"].isin(dims)]
            hot_txt = " Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): " + hs.describe(h, avg_of[outcome]) + "."
        ladder = raw[r.lever].get("strata_ladder", {})
        ladder_txt = ""
        if ladder:
            ladder_txt = " Controls ladder (gap in min; share of flights that have a valid benchmark): " + "; ".join(
                f"{n} {v['gap'][0]:,.0f} ({v['support']:.0%})" for n, v in ladder.items()
            ) + ". Flights without a valid benchmark are unmeasured, not shown to be zero; carriers that fly one aircraft type cannot be compared with same-type peers everywhere."
        finding = (
            f"{lv.label}: delay {r.gap_minutes:,.0f} min above the best-quartile peers "
            f"(95% range {r.gap_minutes_lo:,.0f} to {r.gap_minutes_hi:,.0f}; {r.share_of_delay_minutes:.1%} of all delay minutes; "
            f"{r.noise_floor_minutes_removed:,.0f} min of pure selection noise already removed, "
            f"{r.noise_floor_minutes_removed / max(r.gap_minutes + r.noise_floor_minutes_removed, 1):.0%} of the raw gap). "
            f"Largest contributors: {_entity_text(ent, lv.entity)}. "
            f"Benchmark sensitivity: {r.gap_minutes_q10:,.0f} min against the 10th percentile, {r.gap_minutes_q50:,.0f} min against the median."
            + ladder_txt + hot_txt
        )
        rows.append({
            "lever": r.lever, "label": lv.label, "finding": finding, "recommended_action": lv.action, "owner": lv.owner,
            "gap_minutes": round(r.gap_minutes), "gap_minutes_lo": round(r.gap_minutes_lo), "gap_minutes_hi": round(r.gap_minutes_hi),
            "gap_usd_variable_cost": round(r.gap_usd_low_bound), "gap_usd_variable_cost_lo": round(r.gap_usd_low_bound_lo),
            "gap_usd_variable_cost_hi": round(r.gap_usd_low_bound_hi), "gap_usd_total_cost": round(r.gap_usd_high_bound),
            "prob_rank1": round(float(r.prob_rank1), 3), "prob_top2": round(float(r.prob_top2), 3),
            "gap_distinguishable_from_zero": bool(gap_sig), "gap_at_median_benchmark": round(r.gap_minutes_q50),
            "annualised_gap_usd_variable_cost": round(r.annualised_gap_usd_low_bound) if r.annualised_gap_usd_low_bound == r.annualised_gap_usd_low_bound else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("gap_usd_variable_cost", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    out["benchmark_sensitive"] = out["gap_at_median_benchmark"] < 0.1 * out["gap_minutes"]
    # A gap that vanishes against the median benchmark is never "High": the ranking depends on the benchmark chosen.
    out["priority"] = np.where(~out["gap_distinguishable_from_zero"], "No measurable gap",
                               np.where(out["benchmark_sensitive"], "Medium (benchmark-dependent)",
                                        np.where((out["rank"] == 1) & (out["prob_rank1"] >= 0.6), "High", "Medium")))
    out.attrs["n_days"] = n_days
    return out


def to_markdown(recs: pd.DataFrame, result: dict, cfg: dict, report: dict | None = None) -> str:
    o, pt, tr, m = result["overall"], result["peak_test"], result["trend"], result["model"]
    thr = cfg["kpi"]["otp_threshold_min"]
    opp = result["opportunity"].set_index("lever")
    lines = [
        "# Recommendations to improve on-time performance and cost",
        "",
        "_Real data (BTS on-time records, see README). Costs are published Form 41 figures; savings are MEASURED gaps to peers, "
        "not assumed shares. They rank actions, they do not forecast results._",
        "",
        "## Context",
        f"- OTP over the period: **{o['otp']:.1%}** (95% interval {o['otp_ci_lo']:.1%} to {o['otp_ci_hi']:.1%}, {'day-clustered: flights on one day share conditions' if o.get('otp_ci_method') == 'day-clustered' else 'flight-level Wilson'}; on-time = arrival delay <= {thr} min), "
        f"{o['flights_operated']:,} operated flights. {o['excluded_for_dq']:,} flights were excluded for data-quality reasons: "
        f"if all had been late OTP would be {o['otp_worst_case']:.1%}, if all on time {o['otp_best_case']:.1%}.",
        f"- Completion factor {o['completion_factor']:.1%} ({o['cancelled']:,} cancellations; counted, not costed: no verified public cancellation cost). "
        f"Delay cost USD {o['delay_cost_usd']:,.0f} (published variable cost per block minute) to USD {o['delay_cost_usd_high']:,.0f} (published total cost); "
        f"{o['cost_coverage']:.0%} of delay minutes belong to aircraft with a published cost row, the rest are in minutes but not in dollars.",
    ]
    if "weather_exposure" in opp.index:
        w = opp.loc["weather_exposure"]
        lines.append(
            f"- Observed weather at the origin (low visibility or precipitation) explains {w['gap_minutes']:,.0f} excess delay minutes "
            f"({w['share_of_delay_minutes']:.1%} of all; 95% range {w['gap_minutes_lo']:,.0f} to {w['gap_minutes_hi']:,.0f}; USD {w['gap_usd_low_bound']:,.0f} to {w['gap_usd_high_bound']:,.0f}) "
            "versus matched normal-weather flights. Not an action; shown for scale."
        )
    st = result["stages"]
    if len(st):
        lines.append("- Where delay arises: " + "; ".join(f"{r.label} {r.share_of_cost:.0%} of cost" for r in st.itertuples()) + ". The source carries no delay-cause codes, so this is WHERE, not WHY.")
    if pt["p_value"] == pt["p_value"]:
        lines.append(
            f"- Peak hours OTP {pt['otp_peak']:.1%} vs {pt['otp_offpeak']:.1%} off-peak: difference {pt['diff_pts']:+.1f} pts "
            f"(day-bootstrap 95% interval {pt['diff_ci_lo']:+.1f} to {pt['diff_ci_hi']:+.1f}); standardised over airport x aircraft-category "
            f"{pt['adjusted_diff_pts']:+.1f} pts ({pt['adjusted_ci_lo']:+.1f} to {pt['adjusted_ci_hi']:+.1f}). "
            f"Naive chi-square p = {_fmt_p(pt['p_value'])} (treats flights as independent, so optimistic)."
        )
    if tr["slope_pts_per_30d"] == tr["slope_pts_per_30d"]:
        lines.append(
            f"- OTP trend: {tr['slope_pts_per_30d']:+.2f} points per 30 days (95% block-bootstrap interval "
            f"{tr['slope_ci_lo']:+.2f} to {tr['slope_ci_hi']:+.2f}; {'a trend is supported' if tr['significant'] else 'no trend can be claimed'})."
        )
    if m.get("available"):
        lines.append(
            f"- Delay-risk model (logistic regression), evaluated on the last days of the period (time-based split): AUC {m['auc_test']:.2f} "
            f"(95% interval {m['auc_ci_lo']:.2f} to {m['auc_ci_hi']:.2f}; without weather {m['auc_without_weather']:.2f}), "
            f"Brier skill vs prevalence-only baseline {m['brier_skill']:+.1%}, forward-chaining CV AUC {m['cv_auc_mean']:.2f}. "
            "Weather is the observed value, so a real forecast would do worse."
            + (" An AUC below 0.7 is weak discrimination: read the model as context, not as an early-warning or steering tool." if m["auc_test"] < 0.7 else "")
        )
        g = m.get("gbm")
        if g:
            lines.append(
                f"- Gradient-boosted challenger (same features and split): AUC {g['auc_test']:.2f} "
                f"(95% interval {g['auc_ci_lo']:.2f} to {g['auc_ci_hi']:.2f}), Brier skill {g['brier_skill']:+.1%}, "
                f"calibration error {g['calibration_error']:.3f} (logistic: {m['calibration_error']:.3f}). "
                f"A non-linear model adds {g['auc_test'] - m['auc_test']:+.2f} AUC."
            )
    else:
        lines.append(f"- Delay-risk model not fitted: {m.get('reason', 'unavailable')}.")
    if report:
        tc = report.get("time_check", {})
        lines.append(f"- Time-zone check: {tc.get('verdict', 'n/a')} ({tc.get('anchor_checks_run', 0)} anchor checks run). Timestamps are UTC.")
    lines += ["", "## Ranked actions", ""]
    for r in recs.itertuples():
        ann = (f" (annualised: USD {int(r.annualised_gap_usd_variable_cost):,})" if r.annualised_gap_usd_variable_cost == r.annualised_gap_usd_variable_cost else "")
        lines += [
            f"### {r.rank}. {r.label} (priority: {r.priority})",
            f"- **Finding:** {r.finding}",
            f"- **Action:** {r.recommended_action}",
            f"- **Owner:** {r.owner}",
            *([f"- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate."] if r.benchmark_sensitive else []),
            f"- **Measured gap:** {r.gap_minutes:,} delay minutes = USD {r.gap_usd_variable_cost:,} at the published variable cost{ann}, "
            f"USD {r.gap_usd_total_cost:,} at the published total cost. 95% range at variable cost USD {r.gap_usd_variable_cost_lo:,} to {r.gap_usd_variable_cost_hi:,}; "
            f"ranked first in {r.prob_rank1:.0%} and in the top two in {r.prob_top2:.0%} of bootstrap replicates.",
            "",
        ]
    lines += [
        "## How to read the numbers",
        "- **Gap, not forecast.** The gap is delay that comparable peers under the same observed conditions already avoid. Differences the data cannot see (fleet, gates, network structure) may explain part of it, and capturing a gap needs real operational change.",
        "- **Not additive.** The levers overlap (a carrier's slow turnarounds also show up inside the load comparison). Do not add the rows up.",
        f"- **Costs** are the FAA/BTS Form 41 published values (2018 USD), converted to {cfg['cost']['price_index'].get('target_year') or 2018} dollars with the BLS CPI-U ratio ({result['rates'].get('price_factor', 1):.4f}); the two bounds are the published variable and total cost per block minute.",
        "- **Annualisation** is only produced when the data covers at least "
        f"{cfg['opportunity'].get('min_days_for_annualisation', 300)} days, because delay is seasonal.",
        "",
    ]
    return "\n".join(lines)


def save(recs: pd.DataFrame, text: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    recs.to_csv(out_dir / "recommendations.csv", index=False)
    (out_dir / "recommendations.md").write_text(text, encoding="utf-8")
