"""Turn the findings into ranked, costed recommendations."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import kpis

# cause -> (owner entity, proposed action)
ACTIONS = {
    "reactionary": (
        "Network planning / OCC",
        "Add turnaround buffer on rotations where late inbound aircraft propagate delay, and protect "
        "the first departures of the day; review tail assignment so tight rotations avoid delay-prone aircraft.",
    ),
    "pax_baggage": (
        "Ground handling / Customer services",
        "Review boarding-gate closure discipline and baggage-loading cut-offs, especially on Fridays and Sundays.",
    ),
    "aircraft_ramp": (
        "Ground handling",
        "Audit ramp handling steps (fuelling, catering, cleaning, loading) against planned turnaround times.",
    ),
    "technical": (
        "Maintenance / Engineering",
        "Check maintenance planning and spares for the most affected aircraft category; target recurring defects.",
    ),
    "crew_flight_ops": (
        "Crew planning / Flight operations",
        "Review crew check-in and rest-rule buffers and standby coverage on the affected rotations.",
    ),
    "atc_airport": (
        "Network planning / Slot coordination",
        "Re-time departures away from congested peak windows and congested airports where schedule allows.",
    ),
    "weather": (
        "OCC",
        "Use the weather-warning days to pre-plan contingency: extra buffers, standby aircraft and early passenger information.",
    ),
}


MIN_GROUP_FLIGHTS = 150   # ignore small segments: per-flight averages there are noise
MIN_RATIO = 1.25          # a segment must be 25% worse than average to be called a hotspot


def _hotspots(op: pd.DataFrame, col: str) -> str:
    """Describe where this cause is concentrated (only if it is clearly concentrated)."""
    avg = float(op[col].mean())
    parts = []
    for by, label, fmt in (
        ("aircraft_category", "aircraft category", str),
        ("hour_band", "time of day", str),
        ("airport", "airport", str),
        ("weekday", "weekday", str),
    ):
        g = op.groupby(by)[col].agg(["mean", "size"])
        g = g[g["size"] >= MIN_GROUP_FLIGHTS]
        if g.empty:
            continue
        top = g["mean"].idxmax()
        if avg > 0 and g.loc[top, "mean"] / avg >= MIN_RATIO:
            parts.append(f"{label} {fmt(top)} ({g.loc[top, 'mean']:.1f} vs {avg:.1f} min/flight on average)")
    return "; ".join(parts) if parts else "no segment stands out, the cause is spread evenly"


def build_recommendations(df: pd.DataFrame, result: dict, cfg: dict) -> pd.DataFrame:
    op = kpis.operated(df)
    ctrl = cfg["recommendations"]["controllability"]
    n_days = op["flight_date"].nunique()
    annual = 365 / n_days
    rows = []
    for c in result["causes"].itertuples():
        col = f"delay_min_{c.cause}"
        owner, action = ACTIONS[c.cause]
        saving = c.cost_eur * ctrl.get(c.cause, 0.0)
        finding = (
            f"{c.label} accounts for {c.share_of_minutes:.0%} of attributed delay minutes "
            f"({c.delay_minutes:,.0f} min, est. EUR {c.cost_eur:,.0f} over {n_days} days). "
            f"Hotspots: {_hotspots(op, col)}."
        )
        rows.append(
            {
                "cause": c.cause,
                "finding": finding,
                "recommended_action": action,
                "owner": owner,
                "assumed_addressable_share": ctrl.get(c.cause, 0.0),
                "est_saving_period_eur": round(saving),
                "est_saving_annualised_eur": round(saving * annual),
            }
        )
    out = pd.DataFrame(rows).sort_values("est_saving_period_eur", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    out["priority"] = ["High" if i < 3 else "Medium" if i < 5 else "Low" for i in out.index]
    return out


def to_markdown(recs: pd.DataFrame, result: dict, cfg: dict) -> str:
    o, pt, tr, m = result["overall"], result["peak_test"], result["trend"], result["model"]
    thr = cfg["kpi"]["otp_threshold_min"]
    lines = [
        "# Recommendations to improve on-time performance and cost",
        "",
        "_Based on SIMULATED data. Savings are scenario estimates built from the cost and "
        "addressable-share assumptions in `config.yaml`; they rank actions, they do not forecast results._",
        "",
        "## Context",
        f"- OTP over the period: **{o['otp']:.1%}** (on-time = arrival delay <= {thr} min), "
        f"{o['flights_operated']:,} operated flights, estimated delay cost EUR {o['delay_cost_eur']:,.0f}.",
        f"- Peak hours (07-09h, 16-18h) OTP {pt['otp_peak']:.1%} vs {pt['otp_offpeak']:.1%} off-peak "
        f"(chi-square p = {pt['p_value']:.2g}).",
        f"- OTP trend: {tr['slope_pts_per_30d']:+.2f} points per 30 days (p = {tr['p_value']:.2g}).",
        f"- Delay-risk model (logistic regression) AUC on held-out flights: {m['auc_test']:.2f}.",
        "",
        "## Ranked actions",
    ]
    for r in recs.itertuples():
        lines += [
            f"### {r.rank}. {kpis.CAUSE_LABELS[r.cause]} ({r.priority} priority)",
            f"- **Finding:** {r.finding}",
            f"- **Action:** {r.recommended_action}",
            f"- **Owner:** {r.owner}",
            f"- **Scenario saving:** EUR {r.est_saving_period_eur:,} over the period "
            f"(about EUR {r.est_saving_annualised_eur:,} per year), assuming {r.assumed_addressable_share:.0%} of this cause is addressable.",
            "",
        ]
    return "\n".join(lines)


def save(recs: pd.DataFrame, text: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    recs.to_csv(out_dir / "recommendations.csv", index=False)
    (out_dir / "recommendations.md").write_text(text, encoding="utf-8")
