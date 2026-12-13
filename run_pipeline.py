"""End-to-end pipeline: real data -> clean -> analyse -> daily review -> recommendations.

Usage:
    python run_pipeline.py                          # real BTS flights (needs: pip install nycflights13)
    python run_pipeline.py --input my_flights.csv   # your own extract (same columns, timestamps in UTC)
    python run_pipeline.py --year 2023 --base results_2023   # same airports, 2023 (requirements-validation.txt)
    python run_pipeline.py --days 60                # only the first 60 days of the data (quick run)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src import analysis, daily_review, data_management as dm, real_data, recommendations
from src.config import Paths, load_config
from src.costs import load_rates, with_uncosted


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--input", default=None, help="raw CSV to analyse instead of the real nycflights13 extract")
    ap.add_argument("--year", type=int, choices=[2013, 2023], default=2013, help="which public extract to analyse")
    ap.add_argument("--days", type=int, default=None, help="keep only the first N days of the data")
    ap.add_argument("--base", default=None, help="project output root (default: this folder)")
    ap.add_argument("--review-date", default=None, help="date of the daily review, YYYY-MM-DD (default: latest day in the data)")
    ap.add_argument("--skip-power-study", action="store_true", help="skip the (slower) hotspot power study")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = Paths(Path(args.base)) if args.base else Paths()
    paths.ensure()
    if args.year == 2023:
        cfg["cost"]["price_index"]["target_year"] = 2023
        cfg["cost"]["price_index"]["cpi_u_annual"][2023] = 304.702      # BLS CPI-U annual average
        cfg["data"]["source"] = "nycflights23"

    print("[1/6] Raw data")
    if args.input:
        raw = dm.load_raw(args.input)
        print(f"      loaded {len(raw):,} rows from {args.input}")
    else:
        if args.year == 2023:
            from src import external
            raw = external.build_raw_2023()
        else:
            raw = real_data.build_raw()
        raw.to_csv(paths.raw, index=False)
        print(f"      built {len(raw):,} real flights (BTS On-Time Performance via nycflights{str(args.year)[2:]}) -> {paths.raw}")
    if args.days:
        first = sorted(raw["flight_date"].astype(str).unique())[: args.days]
        raw = raw[raw["flight_date"].astype(str).isin(first)].copy()
        print(f"      keeping the first {len(first)} days ({len(raw):,} rows)")

    print("[2/6] Data management (cleaning, time-zone checks, derived fields)")
    rates = with_uncosted(load_rates(cfg), cfg)
    dm.validate_categories(raw, rates, set(cfg["cost"].get("uncosted_categories", [])))
    clean, report = dm.clean_flights(
        raw, cfg["kpi"]["otp_threshold_min"], hub=cfg["data"].get("hub"), peak_hours=cfg["data"].get("peak_hours"),
        quality=cfg.get("quality"), rotations=cfg["data"].get("rotations", True), time_check=cfg.get("time_check"),
    )
    clean.to_csv(paths.clean, index=False)
    dm.save_report(report, paths.outputs / "data_quality_report.json")
    tc = report["time_check"]
    print(f"      {report['rows_used_for_kpis']:,} of {report['rows_raw']:,} rows used for KPIs "
          f"({report['duplicates_removed']} duplicates removed, {report['missing_actual_time']} missing times)")
    print(f"      time-zone check: {tc['verdict']} ({tc['anchor_checks_run']} anchor checks)")
    for w in report["warnings"]:
        print(f"      WARNING: {w}")
    if report["rows_used_for_kpis"] == 0:
        raise ValueError("No operated flight passed the data-quality checks; see outputs/data_quality_report.json")

    print("[3/6] Delay analysis (KPIs, benchmark gaps, hotspot tests, risk model)")
    result = analysis.run_analysis(clean, cfg, with_power_study=not args.skip_power_study)
    analysis.save_tables(result, paths.tables)
    analysis.make_figures(result, cfg, paths.figures)
    o = result["overall"]
    print(f"      OTP {o['otp']:.1%} (95% CI {o['otp_ci_lo']:.1%}-{o['otp_ci_hi']:.1%}) | avg delay {o['avg_arr_delay_min']:.1f} min | "
          f"delay cost USD {o['delay_cost_usd']:,.0f} to {o['delay_cost_usd_high']:,.0f}")
    if not result["model"].get("available"):
        print(f"      risk model skipped: {result['model']['reason']}")

    print("[4/6] Daily review of the latest day")
    text, meta = daily_review.build_daily_review(clean, cfg, args.review_date)
    path = daily_review.save_daily_review(text, meta["date"], paths.outputs)
    print(f"      {path.name}: OTP {meta['otp']:.1%} (z = {'n/a' if meta['z_otp'] is None else format(meta['z_otp'], '+.2f')})")

    print("[5/6] Recommendations")
    recs = recommendations.build_recommendations(clean, result, cfg)
    recommendations.save(recs, recommendations.to_markdown(recs, result, cfg, report), paths.outputs)
    if len(recs):
        r0 = recs.iloc[0]
        print(f"      top action: {r0['label']} (measured gap USD {r0['gap_usd_variable_cost']:,} at variable cost)")

    print("[6/6] Done. Launch the dashboard with: streamlit run dashboard/app.py")
    return {"report": report, "result": result, "recs": recs}


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, ImportError) as exc:
        sys.exit(f"error: {exc}")
