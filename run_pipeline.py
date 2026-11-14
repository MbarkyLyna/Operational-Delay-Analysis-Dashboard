"""End-to-end pipeline: generate -> clean -> analyse -> daily review -> recommendations.

Usage:
    python run_pipeline.py                      # simulated data, default config
    python run_pipeline.py --input my_flights.csv   # your own extract (same columns)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src import analysis, daily_review, data_management as dm, generate_data, recommendations
from src.config import Paths, load_config


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--input", default=None, help="raw CSV to analyse instead of simulated data")
    ap.add_argument("--days", type=int, default=None, help="number of simulated days")
    ap.add_argument("--base", default=None, help="project output root (default: this folder)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    paths = Paths(Path(args.base)) if args.base else Paths()
    paths.ensure()

    print("[1/6] Raw data")
    if args.input:
        raw = dm.load_raw(args.input)
        print(f"      loaded {len(raw):,} rows from {args.input}")
    else:
        raw = generate_data.generate_flights(cfg, days=args.days)
        raw.to_csv(paths.raw, index=False)
        print(f"      simulated {len(raw):,} rows -> {paths.raw}")

    print("[2/6] Data management (cleaning, validation, derived fields)")
    clean, report = dm.clean_flights(raw, cfg["kpi"]["otp_threshold_min"])
    clean.to_csv(paths.clean, index=False)
    dm.save_report(report, paths.outputs / "data_quality_report.json")
    print(f"      {report['rows_used_for_kpis']:,} of {report['rows_raw']:,} rows used for KPIs "
          f"({report['duplicates_removed']} duplicates removed, "
          f"{report['missing_actual_time']} missing times, "
          f"{report['arrival_not_after_departure']} inconsistent times flagged)")

    print("[3/6] Delay analysis (KPIs, statistical tests, risk model)")
    result = analysis.run_analysis(clean, cfg)
    analysis.save_tables(result, paths.tables)
    analysis.make_figures(result, cfg, paths.figures)
    o = result["overall"]
    print(f"      OTP {o['otp']:.1%} | avg delay {o['avg_arr_delay_min']:.1f} min | "
          f"est. delay cost EUR {o['delay_cost_eur']:,.0f}")

    print("[4/6] Daily review of the latest day")
    text, meta = daily_review.build_daily_review(clean, cfg)
    path = daily_review.save_daily_review(text, meta["date"], paths.outputs)
    print(f"      {path.name}: OTP {meta['otp']:.1%} (z = {meta['z_otp']:+.2f})")

    print("[5/6] Recommendations")
    recs = recommendations.build_recommendations(clean, result, cfg)
    recommendations.save(recs, recommendations.to_markdown(recs, result, cfg), paths.outputs)
    print(f"      top action: {recs.iloc[0]['cause']} (scenario saving EUR {recs.iloc[0]['est_saving_period_eur']:,})")

    print("[6/6] Done. Launch the dashboard with: streamlit run dashboard/app.py")
    return {"report": report, "result": result, "recs": recs}


if __name__ == "__main__":
    main()
