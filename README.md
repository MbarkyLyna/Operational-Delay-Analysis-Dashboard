# Operational Delay Analysis

End-to-end Python project for **structured delay analysis, daily operational-performance review, dashboards and costed recommendations** to improve **on-time performance (OTP)** and **cost optimization** in an airline operations-control setting.

> **Read this first: the data is simulated.**
> No real airline data is used or implied. `src/generate_data.py` simulates an operations dataset (scheduled and actual times, delay-cause minutes, aircraft rotations that propagate delay, deliberately injected data-quality defects) so the full pipeline runs end to end. All costs and "addressable share" figures in `config.yaml` are illustrative assumptions. Results shown below describe the simulation, not any real airline. To analyse real operations, plug in a real extract (see [Using real data](#using-real-data)).

---

## What it does

| Step | Module | What happens |
|---|---|---|
| 1. Data | `src/generate_data.py` | Simulates ~10k flights over 180 days (3 aircraft categories, 15 airports, rotations, weather-warning days) with duplicates, missing times and inconsistent times injected. |
| 2. Data management | `src/data_management.py` | Normalises text, parses timestamps, removes duplicates, flags (never silently drops) invalid rows, derives delays, rotation position and inbound delay. Writes a data-quality report. |
| 3. Delay analysis | `src/kpis.py`, `src/analysis.py` | OTP, delay minutes, cost, causes (Pareto), airport/hour/weekday patterns, chi-square test for peak hours, OTP trend regression, logistic delay-risk model. |
| 4. Daily review | `src/daily_review.py` | One-page morning review: headline KPIs vs the 28-day baseline (z-scores), five worst flights with dominant cause, main causes, watch list. |
| 5. Recommendations | `src/recommendations.py` | Ranks actions by scenario saving, names the owner entity, and points to where each cause is concentrated. |
| 6. Dashboard | `dashboard/app.py` | Streamlit app with filters, KPI tiles, trends, causes, airports/hours, daily drill-down, recommendations. |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py               # runs everything, ~10 seconds
streamlit run dashboard/app.py       # opens the dashboard
pytest                               # 6 tests
```

Pre-generated results are already included in `outputs/` so you can browse them without running anything.

## Project structure

```
ops-delay-analysis/
├── README.md
├── config.yaml              # all assumptions in one place (fleet, costs, thresholds)
├── requirements.txt
├── run_pipeline.py          # one command, end to end
├── src/
│   ├── config.py
│   ├── generate_data.py     # simulated data (clearly not real)
│   ├── data_management.py   # cleaning, validation, derived fields
│   ├── kpis.py              # KPI definitions and summary tables
│   ├── analysis.py          # statistics, risk model, figures
│   ├── daily_review.py      # morning review report
│   └── recommendations.py   # ranked, costed actions
├── dashboard/app.py         # Streamlit dashboard
├── tests/test_pipeline.py
├── data/
│   ├── raw/flights_raw.csv          # simulated, with defects
│   └── processed/flights_clean.csv  # cleaned and enriched
└── outputs/
    ├── daily_review_<date>.md
    ├── recommendations.md / .csv
    ├── data_quality_report.json
    ├── tables/                      # KPI tables (CSV)
    └── figures/                     # PNG charts
```

## KPI definitions

- **OTP**: share of *operated* flights with arrival delay <= 15 minutes (threshold in `config.yaml`).
- **Operated flight**: not cancelled and passing data-quality checks.
- **Delay cost**: positive arrival-delay minutes x assumed EUR per minute for the aircraft category.
- **Cause cost**: attributed delay minutes of that cause x the same per-minute rate. Delay causes are the departure-side delay minutes recorded per cause (simplified groups loosely inspired by delay-code families); *reactionary* means delay inherited from a late inbound aircraft.
- **Daily review z-score**: today's value against the mean and standard deviation of the previous 28 days; |z| > 1.5 is flagged.

## Example results (simulated data, seed 42)

| Metric | Value |
|---|---|
| Rows raw / used for KPIs | 10,110 / 9,883 (30 duplicates removed, 50 missing times and 20 inconsistent times flagged) |
| OTP | 80.3% |
| Peak hours (07-09h, 16-18h) vs off-peak OTP | 79.0% vs 80.9%, chi-square p = 0.031 |
| OTP trend | +0.20 points per 30 days, p = 0.63 (no significant trend) |
| Delay-risk model, held-out AUC | 0.70 |
| Strongest model effect | inbound delay of the previous leg, odds ratio 2.7 per standard deviation |
| Largest cost cause | Reactionary delay, 27% of attributed minutes |

See `outputs/recommendations.md` for the ranked actions and `outputs/figures/` for charts. These numbers are properties of the simulation (for instance, the strong inbound-delay effect exists because the simulator propagates delay along rotations); they illustrate the method, not a finding about any real operation.

## Using real data

1. Export your flight table with these columns (see `REQUIRED_COLUMNS` in `src/data_management.py`):
   `flight_date, flight_no, tail, aircraft_category, origin, destination, scheduled_dep, scheduled_arr, actual_dep, actual_arr, cancelled, weather_warning` plus one minutes column per cause: `delay_min_pax_baggage, delay_min_aircraft_ramp, delay_min_technical, delay_min_crew_flight_ops, delay_min_weather, delay_min_atc_airport, delay_min_reactionary`.
2. Adjust `config.yaml`: cost per delay minute, OTP target, addressable shares.
3. Run `python run_pipeline.py --input path/to/your_flights.csv`.

If your source uses delay codes, map them to the cause groups above in a small pre-processing step before step 3.

## Limitations

- **Simulated data**: conclusions are illustrative only.
- **Costs and addressable shares are assumptions.** Savings rank actions; they are not forecasts.
- **Hotspot detection is descriptive.** Segments are flagged when >= 150 flights and >= 25% above average, without a significance test, so some hotspots can be noise.
- **The risk model is a baseline.** Logistic regression with a handful of pre-departure features; no calibration analysis, cross-validation or time-based split.
- **Simplified cause groups** and a simplified single-hub network.

## Possible extensions

Time-based train/test split and calibration plots; survival or quantile models for delay length; real weather feed; cost model by delay-minute band; scheduled email of the daily review.
