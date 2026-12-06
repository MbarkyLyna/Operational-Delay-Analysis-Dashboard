# Operational Delay Analysis

Python project for structured flight-delay analysis: data cleaning and validation, on-time-performance (OTP) KPIs, costed delay, benchmark-based improvement opportunities, hotspot detection, a delay-risk model, a daily operations review, a Streamlit dashboard and ranked recommendations.

It runs on real flight records: every scheduled departure from New York's three airports (JFK, LGA, EWR) in 2013, 336,776 flights, from the U.S. Bureau of Transportation Statistics (BTS).

## Data

| Item | Source |
|---|---|
| Flights: schedule, actual times, delays, carrier, tail number, route, distance, air time, cancellations | BTS Airline On-Time Performance Data, flights departing JFK, LGA and EWR in 2013 |
| Weather at the origin, hourly: visibility, precipitation, wind, temperature, pressure | Hourly surface observations at the three airports |
| Aircraft model per tail number | FAA aircraft registry |
| Airport time zones | FAA airport list (IANA zone names); BQN, SJU, STT and PSE are not in it and are set to `America/Puerto_Rico` |
| Delay cost per block minute | BTS Form 41 (Schedule P-5.2) operating cost per block hour for U.S. Part 121 passenger carriers, as published in FAA *Economic Values for FAA Investment and Regulatory Decisions*, Section 4, Table 4-6 (2018 USD) |

The flight, weather and aircraft tables are read from the `nycflights13` package (PyPI), which redistributes these public datasets.

**What the data contains:**
- Departures from the three New York airports only. Flights arriving into New York are not included, so aircraft rotations cannot be chained and no inbound-delay feature exists (`data.rotations: false`).
- No delay-cause codes. Delay is analysed by where it arises (before pushback vs. between departure and arrival) and by how entities perform relative to comparable peers, not by recorded cause.
- No cancelled/diverted distinction: a flight with no departure time is a cancellation; a flight that departed but has no arrival time (1,175) is flagged and excluded.
- Local clock times. Scheduled and actual times are local to the airport (arrivals to the destination); they are converted to UTC.

**Costs.** Each delay minute is costed at the published cost per block minute of the flight's aircraft category, between two published bounds: *variable* (fuel and oil, maintenance, crew) and *total* (variable plus fixed). Aircraft models are mapped to Regional jet, Narrowbody or Widebody by model family (`src/real_data.py`). Where the table has two seat classes for one category, the category value is the average of the two rows weighted by the published block hours.

| Category | USD per block minute (variable to total) |
|---|---|
| Regional jet | 16.7 to 22.9 |
| Narrowbody | 60.6 to 69.7 |
| Widebody | 123.4 to 141.4 |

Flights whose aircraft is not in the registry (15.6%) or is another type (0.9%) have no published row; they count in minutes and OTP but not in dollars, and the share of delay minutes with a cost (85%) is reported. Cancellations are counted, not costed.

## Pipeline

| Step | Module | What happens |
|---|---|---|
| 1. Data | `src/real_data.py` | Builds the flight table: local times to UTC (arrival date inferred from block time), weather join, aircraft category, independent time anchors kept from the source. |
| 2. Data management | `src/data_management.py`, `src/timecheck.py` | Text normalisation, strict parsing, de-duplication, hub check, rule-based validation (one `dq_issue` per row), time-zone consistency checks, airport-local hour/weekday/month, weather state, schedule-load level, distance band. Writes a data-quality report. |
| 3. KPIs and statistics | `src/kpis.py`, `src/analysis.py` | OTP with Wilson intervals and best/worst-case bounds, delay cost, delay stages, weather, carrier/airport/hour/category tables, peak vs. off-peak (day bootstrap, standardised), OTP trend (block bootstrap), time-split logistic delay-risk model. |
| 4. Opportunity | `src/opportunity.py` | Cross-fitted benchmark gap per lever, noise floor, bootstrap range, benchmark sensitivity. |
| 5. Hotspots | `src/hotspots.py` | Day-matched, cluster-robust segment test with FDR control; power study. |
| 6. Daily review | `src/daily_review.py` | KPIs against the previous 28 calendar days (z-scores, binomial check, same-weekday mean), worst flights, where delay arose, watch list. |
| 7. Recommendations | `src/recommendations.py` | Ranked actions with owner, measured gap in minutes and USD, range and rank stability. |
| 8. Dashboard | `dashboard/app.py` | Streamlit: filters, KPIs, trends, delay stages and weather, airports and hours, daily review, recommendations, data quality and time-zone checks. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                   # includes the nycflights13 data package
python run_pipeline.py                                # about 90 seconds
pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py                        # run the pipeline first
pytest                                                # 30 tests, about 70 seconds
```

`outputs/` holds the results of a full run. The raw and cleaned flight tables (~100 MB) are regenerated by the pipeline and git-ignored.

Pipeline options: `--input your.csv`, `--days N` (first N days), `--config`, `--base`, `--review-date YYYY-MM-DD`, `--skip-power-study`. The dashboard reads the `OPS_CONFIG` and `OPS_BASE` environment variables.

## Key definitions

- **Operated flight:** not cancelled and passing every data-quality rule.
- **OTP:** share of operated flights with arrival delay <= 15 minutes (`kpi.otp_threshold_min`), with a 95% Wilson interval and best/worst-case bounds that count excluded flights as all on time / all late.
- **Completion factor:** operated / (operated + cancelled).
- **Delay cost:** positive arrival-delay minutes x published cost per block minute of the aircraft category, reported at the variable and the total bound. A category with no cost row and not declared in `cost.uncosted_categories` stops the pipeline.
- **Delay stages:** a flight's arrival delay = delay at departure + change between departure and arrival. Cost is split between the two stages in proportion to their positive parts; the stages add up exactly to the total.
- **Weather state:** from the hourly observation at the origin: *Low visibility* (< 3 miles, FAA IFR criterion), *Precipitation*, *Normal*, or *Unknown*.
- **Schedule load:** scheduled departures at the same origin in the same local hour of the same day, cut into terciles per origin (Low / Medium / High).

## Benchmark gap (opportunity)

For a lever (carrier in normal weather, carrier in adverse weather, schedule load) flights are grouped into strata of comparable operations (origin, quarter, time of day, distance band, weather state). Each entity's mean delay is compared with the 25th percentile of its peers in the same stratum; the excess above that benchmark is the gap.

- **Cross-fitting:** benchmark and "who is above it" come from a random half of the days, the gap is measured on the other half, then the roles swap. Several random splits are averaged.
- **Noise floor:** the same procedure is run on placebo data (entity labels shuffled within stratum and day). The gap that noise alone produces is subtracted and reported.
- **Range:** day-level bootstrap of the whole procedure; interval = estimate +/- 1.96 bootstrap standard errors.
- **Sensitivity:** gaps against the 10th, 25th and 50th percentile benchmark are reported.
- **Weather exposure** is the excess delay of low-visibility and precipitation flights over matched normal-weather flights (same carrier, origin, quarter, time of day, distance band). It is context, not an action.
- A gap is the delay that comparable peers already achieve under the same observed conditions. Levers overlap, so their gaps are not additive.

## Hotspot test

A segment (carrier, origin, destination, time of day, weekday, aircraft category, weather, schedule load) is a hotspot when it has at least 25% more delay minutes per flight than average and survives Benjamini-Hochberg FDR control at 5%. The test compares the segment with the rest of the network on the same day (day fixed effects), weights days by precision, and uses a day-clustered standard error (one-sided t, days - 1 degrees of freedom); weekday segments use a Welch t-test on daily means.

Validation (`power_study`): extra minutes are injected into the real flights of one destination airport, with airport labels shuffled within each day so no real effect remains; 90 airports, 30 targets per setting, FDR 5%. Detection rate:

| Extra minutes per flight | Signed-rank test on daily contrasts | Day-matched cluster-robust test |
|---|---|---|
| 2 | 17% | 33% |
| 4 | 40% | 63% |
| 6 | 50% | 90% |
| 8 | 77% | 97% |

With airport labels shuffled and nothing injected, the unadjusted rejection rate at the 5% level is 3.6% for the day-matched test and 0.2% for the signed-rank test.

## Time-zone handling

All timestamps are naive UTC. Hour of day, weekday, month and `flight_date` are in the origin airport's local time (IANA zones, daylight saving handled; ambiguous or non-existent local times become missing).

`src/timecheck.py` runs two kinds of checks and stops the pipeline when one fails (`time_check.strict`):

- **Anchor checks** compare the timestamps, converted back to local time, with clock readings the source publishes separately: an independent UTC hour for the scheduled departure, the origin-local scheduled and actual departure clock, and the destination-local actual arrival clock. A constant offset on every row shows up as a dominant non-zero difference and is reported in minutes. On the 2013 extract: 100%, 100%, 100% and 99.9997% match.
- **Anchor-free checks** use physical plausibility: implied taxi time (actual block time minus air time) per destination, scheduled block time vs. distance per destination, and the quietest hours of the day. The report includes `blind_check_sensitivity`: on this extract, whole-file shifts of 3 hours or more are caught, shifts of 1 to 2 hours are not.

## Results on the 2013 extract

| Metric | Value |
|---|---|
| Flights | 336,776 scheduled; 327,346 operated and used for KPIs; 8,255 cancelled; 1,175 departed without an arrival time (excluded) |
| OTP | 76.3% (95% interval 76.1 to 76.4%) |
| Delay cost | USD 200.9M (variable) to 238.0M (total) |
| Where delay arises | 75% before pushback, 25% between departure and arrival |
| Weather | OTP 54.5% (low visibility) and 54.5% (precipitation) vs. 78.3% in normal weather; 619k excess delay minutes (95% range 453k to 786k; USD 23.3M to 27.6M) |
| Carrier gap, normal weather | 635k delay minutes above the best-quartile peers (95% range 535k to 734k; 14.6% of delay minutes; USD 21.8M to 26.1M); EV 42%, B6 19%, MQ 10% of the gap; 308k noise minutes subtracted |
| Schedule-load gap | 105k minutes (27k to 182k; USD 4.6M to 5.4M); zero against the median benchmark |
| Carrier gap, adverse weather | 19k minutes; interval includes 0 |
| Peak vs. off-peak OTP | 77.1% vs. 75.7%; +1.1 points after standardising (0.7 to 1.6); evening departures are the late ones |
| OTP trend | +0.17 points per 30 days (-0.51 to +0.83) |
| Delay-risk model (last quarter of days held out) | AUC 0.67 (0.65 to 0.69); 0.62 without weather; Brier skill +7.4% |
| Hotspots (arrival delay) | 28 of 129 segments tested, e.g. TUL, OKC, TYS, DSM, carriers F9, FL, YV, evening departures, precipitation |

## Using another extract

Required columns: `flight_date, flight_no, aircraft_category, origin, destination, scheduled_dep, scheduled_arr, actual_dep, actual_arr, cancelled`, with timestamps in UTC. Optional columns unlock more analysis: `tail` (rotations; set `data.rotations: true`), `carrier`, `origin_tz` and `dest_tz` (IANA zones for local hours), `distance_mi`, `air_time_min`, `visibility_mi`, `precip_in`, wind and temperature columns, and the anchor columns `anchor_sched_dep_hour_utc`, `src_sched_dep_clock`, `src_dep_clock`, `src_arr_clock`. Every `aircraft_category` needs a cost row in `config.yaml` or an entry under `cost.uncosted_categories`. Set `data.hub` to the airport code(s) every flight must touch.

## Data-quality rules

A row gets exactly one `dq_issue` (first matching rule) and is excluded from KPIs but kept in the cleaned table and counted in `outputs/data_quality_report.json`: `unparseable_date_or_scheduled_time`, `missing_identifier`, `invalid_cancelled_flag`, `scheduled_arrival_not_after_departure`, `implausible_block_time`, `cancelled_with_actual_times`, `route_not_touching_hub`, `missing_actual_time`, `arrival_not_after_departure`, `implausible_delay`. Duplicates (same date, flight, tail, scheduled departure, route) are removed keeping the most complete copy. The pipeline warns when more than 5% of rows are excluded.

## Version support

| Python | pandas | numpy | scipy | scikit-learn | matplotlib | Result |
|---|---|---|---|---|---|---|
| 3.10 | 2.0.3 | 1.24.4 | 1.10.1 | 1.3.2 | 3.7.5 | 30/30 tests, full pipeline |
| 3.11 | 2.2.3 | 1.26.4 | 1.13.1 | 1.5.2 | 3.9.2 | 30/30 tests |
| 3.12 | 2.3.3 | 2.2.6 | 1.15.3 | 1.7.2 | 3.10.7 | 30/30 tests |
| 3.13 | 3.0.5 | 2.5.3 | 1.18.1 | 1.9.1 | 3.11.2 | 30/30 tests, full pipeline, dashboard (Streamlit 1.68.0, `AppTest`) |

The full pipeline gives identical OTP, costs and benchmark gaps on the Python 3.10 and 3.13 sets. Exact pins are in `constraints/`; `.github/workflows/ci.yml` runs the same four sets. The declared ranges in `requirements.txt` span these tested versions.

## Project structure

```
config.yaml            costs (with source), thresholds, benchmark and hotspot settings
run_pipeline.py        end-to-end run
src/                   real_data, tztools, timecheck, data_management, costs, kpis,
                       opportunity, hotspots, analysis, daily_review, recommendations, config
dashboard/app.py       Streamlit dashboard
tests/                 30 tests; conftest.py holds a small labelled generator with known ground truth for unit tests
constraints/           exact version sets that were tested
outputs/               recommendations, daily review, data-quality report, tables/, figures/
```

## Known limitations and planned improvements

- **Cost inflation and coverage:** costs are 2018 dollars applied to 2013 flights without a price-index adjustment; flights without a registry match or of other aircraft types are uncosted; the model-family to category mapping is defined in code, not taken from an official list. Fix: CPI adjustment, a fuller aircraft registry join, an official mapping.
- **Coarse strata:** carrier comparisons control for origin, quarter, time of day, distance band and weather state, not for destination airport or aircraft type. Fix: finer strata or a regression-based benchmark.
- **Interval method:** the noise-floor correction is empirical and the interval is the estimate +/- 1.96 bootstrap standard errors. Fix: nested resampling or a bootstrap-t interval.
- **Hotspot clustering:** days are the clusters; aircraft-level dependence is not modelled. Fix: two-way clustering by day and tail number (needs rotations).
- **Weather:** observed hourly values at the origin only, no destination weather and no forecasts, so the weather contribution to the risk model is an upper bound. Fix: destination weather and archived forecasts.
- **Risk model:** logistic regression baseline (AUC 0.67). Fix: gradient-boosted or other non-linear models with calibration checks.
- **Time-zone anchors:** the 2013 anchors come from the same BTS source, so they verify the conversion and arrival-date logic but not the source's own zone convention; without any anchor, whole-file shifts of 1 to 2 hours are not detected. Fix: add an external anchor such as an independent timetable or timestamped feed.
- **Verification coverage:** the GitHub Actions workflow has not yet run on GitHub, only Streamlit 1.68.0 was exercised, and the dashboard was run with Streamlit's `AppTest` rather than in a browser. Fix: run the workflow and a browser session.
