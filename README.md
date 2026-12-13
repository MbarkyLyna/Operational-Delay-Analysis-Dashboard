# Operational Delay Analysis

[![ci](https://github.com/MbarkyLyna/Operational-Delay-Analysis-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/MbarkyLyna/Operational-Delay-Analysis-Dashboard/actions/workflows/ci.yml) [MIT license](LICENSE)

Python project for structured flight-delay analysis: data cleaning and validation, on-time-performance (OTP) KPIs, costed delay, benchmark-based improvement opportunities, hotspot detection, a delay-risk model, a daily operations review, a Streamlit dashboard and ranked recommendations.

It runs on real flight records: every scheduled departure from New York's three airports (JFK, LGA, EWR) in 2013, 336,776 flights, from the U.S. Bureau of Transportation Statistics (BTS).

## Data

| Item | Source |
|---|---|
| Flights: schedule, actual times, delays, carrier, tail number, route, distance, air time, cancellations | BTS Airline On-Time Performance Data, flights departing JFK, LGA and EWR in 2013 |
| Weather at the origin, hourly: visibility, precipitation, wind, temperature, pressure | Hourly surface observations at the three airports |
| Aircraft model per tail number | FAA aircraft registry |
| Airport time zones | FAA airport list (IANA zone names); BQN, SJU, STT and PSE are not in it and are set to `America/Puerto_Rico` |
| Delay cost per block minute | BTS Form 41 (Schedule P-5.2) operating cost per block hour for U.S. Part 121 passenger carriers, as published in FAA *Economic Values for FAA Investment and Regulatory Decisions*, Section 4, Table 4-6 (2018 USD), deflated to 2013 dollars |
| Price index | BLS CPI-U, U.S. city average, all items, annual average: 232.957 (2013) and 251.107 (2018), factor 0.9277 |

The flight, weather and aircraft tables are read from the `nycflights13` package (PyPI), which redistributes these public datasets.

**What the data contains:**
- Departures from the three New York airports only. Flights arriving into New York are not included, so aircraft rotations cannot be chained and no inbound-delay feature exists (`data.rotations: false`).
- No delay-cause codes. Delay is analysed by where it arises (before pushback vs. between departure and arrival) and by how entities perform relative to comparable peers, not by recorded cause.
- No cancelled/diverted distinction: a flight with no departure time is a cancellation; a flight that departed but has no arrival time (1,175) is flagged and excluded.
- Local clock times. Scheduled and actual times are local to the airport (arrivals to the destination); they are converted to UTC.

**Costs.** Each delay minute is costed at the published cost per block minute of the flight's aircraft category, between two published bounds: *variable* (fuel and oil, maintenance, crew) and *total* (variable plus fixed). The 2018 rates are multiplied by the CPI-U ratio 2013/2018 (`cost.price_index` in `config.yaml`; set `target_year: null` for nominal 2018 dollars). Aircraft models are mapped to Regional jet, Narrowbody or Widebody by model family (`src/real_data.py`). Where the table has two seat classes for one category, the category value is the average of the two rows weighted by the published block hours.

| Category | USD per block minute, 2013 dollars (variable to total) |
|---|---|
| Regional jet | 15.5 to 21.2 |
| Narrowbody | 56.2 to 64.7 |
| Widebody | 114.5 to 131.1 |

Flights whose aircraft is not in the registry (15.6%) or is another type (0.9%) have no published row; they count in minutes and OTP but not in dollars, and the share of delay minutes with a cost (85%) is reported. Cancellations are counted, not costed.

## Pipeline

| Step | Module | What happens |
|---|---|---|
| 1. Data | `src/real_data.py` | Builds the flight table: local times to UTC (arrival date inferred from block time), weather join, aircraft category, independent time anchors kept from the source. |
| 2. Data management | `src/data_management.py`, `src/timecheck.py` | Text normalisation, strict parsing, de-duplication, hub check, rule-based validation (one `dq_issue` per row), time-zone consistency checks, airport-local hour/weekday/month, weather state, schedule-load level, distance band. Writes a data-quality report. |
| 3. KPIs and statistics | `src/kpis.py`, `src/analysis.py` | OTP with day-clustered intervals (Wilson only for single days) and best/worst-case bounds, delay cost, delay stages, weather, carrier/airport/hour/category tables, peak vs. off-peak (day bootstrap, standardised), OTP trend (block bootstrap), time-split logistic delay-risk model with a gradient-boosted challenger. |
| 4. Opportunity | `src/opportunity.py` | Cross-fitted benchmark gap per lever, noise floor, bootstrap range, benchmark sensitivity. |
| 5. Hotspots | `src/hotspots.py` | Day-matched segment test with day and aircraft (tail number) clustered errors and FDR control; power study. |
| 6. Daily review | `src/daily_review.py` | KPIs against the previous 28 calendar days (z-scores, binomial check, same-weekday mean), worst flights, where delay arose, watch list. |
| 7. Recommendations | `src/recommendations.py` | Ranked actions with owner, measured gap in minutes and USD, range and rank stability. |
| 8. Dashboard | `dashboard/app.py` | Streamlit: filters, KPIs, trends, delay stages and weather, airports and hours, daily review, recommendations, data quality and time-zone checks. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                   # includes the nycflights13 data package
python run_pipeline.py                                # 1.5 to 4 minutes depending on the machine
pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py                        # run the pipeline first
pytest                                                # 43 tests, about 1 to 3 minutes
```

`outputs/` holds the results of a full run. The raw and cleaned flight tables (~100 MB) are regenerated by the pipeline and git-ignored.

Pipeline options: `--input your.csv`, `--days N` (first N days), `--config`, `--base`, `--review-date YYYY-MM-DD`, `--skip-power-study`. The dashboard reads the `OPS_CONFIG` and `OPS_BASE` environment variables; for 2023 results set `OPS_CONFIG=config_2023.yaml` and `OPS_BASE=results_2023`.

## Key definitions

- **Operated flight:** not cancelled and passing every data-quality rule.
- **OTP:** share of operated flights with arrival delay <= 15 minutes (`kpi.otp_threshold_min`), with a 95% interval that treats the day as the unit of independence (cluster-robust ratio estimator, t quantile with days - 1 degrees of freedom; flights on one day share weather and congestion, so a flight-level Wilson interval is far too narrow and is kept only as `otp_ci_wilson_*` and for single days) and best/worst-case bounds that count excluded flights as all on time / all late.
- **Completion factor:** operated / (operated + cancelled).
- **Delay cost:** positive arrival-delay minutes x published cost per block minute of the aircraft category (2013 dollars), reported at the variable and the total bound. A category with no cost row and not declared in `cost.uncosted_categories` stops the pipeline.
- **Delay stages:** a flight's arrival delay = delay at departure + change between departure and arrival. Cost is split between the two stages in proportion to their positive parts; the stages add up exactly to the total.
- **Weather state:** from the hourly observation at the origin: *Low visibility* (< 3 miles, FAA IFR criterion), *Precipitation*, *Normal*, or *Unknown*.
- **Schedule load:** scheduled departures at the same origin in the same local hour of the same day, cut into terciles per origin (Low / Medium / High).

## Benchmark gap (opportunity)

For a lever (carrier in normal weather, carrier in adverse weather, schedule load) flights are grouped into strata of comparable operations (origin, quarter, time of day, distance band, weather state and, for the carrier levers, aircraft category). Each entity's mean delay is compared with the 25th percentile of its peers in the same stratum; the excess above that benchmark is the gap.

- **Cross-fitting:** benchmark and "who is above it" come from a random half of the days, the gap is measured on the other half, then the roles swap. Several random splits are averaged.
- **Noise floor:** the same procedure is run on placebo data (entity labels shuffled within stratum and day). The gap that noise alone produces is subtracted and reported.
- **Range:** day-level bootstrap of the whole procedure; interval = estimate +/- 1.96 bootstrap standard errors.
- **Sensitivity:** gaps against the 10th, 25th and 50th percentile benchmark are reported.
- **Controls ladder (carrier levers):** the gap is also computed without aircraft category and with aircraft category plus destination airport, together with the share of flights that sit in a stratum where a benchmark can be set at all. Flights outside such strata are unmeasured, not shown to be zero.
- **Weather exposure** is the excess delay of low-visibility and precipitation flights over matched normal-weather flights (same carrier, origin, quarter, time of day, distance band). It is context, not an action.
- A gap is the delay that comparable peers already achieve under the same observed conditions. Levers overlap, so their gaps are not additive.

## Hotspot test

A segment (carrier, origin, destination, time of day, weekday, aircraft category, weather, schedule load) is a hotspot when it has at least 25% more delay minutes per flight than average and survives Benjamini-Hochberg FDR control at 5%. The test compares the segment with the rest of the network on the same day (day fixed effects) and weights days by precision. The standard error is clustered by day and by aircraft (tail number), combined two-way (Cameron-Gelbach-Miller: day + tail - day x tail; if that comes out below the day-only variance, the day-only variance is used); one-sided t with min(days, tails) - 1 degrees of freedom. Flights without a tail number are one cluster each. Weekday segments use a Welch t-test on daily means.

Validation (`power_study`): extra minutes are injected into the real flights of one destination airport, with airport labels shuffled within each day so no real effect remains; 89 airports, 30 targets per setting, FDR 5%. Detection rate:

| Extra minutes per flight | Signed-rank test on daily contrasts | Day-matched, day-clustered | Day-matched, day and tail clustered (used) |
|---|---|---|---|
| 2 | 17% | 33% | 30% |
| 4 | 40% | 63% | 63% |
| 6 | 50% | 90% | 90% |
| 8 | 77% | 97% | 97% |

With airport labels shuffled and nothing injected, the unadjusted rejection rate at the 5% level is 3.6% for both day-matched tests and 0.2% for the signed-rank test. On the real 2013 data, adding tail clustering changes no verdict (28 of 129 arrival-delay segments are hotspots with either error structure; the p-values rise sharply for some segments, e.g. carrier F9). It does matter when few aircraft carry a segment: in a planted case of one carrier with 12 aircraft, each with its own persistent delay level, day-only errors give p < 1e-6 and two-way errors p = 0.16 (`tests/test_pipeline.py`).

## Time-zone handling

All timestamps are naive UTC. Hour of day, weekday, month and `flight_date` are in the origin airport's local time (IANA zones, daylight saving handled; ambiguous or non-existent local times become missing).

`src/timecheck.py` runs two kinds of checks and stops the pipeline when one fails (`time_check.strict`):

- **Anchor checks** compare the timestamps, converted back to local time, with clock readings the source publishes separately: an independent UTC hour for the scheduled departure, the origin-local scheduled and actual departure clock, and the destination-local actual arrival clock. A constant offset on every row shows up as a dominant non-zero difference and is reported in minutes. On the 2013 extract: 100%, 100%, 100% and 99.9997% match.
- **Anchor-free checks** use physical plausibility: implied taxi time (actual block time minus air time) per destination, scheduled block time vs. distance per destination, and the quietest hours of the day. The report includes `blind_check_sensitivity`: on this extract, whole-file shifts of 3 hours or more are caught, shifts of 1 to 2 hours are not.

## How strong is the evidence

Read the results table with these four facts in mind; each is measured in this repository.

- **The carrier and schedule-load gaps depend on the benchmark.** Against the median benchmark both are 0 minutes; only the best-quartile benchmark shows them. They are ranked "Medium (benchmark-dependent)", never "High", and are upper estimates.
- **Support is partial.** With aircraft category held constant only 44% of flights (normal weather) and 3% (adverse weather) have a valid peer benchmark. Selection noise is 48% (carrier) and 73% (schedule load) of the raw gap and is subtracted by a placebo procedure that is empirical, not proven.
- **The delay-risk model is modest.** The pipeline's pre-departure model has AUC 0.67 (0.62 without weather, and weather is observed, not forecast). Recent-state features raise it to 0.74 at scheduled departure (boosted trees 0.76), but the gain nearly vanishes four hours ahead. It is not an early-warning tool.
- **Intervals count days, not flights.** OTP intervals are day-clustered. A flight-level Wilson interval (76.1 to 76.4%) would be about ten times too narrow (day-clustered: 74.8 to 77.8%).

## Results on the 2013 extract

| Metric | Value |
|---|---|
| Flights | 336,776 scheduled; 327,346 operated and used for KPIs; 8,255 cancelled; 1,175 departed without an arrival time (excluded) |
| OTP | 76.3% (95% day-clustered interval 74.8 to 77.8%; the flight-level Wilson interval, 76.1 to 76.4%, ignores that flights on one day share conditions) |
| Delay cost | USD 186.4M (variable) to 220.8M (total), 2013 dollars |
| Where delay arises | 75% before pushback, 25% between departure and arrival |
| Weather | OTP 54.5% (low visibility) and 54.5% (precipitation) vs. 78.3% in normal weather; 619k excess delay minutes (95% range 453k to 786k; USD 21.6M to 25.6M) |
| Carrier gap, normal weather | 149k delay minutes above the best-quartile peers of the same aircraft category (95% range 102k to 195k; 3.4% of delay minutes; USD 8.0M to 9.2M); B6 36%, UA 22%, WN 17% of the gap; 139k noise minutes subtracted. Controls ladder: 655k without aircraft category (91% of flights benchmarkable), 162k with it (44%), 11k with destination as well (2%). Most of the gap measured without fleet controls is fleet mix, and a destination-level comparison has too little support to say anything. |
| Schedule-load gap | 105k minutes (27k to 182k; USD 4.3M to 5.0M); zero against the median benchmark |
| Carrier gap, adverse weather | 3k minutes; interval includes 0; 3% of flights benchmarkable |
| Peak vs. off-peak OTP | 77.1% vs. 75.7%; +1.1 points after standardising (0.7 to 1.6); evening departures are the late ones |
| OTP trend | +0.17 points per 30 days (-0.51 to +0.83) |
| Delay-risk model (last quarter of days held out) | Logistic: AUC 0.67 (0.65 to 0.69), 0.62 without weather, Brier skill +7.4%, calibration error 0.013. Gradient boosting on the same features: AUC 0.67 (0.64 to 0.69), Brier skill +6.3%, calibration error 0.025. The non-linear model adds nothing. |
| Hotspots (arrival delay) | 28 of 129 segments tested, e.g. TUL, OKC, TYS, DSM, carriers F9, FL, YV, evening departures, precipitation |

## Does it hold outside the data it was built on?

`python run_validation.py` writes [`outputs/validation/VALIDATION.md`](outputs/validation/VALIDATION.md); `python run_pipeline.py --year 2023 --base results_2023` reruns the whole analysis on 2023 (copy in `outputs/2023/`). Both need `requirements-validation.txt` and download pinned commits of public data.

| Question | Result |
|---|---|
| Does recent airport state help the delay model? | Yes. AUC 0.67 to 0.74 (2013) and 0.66 to 0.71 (2023) with departures known at scheduled departure time. |
| Is that early warning? | Barely. Four hours ahead the AUC gain is 0.008 to 0.013 (2013) and 0.000 to 0.004 (2023). |
| Does a 2013 fit work on 2023? | Ranking carries over with recent-state features (AUC 0.73); without them it falls to 0.62. Probabilities are about 5 points too high, so it needs recalibration. |
| Does a noon warning (threshold frozen on 2013) work on 2023? | Precision 43%, recall 42% against a 14% base rate. It does **not** beat "yesterday was bad" (46% / 46%). |
| Do the benchmark gaps replicate in 2023? | Carrier gap in normal weather: yes, larger (9.6% of delay minutes) and still 178k minutes against the median benchmark (0 in 2013). Schedule load: no, its interval starts at 0. |
| Does the KRI code run outside aviation? | It runs on an IT service-desk incident log, but 31 test days with 3 bad days prove nothing about accuracy. |

Note on the 2023 source: in `nycflights23`, `flights.time_hour` is local while the hourly weather series behaves like UTC, so the join used for 2013 would be 4 to 5 hours off (see `src/external.py`).

## Using another extract

Required columns: `flight_date, flight_no, aircraft_category, origin, destination, scheduled_dep, scheduled_arr, actual_dep, actual_arr, cancelled`, with timestamps in UTC. Optional columns unlock more analysis: `tail` (rotations; set `data.rotations: true`), `carrier`, `origin_tz` and `dest_tz` (IANA zones for local hours), `distance_mi`, `air_time_min`, `visibility_mi`, `precip_in`, wind and temperature columns, and the anchor columns `anchor_sched_dep_hour_utc`, `src_sched_dep_clock`, `src_dep_clock`, `src_arr_clock`. Every `aircraft_category` needs a cost row in `config.yaml` or an entry under `cost.uncosted_categories`. Set `data.hub` to the airport code(s) every flight must touch.

## Data-quality rules

A row gets exactly one `dq_issue` (first matching rule) and is excluded from KPIs but kept in the cleaned table and counted in `outputs/data_quality_report.json`: `unparseable_date_or_scheduled_time`, `missing_identifier`, `invalid_cancelled_flag`, `scheduled_arrival_not_after_departure`, `implausible_block_time`, `cancelled_with_actual_times`, `route_not_touching_hub`, `missing_actual_time`, `arrival_not_after_departure`, `implausible_delay`. Duplicates (same date, flight, tail, scheduled departure, route) are removed keeping the most complete copy. The pipeline warns when more than 5% of rows are excluded.

## Version support

The 38 pipeline tests passed on Python 3.10 (floor set), 3.12 and 3.13 (latest set, plus the dashboard `AppTest` on Streamlit 1.68.0). The 3.11 set was last run when the suite had 34 tests. The 5 tests in `tests/test_validation.py` and the 2023 run have only been run on the newest package releases. CI reruns every set on each push: check the badge for the current status.

| Python | pandas | numpy | scipy | scikit-learn | matplotlib | Result |
|---|---|---|---|---|---|---|
| 3.10 | 2.0.3 | 1.24.4 | 1.10.1 | 1.3.2 | 3.7.5 | 38 tests, full pipeline |
| 3.11 | 2.2.3 | 1.26.4 | 1.13.1 | 1.5.2 | 3.9.2 | 34 tests (earlier suite) |
| 3.12 | 2.3.3 | 2.2.6 | 1.15.3 | 1.7.2 | 3.10.7 | 38 tests |
| 3.13 | 3.0.5 | 2.5.3 | 1.18.1 | 1.9.1 | 3.11.2 | 38 tests, full pipeline, dashboard (Streamlit 1.68.0, `AppTest`) |

The dashboard was also run with Streamlit's `AppTest` on 1.40.2 (Python 3.11) and 1.55.0 (Python 3.11); the 1.40.2 run exposed `width="stretch"`, which older versions lack, and the dashboard now picks the spelling the installed version supports. The declared range `streamlit>=1.40,<1.69` spans the three tested versions.

The full pipeline gives identical OTP, costs and benchmark gaps on the Python 3.10 and 3.13 sets. Exact pins are in `constraints/`; `.github/workflows/ci.yml` runs the same four sets. The declared ranges in `requirements.txt` span these tested versions.

## Project structure

```
config.yaml            costs (with source), thresholds, benchmark and hotspot settings
run_pipeline.py        end-to-end run (--year 2023 for the second extract)
run_validation.py      out-of-year checks, noon warning backtest, IT incident run
config_2023.yaml       costs in 2023 dollars, for the dashboard on 2023 results
src/                   real_data, tztools, timecheck, data_management, costs, kpis,
                       opportunity, hotspots, analysis, daily_review, recommendations, config,
                       external (2023 and IT data), lags (recent-state features), kri (noon warning)
dashboard/app.py       Streamlit dashboard
tests/                 43 tests; conftest.py holds a small labelled generator with known ground truth for unit tests
constraints/           exact version sets that were tested
outputs/               recommendations, daily review, data-quality report, tables/, figures/
```

## Known limitations and planned improvements

- **Domain and age:** flight departures from New York (2013 and 2023). No bank loss data, operational-risk taxonomy or third-party risk.
- **Noon warning:** no better than a naive baseline; do not present it as a working KRI.
- **Cost coverage and mapping:** flights without a match in the packaged aircraft table (15.6%) or of other aircraft types (0.9%) are uncosted, and the model-family to category mapping is defined in code, not taken from an official list. Needs the full FAA registry file and an official aircraft-category list.
- **Carrier comparison support:** with aircraft category held constant only 44% of flights (normal weather) and 3% (adverse weather) have a valid peer benchmark, and with destination as well 2%, because most carriers fly one aircraft type. A regression-based benchmark that borrows strength across cells would extend the support.
- **Interval method:** the noise-floor correction is empirical and the interval is the estimate +/- 1.96 bootstrap standard errors. A bootstrap-t interval needs nested resampling of the whole procedure (about 100 times the current run time); it is not expected to change any conclusion.
- **Weather:** observed hourly values at the origin only; the weather contribution to the risk model is an upper bound. Needs destination weather and archived forecasts from an external source.
- **Time-zone anchors:** the 2013 anchors come from the same BTS source, so they verify the conversion and arrival-date logic but not the source's own zone convention; without any anchor, whole-file shifts of 1 to 2 hours are not detected. Needs an external anchor such as an independent timetable or timestamped feed.
- **Verification coverage:** the GitHub Actions workflow (four Python versions, three Streamlit versions) must be checked on GitHub after each push, and the dashboard was run with Streamlit's `AppTest`, not in a browser.

## License

MIT, see `LICENSE`.
