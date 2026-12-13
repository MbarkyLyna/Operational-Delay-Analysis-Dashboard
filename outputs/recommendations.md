# Recommendations to improve on-time performance and cost

_Real data (BTS on-time records, see README). Costs are published Form 41 figures; savings are MEASURED gaps to peers, not assumed shares. They rank actions, they do not forecast results._

## Context
- OTP over the period: **76.3%** (95% interval 74.8% to 77.8%, day-clustered: flights on one day share conditions; on-time = arrival delay <= 15 min), 327,346 operated flights. 1,175 flights were excluded for data-quality reasons: if all had been late OTP would be 76.0%, if all on time 76.4%.
- Completion factor 97.5% (8,255 cancellations; counted, not costed: no verified public cancellation cost). Delay cost USD 186,380,362 (published variable cost per block minute) to USD 220,762,470 (published total cost); 85% of delay minutes belong to aircraft with a published cost row, the rest are in minutes but not in dollars.
- Observed weather at the origin (low visibility or precipitation) explains 619,419 excess delay minutes (11.6% of all; 95% range 452,901 to 785,938; USD 21,599,563 to 25,594,578) versus matched normal-weather flights. Not an action; shown for scale.
- Where delay arises: Departure delay (before pushback) 75% of cost; En route / arrival (taxi, airborne, ATC, gate) 25% of cost. The source carries no delay-cause codes, so this is WHERE, not WHY.
- Peak hours OTP 77.1% vs 75.7% off-peak: difference +1.4 pts (day-bootstrap 95% interval +1.0 to +1.9); standardised over airport x aircraft-category +1.1 pts (+0.7 to +1.6). Naive chi-square p = 7.7e-21 (treats flights as independent, so optimistic).
- OTP trend: +0.17 points per 30 days (95% block-bootstrap interval -0.51 to +0.83; no trend can be claimed).
- Delay-risk model (logistic regression), evaluated on the last days of the period (time-based split): AUC 0.67 (95% interval 0.65 to 0.69; without weather 0.62), Brier skill vs prevalence-only baseline +7.4%, forward-chaining CV AUC 0.67. Weather is the observed value, so a real forecast would do worse. An AUC below 0.7 is weak discrimination: read the model as context, not as an early-warning or steering tool.
- Gradient-boosted challenger (same features and split): AUC 0.67 (95% interval 0.64 to 0.69), Brier skill +6.3%, calibration error 0.025 (logistic: 0.013). A non-linear model adds -0.00 AUC.
- Time-zone check: pass_with_anchor (4 anchor checks run). Timestamps are UTC.

## Ranked actions

### 1. Carrier performance in normal weather (priority: Medium (benchmark-dependent))
- **Finding:** Carrier performance in normal weather: delay 148,526 min above the best-quartile peers (95% range 102,421 to 194,631; 3.4% of all delay minutes; 139,406 min of pure selection noise already removed, 48% of the raw gap). Largest contributors: B6 (36%), UA (22%), WN (17%). Benchmark sensitivity: 302,395 min against the 10th percentile, 0 min against the median. Controls ladder (gap in min; share of flights that have a valid benchmark): without aircraft category 654,841 (91%); with aircraft category (headline) 161,640 (44%); with aircraft category and destination 11,040 (2%). Flights without a valid benchmark are unmeasured, not shown to be zero; carriers that fly one aircraft type cannot be compared with same-type peers everywhere. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): carrier F9 (27.4 vs 16.4 min/flight, q=0.00018); carrier FL (24.5 vs 16.4 min/flight, q=7.2e-11); carrier YV (24.2 vs 16.4 min/flight, q=2e-05).
- **Action:** Benchmark turnaround, boarding and dispatch practice against the best-performing peers on the same airports and time bands; target the carriers and time bands with the largest gap first.
- **Owner:** Carrier operations control
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 148,526 delay minutes = USD 7,989,015 at the published variable cost (annualised: USD 7,989,015), USD 9,220,989 at the published total cost. 95% range at variable cost USD 5,460,370 to 10,517,660; ranked first in 99% and in the top two in 100% of bootstrap replicates.

### 2. Schedule load at the origin (same time of day) (priority: Medium (benchmark-dependent))
- **Finding:** Schedule load at the origin (same time of day): delay 104,761 min above the best-quartile peers (95% range 27,479 to 182,044; 2.4% of all delay minutes; 286,108 min of pure selection noise already removed, 73% of the raw gap). Largest contributors: Medium (53%), High (35%), Low (12%). Benchmark sensitivity: 247,234 min against the 10th percentile, 0 min against the median. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): time of day Evening (16h+) (24.3 vs 16.4 min/flight, q=5.8e-28).
- **Action:** Spread departures away from the highest-load hours of each airport where the schedule allows. Load levels are compared inside the same time-of-day band, so the build-up of delay through the day is not counted as a load effect.
- **Owner:** Network planning / slot coordination
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 104,761 delay minutes = USD 4,283,096 at the published variable cost (annualised: USD 4,283,096), USD 4,997,050 at the published total cost. 95% range at variable cost USD 1,376,801 to 7,189,391; ranked first in 1% and in the top two in 100% of bootstrap replicates.

### 3. Carrier performance in adverse weather (priority: No measurable gap)
- **Finding:** Carrier performance in adverse weather: delay 3,303 min above the best-quartile peers (95% range 0 to 16,215; 0.3% of all delay minutes; 3,236 min of pure selection noise already removed, 49% of the raw gap). Largest contributors: DL (44%), B6 (28%), WN (28%). Benchmark sensitivity: 2,349 min against the 10th percentile, 0 min against the median. Controls ladder (gap in min; share of flights that have a valid benchmark): without aircraft category 17,470 (30%); with aircraft category (headline) 2,993 (3%); with aircraft category and destination 0 (0%). Flights without a valid benchmark are unmeasured, not shown to be zero; carriers that fly one aircraft type cannot be compared with same-type peers everywhere. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): weather at origin Precipitation (36.9 vs 16.4 min/flight, q=0.00077); carrier F9 (27.4 vs 16.4 min/flight, q=0.00018); carrier FL (24.5 vs 16.4 min/flight, q=7.2e-11); carrier YV (24.2 vs 16.4 min/flight, q=2e-05).
- **Action:** Pre-plan contingency for low-visibility and precipitation hours (earlier cancellations/swaps, buffers, de-icing and gate resources) and compare recovery against the best-performing carriers in the same conditions.
- **Owner:** Operations control / flight dispatch
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 3,303 delay minutes = USD 185,737 at the published variable cost (annualised: USD 185,737), USD 213,699 at the published total cost. 95% range at variable cost USD 0 to 911,675; ranked first in 0% and in the top two in 0% of bootstrap replicates.

## How to read the numbers
- **Gap, not forecast.** The gap is delay that comparable peers under the same observed conditions already avoid. Differences the data cannot see (fleet, gates, network structure) may explain part of it, and capturing a gap needs real operational change.
- **Not additive.** The levers overlap (a carrier's slow turnarounds also show up inside the load comparison). Do not add the rows up.
- **Costs** are the FAA/BTS Form 41 published values (2018 USD), converted to 2013 dollars with the BLS CPI-U ratio (0.9277); the two bounds are the published variable and total cost per block minute.
- **Annualisation** is only produced when the data covers at least 300 days, because delay is seasonal.
