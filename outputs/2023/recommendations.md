# Recommendations to improve on-time performance and cost

_Real data (BTS on-time records, see README). Costs are published Form 41 figures; savings are MEASURED gaps to peers, not assumed shares. They rank actions, they do not forecast results._

## Context
- OTP over the period: **79.3%** (95% interval 78.1% to 80.6%, day-clustered: flights on one day share conditions; on-time = arrival delay <= 15 min), 422,796 operated flights. 1,818 flights were excluded for data-quality reasons: if all had been late OTP would be 79.0%, if all on time 79.4%.
- Completion factor 97.5% (10,738 cancellations; counted, not costed: no verified public cancellation cost). Delay cost USD 422,314,469 (published variable cost per block minute) to USD 494,557,892 (published total cost); 98% of delay minutes belong to aircraft with a published cost row, the rest are in minutes but not in dollars.
- Observed weather at the origin (low visibility or precipitation) explains 801,701 excess delay minutes (11.3% of all; 95% range 610,902 to 992,501; USD 41,941,394 to 49,666,702) versus matched normal-weather flights. Not an action; shown for scale.
- Where delay arises: Departure delay (before pushback) 83% of cost; En route / arrival (taxi, airborne, ATC, gate) 17% of cost. The source carries no delay-cause codes, so this is WHERE, not WHY.
- Peak hours OTP 80.4% vs 78.6% off-peak: difference +1.8 pts (day-bootstrap 95% interval +1.4 to +2.2); standardised over airport x aircraft-category +1.9 pts (+1.4 to +2.3). Naive chi-square p = 4e-46 (treats flights as independent, so optimistic).
- OTP trend: +0.81 points per 30 days (95% block-bootstrap interval +0.12 to +1.43; a trend is supported).
- Delay-risk model (logistic regression), evaluated on the last days of the period (time-based split): AUC 0.66 (95% interval 0.65 to 0.68; without weather 0.64), Brier skill vs prevalence-only baseline +8.9%, forward-chaining CV AUC 0.66. Weather is the observed value, so a real forecast would do worse. An AUC below 0.7 is weak discrimination: read the model as context, not as an early-warning or steering tool.
- Gradient-boosted challenger (same features and split): AUC 0.66 (95% interval 0.64 to 0.68), Brier skill +6.0%, calibration error 0.072 (logistic: 0.064). A non-linear model adds -0.00 AUC.
- Time-zone check: pass_with_anchor (3 anchor checks run). Timestamps are UTC.

## Ranked actions

### 1. Carrier performance in normal weather (priority: High)
- **Finding:** Carrier performance in normal weather: delay 527,665 min above the best-quartile peers (95% range 431,038 to 624,291; 9.6% of all delay minutes; 314,304 min of pure selection noise already removed, 37% of the raw gap). Largest contributors: B6 (69%), AA (8%), OO (6%). Benchmark sensitivity: 872,044 min against the 10th percentile, 177,775 min against the median. Controls ladder (gap in min; share of flights that have a valid benchmark): without aircraft category 950,424 (95%); with aircraft category (headline) 548,182 (79%); with aircraft category and destination 8,567 (5%). Flights without a valid benchmark are unmeasured, not shown to be zero; carriers that fly one aircraft type cannot be compared with same-type peers everywhere. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): carrier F9 (35.0 vs 16.8 min/flight, q=1.6e-09); carrier B6 (25.8 vs 16.8 min/flight, q=2.4e-38); carrier OO (23.6 vs 16.8 min/flight, q=3.1e-08).
- **Action:** Benchmark turnaround, boarding and dispatch practice against the best-performing peers on the same airports and time bands; target the carriers and time bands with the largest gap first.
- **Owner:** Carrier operations control
- **Measured gap:** 527,665 delay minutes = USD 31,670,468 at the published variable cost (annualised: USD 31,670,468), USD 37,028,241 at the published total cost. 95% range at variable cost USD 25,498,593 to 37,842,344; ranked first in 100% and in the top two in 100% of bootstrap replicates.

### 2. Schedule load at the origin (same time of day) (priority: No measurable gap)
- **Finding:** Schedule load at the origin (same time of day): delay 85,512 min above the best-quartile peers (95% range 0 to 188,017; 1.6% of all delay minutes; 358,795 min of pure selection noise already removed, 81% of the raw gap). Largest contributors: Low (40%), Medium (39%), High (21%). Benchmark sensitivity: 262,022 min against the 10th percentile, 0 min against the median. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): time of day Evening (16h+) (23.4 vs 16.8 min/flight, q=1.1e-27).
- **Action:** Spread departures away from the highest-load hours of each airport where the schedule allows. Load levels are compared inside the same time-of-day band, so the build-up of delay through the day is not counted as a load effect.
- **Owner:** Network planning / slot coordination
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 85,512 delay minutes = USD 4,721,334 at the published variable cost (annualised: USD 4,721,334), USD 5,552,513 at the published total cost. 95% range at variable cost USD 0 to 11,145,089; ranked first in 0% and in the top two in 91% of bootstrap replicates.

### 3. Carrier performance in adverse weather (priority: Medium (benchmark-dependent))
- **Finding:** Carrier performance in adverse weather: delay 64,725 min above the best-quartile peers (95% range 19,878 to 109,572; 4.0% of all delay minutes; 64,050 min of pure selection noise already removed, 50% of the raw gap). Largest contributors: B6 (74%), DL (13%), AA (5%). Benchmark sensitivity: 120,788 min against the 10th percentile, 0 min against the median. Controls ladder (gap in min; share of flights that have a valid benchmark): without aircraft category 101,492 (71%); with aircraft category (headline) 51,639 (55%); with aircraft category and destination 234 (0%). Flights without a valid benchmark are unmeasured, not shown to be zero; carriers that fly one aircraft type cannot be compared with same-type peers everywhere. Hotspots (day-matched test, day- and aircraft-clustered errors, FDR 5%): carrier F9 (35.0 vs 16.8 min/flight, q=1.6e-09); carrier B6 (25.8 vs 16.8 min/flight, q=2.4e-38); carrier OO (23.6 vs 16.8 min/flight, q=3.1e-08); weather at origin Precipitation (28.5 vs 16.8 min/flight, q=0.00052).
- **Action:** Pre-plan contingency for low-visibility and precipitation hours (earlier cancellations/swaps, buffers, de-icing and gate resources) and compare recovery against the best-performing carriers in the same conditions.
- **Owner:** Operations control / flight dispatch
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 64,725 delay minutes = USD 3,623,203 at the published variable cost (annualised: USD 3,623,203), USD 4,262,647 at the published total cost. 95% range at variable cost USD 873,748 to 6,372,658; ranked first in 0% and in the top two in 9% of bootstrap replicates.

## How to read the numbers
- **Gap, not forecast.** The gap is delay that comparable peers under the same observed conditions already avoid. Differences the data cannot see (fleet, gates, network structure) may explain part of it, and capturing a gap needs real operational change.
- **Not additive.** The levers overlap (a carrier's slow turnarounds also show up inside the load comparison). Do not add the rows up.
- **Costs** are the FAA/BTS Form 41 published values (2018 USD), deflated to 2013 dollars with the BLS CPI-U ratio (1.2134); the two bounds are the published variable and total cost per block minute.
- **Annualisation** is only produced when the data covers at least 300 days, because delay is seasonal.
