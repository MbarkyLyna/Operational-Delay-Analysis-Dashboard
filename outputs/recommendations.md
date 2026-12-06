# Recommendations to improve on-time performance and cost

_Real data (BTS on-time records, see README). Costs are published Form 41 figures; savings are MEASURED gaps to peers, not assumed shares. They rank actions, they do not forecast results._

## Context
- OTP over the period: **76.3%** (95% interval 76.1% to 76.4%; on-time = arrival delay <= 15 min), 327,346 operated flights. 1,175 flights were excluded for data-quality reasons: if all had been late OTP would be 76.0%, if all on time 76.4%.
- Completion factor 97.5% (8,255 cancellations; counted, not costed: no verified public cancellation cost). Delay cost USD 200,901,513 (published variable cost per block minute) to USD 237,962,378 (published total cost); 85% of delay minutes belong to aircraft with a published cost row, the rest are in minutes but not in dollars.
- Observed weather at the origin (low visibility or precipitation) explains 619,419 excess delay minutes (11.6% of all; 95% range 452,901 to 785,938; USD 23,282,415 to 27,588,687) versus matched normal-weather flights. Not an action; shown for scale.
- Where delay arises: Departure delay (before pushback) 75% of cost; En route / arrival (taxi, airborne, ATC, gate) 25% of cost. The source carries no delay-cause codes, so this is WHERE, not WHY.
- Peak hours OTP 77.1% vs 75.7% off-peak: difference +1.4 pts (day-bootstrap 95% interval +1.0 to +1.9); standardised over airport x aircraft-category +1.1 pts (+0.7 to +1.6). Naive chi-square p = 7.7e-21 (treats flights as independent, so optimistic).
- OTP trend: +0.17 points per 30 days (95% block-bootstrap interval -0.51 to +0.83; no trend can be claimed).
- Delay-risk model (logistic regression), evaluated on the last days of the period (time-based split): AUC 0.67 (95% interval 0.65 to 0.69; without weather 0.62), Brier skill vs prevalence-only baseline +7.4%, forward-chaining CV AUC 0.67. Weather is the observed value, so a real forecast would do worse.
- Time-zone check: pass_with_anchor (4 anchor checks run). Timestamps are UTC.

## Ranked actions

### 1. Carrier performance in normal weather (High priority)
- **Finding:** Carrier performance in normal weather: delay 634,656 min above the best-quartile peers (95% range 534,824 to 734,487; 14.6% of all delay minutes; 308,307 min of pure selection noise already removed). Largest contributors: EV (42%), B6 (19%), MQ (10%). Benchmark sensitivity: 1,008,172 min against the 10th percentile, 152,467 min against the median. Hotspots (day-matched test, FDR 5%): carrier F9 (27.4 vs 16.4 min/flight, q=1.6e-06); carrier FL (24.5 vs 16.4 min/flight, q=7.2e-11); carrier YV (24.2 vs 16.4 min/flight, q=2e-05).
- **Action:** Benchmark turnaround, boarding and dispatch practice against the best-performing peers on the same airports and time bands; target the carriers and time bands with the largest gap first.
- **Owner:** Carrier operations control
- **Measured gap:** 634,656 delay minutes = USD 21,811,648 at the published variable cost (annualised: USD 21,811,648), USD 26,088,063 at the published total cost. 95% range at variable cost USD 18,000,148 to 25,623,148; ranked first in 100% and in the top two in 100% of bootstrap replicates.

### 2. Schedule load at the origin (same time of day) (Medium priority)
- **Finding:** Schedule load at the origin (same time of day): delay 104,761 min above the best-quartile peers (95% range 27,479 to 182,044; 2.4% of all delay minutes; 286,108 min of pure selection noise already removed). Largest contributors: Medium (53%), High (35%), Low (12%). Benchmark sensitivity: 247,234 min against the 10th percentile, 0 min against the median. Hotspots (day-matched test, FDR 5%): time of day Evening (16h+) (24.3 vs 16.4 min/flight, q=4.8e-28).
- **Action:** Spread departures away from the highest-load hours of each airport where the schedule allows. Load levels are compared inside the same time-of-day band, so the build-up of delay through the day is not counted as a load effect.
- **Owner:** Network planning / slot coordination
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 104,761 delay minutes = USD 4,616,798 at the published variable cost (annualised: USD 4,616,798), USD 5,386,377 at the published total cost. 95% range at variable cost USD 1,484,070 to 7,749,526; ranked first in 0% and in the top two in 100% of bootstrap replicates.

### 3. Carrier performance in adverse weather (No measurable gap priority)
- **Finding:** Carrier performance in adverse weather: delay 19,497 min above the best-quartile peers (95% range 0 to 55,005; 1.9% of all delay minutes; 26,439 min of pure selection noise already removed). Largest contributors: B6 (30%), DL (22%), EV (14%). Benchmark sensitivity: 33,124 min against the 10th percentile, 0 min against the median. Hotspots (day-matched test, FDR 5%): weather at origin Precipitation (36.9 vs 16.4 min/flight, q=0.00075); carrier F9 (27.4 vs 16.4 min/flight, q=1.6e-06); carrier FL (24.5 vs 16.4 min/flight, q=7.2e-11); carrier YV (24.2 vs 16.4 min/flight, q=2e-05).
- **Action:** Pre-plan contingency for low-visibility and precipitation hours (earlier cancellations/swaps, buffers, de-icing and gate resources) and compare recovery against the best-performing carriers in the same conditions.
- **Owner:** Operations control / flight dispatch
- **Caution:** the gap disappears against a median benchmark (only the stricter best-quartile comparison shows it), so treat it as an upper estimate.
- **Measured gap:** 19,497 delay minutes = USD 714,304 at the published variable cost (annualised: USD 714,304), USD 839,079 at the published total cost. 95% range at variable cost USD 0 to 2,001,145; ranked first in 0% and in the top two in 0% of bootstrap replicates.

## How to read the numbers
- **Gap, not forecast.** The gap is delay that comparable peers under the same observed conditions already avoid. Differences the data cannot see (fleet, gates, network structure) may explain part of it, and capturing a gap needs real operational change.
- **Not additive.** The levers overlap (a carrier's slow turnarounds also show up inside the load comparison). Do not add the rows up.
- **Costs** are the FAA/BTS Form 41 published values in 2018 USD applied to 2013 flights, without inflation adjustment; the two bounds are the published variable and total cost per block minute.
- **Annualisation** is only produced when the data covers at least 300 days, because delay is seasonal.
