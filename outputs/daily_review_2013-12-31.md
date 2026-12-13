# Daily operations review, Tuesday 31 December 2013

_Generated from the data extract named in the README (real BTS flights in the shipped configuration)._

## Warnings
- 1 flight(s) excluded for data-quality reasons (OTP between 77.1% and 77.2% if they are counted).

## Headline
- Flights: 776 scheduled, 759 operated, 16 cancelled
- OTP: **77.2%** (28-day mean 65.2% over 28 days, z = +0.68, normal)
  - 95% interval for today's OTP: 74.1% to 80.0% (759 flights; flight-level Wilson, optimistic because flights on one day share conditions)
  - Binomial check against the pooled baseline rate: p = 9.9e-12 (accounts for today's volume; the z-score does not)
  - Same weekday in the baseline: mean OTP 54.8% over 4 days
- Average arrival delay: 12.4 min, 90th percentile 35 min
- Delay cost (published Form 41 rates, variable to total): USD 328,227 to 390,195 (28-day mean of the variable bound USD 692,876, z = -0.90, normal); 89% of delay minutes have a published cost

## Five most delayed flights
| Flight | Route | Tail | Arrival delay (min) | Where the delay arose |
|---|---|---|---|---|
| B62402 | JFK-BUF | N292JB | 231 | Departure delay (before pushback) |
| EV4171 | EWR-MSN | N19966 | 222 | Departure delay (before pushback) |
| B61407 | JFK-IAD | N292JB | 195 | Departure delay (before pushback) |
| EV4381 | EWR-DTW | N16151 | 188 | Departure delay (before pushback) |
| EV4140 | EWR-ATL | N16999 | 173 | Departure delay (before pushback) |

## Where today's delay arose (the source has no cause codes)
- Departure delay (before pushback): USD 196,273 (6,131 min, 65% of delay minutes)
- En route / arrival (taxi, airborne, ATC, gate): USD 131,954 (3,309 min, 35% of delay minutes)

## Watch list
- DEN: OTP 53% over 17 flights
- SAN: OTP 57% over 7 flights
- SLC: OTP 43% over 7 flights
- HOU: OTP 29% over 7 flights
- MSY: OTP 50% over 8 flights
- STL: OTP 43% over 7 flights
- BTV: OTP 57% over 7 flights
