# Recommendations to improve on-time performance and cost

_Based on SIMULATED data. Savings are scenario estimates built from the cost and addressable-share assumptions in `config.yaml`; they rank actions, they do not forecast results._

## Context
- OTP over the period: **80.3%** (on-time = arrival delay <= 15 min), 9,883 operated flights, estimated delay cost EUR 6,548,080.
- Peak hours (07-09h, 16-18h) OTP 79.0% vs 80.9% off-peak (chi-square p = 0.031).
- OTP trend: +0.20 points per 30 days (p = 0.63).
- Delay-risk model (logistic regression) AUC on held-out flights: 0.70.

## Ranked actions
### 1. Reactionary (late inbound aircraft) (High priority)
- **Finding:** Reactionary (late inbound aircraft) accounts for 27% of attributed delay minutes (31,694 min, est. EUR 2,080,115 over 180 days). Hotspots: time of day Midday (09-15h) (4.5 vs 3.2 min/flight on average); airport FRA (5.3 vs 3.2 min/flight on average); weekday Sun (4.9 vs 3.2 min/flight on average).
- **Action:** Add turnaround buffer on rotations where late inbound aircraft propagate delay, and protect the first departures of the day; review tail assignment so tight rotations avoid delay-prone aircraft.
- **Owner:** Network planning / OCC
- **Scenario saving:** EUR 520,029 over the period (about EUR 1,054,503 per year), assuming 25% of this cause is addressable.

### 2. Passenger & baggage (High priority)
- **Finding:** Passenger & baggage accounts for 13% of attributed delay minutes (15,247 min, est. EUR 1,059,340 over 180 days). Hotspots: weekday Fri (2.1 vs 1.5 min/flight on average).
- **Action:** Review boarding-gate closure discipline and baggage-loading cut-offs, especially on Fridays and Sundays.
- **Owner:** Ground handling / Customer services
- **Scenario saving:** EUR 158,901 over the period (about EUR 322,216 per year), assuming 15% of this cause is addressable.

### 3. Technical (High priority)
- **Finding:** Technical accounts for 19% of attributed delay minutes (22,862 min, est. EUR 1,494,770 over 180 days). Hotspots: aircraft category Turboprop (3.1 vs 2.3 min/flight on average); airport LHR (3.5 vs 2.3 min/flight on average).
- **Action:** Check maintenance planning and spares for the most affected aircraft category; target recurring defects.
- **Owner:** Maintenance / Engineering
- **Scenario saving:** EUR 149,477 over the period (about EUR 303,106 per year), assuming 10% of this cause is addressable.

### 4. Aircraft & ramp handling (Medium priority)
- **Finding:** Aircraft & ramp handling accounts for 6% of attributed delay minutes (7,637 min, est. EUR 536,105 over 180 days). Hotspots: no segment stands out, the cause is spread evenly.
- **Action:** Audit ramp handling steps (fuelling, catering, cleaning, loading) against planned turnaround times.
- **Owner:** Ground handling
- **Scenario saving:** EUR 80,416 over the period (about EUR 163,065 per year), assuming 15% of this cause is addressable.

### 5. Crew & flight operations (Medium priority)
- **Finding:** Crew & flight operations accounts for 9% of attributed delay minutes (11,170 min, est. EUR 756,605 over 180 days). Hotspots: airport MUC (1.5 vs 1.1 min/flight on average).
- **Action:** Review crew check-in and rest-rule buffers and standby coverage on the affected rotations.
- **Owner:** Crew planning / Flight operations
- **Scenario saving:** EUR 75,660 over the period (about EUR 153,423 per year), assuming 10% of this cause is addressable.

### 6. ATC & airport (Low priority)
- **Finding:** ATC & airport accounts for 14% of attributed delay minutes (17,258 min, est. EUR 1,145,755 over 180 days). Hotspots: aircraft category Turboprop (2.2 vs 1.7 min/flight on average); time of day Evening (16h+) (2.2 vs 1.7 min/flight on average); airport CDG (2.8 vs 1.7 min/flight on average); weekday Thu (2.2 vs 1.7 min/flight on average).
- **Action:** Re-time departures away from congested peak windows and congested airports where schedule allows.
- **Owner:** Network planning / Slot coordination
- **Scenario saving:** EUR 57,288 over the period (about EUR 116,167 per year), assuming 5% of this cause is addressable.

### 7. Weather (Low priority)
- **Finding:** Weather accounts for 11% of attributed delay minutes (13,331 min, est. EUR 915,040 over 180 days). Hotspots: airport BER (2.2 vs 1.3 min/flight on average); weekday Sun (2.0 vs 1.3 min/flight on average).
- **Action:** Use the weather-warning days to pre-plan contingency: extra buffers, standby aircraft and early passenger information.
- **Owner:** OCC
- **Scenario saving:** EUR 45,752 over the period (about EUR 92,775 per year), assuming 5% of this cause is addressable.
