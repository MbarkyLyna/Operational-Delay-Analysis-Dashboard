"""Measured improvement opportunity: the benchmark gap.

The earlier version of this project multiplied each cost by an ASSUMED "addressable share". There is no
such number in the data, so it is gone. What the data CAN say is how much delay would disappear if
comparable operations all performed as well as the better-performing ones already do:

  gap = sum over cells below benchmark of (observed delay minutes - benchmark delay per flight x flights)

* A "cell" is one entity (e.g. one carrier) inside one stratum of comparable flights (same origin, month,
  time of day, distance band, weather state). Entities are only compared with peers in the same stratum.
* The benchmark of a stratum is the `benchmark_quantile` (default 25th percentile) of its entities' mean
  delay per flight: the level that 3 out of 4 peers do NOT reach.
* CROSS-FITTING removes the selection bias that would otherwise inflate the gap (picking the best of
  several noisy means and then measuring against it): days are split at random in two halves; benchmark and
  "which cells are above it" are determined on one half, the gap is measured on the other half, then the
  roles swap. Both directions and several random splits are averaged.
* NOISE FLOOR: the benchmark is an order statistic of noisy means, so even identical peers would show a
  small positive gap. The same procedure is run on placebo data (entity labels shuffled inside each stratum
  and day) and that floor is SUBTRACTED; the amount removed is reported.
* Ranges come from a day-level bootstrap of the WHOLE procedure (splits, benchmarks and gaps), so they
  cover sampling noise and the noise of the benchmark itself.
* Dollar figures use the two PUBLISHED cost bounds (src/costs.py), never an assumption. The sensitivity of
  the result to the benchmark quantile is reported next to the headline.

What a gap is NOT: a forecast. It is the delay already achieved by peers under the same observed
conditions; unobserved differences (fleet, gates, network structure) may explain part of it. Gaps of
different levers overlap and must not be added.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import kpis
from .costs import rate_series


@dataclass
class Lever:
    key: str
    label: str
    entity: str
    strata: list[str]
    where: dict | None = None            # {column: [allowed values]}
    owner: str = ""
    action: str = ""
    actionable: bool = True
    min_peers: int | None = None
    quantile: float | None = None       # overrides opportunity.benchmark_quantile (0 = best peer)
    note: str = ""
    # Extra strata added one step at a time to show how the gap shrinks as more is held constant
    # (reported as `strata_ladder`; the headline uses `strata`).
    ladder: list[tuple[str, list[str]]] = field(default_factory=list)


ADVERSE = ["Low visibility (<3 mi)", "Precipitation"]

LEVERS = [
    Lever(
        "carrier_normal", "Carrier performance in normal weather", "carrier",
        ["origin", "quarter", "hour_band", "distance_band", "aircraft_category"], {"weather_state": ["Normal"]},
        ladder=[("without aircraft category", ["origin", "quarter", "hour_band", "distance_band"]),
                ("with aircraft category (headline)", ["origin", "quarter", "hour_band", "distance_band", "aircraft_category"]),
                ("with aircraft category and destination", ["origin", "quarter", "hour_band", "distance_band", "aircraft_category", "destination"])],
        owner="Carrier operations control",
        action="Benchmark turnaround, boarding and dispatch practice against the best-performing peers on the same airports and time bands; "
               "target the carriers and time bands with the largest gap first.",
    ),
    Lever(
        "carrier_adverse", "Carrier performance in adverse weather", "carrier",
        ["origin", "hour_band", "distance_band", "weather_state", "aircraft_category"], {"weather_state": ADVERSE},
        ladder=[("without aircraft category", ["origin", "hour_band", "distance_band", "weather_state"]),
                ("with aircraft category (headline)", ["origin", "hour_band", "distance_band", "weather_state", "aircraft_category"]),
                ("with aircraft category and destination", ["origin", "hour_band", "distance_band", "weather_state", "aircraft_category", "destination"])],
        owner="Operations control / flight dispatch",
        action="Pre-plan contingency for low-visibility and precipitation hours (earlier cancellations/swaps, buffers, de-icing and gate resources) "
               "and compare recovery against the best-performing carriers in the same conditions.",
    ),
    Lever(
        "schedule_load", "Schedule load at the origin (same time of day)", "load_level",
        ["origin", "carrier", "quarter", "distance_band", "hour_band"], {"weather_state": ["Normal"]},
        owner="Network planning / slot coordination",
        action="Spread departures away from the highest-load hours of each airport where the schedule allows. Load levels are compared "
               "inside the same time-of-day band, so the build-up of delay through the day is not counted as a load effect.",
        min_peers=2,
    ),
]


@dataclass
class _Cells:
    day: np.ndarray
    cell: np.ndarray
    n: np.ndarray
    y: np.ndarray
    yr_low: np.ndarray
    r_low: np.ndarray
    yr_high: np.ndarray
    r_high: np.ndarray
    cell_stratum: np.ndarray
    cell_entity: np.ndarray
    entity_names: np.ndarray
    n_days: int
    total_minutes: float = 0.0
    total_cost_low: float = 0.0
    total_cost_high: float = 0.0
    strata_names: list = field(default_factory=list)


def _prepare(op: pd.DataFrame, lever: Lever, rates: dict, permute_seed: int | None = None) -> _Cells | None:
    d = op
    if lever.where:
        for col, vals in lever.where.items():
            d = d[d[col].isin(vals)]
    if lever.entity == "weather_state":
        d = d[d["weather_state"] != "Unknown"]
    if d.empty:
        return None
    y = d["arr_delay_min"].clip(lower=0).to_numpy(float)
    low, high = rate_series(d, rates, "low").to_numpy(float), rate_series(d, rates, "high").to_numpy(float)
    ok = ~np.isnan(low)
    day = pd.factorize(d["flight_date"], sort=True)[0]
    stratum = d.groupby(lever.strata, observed=True).ngroup().to_numpy()
    entity = pd.factorize(d[lever.entity], sort=True)[0]
    if permute_seed is not None:
        # Placebo: shuffle the entity labels among flights of the same stratum AND day. Real differences between
        # entities are destroyed; cell sizes, day-level shocks and noise stay. The gap this still produces is
        # the part of any gap that selection noise alone creates.
        r = np.random.default_rng(permute_seed).random(len(d))
        by_random = np.lexsort((r, day, stratum))
        by_entity = np.lexsort((entity, day, stratum))
        shuffled = np.empty_like(entity)
        shuffled[by_random] = entity[by_entity]
        entity = shuffled
    frame = pd.DataFrame({
        "day": day, "stratum": stratum, "entity": entity,
        "n": 1.0, "y": y,
        "yr_low": np.where(ok, y * np.nan_to_num(low), 0.0), "r_low": np.where(ok, low, 0.0),
        "yr_high": np.where(ok, y * np.nan_to_num(high), 0.0), "r_high": np.where(ok, high, 0.0),
    }, index=d.index)
    frame["cell"] = frame.groupby(["stratum", "entity"]).ngroup()
    cells = frame.groupby(["cell", "day"], sort=False)[["n", "y", "yr_low", "r_low", "yr_high", "r_high"]].sum().reset_index()
    cmap = frame.drop_duplicates("cell").sort_values("cell")
    return _Cells(
        day=cells["day"].to_numpy(), cell=cells["cell"].to_numpy(), n=cells["n"].to_numpy(), y=cells["y"].to_numpy(),
        yr_low=cells["yr_low"].to_numpy(), r_low=cells["r_low"].to_numpy(), yr_high=cells["yr_high"].to_numpy(), r_high=cells["r_high"].to_numpy(),
        cell_stratum=cmap["stratum"].to_numpy(), cell_entity=cmap["entity"].to_numpy(),
        entity_names=np.array(sorted(d[lever.entity].unique(), key=str)), n_days=int(frame["day"].max()) + 1,
        total_minutes=float(y.sum()), total_cost_low=float(frame["yr_low"].sum()), total_cost_high=float(frame["yr_high"].sum()),
    )


def support_share(c: _Cells, min_cell: int, min_peers: int) -> float:
    """Share of flights that sit in a stratum where a benchmark can be set at all.

    A cell counts when it would still hold `min_cell` flights in one half of the days (cross-fitting uses
    half-samples); a stratum counts when at least `min_peers` cells qualify. Whatever is outside has no valid
    benchmark, so its gap is unmeasured (counted as zero), not shown to be zero.
    """
    C = len(c.cell_stratum)
    n = np.bincount(c.cell, weights=c.n, minlength=C)
    elig = n / 2 >= min_cell
    peers = pd.Series(elig.astype(int)).groupby(c.cell_stratum).sum()
    ok_strata = set(peers[peers >= min_peers].index)
    covered = elig & np.isin(c.cell_stratum, list(ok_strata))
    return float(n[covered].sum() / max(n.sum(), 1.0))


def _half_gap(c: _Cells, wa: np.ndarray, wb: np.ndarray, q: float, min_cell: int, min_peers: int):
    """Benchmark from the days weighted by `wa`, gap measured on the days weighted by `wb`."""
    C = len(c.cell_stratum)
    wr_a, wr_b = wa[c.day], wb[c.day]
    nA = np.bincount(c.cell, weights=wr_a * c.n, minlength=C)
    yA = np.bincount(c.cell, weights=wr_a * c.y, minlength=C)
    nB = np.bincount(c.cell, weights=wr_b * c.n, minlength=C)
    yB = np.bincount(c.cell, weights=wr_b * c.y, minlength=C)
    ryl = np.bincount(c.cell, weights=wr_b * c.yr_low, minlength=C)
    rl = np.bincount(c.cell, weights=wr_b * c.r_low, minlength=C)
    ryh = np.bincount(c.cell, weights=wr_b * c.yr_high, minlength=C)
    rh = np.bincount(c.cell, weights=wr_b * c.r_high, minlength=C)
    elig = (nA >= min_cell) & (nB > 0)
    n_ent = len(c.entity_names)
    if not elig.any():
        return np.zeros(3), np.zeros(n_ent)
    mA = np.where(elig, yA / np.maximum(nA, 1), np.nan)
    df = pd.DataFrame({"s": c.cell_stratum[elig], "m": mA[elig]})
    g = df.groupby("s")["m"]
    bench = g.quantile(q)
    peers = g.size()
    valid = peers[peers >= min_peers].index
    b_cell = pd.Series(c.cell_stratum).map(bench.loc[bench.index.isin(valid)]).to_numpy(float)
    sel = elig & ~np.isnan(b_cell) & (mA > b_cell)
    b = np.where(sel, b_cell, 0.0)
    gap_min = np.where(sel, yB - b * nB, 0.0)
    gap_low = np.where(sel, ryl - b * rl, 0.0)
    gap_high = np.where(sel, ryh - b * rh, 0.0)
    ent = np.bincount(c.cell_entity, weights=gap_min, minlength=n_ent)
    return np.array([gap_min.sum(), gap_low.sum(), gap_high.sum()]), ent


def _estimate(c: _Cells, day_w: np.ndarray, q: float, min_cell: int, min_peers: int, repeats: int, rng, with_entities: bool = False):
    """Cross-fitted gap (minutes, USD low, USD high), scaled to the full weighted period."""
    out = np.zeros(3)
    ent = np.zeros(len(c.entity_names))
    k = 0
    for _ in range(repeats):
        fold = rng.random(c.n_days) < 0.5
        wa, wb = np.where(fold, day_w, 0.0), np.where(fold, 0.0, day_w)
        for a, b in ((wa, wb), (wb, wa)):
            if b.sum() == 0 or a.sum() == 0:
                continue
            g, e = _half_gap(c, a, b, q, min_cell, min_peers)
            scale = day_w.sum() / b.sum()
            out += g * scale
            ent += e * scale
            k += 1
    out, ent = out / max(k, 1), ent / max(k, 1)
    return (out, ent) if with_entities else out


def lever_opportunity(op: pd.DataFrame, lever: Lever, rates: dict, ocfg: dict, seed: int = 42, n_boot: int | None = None) -> dict | None:
    """Gap, bootstrap range, sensitivity to the benchmark quantile and the entities behind the gap."""
    c = _prepare(op, lever, rates)
    if c is None or c.n_days < 20:
        return None
    q = ocfg["benchmark_quantile"] if lever.quantile is None else lever.quantile
    min_cell = ocfg["min_cell_flights"]
    peers = lever.min_peers or ocfg["min_peers"]
    reps = ocfg["repeats"]
    n_boot = ocfg["bootstrap_n"] if n_boot is None else n_boot
    rng = np.random.default_rng(seed)

    point, ent = _estimate(c, np.ones(c.n_days), q, min_cell, peers, reps, rng, with_entities=True)
    sens = {}
    for qq in (ocfg.get("sensitivity_quantiles", [q]) if lever.quantile is None else [q]):
        sens[qq] = _estimate(c, np.ones(c.n_days), qq, min_cell, peers, reps, np.random.default_rng(seed + 1))
    boots = np.empty((n_boot, 3))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, c.n_days, c.n_days), minlength=c.n_days).astype(float)
        boots[b] = _estimate(c, w, q, min_cell, peers, max(1, reps // 2), rng)
    nulls = []
    for k in range(ocfg.get("null_permutations", 5)):
        cn = _prepare(op, lever, rates, permute_seed=seed * 1000 + k)
        nulls.append(_estimate(cn, np.ones(cn.n_days), q, min_cell, peers, reps, np.random.default_rng(seed + 7 + k)))
    null = np.mean(nulls, axis=0) if nulls else np.zeros(3)
    gross = point.copy()
    point = np.maximum(gross - null, 0.0)
    se = boots.std(axis=0, ddof=1)
    ladder = {}
    for name, strata in lever.ladder:
        lv2 = Lever(lever.key, lever.label, lever.entity, strata, lever.where, min_peers=lever.min_peers, quantile=lever.quantile)
        c2 = _prepare(op, lv2, rates)
        g2 = _estimate(c2, np.ones(c2.n_days), q, min_cell, peers, reps, np.random.default_rng(seed + 3))
        nl = np.mean([_estimate(_prepare(op, lv2, rates, permute_seed=seed * 1000 + k), np.ones(c2.n_days), q, min_cell, peers, reps,
                                np.random.default_rng(seed + 7 + k)) for k in range(ocfg.get("null_permutations", 5))], axis=0)
        ladder[name] = {"gap": np.maximum(g2 - nl, 0.0), "strata": strata, "support": support_share(c2, min_cell, peers)}
    ent_tbl = pd.DataFrame({lever.entity: c.entity_names, "gap_minutes": ent}).sort_values("gap_minutes", ascending=False)
    ent_tbl["share_of_gap"] = ent_tbl["gap_minutes"] / ent_tbl["gap_minutes"].sum() if ent_tbl["gap_minutes"].sum() > 0 else 0.0
    return {
        "lever": lever, "point": point, "gross": gross, "null_floor": null,
        "boots": np.maximum(boots - null, 0.0),
        # point +/- 1.96 bootstrap standard errors (the percentile interval is shifted by the resampling bias of
        # a benchmark-based estimator; the standard error is not)
        "ci_lo": np.maximum(point - 1.96 * se, 0.0), "ci_hi": point + 1.96 * se,
        "sensitivity": {k: np.maximum(v - null, 0.0) for k, v in sens.items()}, "strata_ladder": ladder,
        "entities": ent_tbl.reset_index(drop=True),
        "total_minutes": c.total_minutes, "total_cost_low": c.total_cost_low, "total_cost_high": c.total_cost_high,
        "n_days": c.n_days,
    }


def weather_exposure(op: pd.DataFrame, rates: dict, ocfg: dict, seed: int = 42) -> dict | None:
    """Extra delay in flights that departed in adverse observed weather, versus flights of the SAME carrier,
    origin, quarter, time-of-day band and distance band in normal weather.

    The benchmark here is a large fixed group (normal-weather flights), not a best-of-noisy-means, so no
    cross-fitting is needed. Not an action lever: it sizes how much delay the observed weather explains.
    """
    d = op[op["weather_state"] != "Unknown"]
    strata = ["origin", "carrier", "quarter", "hour_band", "distance_band"]
    if d.empty or (d["weather_state"] == "Normal").sum() == 0:
        return None
    y = d["arr_delay_min"].clip(lower=0).to_numpy(float)
    low, high = rate_series(d, rates, "low").to_numpy(float), rate_series(d, rates, "high").to_numpy(float)
    ok = ~np.isnan(low)
    f = pd.DataFrame({
        "day": pd.factorize(d["flight_date"], sort=True)[0], "s": d.groupby(strata, observed=True).ngroup().to_numpy(),
        "adverse": (d["weather_state"] != "Normal").to_numpy(), "state": d["weather_state"].to_numpy(),
        "n": 1.0, "y": y, "r_low": np.where(ok, low, 0.0), "r_high": np.where(ok, high, 0.0),
    })
    f["yr_low"], f["yr_high"] = f["y"] * f["r_low"], f["y"] * f["r_high"]
    S, n_days = int(f["s"].max()) + 1, int(f["day"].max()) + 1
    min_n = ocfg["min_cell_flights"]
    grp = f.groupby(["day", "s", "state"])[["n", "y", "r_low", "r_high", "yr_low", "yr_high"]].sum().reset_index()
    adv_states = sorted(set(f.loc[f["adverse"], "state"]))

    def run(w: np.ndarray):
        wr = w[grp["day"].to_numpy()]
        norm = (grp["state"] == "Normal").to_numpy()
        nn = np.bincount(grp["s"][norm], weights=(wr * grp["n"])[norm], minlength=S)
        yn = np.bincount(grp["s"][norm], weights=(wr * grp["y"])[norm], minlength=S)
        bench = np.where(nn >= min_n, yn / np.maximum(nn, 1), np.nan)
        out, per_state = np.zeros(3), {}
        covered = 0.0
        for st in adv_states:
            m = (grp["state"] == st).to_numpy()
            b = bench[grp["s"].to_numpy()[m]]
            use = ~np.isnan(b)
            wm = wr[m]
            n_, y_ = grp["n"].to_numpy()[m], grp["y"].to_numpy()[m]
            g_min = (wm * (y_ - np.nan_to_num(b) * n_))[use].sum()
            g_low = (wm * (grp["yr_low"].to_numpy()[m] - np.nan_to_num(b) * grp["r_low"].to_numpy()[m]))[use].sum()
            g_high = (wm * (grp["yr_high"].to_numpy()[m] - np.nan_to_num(b) * grp["r_high"].to_numpy()[m]))[use].sum()
            per_state[st] = np.array([g_min, g_low, g_high])
            out += per_state[st]
            covered += float((wm * n_)[use].sum() / max((wm * n_).sum(), 1e-9))
        return out, per_state, covered / max(len(adv_states), 1)

    point, per_state, cov = run(np.ones(n_days))
    rng = np.random.default_rng(seed)
    boots = np.array([run(np.bincount(rng.integers(0, n_days, n_days), minlength=n_days).astype(float))[0]
                      for _ in range(ocfg["bootstrap_n"])])
    se = boots.std(axis=0, ddof=1)
    lever = Lever("weather_exposure", "Weather exposure (context, not an action)", "weather_state", strata, None,
                  owner="-", action="Not controllable; shown to size how much delay the observed weather explains.", actionable=False,
                  note="Excess delay of flights departing in low visibility or precipitation versus matched normal-weather flights.")
    ent = pd.DataFrame({"weather_state": list(per_state), "gap_minutes": [v[0] for v in per_state.values()]})
    ent["share_of_gap"] = ent["gap_minutes"] / ent["gap_minutes"].sum() if ent["gap_minutes"].sum() > 0 else 0.0
    return {
        "lever": lever, "point": point, "gross": point.copy(), "null_floor": np.zeros(3), "boots": boots,
        "ci_lo": np.maximum(point - 1.96 * se, 0.0), "ci_hi": point + 1.96 * se, "sensitivity": {},
        "entities": ent.sort_values("gap_minutes", ascending=False).reset_index(drop=True),
        "total_minutes": float(y.sum()), "total_cost_low": float(f["yr_low"].sum()), "total_cost_high": float(f["yr_high"].sum()),
        "n_days": n_days, "benchmark_coverage": cov,
    }


def run_opportunity(df: pd.DataFrame, rates: dict, ocfg: dict, seed: int = 42, levers: list[Lever] | None = None) -> dict:
    """Run every lever; rank ACTIONABLE levers by their gap in dollars (low bound), with rank stability."""
    op = kpis.operated(df)
    levers = LEVERS if levers is None else levers
    res = {lv.key: lever_opportunity(op, lv, rates, ocfg, seed + i) for i, lv in enumerate(levers)}
    w = weather_exposure(op, rates, ocfg, seed + 99)
    if w is not None:
        res["weather_exposure"] = w
    res = {k: v for k, v in res.items() if v is not None}
    act = [k for k, v in res.items() if v["lever"].actionable]
    if act:
        nb = min(len(res[k]["boots"]) for k in act)
        cost = np.column_stack([res[k]["boots"][:nb, 1] for k in act])
        ranks = (-cost).argsort(axis=1).argsort(axis=1) + 1
        for i, k in enumerate(act):
            res[k]["prob_rank1"] = float((ranks[:, i] == 1).mean())
            res[k]["prob_top2"] = float((ranks[:, i] <= 2).mean())
    return res


def opportunity_table(res: dict, span_days: int, min_days_for_annualisation: int = 300) -> pd.DataFrame:
    rows = []
    for k, v in res.items():
        lv = v["lever"]
        m, lo, hi = v["point"], v["ci_lo"], v["ci_hi"]
        row = {
            "lever": k, "label": lv.label, "actionable": lv.actionable, "owner": lv.owner,
            "gap_minutes": m[0], "gap_minutes_lo": lo[0], "gap_minutes_hi": hi[0],
            "noise_floor_minutes_removed": v["null_floor"][0],
            "share_of_delay_minutes": m[0] / v["total_minutes"] if v["total_minutes"] > 0 else np.nan,
            "gap_usd_low_bound": m[1], "gap_usd_low_bound_lo": lo[1], "gap_usd_low_bound_hi": hi[1],
            "gap_usd_high_bound": m[2], "gap_usd_high_bound_lo": lo[2], "gap_usd_high_bound_hi": hi[2],
            "prob_rank1": v.get("prob_rank1", np.nan), "prob_top2": v.get("prob_top2", np.nan),
        }
        for q, s in v["sensitivity"].items():
            row[f"gap_minutes_q{int(round(q * 100)):02d}"] = s[0]
            row[f"gap_usd_low_bound_q{int(round(q * 100)):02d}"] = s[1]
        for name, v2 in v.get("strata_ladder", {}).items():
            tag = "base" if name.startswith("without") else ("fleet_dest" if "destination" in name else "fleet")
            row[f"gap_minutes_strata_{tag}"] = v2["gap"][0]
            row[f"benchmarkable_share_strata_{tag}"] = v2["support"]
        row["annualised_gap_usd_low_bound"] = m[1] * 365 / span_days if span_days >= min_days_for_annualisation else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out = out.sort_values(["actionable", "gap_usd_low_bound"], ascending=[False, False]).reset_index(drop=True)
    return out
