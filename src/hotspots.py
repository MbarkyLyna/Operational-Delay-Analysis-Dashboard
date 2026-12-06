"""Hotspot detection: which segments carry clearly more delay than the rest?

Flights on the same day share weather, congestion and disruptions, so flights are not independent and a
naive test finds hotspots that are really bad days. The tests below therefore compare a segment with the
rest of the network ON THE SAME DAY (day fixed effects) and measure uncertainty across days (day-clustered).

Two within-day tests live here:
  * `fe_cluster_p`  (used)    day-matched mean contrast, precision-weighted, day-cluster-robust standard error
                              (one-sided t with days-1 degrees of freedom).
  * `legacy_wilcoxon_p`       the earlier test: signed-rank test on the daily contrasts, every day weighted
                              equally. Kept ONLY so the power study can compare the two.

Why the new one has more power: the signed-rank test throws away the size of each day's contrast and counts a
day with 2 segment flights as much as a day with 40. The weighted contrast uses both, and the clustered
standard error still respects that flights of one day are dependent. `power_study` measures the gain on the
real flights (see below) instead of asserting it.

POWER STUDY (semi-synthetic, base data is REAL): add `delta` extra delay minutes to the real flights of one
chosen segment, run the whole procedure (all segments, Benjamini-Hochberg FDR), and record whether the
chosen segment is detected. Repeated over many target segments and several deltas. A shuffled-label null
(destination labels shuffled among flights of the same day) shows that the new test keeps its size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import kpis

DIMENSIONS = (
    ("carrier", "carrier"), ("origin", "origin airport"), ("airport", "destination airport"),
    ("hour_band", "time of day"), ("weekday", "weekday"), ("aircraft_category", "aircraft category"),
    ("weather_state", "weather at origin"), ("load_level", "schedule load"),
)


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


class DayTable:
    """Per-day sums of an outcome for every segment of one dimension, plus per-day network totals."""

    def __init__(self, day: np.ndarray, seg: np.ndarray, y: np.ndarray):
        self.n_days = int(day.max()) + 1
        codes, self.names = pd.factorize(seg, sort=True)
        self.n_seg = len(self.names)
        key = codes.astype(np.int64) * self.n_days + day
        size = self.n_seg * self.n_days
        self.n = np.bincount(key, minlength=size).reshape(self.n_seg, self.n_days).astype(float)
        self.s = np.bincount(key, weights=y, minlength=size).reshape(self.n_seg, self.n_days)
        self.tot_n = self.n.sum(axis=0)
        self.tot_s = self.s.sum(axis=0)

    def contrasts(self, i: int, s_override: np.ndarray | None = None):
        """Per day: segment mean minus mean of the other flights that day, and the precision weight."""
        s = self.s[i] if s_override is None else s_override
        n1, n0 = self.n[i], self.tot_n - self.n[i]
        tot_s = self.tot_s if s_override is None else self.tot_s + (s_override - self.s[i])
        ok = (n1 > 0) & (n0 > 0)
        d = s[ok] / n1[ok] - (tot_s[ok] - s[ok]) / n0[ok]
        w = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
        return d, w


def fe_cluster_p(d: np.ndarray, w: np.ndarray, min_days: int = 5) -> float:
    """One-sided p that the day-matched contrast is > 0 (day-cluster-robust, t with G-1 df)."""
    G = len(d)
    if G < min_days or w.sum() <= 0:
        return 1.0
    theta = float((w * d).sum() / w.sum())
    var = float(((w * (d - theta)) ** 2).sum() / w.sum() ** 2 * G / (G - 1))
    if var <= 0:
        return 0.0 if theta > 0 else 1.0
    return float(stats.t.sf(theta / np.sqrt(var), df=G - 1))


def legacy_wilcoxon_p(d: np.ndarray, w: np.ndarray, min_days: int = 5) -> float:
    if len(d) < min_days or np.all(d == 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, alternative="greater").pvalue)
    except ValueError:
        return 1.0


def _weekday_p(day_mean: np.ndarray, day_wd: np.ndarray, seg: str) -> float:
    """Weekday segments are whole days: Welch t on the daily means (day is the unit)."""
    a, b = day_mean[day_wd == seg], day_mean[day_wd != seg]
    if len(a) < 5 or len(b) < 5:
        return 1.0
    return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)


def segment_table(op: pd.DataFrame, ycol: str, by: str, method: str = "fe", y: np.ndarray | None = None,
                  seg: np.ndarray | None = None) -> pd.DataFrame:
    """All segments of one dimension: n, mean, p-value (one-sided: segment worse than the rest)."""
    yv = op[ycol].to_numpy(float) if y is None else y
    sv = op[by].to_numpy() if seg is None else seg
    day = pd.factorize(op["flight_date"], sort=True)[0]
    tab = DayTable(day, sv, yv)
    rows = []
    if by == "weekday":
        wd = op.groupby(day)["weekday"].first().to_numpy()
        dm = np.where(tab.tot_n > 0, tab.tot_s / np.maximum(tab.tot_n, 1), np.nan)
        keep = ~np.isnan(dm)
    for i, name in enumerate(tab.names):
        n = int(tab.n[i].sum())
        if by == "weekday":
            p = _weekday_p(dm[keep], wd[keep], name)
        else:
            d, w = tab.contrasts(i)
            p = fe_cluster_p(d, w) if method == "fe" else legacy_wilcoxon_p(d, w)
        rows.append({"segment": name, "n": n, "mean": float(tab.s[i].sum() / n) if n else np.nan, "p": p})
    return pd.DataFrame(rows)


def find_hotspots(op: pd.DataFrame, ycol: str, hcfg: dict, dims=DIMENSIONS, method: str = "fe") -> pd.DataFrame:
    """Segments clearly worse than the rest: size AND effect AND FDR-controlled significance."""
    avg = float(op[ycol].mean())
    parts = []
    for by, label in dims:
        if by not in op.columns:
            continue
        t = segment_table(op, ycol, by, method)
        t = t[(t["n"] >= hcfg["min_flights"]) & (t["n"] < len(op))]
        t.insert(0, "dimension", label)
        parts.append(t)
    if not parts:
        return pd.DataFrame(columns=["dimension", "segment", "n", "mean", "p", "q", "ratio", "hotspot"])
    out = pd.concat(parts, ignore_index=True)
    out["q"] = bh_qvalues(out["p"].to_numpy())
    out["ratio"] = out["mean"] / avg if avg > 0 else np.nan
    out["hotspot"] = (out["q"] < hcfg["fdr_alpha"]) & (out["ratio"] >= hcfg["min_ratio"])
    return out.sort_values(["hotspot", "ratio"], ascending=[False, False]).reset_index(drop=True)


def describe(hot: pd.DataFrame, avg: float, unit: str = "min/flight", top: int = 3) -> str:
    h = hot[hot["hotspot"]]
    if h.empty:
        return f"no segment is significantly worse than the rest (FDR-controlled, {len(hot)} segments tested)"
    parts = []
    for label in dict.fromkeys(h["dimension"]):
        sub = h[h["dimension"] == label].head(top)
        parts.append("; ".join(f"{label} {r.segment} ({r.mean:.1f} vs {avg:.1f} {unit}, q={r.q:.2g})" for r in sub.itertuples()))
    return "; ".join(parts)


# ----------------------------------------------------------------------------------------------
def _shuffle_within_day(seg: np.ndarray, day: np.ndarray, seed: int) -> np.ndarray:
    """Shuffle segment labels among the flights of each day: real segment effects vanish, days stay real."""
    r = np.random.default_rng(seed)
    order = np.lexsort((r.random(len(seg)), day))           # random order inside each day
    ref = np.lexsort((np.arange(len(seg)), day))            # original order inside each day
    out = np.empty_like(seg)
    out[order] = seg[ref]
    return out


def power_study(op: pd.DataFrame, hcfg: dict, seed: int = 42, ycol: str = "pos_delay", by: str = "airport",
                alpha: float = 0.05, n_null: int = 5) -> dict:
    """Detection rate of an injected extra delay, legacy test vs. day-fixed-effect test (see module docstring).

    Base = the real flights with the segment labels shuffled inside each day, so no real segment effect is
    left: at delta = 0 the "power" is the false-positive rate, and any detection at delta > 0 comes from the
    injected minutes alone.
    """
    ps = hcfg.get("power_study", {})
    deltas, n_targets = ps.get("deltas_min", [0, 2, 4, 6, 10]), ps.get("n_targets", 20)
    y0 = op[ycol].to_numpy(float)
    day = pd.factorize(op["flight_date"], sort=True)[0]
    seg = _shuffle_within_day(op[by].to_numpy(), day, seed)
    tab0 = DayTable(day, seg, y0)
    eligible = [i for i in range(tab0.n_seg) if tab0.n[i].sum() >= hcfg["min_flights"]]
    rng = np.random.default_rng(seed)
    targets = list(rng.choice(eligible, size=min(n_targets, len(eligible)), replace=False))

    def pvals(tab: DayTable, method: str) -> np.ndarray:
        p = np.ones(tab.n_seg)
        for i in eligible:
            d, w = tab.contrasts(i)
            p[i] = fe_cluster_p(d, w) if method == "fe" else legacy_wilcoxon_p(d, w)
        return p

    rows = []
    for delta in deltas:
        for method in ("legacy", "fe"):
            hit, fp = [], []
            for t in targets:
                tab = tab0 if delta == 0 else DayTable(day, seg, y0 + delta * (seg == tab0.names[t]))
                p = pvals(tab, method)
                q = np.ones(tab.n_seg)
                q[eligible] = bh_qvalues(p[eligible])
                hit.append(q[t] < alpha)
                others = [i for i in eligible if i != t]
                fp.append(float((q[others] < alpha).mean()))
            rows.append({"delta_min": delta, "method": method, "power": float(np.mean(hit)),
                         "other_segments_flagged_share": float(np.mean(fp)), "targets": len(targets)})
    # size of the unadjusted tests under repeated shuffles (nominal level = alpha)
    rej = {"legacy": [], "fe": []}
    for k in range(n_null):
        tab = DayTable(day, _shuffle_within_day(op[by].to_numpy(), day, seed + 100 + k), y0)
        for m in rej:
            rej[m].append(float((pvals(tab, m)[eligible] < alpha).mean()))
    return {
        "table": pd.DataFrame(rows),
        "null_rejection_rate": {m: float(np.mean(v)) for m, v in rej.items()},
        "n_segments": len(eligible), "dimension": by, "alpha": alpha, "base_mean": float(y0.mean()),
    }
