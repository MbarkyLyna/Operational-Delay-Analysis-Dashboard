"""Published delay-cost rates (see config.yaml for the source) turned into USD per delay minute."""
from __future__ import annotations

import pandas as pd


def load_rates(cfg: dict) -> dict:
    """Return {"low": {category: usd_per_min}, "high": {...}}.

    low  = published variable cost per block minute (fuel + maintenance + crew),
    high = published total cost per block minute (variable + fixed).
    Rows of one category are averaged with the published block hours as weights.
    """
    table = cfg["cost"]["form41_2018_per_block_hour"]
    low, high = {}, {}
    for cat, rows in table.items():
        hours = sum(r["block_hours"] for r in rows)
        low[cat] = sum(r["variable"] * r["block_hours"] for r in rows) / hours / 60.0
        high[cat] = sum(r["total"] * r["block_hours"] for r in rows) / hours / 60.0
    return {"low": low, "high": high}


def uncosted(cfg: dict) -> set[str]:
    return set(cfg["cost"].get("uncosted_categories", []))


def rate_series(df: pd.DataFrame, rates: dict, which: str = "low") -> pd.Series:
    """USD per delay minute for every row; NaN for categories declared uncosted.

    A category that is neither costed nor declared uncosted is an ERROR (never silently costed at zero).
    """
    table = rates[which]
    r = df["aircraft_category"].map(table)
    skip = set(rates.get("_uncosted", ()))
    bad = r.isna() & ~df["aircraft_category"].isin(skip)
    if bad.any():
        raise ValueError(
            f"No published cost for aircraft categories {sorted(df.loc[bad, 'aircraft_category'].unique())}; "
            "add them to cost.form41_2018_per_block_hour or list them under cost.uncosted_categories."
        )
    return r


def with_uncosted(rates: dict, cfg: dict) -> dict:
    return {**rates, "_uncosted": sorted(uncosted(cfg))}
