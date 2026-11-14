"""Configuration loading and shared paths."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class Paths:
    """All input/output locations of the pipeline."""

    base: Path = ROOT

    @property
    def raw(self) -> Path:
        return self.base / "data" / "raw" / "flights_raw.csv"

    @property
    def clean(self) -> Path:
        return self.base / "data" / "processed" / "flights_clean.csv"

    @property
    def outputs(self) -> Path:
        return self.base / "outputs"

    @property
    def figures(self) -> Path:
        return self.outputs / "figures"

    @property
    def tables(self) -> Path:
        return self.outputs / "tables"

    def ensure(self) -> None:
        for p in (self.raw.parent, self.clean.parent, self.figures, self.tables):
            p.mkdir(parents=True, exist_ok=True)
