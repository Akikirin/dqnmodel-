"""
Adaptive fuzzy classification: linguistic classes (Low / Medium / High) are
fitted per parameter from data quantiles — not fixed [0, 0.33, 0.66] cuts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LINGUISTIC_LABELS = ("low", "medium", "high")


@dataclass
class TriangularMF:
    """Triangular membership function (a, b, c)."""

    a: float
    b: float
    c: float

    def membership(self, x: float) -> float:
        x = float(x)
        if x <= self.a or x >= self.c:
            return 0.0
        if abs(x - self.b) < 1e-12:
            return 1.0
        if self.a < x < self.b:
            return (x - self.a) / (self.b - self.a) if self.b != self.a else 0.0
        return (self.c - x) / (self.c - self.b) if self.c != self.b else 0.0

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "c": self.c}


@dataclass
class ParameterFuzzyClass:
    """Adaptive fuzzy classes for one parameter."""

    name: str
    mfs: dict[str, TriangularMF] = field(default_factory=dict)
    percentiles: dict[str, float] = field(default_factory=dict)
    data_min: float = 0.0
    data_max: float = 1.0

    def fuzzify(self, x: float) -> dict[str, float]:
        return {label: self.mfs[label].membership(x) for label in LINGUISTIC_LABELS}

    def defuzzify(self, memberships: dict[str, float]) -> float:
        centers = {"low": 0.0, "medium": 0.0, "high": 0.0}
        for label, mf in self.mfs.items():
            centers[label] = mf.b
        num = sum(memberships[k] * centers[k] for k in LINGUISTIC_LABELS)
        den = sum(memberships.values())
        return num / den if den > 1e-9 else self.percentiles.get("p50", 0.5)

    def dominant_class(self, x: float) -> str:
        mem = self.fuzzify(x)
        return max(mem, key=mem.get)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "data_min": self.data_min,
            "data_max": self.data_max,
            "percentiles": self.percentiles,
            "membership_functions": {k: v.to_dict() for k, v in self.mfs.items()},
        }


class AdaptiveFuzzyBank:
    """Collection of per-parameter adaptive fuzzy classifiers."""

    def __init__(self):
        self.parameters: dict[str, ParameterFuzzyClass] = {}

    def fit_column(self, name: str, values: np.ndarray | pd.Series) -> ParameterFuzzyClass:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            v = np.array([0.0, 0.5, 1.0])

        p10, p30, p50, p70, p90 = np.percentile(v, [10, 30, 50, 70, 90])
        vmin, vmax = float(v.min()), float(v.max())
        span = max(vmax - vmin, 1e-9)

        # Adaptive triangular MFs from data-driven breakpoints
        mfs = {
            "low": TriangularMF(vmin, p10, p30),
            "medium": TriangularMF(p30, p50, p70),
            "high": TriangularMF(p70, p90, vmax),
        }

        param = ParameterFuzzyClass(
            name=name,
            mfs=mfs,
            percentiles={
                "p10": float(p10),
                "p30": float(p30),
                "p50": float(p50),
                "p70": float(p70),
                "p90": float(p90),
            },
            data_min=vmin,
            data_max=vmax,
        )
        self.parameters[name] = param
        return param

    def fit_dataframe(self, df: pd.DataFrame, columns: list[str]) -> "AdaptiveFuzzyBank":
        for col in columns:
            if col in df.columns:
                self.fit_column(col, df[col].values)
        return self

    def get(self, name: str) -> ParameterFuzzyClass:
        if name not in self.parameters:
            raise KeyError(f"No adaptive fuzzy model for parameter: {name}")
        return self.parameters[name]

    def fuzzify_row(self, row: pd.Series, columns: list[str]) -> dict[str, dict[str, float]]:
        out = {}
        for col in columns:
            if col in self.parameters:
                out[col] = self.parameters[col].fuzzify(float(row[col]))
        return out

    def dominant_classes_row(self, row: pd.Series, columns: list[str]) -> dict[str, str]:
        return {
            col: self.parameters[col].dominant_class(float(row[col]))
            for col in columns
            if col in self.parameters
        }

    def export_summary(self) -> pd.DataFrame:
        rows = []
        for name, p in self.parameters.items():
            for label in LINGUISTIC_LABELS:
                mf = p.mfs[label]
                rows.append(
                    {
                        "parameter": name,
                        "fuzzy_class": label,
                        "mf_a": mf.a,
                        "mf_b": mf.b,
                        "mf_c": mf.c,
                        "p10": p.percentiles.get("p10"),
                        "p30": p.percentiles.get("p30"),
                        "p50": p.percentiles.get("p50"),
                        "p70": p.percentiles.get("p70"),
                        "p90": p.percentiles.get("p90"),
                        "data_min": p.data_min,
                        "data_max": p.data_max,
                    }
                )
        return pd.DataFrame(rows)

    def save_json(self, path: Path) -> None:
        payload = {name: p.to_dict() for name, p in self.parameters.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
