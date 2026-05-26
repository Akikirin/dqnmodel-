"""Fuzzy TOPSIS with FPIS, FNIS, and closeness (per-customer product ranking)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_fuzzy import AdaptiveFuzzyBank
from .config import COST_CRITERIA, TOPSIS_CRITERIA, criterion_display_name

HML_MAP = {"low": "L", "medium": "M", "high": "H"}
TIE_EPS = 1e-9


def _clip_criteria_matrix(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), 0.0, None)


def _benefit_columns(criteria_names: list[str]) -> list[str]:
    return [c for c in criteria_names if c not in COST_CRITERIA]


def fuzzify_criterion(
    value: float,
    fuzzy_bank: AdaptiveFuzzyBank | None,
    name: str,
) -> tuple[str, str]:
    val = float(np.clip(value, 0, 1))
    if fuzzy_bank and name in fuzzy_bank.parameters:
        dc = fuzzy_bank.get(name).dominant_class(val)
    else:
        dc = "low" if val < 0.33 else ("medium" if val < 0.66 else "high")
    return dc, HML_MAP.get(dc, "M")


def _rescale_per_customer(raw: np.ndarray) -> np.ndarray:
    """Map closeness_raw to [0, 1] within one customer (best=1, worst=0)."""
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 1e-12:
        return np.full_like(raw, 0.5, dtype=float)
    return (raw - lo) / (hi - lo)


def _pick_recommended_row(group: pd.DataFrame, criteria_names: list[str]) -> pd.Series:
    """Tie-break: highest topsis_score, then lowest cost, then highest benefit mean."""
    g = group.copy()
    mx = g["topsis_score"].max()
    cand = g[g["topsis_score"] >= mx - TIE_EPS]
    benefit_cols = [c for c in _benefit_columns(criteria_names) if c in cand.columns]
    sort_cols = []
    ascending = []
    if "operational_complexity" in cand.columns:
        sort_cols.append("operational_complexity")
        ascending.append(True)
    if benefit_cols:
        cand["_benefit_mean"] = cand[benefit_cols].mean(axis=1)
        sort_cols.append("_benefit_mean")
        ascending.append(False)
    sort_cols.append("product_id")
    ascending.append(True)
    cand = cand.sort_values(sort_cols, ascending=ascending)
    return cand.iloc[0]


def build_topsis_score_lookup(topsis_results: pd.DataFrame) -> dict[tuple[int, int], float]:
    lookup: dict[tuple[int, int], float] = {}
    for _, row in topsis_results.iterrows():
        key = (int(row["customer_id"]), int(row["product_id"]))
        lookup[key] = float(row["topsis_score"])
    return lookup


def topsis_results_or_outcomes(topsis: "FuzzyTOPSIS", outcomes_df: pd.DataFrame) -> pd.DataFrame:
    """Use cached TOPSIS results when present; avoid `df or other` (ambiguous truth value)."""
    tr = getattr(topsis, "_results_df", None)
    return tr if tr is not None else outcomes_df


def build_top_k_lookup(
    topsis_results: pd.DataFrame,
    k: int = 5,
) -> dict[int, list[int]]:
    """Per customer: top-k product_ids by rescaled topsis_score."""
    out: dict[int, list[int]] = {}
    for cid, group in topsis_results.groupby("customer_id"):
        top = group.nlargest(k, "topsis_score")
        out[int(cid)] = top["product_id"].astype(int).tolist()
    return out


def export_top_k_per_customer(
    topsis_results: pd.DataFrame,
    k: int = 5,
    prod_inv: dict | None = None,
    cust_inv: dict | None = None,
) -> pd.DataFrame:
    rows = []
    for cid, group in topsis_results.groupby("customer_id"):
        top = group.nlargest(k, "topsis_score").reset_index(drop=True)
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            rec = row.to_dict()
            rec["rank_in_slate"] = rank
            rec["customer_id"] = int(cid)
            rows.append(rec)
    out = pd.DataFrame(rows)
    if prod_inv and "product_id" in out.columns:
        out["product_code"] = out["product_id"].map(prod_inv)
    if cust_inv and "customer_id" in out.columns:
        out["customer_code"] = out["customer_id"].map(cust_inv)
    return out.reset_index(drop=True)


def build_recommended_product_lookup(
    topsis_results: pd.DataFrame,
    criteria_names: list[str] | None = None,
) -> dict[int, int]:
    criteria_names = criteria_names or list(TOPSIS_CRITERIA)
    out: dict[int, int] = {}
    for cid, group in topsis_results.groupby("customer_id"):
        row = _pick_recommended_row(group, criteria_names)
        out[int(cid)] = int(row["product_id"])
    return out


def compute_topsis_quality_metrics(topsis_results: pd.DataFrame) -> dict:
    """Summary stats for analysis_summary.json."""
    if topsis_results is None or topsis_results.empty:
        return {
            "topsis_score_saturation_pct": 0.0,
            "topsis_mean_score_spread": 0.0,
            "topsis_n_tied_at_top": 0.0,
        }
    saturated = 0
    spreads = []
    ties = []
    for _, g in topsis_results.groupby("customer_id"):
        raw = g["closeness_raw"].values.astype(float)
        rescaled = g["topsis_score"].values.astype(float)
        spreads.append(float(rescaled.max() - rescaled.min()))
        if float(raw.max()) > 0.99:
            saturated += 1
        mx = float(raw.max())
        ties.append(int((raw >= mx - TIE_EPS).sum()))
    n_cust = max(topsis_results["customer_id"].nunique(), 1)
    return {
        "topsis_score_saturation_pct": float(saturated / n_cust),
        "topsis_mean_score_spread": float(np.mean(spreads)) if spreads else 0.0,
        "topsis_n_tied_at_top": float(np.mean(ties)) if ties else 0.0,
    }


class FuzzyTOPSIS:
    """
    Per-customer TOPSIS on raw normalized criteria (not defuzzified centroids).
    topsis_score = per-customer rescaled closeness (best product = 1.0).
    Fuzzy H/M/L labels are computed separately for display.
    """

    def __init__(
        self,
        fuzzy_bank: AdaptiveFuzzyBank | None = None,
        weights: np.ndarray | None = None,
        criteria_names: list[str] | None = None,
    ):
        self.criteria_names = criteria_names or list(TOPSIS_CRITERIA)
        self.fuzzy_bank = fuzzy_bank
        n = len(self.criteria_names)
        if weights is None:
            self.weights = np.ones(n, dtype=float) / n
        else:
            w = np.asarray(weights, dtype=float)
            self.weights = w / w.sum()
        self.last_fpis: np.ndarray | None = None
        self.last_fnis: np.ndarray | None = None
        self._results_df: pd.DataFrame | None = None
        self._recommend_lookup: dict[int, int] = {}

    def _benefit_mask(self) -> np.ndarray:
        benefit = np.ones(len(self.criteria_names), dtype=bool)
        for j, name in enumerate(self.criteria_names):
            if name in COST_CRITERIA:
                benefit[j] = False
        return benefit

    def compute_details(self, decision_matrix: np.ndarray) -> dict:
        """TOPSIS on raw normalized criteria (closeness_raw)."""
        x = _clip_criteria_matrix(decision_matrix)
        if x.ndim == 1:
            x = x.reshape(1, -1)

        denom = np.sqrt((x**2).sum(axis=0)) + 1e-12
        r = x / denom
        v = r * self.weights

        benefit = self._benefit_mask()
        fpis = np.where(benefit, v.max(axis=0), v.min(axis=0))
        fnis = np.where(benefit, v.min(axis=0), v.max(axis=0))
        self.last_fpis = fpis
        self.last_fnis = fnis

        d_pos = np.sqrt(((v - fpis) ** 2).sum(axis=1))
        d_neg = np.sqrt(((v - fnis) ** 2).sum(axis=1))
        closeness_raw = d_neg / (d_pos + d_neg + 1e-12)

        return {
            "normalized_r": r,
            "weighted_v": v,
            "fpis": fpis,
            "fnis": fnis,
            "d_positive": d_pos,
            "d_negative": d_neg,
            "closeness": closeness_raw,
            "closeness_raw": closeness_raw,
        }

    def score_batch(self, decision_matrix: np.ndarray) -> np.ndarray:
        return self.compute_details(decision_matrix)["closeness_raw"]

    def score(self, criteria: np.ndarray) -> float:
        return float(self.score_batch(criteria)[0])

    def _record_row(
        self,
        customer_id: int,
        product_id: int,
        row: pd.Series,
        closeness_raw: float,
        topsis_score: float,
        v_row: np.ndarray,
        d_pos: float,
        d_neg: float,
    ) -> dict:
        rec = {
            "customer_id": customer_id,
            "product_id": product_id,
            "closeness_raw": float(closeness_raw),
            "closeness_coefficient": float(closeness_raw),
            "topsis_score": float(topsis_score),
            "distance_to_FPIS": float(d_pos),
            "distance_to_FNIS": float(d_neg),
        }
        for j, c in enumerate(self.criteria_names):
            val = float(np.clip(row[c], 0, 1))
            display = criterion_display_name(c)
            rec[c] = val
            rec[display] = val
            rec[f"{c}_weighted"] = float(v_row[j])
            rec[f"{display}_weighted"] = float(v_row[j])
            fuzzy_class, hml = fuzzify_criterion(val, self.fuzzy_bank, c)
            rec[f"{c}_fuzzy_class"] = fuzzy_class
            rec[f"{c}_fuzzy_HML"] = hml
            rec[f"{display}_fuzzy_HML"] = hml
        return rec

    def evaluate_outcomes_by_customer(self, outcomes_df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        for cid, group in outcomes_df.groupby("customer_id", sort=True):
            group = group.sort_values("product_id").reset_index(drop=True)
            mat = _clip_criteria_matrix(group[self.criteria_names].values.astype(float))
            if mat.shape[0] == 0:
                continue
            details = self.compute_details(mat)
            closeness_raw = details["closeness_raw"]
            rescaled = _rescale_per_customer(closeness_raw)
            v = details["weighted_v"]
            d_pos = details["d_positive"]
            d_neg = details["d_negative"]
            for i in range(len(group)):
                prow = group.iloc[i]
                rows.append(
                    self._record_row(
                        int(cid),
                        int(prow["product_id"]),
                        prow,
                        closeness_raw[i],
                        rescaled[i],
                        v[i],
                        d_pos[i],
                        d_neg[i],
                    )
                )

        out = pd.DataFrame(rows)
        if not out.empty:
            out["topsis_rank"] = (
                out.groupby("customer_id")["topsis_score"]
                .rank(ascending=False, method="dense")
                .astype(int)
            )
            self._results_df = out
            self._recommend_lookup = build_recommended_product_lookup(
                out, self.criteria_names
            )
        return out

    def evaluate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if "customer_id" in df.columns and "product_id" in df.columns:
            if df.groupby("customer_id").size().max() > 1:
                return self.evaluate_outcomes_by_customer(df)
        return self._evaluate_legacy(df)

    def _evaluate_legacy(self, df: pd.DataFrame) -> pd.DataFrame:
        mat = _clip_criteria_matrix(df[self.criteria_names].values.astype(float))
        details = self.compute_details(mat)
        closeness_raw = details["closeness_raw"]
        rescaled = _rescale_per_customer(closeness_raw)
        v = details["weighted_v"]
        d_pos = details["d_positive"]
        d_neg = details["d_negative"]

        rows = []
        for idx, (_, row) in enumerate(df.iterrows()):
            cid = int(row["customer_id"]) if "customer_id" in row else 0
            pid = int(row["product_id"]) if "product_id" in row else idx
            rows.append(
                self._record_row(
                    cid,
                    pid,
                    row,
                    closeness_raw[idx],
                    rescaled[idx],
                    v[idx],
                    d_pos[idx],
                    d_neg[idx],
                )
            )
        out = pd.DataFrame(rows)
        if "customer_id" in out.columns and "step" in df.columns:
            out["step"] = df["step"].values
            out["topsis_rank"] = (
                out.groupby(["customer_id", "step"])["topsis_score"]
                .rank(ascending=False, method="dense")
                .astype(int)
            )
        return out

    def recommend_product(self, customer_id: int) -> int | None:
        return self._recommend_lookup.get(int(customer_id))

    def score_lookup(self, topsis_results: pd.DataFrame | None = None) -> dict[tuple[int, int], float]:
        df = topsis_results if topsis_results is not None else self._results_df
        if df is None or df.empty:
            return {}
        return build_topsis_score_lookup(df)

    def recommended_lookup(
        self, topsis_results: pd.DataFrame | None = None
    ) -> dict[int, int]:
        if topsis_results is not None and not topsis_results.empty:
            return build_recommended_product_lookup(topsis_results, self.criteria_names)
        return dict(self._recommend_lookup)

    def export_best_per_customer(
        self,
        topsis_results: pd.DataFrame,
        prod_inv: dict | None = None,
        cust_inv: dict | None = None,
    ) -> pd.DataFrame:
        picks = []
        for cid, group in topsis_results.groupby("customer_id"):
            picks.append(_pick_recommended_row(group, self.criteria_names))
        best = pd.DataFrame(picks)
        if prod_inv:
            best["product_code"] = best["product_id"].map(prod_inv)
        if cust_inv:
            best["customer_code"] = best["customer_id"].map(cust_inv)
        return best.reset_index(drop=True)

    def export_best_per_step(
        self,
        topsis_results: pd.DataFrame,
        states_df: pd.DataFrame,
        prod_inv: dict | None = None,
        cust_inv: dict | None = None,
    ) -> pd.DataFrame:
        best = self.export_best_per_customer(topsis_results, prod_inv, cust_inv)
        steps = states_df[["customer_id", "step"]].drop_duplicates()
        return steps.merge(best, on="customer_id", how="left", suffixes=("", "_rec"))

    def fpis_fnis_dataframe(self) -> pd.DataFrame:
        if self.last_fpis is None or self.last_fnis is None:
            return pd.DataFrame()
        rows = []
        for i, name in enumerate(self.criteria_names):
            display = criterion_display_name(name)
            rows.append(
                {
                    "criterion": name,
                    "criterion_display": display,
                    "FPIS": float(self.last_fpis[i]),
                    "FNIS": float(self.last_fnis[i]),
                    "criterion_type": "benefit" if name not in COST_CRITERIA else "cost",
                }
            )
        return pd.DataFrame(rows)

    def save_fpis_fnis(self, path: Path) -> None:
        df = self.fpis_fnis_dataframe()
        if not df.empty:
            export = df.rename(columns={"criterion_display": "criterion_label"})
            export.to_csv(path, index=False)
        payload = {
            "criteria": self.criteria_names,
            "criteria_display": [criterion_display_name(c) for c in self.criteria_names],
            "weights": self.weights.tolist(),
            "FPIS": self.last_fpis.tolist() if self.last_fpis is not None else [],
            "FNIS": self.last_fnis.tolist() if self.last_fnis is not None else [],
        }
        path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
