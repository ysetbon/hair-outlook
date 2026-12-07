"""Trainable estimator: quantile gradient boosting on the clinic's own outcomes.

Train on a CSV with hairoutlook.data.schema.TRAINING_COLUMNS. The target is the
% change in hair count at month 6. Each quantile gets its own model; predictions
are sorted so the quantiles never cross. Keep the baseline estimator as the
fallback until this beats it on held-out patients (see scripts/train_estimator.py).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from hairoutlook.data.schema import FEMALE_STAGES, MALE_STAGES, Protocol

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
STAGE_ORDER = {s: i / (len(MALE_STAGES) - 1) for i, s in enumerate(MALE_STAGES)}
STAGE_ORDER.update({s: i / (len(FEMALE_STAGES) - 1) for i, s in enumerate(FEMALE_STAGES)})


def features(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame({
        "female": (df["sex"] == "f").astype(int),
        "age": df["age"].astype(float),
        "stage": df["stage"].map(STAGE_ORDER).astype(float),
        "duration": df["duration"].astype(float),
        "adherence": df["adherence"].astype(float),
        "te": (df["loss_type"] == "te").astype(int),
    })
    for p in Protocol:
        x[f"proto_{p.value}"] = (df["protocol"] == p.value).astype(int)
    return x


def target(df: pd.DataFrame) -> pd.Series:
    return 100 * (df["month6_count"] / df["baseline_count"] - 1)


@dataclass
class QuantileModel:
    models: dict[float, GradientBoostingRegressor]

    @classmethod
    def fit(cls, df: pd.DataFrame, seed: int = 0) -> "QuantileModel":
        x, y = features(df), target(df)
        models = {}
        for q in QUANTILES:
            m = GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=200,
                                          max_depth=2, learning_rate=0.05,
                                          min_samples_leaf=15, random_state=seed)
            models[q] = m.fit(x, y)
        return cls(models)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = features(df)
        raw = np.column_stack([self.models[q].predict(x) for q in QUANTILES])
        raw.sort(axis=1)  # no crossing quantiles
        return pd.DataFrame(raw, columns=[f"p{int(q * 100)}" for q in QUANTILES], index=df.index)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.models))

    @classmethod
    def load(cls, path: str | Path) -> "QuantileModel":
        return cls(pickle.loads(Path(path).read_bytes()))


def coverage(pred: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Calibration check: share of real outcomes inside each predicted band."""
    return {
        "inside_p10_p90": float(((y >= pred["p10"]) & (y <= pred["p90"])).mean()),  # target ~0.80
        "inside_p25_p75": float(((y >= pred["p25"]) & (y <= pred["p75"])).mean()),  # target ~0.50
        "median_abs_error": float((y - pred["p50"]).abs().median()),
    }
