"""Train the quantile model and compare it with the baseline priors.

    python scripts/train_estimator.py --csv data/clinic_outcomes.csv --out models/quantile.pkl
    python scripts/train_estimator.py --synthetic      # dry run on synthetic data

Hold-out split is by patient. Ship the trained model only if its 80% band
covers ~80% of held-out patients and its median error beats the baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from hairoutlook.data.schema import LossType, PatientProfile, Protocol, Sex, TRAINING_COLUMNS
from hairoutlook.data.synthetic import make_cohort
from hairoutlook.estimator import baseline
from hairoutlook.estimator.quantile_model import QuantileModel, coverage, target


def baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        p = PatientProfile(Sex(r.sex), int(r.age), LossType(r.loss_type), r.stage,
                           int(r.duration), Protocol(r.protocol), int(r.adherence))
        e = baseline.estimate(p, 6)
        rows.append({"p10": e.p10, "p25": e.p25, "p50": e.median, "p75": e.p75, "p90": e.p90})
    return pd.DataFrame(rows, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="models/quantile.pkl")
    a = ap.parse_args()
    if not a.csv and not a.synthetic:
        ap.error("give --csv or --synthetic")
    df = make_cohort(600) if a.synthetic else pd.read_csv(a.csv)
    missing = set(TRAINING_COLUMNS) - set(df.columns)
    if missing:
        raise SystemExit(f"CSV is missing columns: {sorted(missing)}")
    df = df[df["loss_type"] != "aa"]
    train, test = train_test_split(df, test_size=0.25, random_state=0)
    model = QuantileModel.fit(train)
    y = target(test)
    report = {"n_train": len(train), "n_test": len(test),
              "trained": coverage(model.predict(test), y),
              "baseline": coverage(baseline_predictions(test), y)}
    print(json.dumps(report, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
