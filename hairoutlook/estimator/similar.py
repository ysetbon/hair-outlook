"""'Patients like you': nearest past cases, shown next to the estimate for trust."""
from __future__ import annotations

import pandas as pd

from hairoutlook.data.schema import PatientProfile
from hairoutlook.estimator.quantile_model import STAGE_ORDER, target


def nearest(p: PatientProfile, cohort: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    d = ((cohort["sex"] != p.sex.value) * 3.0
         + (cohort["stage"].map(STAGE_ORDER) - STAGE_ORDER[p.stage]).abs() * 2.0
         + (cohort["duration"] - p.duration).abs() * 0.6
         + (cohort["age"] - p.age).abs() / 15
         + (cohort["protocol"] != p.protocol.value) * 1.2
         + (cohort["adherence"] - p.adherence).abs() * 0.3)
    out = cohort.assign(distance=d, month6_change=target(cohort))
    return out.nsmallest(k, "distance")
