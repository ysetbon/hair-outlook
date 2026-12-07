"""Session plan: induction, checkpoints, maintenance.

Counts and intervals are PLACEHOLDERS; the clinic owns its protocol table.
Once data exists, the maintenance interval should come from measured fade
rates in patients who stopped (see hairoutlook.estimator.baseline.DECAY_MONTHS).
"""
from __future__ import annotations

from dataclasses import dataclass

from hairoutlook.data.schema import PatientProfile
from hairoutlook.estimator.baseline import DURATION_FACTOR, STAGE_FACTOR


@dataclass
class Plan:
    induction_months: list[int]
    maintenance_months: list[int]
    checkpoint_months: list[int]
    maintenance_every: int


def make_plan(p: PatientProfile, horizon: int = 18) -> Plan:
    harder = STAGE_FACTOR[p.stage] * DURATION_FACTOR[p.duration] < 0.8
    n_ind = 4 if harder else 3
    every = 4 if harder else 6
    induction = list(range(n_ind))
    maintenance = list(range(n_ind - 1 + every, horizon + 1, every))
    return Plan(induction, maintenance, [4, 6, 12], every)
