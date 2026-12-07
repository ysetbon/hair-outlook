"""Baseline estimator: transparent priors, used until the clinic's own data trains a model.

All numbers here are PLACEHOLDERS. The protocol baselines are anchored loosely on
a 2026 RCT in women (hair count +14.5% PRP vs +26.5% PRF at 24 weeks). Every
modifier must be replaced or validated with the clinic's data before any patient
sees an estimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from hairoutlook.data.schema import LossType, PatientProfile, Protocol, Sex

PROTOCOL_GAIN_M6 = {  # median % change in hair count at month 6
    Protocol.prp: 14.0,
    Protocol.iprf: 24.0,
    Protocol.prp_mn: 18.0,
    Protocol.iprf_mn: 28.0,
}
STAGE_FACTOR = {"N2": 1.2, "N3": 1.1, "N4": 1.0, "N5": 0.75, "N6": 0.45,
                "L1": 1.15, "L2": 0.95, "L3": 0.5}
STAGE_SEVERITY = {"N2": .25, "N3": .4, "N4": .55, "N5": .7, "N6": .85,
                  "L1": .3, "L2": .55, "L3": .8}
DURATION_FACTOR = (1.15, 1.0, 0.8, 0.6)
ADHERENCE_FACTOR = (0.9, 1.0, 1.1)
TAU_MONTHS = 2.2           # response time constant
DECAY_MONTHS = 6.0         # fade time constant after stopping
RESPONSE_THRESHOLD = 5.0   # % change counted as "visible response"


@dataclass
class Estimate:
    month: float
    median: float
    p10: float
    p25: float
    p75: float
    p90: float


@dataclass
class Scope:
    in_scope: bool
    note: str | None


def check_scope(p: PatientProfile) -> Scope:
    """Cases the estimator must not quote numbers for."""
    if p.loss_type == LossType.aa:
        return Scope(False, "Patchy hair loss is outside the model's scope: physician assessment.")
    if STAGE_FACTOR[p.stage] < 0.5 and p.duration >= 2:
        return Scope(False, "Advanced, long-standing loss: route to physician consult.")
    if p.loss_type == LossType.unknown:
        return Scope(True, "No diagnosis yet: range is wider; trichological diagnosis first.")
    if p.loss_type == LossType.te:
        return Scope(True, "Shedding often settles on its own; part of any gain may not be the treatment.")
    return Scope(True, None)


def gain_month6(p: PatientProfile) -> float:
    g = (PROTOCOL_GAIN_M6[p.protocol] * STAGE_FACTOR[p.stage]
         * DURATION_FACTOR[p.duration] * ADHERENCE_FACTOR[p.adherence])
    g *= 1.05 if p.age < 35 else 0.9 if p.age > 50 else 1.0
    if p.loss_type == LossType.te:
        g *= 1.2
    return g


def spread(p: PatientProfile, g: float) -> float:
    sd = 0.45 * abs(g) + 6.0
    return sd * (1.5 if p.loss_type == LossType.unknown else 1.0)


def curve(g6: float, month: float, stop_after: float | None = None) -> float:
    """Median trajectory. stop_after: month at which maintenance stops."""
    norm = 1 - math.exp(-6 / TAU_MONTHS)
    if stop_after is not None and month > stop_after:
        at_stop = g6 * (1 - math.exp(-stop_after / TAU_MONTHS)) / norm
        return at_stop * math.exp(-(month - stop_after) / DECAY_MONTHS) - (month - stop_after) * 0.4
    return g6 * (1 - math.exp(-month / TAU_MONTHS)) / norm


def estimate(p: PatientProfile, month: float) -> Estimate:
    p.validate()
    g = gain_month6(p)
    sd = spread(p, g) * min(1.0, month / 6)
    m = curve(g, month)
    return Estimate(month, m, m - 1.28 * sd, m - 0.674 * sd, m + 0.674 * sd, m + 1.28 * sd)


def response_probability(p: PatientProfile) -> float:
    g = gain_month6(p)
    sd = spread(p, g)
    return 0.5 * (1 + math.erf((g - RESPONSE_THRESHOLD) / (sd * math.sqrt(2))))


def severity(p: PatientProfile) -> float:
    return STAGE_SEVERITY[p.stage]


def trajectory(p: PatientProfile, months: int = 18) -> list[Estimate]:
    return [estimate(p, m) for m in range(months + 1)]


__all__ = ["Estimate", "Scope", "check_scope", "estimate", "trajectory",
           "response_probability", "gain_month6", "curve", "severity", "Sex"]
