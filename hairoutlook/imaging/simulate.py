"""Generate -> composite -> measure -> select.

The image model proposes candidates; our own measurement decides which one
matches the predicted density. A candidate outside the predicted band is
rejected, so the picture can never promise more than the estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from hairoutlook.imaging.composite import add_watermark, composite_outside_mask
from hairoutlook.imaging.measure import (otsu_threshold, scalp_visible_ratio,
                                         target_scalp_ratio)
from hairoutlook.imaging.prompts import REFERENCE_NOTE, build_prompt
from hairoutlook.imaging.providers import EditProvider


@dataclass
class Candidate:
    image: Image.Image
    scalp_ratio: float
    error: float


@dataclass
class SimulationResult:
    accepted: bool
    image: Image.Image | None
    target_ratio: float
    band: tuple[float, float]
    before_ratio: float
    candidates: list[Candidate]
    prompt: str


def simulate(before: Image.Image, mask: Image.Image, median_pct: float,
             band_pct: tuple[float, float], provider: EditProvider,
             references: list[Image.Image] | None = None, n: int = 4,
             max_rounds: int = 2) -> SimulationResult:
    """band_pct: (low, high) % change, e.g. the P25..P75 estimate."""
    t = otsu_threshold(before, mask)
    before_ratio = scalp_visible_ratio(before, mask, t)
    target = target_scalp_ratio(before_ratio, median_pct)
    # Higher density -> less scalp, so the band flips.
    band = (target_scalp_ratio(before_ratio, band_pct[1]), target_scalp_ratio(before_ratio, band_pct[0]))
    prompt = build_prompt(median_pct, before_ratio, target)
    if references:
        prompt += " " + REFERENCE_NOTE

    cands: list[Candidate] = []
    for _ in range(max_rounds):
        for raw in provider.edit(before, mask, prompt, references or [], n):
            img = composite_outside_mask(before, raw, mask)
            r = scalp_visible_ratio(img, mask, t)
            cands.append(Candidate(img, r, abs(r - target)))
        inside = [c for c in cands if band[0] <= c.scalp_ratio <= band[1]]
        if inside:
            best = min(inside, key=lambda c: c.error)
            return SimulationResult(True, add_watermark(best.image), target, band,
                                    before_ratio, cands, prompt)
    return SimulationResult(False, None, target, band, before_ratio, cands, prompt)
