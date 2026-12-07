"""Measure how much scalp shows inside a region of a photo.

BASELINE ONLY: separates skin from hair by luminance with Otsu's threshold. It
assumes dark hair on lighter skin under even, standardised lighting. Replace it
with a trained segmentation model (and trichoscopy counts) for production; the
rest of the pipeline only depends on the function signature.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def mask_array(mask: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Binary mask; white (or opaque) = region of interest."""
    m = mask.resize(size)
    if m.mode in ("RGBA", "LA"):
        return np.asarray(m.getchannel("A")) > 127
    return np.asarray(m.convert("L")) > 127


def scalp_visible_ratio(img: Image.Image, mask: Image.Image,
                        threshold: float | None = None) -> float:
    """Share of pixels in the mask that look like scalp (lighter than hair).

    Pass the threshold measured on the 'before' photo when comparing images, so
    before and after are judged on the same scale.
    """
    g = _gray(img)
    m = mask_array(mask, img.size)
    if not m.any():
        raise ValueError("mask is empty")
    t = threshold_otsu(g[m]) if threshold is None else threshold
    return float((g[m] > t).mean())


def otsu_threshold(img: Image.Image, mask: Image.Image) -> float:
    g = _gray(img)
    return float(threshold_otsu(g[mask_array(mask, img.size)]))


def target_scalp_ratio(before_ratio: float, density_change_pct: float) -> float:
    """Approximate scalp visibility after a density change.

    Treats hair coverage as 1 - scalp_ratio and scales it with density. This is a
    first-order approximation; calibrate it on real before/after pairs.
    """
    coverage = (1 - before_ratio) * (1 + density_change_pct / 100)
    return float(min(1.0, max(0.0, 1 - coverage)))
