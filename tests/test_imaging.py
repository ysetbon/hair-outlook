import numpy as np
from PIL import Image

from hairoutlook.imaging.composite import composite_outside_mask
from hairoutlook.imaging.measure import scalp_visible_ratio, target_scalp_ratio
from hairoutlook.imaging.providers import FakeProvider
from hairoutlook.imaging.simulate import simulate


def synthetic_scalp(scalp_share=0.5, size=128, seed=0):
    """Light 'skin' pixels mixed with dark 'hair' pixels."""
    rng = np.random.default_rng(seed)
    hair = rng.random((size, size)) > scalp_share
    img = np.where(hair[..., None], [45, 32, 25], [225, 190, 165]).astype("uint8")
    return Image.fromarray(img)


def centre_mask(size=128):
    m = np.zeros((size, size), "uint8")
    m[32:96, 32:96] = 255
    return Image.fromarray(m)


def test_measure_scalp_ratio():
    r = scalp_visible_ratio(synthetic_scalp(0.4), centre_mask())
    assert 0.35 < r < 0.45


def test_target_ratio_drops_with_density():
    assert target_scalp_ratio(0.4, 25) < 0.4
    assert target_scalp_ratio(0.4, 0) == 0.4


def test_composite_keeps_outside_pixels():
    orig, gen = synthetic_scalp(), Image.new("RGB", (128, 128), (0, 255, 0))
    out = np.asarray(composite_outside_mask(orig, gen, centre_mask(), feather_px=0))
    assert (out[0:20, 0:20] == np.asarray(orig)[0:20, 0:20]).all()
    assert (out[60, 60] == [0, 255, 0]).all()


def test_simulate_selects_candidate_inside_band():
    before = synthetic_scalp(0.5)
    res = simulate(before, centre_mask(), median_pct=20, band_pct=(10, 30), provider=FakeProvider())
    assert res.candidates
    if res.accepted:
        lo, hi = res.band
        assert any(lo <= c.scalp_ratio <= hi for c in res.candidates)
        assert res.image is not None
