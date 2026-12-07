"""Back-test image providers on real before/after pairs.

For each patient with a month-0 and a month-6 photo of the same view:
generate month 6 from month 0, then compare with the real month-6 photo.
This is the benchmark that picks the image model.

Folder layout (one folder per patient, de-identified):
    pairs/<patient_id>/before.jpg
    pairs/<patient_id>/after.jpg      # real month-6 photo, same view
    pairs/<patient_id>/mask.png       # white = thinning area
    pairs/<patient_id>/meta.json      # {"change_pct": <real measured % change>}

    python scripts/backtest_images.py --pairs pairs --providers seedream openai
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from hairoutlook.imaging.measure import otsu_threshold, scalp_visible_ratio
from hairoutlook.imaging.providers import get_provider
from hairoutlook.imaging.simulate import simulate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--providers", nargs="+", default=["fake"])
    ap.add_argument("--out", default="backtest_results.csv")
    a = ap.parse_args()
    rows = []
    for d in sorted(Path(a.pairs).iterdir()):
        if not (d / "before.jpg").exists():
            continue
        before, after = Image.open(d / "before.jpg").convert("RGB"), Image.open(d / "after.jpg").convert("RGB")
        mask = Image.open(d / "mask.png")
        change = json.loads((d / "meta.json").read_text())["change_pct"]
        t = otsu_threshold(before, mask)
        real_after = scalp_visible_ratio(after, mask, t)
        for name in a.providers:
            # Give the model the REAL outcome, so we test image fidelity, not the estimator.
            res = simulate(before, mask, change, (change - 3, change + 3), get_provider(name))
            sim = min(res.candidates, key=lambda c: c.error).scalp_ratio if res.candidates else None
            rows.append({"patient": d.name, "provider": name, "accepted": res.accepted,
                         "real_after_ratio": round(real_after, 4),
                         "sim_ratio": None if sim is None else round(sim, 4),
                         "abs_error": None if sim is None else round(abs(sim - real_after), 4)})
            if res.image is not None:
                res.image.save(d / f"sim_{name}.jpg")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["patient"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} results -> {a.out}. Also review sim_*.jpg next to after.jpg by eye.")


if __name__ == "__main__":
    main()
