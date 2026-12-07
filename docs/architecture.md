# Architecture

```
 intake form ──► /estimate ──► baseline priors (now) / quantile model (after training)
                    │              ├─ trajectory P10..P90, months 0-18
                    │              ├─ response probability
                    │              ├─ session plan (clinic protocol table)
                    │              └─ similar past cases (kNN)
                    ▼
 photo + mask ──► /simulate
                    1. estimate → target scalp visibility for the masked area
                    2. prompt built from the numbers (imaging/prompts.py)
                    3. provider generates N candidates (Seedream / GPT Image / fake)
                    4. original pixels pasted back outside the mask
                    5. each candidate measured; keep the one closest to target,
                       reject anything outside the P25..P75 band, retry once
                    6. watermark → clinician approves → patient sees it
```

## Modules

| Path | Role |
|---|---|
| `hairoutlook/data/schema.py` | Data contract with the clinic |
| `hairoutlook/estimator/baseline.py` | Placeholder priors and scope rules |
| `hairoutlook/estimator/quantile_model.py` | Trainable quantile GBM + calibration check |
| `hairoutlook/estimator/plan.py` | Induction / checkpoint / maintenance schedule |
| `hairoutlook/estimator/similar.py` | Nearest past cases |
| `hairoutlook/imaging/measure.py` | Scalp-visible ratio (Otsu baseline → segmentation model later) |
| `hairoutlook/imaging/simulate.py` | Generate → composite → measure → select loop |
| `hairoutlook/imaging/providers.py` | Seedream (fal), OpenAI, fake |
| `hairoutlook/api.py` | FastAPI app |
| `web/demo/index.html` | Clickable pitch demo (static, no backend) |

## Roadmap

1. Data audit with the clinic (docs/data-request.md).
2. Replace `measure.py` with a hair/scalp segmentation model trained on clinic photos;
   validate against trichoscopy counts.
3. Train the quantile model; ship only if calibrated on held-out patients.
4. Back-test image providers on real pairs (scripts/backtest_images.py).
5. Patient app + clinician approval screen, Hebrew/RTL.
