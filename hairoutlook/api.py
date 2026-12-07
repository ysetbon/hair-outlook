"""HTTP API: estimate, plan, similar cases, and photo simulation.

Run: uvicorn hairoutlook.api:app --reload
"""
from __future__ import annotations

import base64
import io
import os
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from hairoutlook.data.schema import LossType, PatientProfile, Protocol, Sex
from hairoutlook.data.synthetic import make_cohort
from hairoutlook.estimator import baseline
from hairoutlook.estimator.plan import make_plan
from hairoutlook.estimator.similar import nearest
from hairoutlook.imaging.providers import get_provider
from hairoutlook.imaging.simulate import simulate

app = FastAPI(title="Hair Outlook API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])

# Replace with the clinic's de-identified cohort once available.
COHORT = make_cohort()


class ProfileIn(BaseModel):
    sex: Sex
    age: int = Field(ge=12, le=100)
    loss_type: LossType
    stage: str
    duration: int = Field(ge=0, le=3)
    protocol: Protocol
    adherence: int = Field(ge=0, le=2)

    def to_profile(self) -> PatientProfile:
        p = PatientProfile(**self.model_dump())
        try:
            p.validate()
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return p


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/estimate")
def estimate(body: ProfileIn):
    p = body.to_profile()
    scope = baseline.check_scope(p)
    return {
        "scope": asdict(scope),
        "response_probability": None if not scope.in_scope else baseline.response_probability(p),
        "trajectory": [] if not scope.in_scope else [asdict(e) for e in baseline.trajectory(p)],
        "plan": asdict(make_plan(p)),
        "similar_cases": nearest(p, COHORT).drop(columns=["distance"]).to_dict("records"),
        "model": "baseline-priors-v0 (placeholder numbers)",
    }


@app.post("/simulate")
async def simulate_photo(
    profile: str = Form(..., description="ProfileIn as JSON"),
    month: int = Form(6, ge=1, le=18),
    provider: str = Form(os.environ.get("IMAGE_PROVIDER", "fake")),
    photo: UploadFile = File(...),
    mask: UploadFile = File(..., description="white = thinning area"),
):
    p = ProfileIn.model_validate_json(profile).to_profile()
    scope = baseline.check_scope(p)
    if not scope.in_scope:
        raise HTTPException(422, scope.note)
    e = baseline.estimate(p, month)
    before = Image.open(io.BytesIO(await photo.read())).convert("RGB")
    m = Image.open(io.BytesIO(await mask.read()))
    res = simulate(before, m, e.median, (e.p25, e.p75), get_provider(provider))
    img_b64 = None
    if res.image is not None:
        buf = io.BytesIO()
        res.image.save(buf, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buf.getvalue()).decode()
    return {
        "accepted": res.accepted,
        "image_jpeg_b64": img_b64,
        "needs_clinician_approval": True,
        "estimate": asdict(e),
        "scalp_ratio": {"before": res.before_ratio, "target": res.target_ratio, "band": res.band,
                        "candidates": [c.scalp_ratio for c in res.candidates]},
        "prompt": res.prompt,
    }
