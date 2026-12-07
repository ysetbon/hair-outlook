import io
import json

from fastapi.testclient import TestClient

from hairoutlook.api import app
from tests.test_imaging import centre_mask, synthetic_scalp

client = TestClient(app)
PROFILE = {"sex": "m", "age": 34, "loss_type": "aga", "stage": "N3", "duration": 1,
           "protocol": "iprf", "adherence": 1}


def png(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def test_estimate():
    r = client.post("/estimate", json=PROFILE)
    assert r.status_code == 200
    body = r.json()
    assert len(body["trajectory"]) == 19 and len(body["similar_cases"]) == 5


def test_estimate_out_of_scope():
    r = client.post("/estimate", json={**PROFILE, "loss_type": "aa"})
    assert r.json()["trajectory"] == []


def test_bad_stage_rejected():
    assert client.post("/estimate", json={**PROFILE, "stage": "L2"}).status_code == 422


def test_simulate_with_fake_provider():
    r = client.post("/simulate", data={"profile": json.dumps(PROFILE), "month": 6, "provider": "fake"},
                    files={"photo": ("p.png", png(synthetic_scalp(0.5))), "mask": ("m.png", png(centre_mask()))})
    assert r.status_code == 200
    assert r.json()["needs_clinician_approval"] is True
