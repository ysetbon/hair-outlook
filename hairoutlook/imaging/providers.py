"""Image-edit providers behind one interface, so models can be A/B tested.

Model ids change often: they are read from environment variables (see
.env.example). Check each provider's current docs before going live.

Patient photos leave your infrastructure here. Only enable a provider that has
a signed data-processing agreement and the patient's written consent.
"""
from __future__ import annotations

import base64
import io
import os
from typing import Protocol as TypingProtocol

from PIL import Image


class EditProvider(TypingProtocol):
    name: str

    def edit(self, image: Image.Image, mask: Image.Image, prompt: str,
             references: list[Image.Image], n: int) -> list[Image.Image]: ...


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode()


class SeedreamFal:
    """ByteDance Seedream edit via fal.ai (multi-reference editing)."""
    name = "seedream"

    def __init__(self) -> None:
        import fal_client  # pip install fal-client; needs FAL_KEY
        self._fal = fal_client
        self.model = os.environ.get("SEEDREAM_MODEL", "fal-ai/bytedance/seedream/v4/edit")

    def edit(self, image, mask, prompt, references, n):
        # Seedream takes no mask: the prompt names the area and we composite afterwards.
        urls = [_data_url(image)] + [_data_url(r) for r in references[:9]]
        out = self._fal.subscribe(self.model, arguments={
            "prompt": prompt, "image_urls": urls, "num_images": n,
        })
        import urllib.request
        return [Image.open(io.BytesIO(urllib.request.urlopen(i["url"]).read()))
                for i in out["images"]]


class OpenAIImage:
    """OpenAI GPT Image edit endpoint (mask is a hint, not a hard constraint)."""
    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI  # pip install openai; needs OPENAI_API_KEY
        self._client = OpenAI()
        self.model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2")

    def edit(self, image, mask, prompt, references, n):
        # OpenAI masks: transparent = area to edit.
        alpha = mask.convert("L").resize(image.size).point(lambda v: 0 if v > 127 else 255)
        m = image.convert("RGBA")
        m.putalpha(alpha)
        files = [("image.png", _png_bytes(image))] + [
            (f"ref{i}.png", _png_bytes(r)) for i, r in enumerate(references[:8])]
        res = self._client.images.edit(model=self.model, image=files, mask=("mask.png", _png_bytes(m)),
                                       prompt=prompt, n=n)
        return [Image.open(io.BytesIO(base64.b64decode(d.b64_json))) for d in res.data]


class FakeProvider:
    """Offline provider for tests and demos: darkens the masked area a little."""
    name = "fake"

    def __init__(self, strengths: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)) -> None:
        self.strengths = strengths

    def edit(self, image, mask, prompt, references, n):
        from hairoutlook.imaging.measure import mask_array
        import numpy as np
        a = np.asarray(image.convert("RGB"), dtype=np.float32)
        m = mask_array(mask, image.size)[..., None]
        outs = []
        for s in self.strengths[:n]:
            darker = np.where(m, a * (1 - s) + 40 * s, a)
            outs.append(Image.fromarray(darker.clip(0, 255).astype("uint8")))
        return outs


PROVIDERS = {"seedream": SeedreamFal, "openai": OpenAIImage, "fake": FakeProvider}


def get_provider(name: str) -> EditProvider:
    try:
        return PROVIDERS[name]()
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}") from None
