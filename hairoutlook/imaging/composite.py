"""Paste the original pixels back outside the mask.

Edit models treat masks as a hint and may change faces, skin or background.
Compositing guarantees that only the treated area can differ from the original.
"""
from __future__ import annotations

from PIL import Image, ImageFilter

from hairoutlook.imaging.measure import mask_array


def composite_outside_mask(original: Image.Image, generated: Image.Image,
                           mask: Image.Image, feather_px: int = 6) -> Image.Image:
    gen = generated.convert("RGB").resize(original.size, Image.LANCZOS)
    m = Image.fromarray((mask_array(mask, original.size) * 255).astype("uint8"), "L")
    if feather_px:
        m = m.filter(ImageFilter.GaussianBlur(feather_px))
    return Image.composite(gen, original.convert("RGB"), m)


def add_watermark(img: Image.Image, text: str = "Simulation - not a guaranteed result") -> Image.Image:
    from PIL import ImageDraw
    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    d.rectangle([0, h - 28, w, h], fill=(0, 0, 0))
    d.text((10, h - 22), text, fill=(255, 255, 255))
    return out
