"""The seven edits of the evaluation protocol. Each one is ``edit(img, rng) -> img``; needs Pillow."""
from __future__ import annotations

import io
from typing import TYPE_CHECKING, Callable, Dict

import numpy as np

from .image import CROP_BOXES, _pil, crop_box

if TYPE_CHECKING:
    from PIL.Image import Image

Edit = Callable[["Image", np.random.Generator], "Image"]
EDIT_SEED = 4242


def _jpeg(img: Image, quality: int) -> Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return _pil().open(buf).convert("RGB")


def crop60(img: Image, rng: np.random.Generator) -> Image:
    return crop_box(img, CROP_BOXES["c60"])


def flip(img: Image, rng: np.random.Generator) -> Image:
    return img.transpose(_pil().FLIP_LEFT_RIGHT)


def jpeg40(img: Image, rng: np.random.Generator) -> Image:
    return _jpeg(img, 40)


def watermark(img: Image, rng: np.random.Generator) -> Image:
    from PIL import ImageDraw

    out = img.copy()
    ImageDraw.Draw(out).text((10, 10), "URGENTE AYUDA DONA", fill=(255, 255, 255))
    return out


def color(img: Image, rng: np.random.Generator) -> Image:
    from PIL import ImageEnhance

    return ImageEnhance.Color(ImageEnhance.Brightness(img).enhance(1.3)).enhance(0.6)


def crop70off(img: Image, rng: np.random.Generator) -> Image:
    x0, y0 = rng.uniform(0, 0.3), rng.uniform(0, 0.3)
    return crop_box(img, (x0, y0, x0 + 0.7, y0 + 0.7))


def crop60jpeg40(img: Image, rng: np.random.Generator) -> Image:
    return _jpeg(crop60(img, rng), 40)


EDITS: Dict[str, Edit] = {
    f.__name__: f for f in (crop60, flip, jpeg40, watermark, color, crop70off, crop60jpeg40)
}
