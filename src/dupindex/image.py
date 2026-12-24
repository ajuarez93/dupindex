"""Crops and perceptual hash. Needs Pillow (``pip install "dupindex[image]"``); importing this module does not."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Sequence

import numpy as np

if TYPE_CHECKING:
    from PIL.Image import Image

# fractions of width and height: left, top, right, bottom
CROP_BOXES = {
    "full": (0, 0, 1, 1),
    "c80": (0.1, 0.1, 0.9, 0.9),
    "c60": (0.2, 0.2, 0.8, 0.8),
    "tl": (0, 0, 0.8, 0.8),
    "tr": (0.2, 0, 1, 0.8),
    "bl": (0, 0.2, 0.8, 1),
    "br": (0.2, 0.2, 1, 1),
}
DEFAULT_CROPS = ("full", "c80", "c60", "tl", "tr", "bl", "br")
HASH_CROPS = ("full", "c80", "c60")

_N, _K = 32, 8
# first 8 rows of the orthonormal 32-point DCT-II
_DCT = np.array(
    [[math.cos(math.pi * (2 * i + 1) * k / (2 * _N)) * math.sqrt((1.0 if k == 0 else 2.0) / _N) for i in range(_N)] for k in range(_K)]
)


def _pil():
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError('this function needs Pillow: pip install "dupindex[image]"') from e
    return Image


def crop_box(img: Image, box: Sequence[float]) -> Image:
    """Crop by fractions of the size; the result has at least one pixel."""
    w, h = img.size
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    return img.crop((x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)))


def crops(img: Image, names: Sequence[str] = DEFAULT_CROPS) -> Dict[str, Image]:
    """The named crops of an image. ``full`` is the image itself."""
    unknown = [n for n in names if n not in CROP_BOXES]
    if unknown:
        raise ValueError(f"unknown crops {unknown}; available: {list(CROP_BOXES)}")
    return {n: img if n == "full" else crop_box(img, CROP_BOXES[n]) for n in names}


def phash(img: Image) -> bytes:
    """64-bit perceptual hash as 8 big-endian bytes.

    Grey, 32x32 LANCZOS, orthonormal 2-D DCT-II, top-left 8x8 block; bit = coefficient > median of the 63 AC terms.
    EXIF rotation is not applied: call ``PIL.ImageOps.exif_transpose`` first when the photo comes from a phone.
    """
    grey = np.asarray(img.convert("L").resize((_N, _N), _pil().LANCZOS), np.float64)
    d = (_DCT @ grey @ _DCT.T).ravel()
    return np.packbits(d > np.median(d[1:])).tobytes()


def query_hashes(img: Image) -> List[bytes]:
    """Hash of the image and of its mirror image, the pair that ``DupIndex.query`` expects."""
    return [phash(img), phash(img.transpose(_pil().FLIP_LEFT_RIGHT))]
