import io

import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")

from dupindex import DEFAULT_CROPS, HASH_CROPS, DupIndex, crops, phash, query_hashes  # noqa: E402
from dupindex.edits import EDITS  # noqa: E402


def photo(seed, size=(320, 240)):
    """Smooth random picture: random low-resolution colours, upscaled."""
    small = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), np.uint8)
    return Image.fromarray(small).resize(size, Image.BICUBIC)


def embed(img):
    x = np.asarray(img.convert("RGB").resize((12, 12), Image.BILINEAR), np.float32).ravel()
    return x - x.mean()


def hamming(a, b):
    return bin(int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).count("1")


def test_phash_matches_a_reference_dct():
    grey = np.asarray(photo(0).convert("L").resize((32, 32), Image.LANCZOS), float)
    k, i = np.mgrid[:32, :32]
    dct = np.sqrt(2 / 32) * np.cos(np.pi * (2 * i + 1) * k / 64)
    dct[0] /= np.sqrt(2)
    d = (dct @ grey @ dct.T)[:8, :8].ravel()
    bits = "".join("1" if v > np.median(d[1:]) else "0" for v in d)
    assert phash(photo(0)) == int(bits, 2).to_bytes(8, "big")


@pytest.mark.parametrize("seed", range(5))
def test_phash_is_stable_under_jpeg_and_mirror(seed):
    img = photo(seed)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=40)
    assert hamming(phash(img), phash(Image.open(buf))) <= 4
    mirror = img.transpose(Image.FLIP_LEFT_RIGHT)
    assert query_hashes(mirror)[1] == phash(img)
    assert hamming(phash(img), phash(photo(seed + 100))) > 9


def test_crops():
    out = crops(photo(0))
    assert tuple(out) == DEFAULT_CROPS
    assert {n: c.size for n, c in out.items()} == {
        "full": (320, 240), "c80": (256, 192), "c60": (192, 144), "tl": (256, 192), "tr": (256, 192), "bl": (256, 192), "br": (256, 192)}
    assert all(len(phash(c)) == 8 for c in crops(photo(0, (1, 1))).values())
    with pytest.raises(ValueError, match="unknown"):
        crops(photo(0), ["nope"])


def test_evaluate_with_embedder():
    photos = [photo(i) for i in range(60)]
    cut = [crops(p) for p in photos]
    index = DupIndex.build(
        {c: np.stack([embed(x[c]) for x in cut]) for c in DEFAULT_CROPS},
        {h: [phash(x[h]) for x in cut] for h in HASH_CROPS})
    index.calibrate((embed(p), query_hashes(p)) for p in (photo(i) for i in range(1000, 1200)))
    pairs = [(p, str(i)) for i, p in enumerate(photos)]
    report = index.evaluate(pairs, EDITS, embed)
    assert list(report.recall) == ["crop60", "flip", "jpeg40", "watermark", "color", "crop70off", "crop60jpeg40"]
    assert all(n == 60 for n in report.n.values())
    for name in ("crop60", "flip", "jpeg40", "watermark", "crop60jpeg40"):
        assert report.recall[name] >= 0.95, name
    assert report.fp_rate <= 0.01
    assert index.evaluate(pairs, ["crop70off"], embed).recall == index.evaluate(pairs, ["crop70off"], embed).recall
    assert index.evaluate(pairs, embedder=embed).recall == {"exact": 1.0}
    with pytest.raises(ValueError, match="embedder"):
        index.evaluate([], ["flip"])
