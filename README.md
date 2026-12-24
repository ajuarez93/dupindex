# dupindex

Find reused photos, also after a crop, a mirror flip, a watermark, a colour change or JPEG recompression.

`dupindex` keeps several int8 embedding vectors per photo (the full image and six crops) and a 64-bit perceptual hash,
and fuses both signals in one score. It is a brute-force index: numpy only, no server, no GPU, no build step.
You bring the embedding model.

```bash
pip install dupindex            # index only, needs numpy
pip install "dupindex[image]"   # adds Pillow: crops, perceptual hash, evaluation edits
```

Python 3.9 or later. Not on PyPI yet: until then, install from a clone with `pip install ".[image]"`.

## Example with onnxruntime

Any function `PIL image -> 1-D vector` works. This one uses an ONNX export of EfficientNet-B0 without its classifier
(output of 1280 values). The model is not included in the package.

```python
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from dupindex import DEFAULT_CROPS, HASH_CROPS, PCA, DupIndex, crops, phash, query_hashes

session = ort.InferenceSession("effb0_features.onnx", providers=["CPUExecutionProvider"])
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

def open_photo(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

def embed(img):
    img = ImageOps.fit(img, (224, 224), Image.BILINEAR, bleed=0.0625)
    x = ((np.asarray(img, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    return session.run(None, {session.get_inputs()[0].name: x})[0][0]

# 1. index: 7 vectors and 3 hashes per photo
cut = [crops(open_photo(p)) for p in paths]
embeddings = {c: np.stack([embed(x[c]) for x in cut]) for c in DEFAULT_CROPS}
hashes = {h: [phash(x[h]) for x in cut] for h in HASH_CROPS}
pca = PCA.fit(embeddings["full"], dim=128)          # needs at least 128 photos; pca=None keeps all dimensions
index = DupIndex.build(embeddings, hashes, ids=paths, pca=pca)

# 2. threshold: photos that you know are not in the index
new = [open_photo(p) for p in negative_paths]
print(index.calibrate(((embed(x), query_hashes(x)) for x in new), fp_rate=0.01))

# 3. query: one embedding, of the full image
img = open_photo("upload.jpg")
print(index.query(embed(img), query_hashes(img)))
# Match(matched=True, fused=1.21, cosine=0.96, hamming=0, nearest_id='...', source='phash')

index.save("my_index")                              # my_index/index.npz + my_index/meta.json
index = DupIndex.load("my_index")
```

**Calibrate before you trust `matched`.** Without `calibrate`, the threshold is 0.9874, which is only right for
EfficientNet-B0 with PCA to 128 on pet photos. For a 1 % budget use several hundred negatives: with fewer than 100, no
false positive is allowed and the threshold is the highest negative score.

## How it works

| Step | Rule |
|---|---|
| Crops | `full`, `c80`, `c60` (centre 80 % and 60 %), `tl`, `tr`, `bl`, `br` (80 % corners). |
| Vector | Optional PCA, unit length, `round(z * 127)` as int8. |
| Hash | Grey, 32×32, 2-D DCT, 8×8 low frequencies, bit = above the AC median. Stored for `full`, `c80`, `c60`. |
| Query | Full image only. `cosine` = best over all vectors; `hamming` = best over all hashes, for the query and its mirror image. |
| Score | `fused = cosine + 0.25 * max(0, 1 - min(hamming, 16) / 16)`; `matched = fused > threshold`. |
| Nearest photo | From the hash if `hamming <= phash_max_hamming`, otherwise from the embedding. |

## API notes

- `build(embeddings, phashes, ids, pca)`: `{crop: (N, D) array}`; the same row is the same photo. int8 arrays are taken
  as already quantised and skip the PCA. In `phashes`, `None` marks a photo without a valid hash: it never matches.
- `ids` may repeat. The rows with one id are a group, and `query(..., exclude=id)` leaves out the whole group.
- `add(embeddings, phashes, ids)` copies the matrices, so add in batches. It needs the same crops as the index.
- `calibrate(negatives)`: items are `(embedding, hashes)`, with an optional third item, the id to exclude.
- `evaluate(pairs, edits, embedder)`: recall at rank 1. With an embedder, `pairs` are `(image, source_id)` and `edits`
  is `dupindex.edits.EDITS` or a list of its names. Without one, `pairs` are `(embedding, hashes, source_id)`. Both take
  an optional last item, the id to exclude.

## Results

Original evaluation: 68,223 pet photos, EfficientNet-B0, PCA to 128, threshold 0.9874, 0.93 % false positives on 1,498
held-out photos. Recall at rank 1:

| Edit | Queries | Recall |
|---|---|---|
| exact copy | 2,000 | 0.9995 |
| `crop60`: centre 60 % | 1,500 | 1.000 |
| `flip`: mirror image | 1,500 | 1.000 |
| `jpeg40`: JPEG quality 40 | 1,500 | 0.9993 |
| `watermark`: text on the photo | 1,500 | 1.000 |
| `color`: brightness 1.3, saturation 0.6 | 1,500 | 0.996 |
| `crop70off`: 70 % crop at a random position | 1,500 | **0.501** |
| `crop60jpeg40`: centre 60 %, then JPEG 40 | 1,500 | 0.998 |

The weak point is an off-centre crop that no stored crop resembles: half of them are missed.

**What this repository reproduces.** `tests/data/v4_subset.npz` is real data from that evaluation (vectors and hashes,
no photos). With it, the tests check the threshold, the false-positive rate and the recall for `exact` and `crop60`. The
queries of the other six edits need the photos, so their recall is quoted from the original run and is not tested here.
The mirror hashes of the negatives were not saved either; they are estimated from the stored hashes
(`tools/make_fixture.py`). On the whole index this replay gives the saved threshold to six decimals.

## Speed

`python bench.py`, one thread on an Apple M2 Max: **22.4 ms** median per query over 500,003 int8 vectors of 128
dimensions; **26.6 ms** with the hash search (two query hashes against 214,287). The vectors take 64.0 MB and the hashes
1.7 MB. That is 71,429 photos with 7 vectors and 3 hashes each. The time to embed the query is not included.

## Credits and license

The method was developed and measured on the dataset of the PetFinder.my "AI Fur Good" Kaggle competition. The dataset
is not included; its own terms apply.

Code: Apache License 2.0, see [LICENSE](LICENSE).
