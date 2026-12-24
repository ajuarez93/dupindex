"""The index: int8 multi-crop vectors and 64-bit hashes, searched by brute force."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .image import query_hashes
from .pca import PCA

if TYPE_CHECKING:
    from PIL.Image import Image

Embedder = Callable[["Image"], np.ndarray]

FORMAT_VERSION = 1
BLOCK = 16384  # rows per block: bounds the float32 scratch memory of build and query
HAM_CAP = 16  # from this distance on, the hash adds nothing to the fused score
NO_HASH = 99  # internal distance of a row that must never match
DEFAULT_WEIGHT = 0.25
# operating point of the original evaluation (EfficientNet-B0 -> PCA 128); calibrate() replaces it
DEFAULT_THRESHOLD = 0.987379789352417
DEFAULT_PHASH_MAX_HAMMING = 9
_POPCOUNT16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


@dataclass(frozen=True)
class Match:
    matched: bool  # fused > threshold
    fused: float
    cosine: float
    hamming: Optional[int]  # None: no hash to compare
    nearest_id: Optional[str]  # the closest photo, also when matched is False; None: no candidate
    source: str  # signal that gave nearest_id: "embedding" or "phash"


@dataclass(frozen=True)
class Calibration:
    threshold: float
    fp_rate: float  # measured on the negatives, not the requested value
    n_negatives: int
    phash_max_hamming: int  # -1: no distance is within the false-positive budget


@dataclass(frozen=True)
class EvalReport:
    recall: Dict[str, float]  # correct photo at rank 1 and fused > threshold
    top1: Dict[str, float]  # correct photo at rank 1, any score
    n: Dict[str, int]
    threshold: float
    fp_rate: Optional[float]  # of the last calibration; None: the index was not calibrated


def fuse(cosine: float, hamming: Optional[int], weight: float = DEFAULT_WEIGHT) -> float:
    """``cosine + weight * max(0, 1 - min(hamming, 16) / 16)``; no hash counts as distance 16."""
    ham = HAM_CAP if hamming is None else min(int(hamming), HAM_CAP)
    return float(cosine) + weight * (1.0 - ham / HAM_CAP)


def _quantize(X: np.ndarray, pca: Optional[PCA]) -> np.ndarray:
    """float (N, D) -> int8 unit vectors x 127. int8 input is already in the stored form and passes through."""
    X = np.asarray(X)
    if X.dtype == np.int8:
        return X
    Z = pca.transform(X) if pca is not None else X.astype(np.float32)
    if not np.isfinite(Z).all():
        raise ValueError("embeddings contain NaN or infinite values")
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return np.clip(np.round(Z * 127), -127, 127).astype(np.int8)


def _pack_hashes(values, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """uint8 (N, 8), or N items of 8 bytes / None -> hashes and valid mask."""
    if len(values) != n:
        raise ValueError(f"expected {n} hashes, got {len(values)}")
    if isinstance(values, np.ndarray) and values.dtype == np.uint8 and values.shape == (n, 8):
        return values, np.ones(n, bool)
    H, valid = np.zeros((n, 8), np.uint8), np.zeros(n, bool)
    for i, v in enumerate(values):
        # a numpy "S8" array drops trailing zero bytes, so only 8-byte items are accepted
        if isinstance(v, (bytes, bytearray)) and len(v) == 8:
            H[i], valid[i] = np.frombuffer(v, np.uint8), True
    return H, valid


class DupIndex:
    """Reused-photo index. Create it with ``DupIndex.build`` or ``DupIndex.load``."""

    def __init__(self, crops: Sequence[str], M: np.ndarray, norms: np.ndarray, hash_crops: Sequence[str], H: np.ndarray,
                 hash_valid: np.ndarray, ids: Sequence[str], pca: Optional[PCA] = None, weight: float = DEFAULT_WEIGHT,
                 calibration: Optional[Calibration] = None):
        self.crops = list(crops)
        self.M = M  # int8 (crops * N, D): all rows of the first crop, then all rows of the second, ...
        self.norms = norms  # float32 (crops * N,)
        self.hash_crops = list(hash_crops)
        self.H = H  # uint8 (hash_crops * N, 8)
        self.hash_valid = hash_valid  # bool (hash_crops * N,)
        self.ids = list(ids)
        self.pca = pca
        self.weight = weight
        self.calibration = calibration
        self._rows: Optional[Dict[str, List[int]]] = None  # id -> photo rows, built on first use

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def threshold(self) -> float:
        return self.calibration.threshold if self.calibration else DEFAULT_THRESHOLD

    @property
    def phash_max_hamming(self) -> int:
        return self.calibration.phash_max_hamming if self.calibration else DEFAULT_PHASH_MAX_HAMMING

    # ------------------------------------------------------------------------------------------- build
    @classmethod
    def build(cls, embeddings: Dict[str, np.ndarray], phashes: Optional[Dict[str, np.ndarray]] = None,
              ids: Optional[List[str]] = None, pca: Optional[PCA] = None) -> DupIndex:
        """Build from ``{crop: (N, D) embeddings}`` and ``{crop: N hashes}``; the same row is the same photo.

        Hashes are a uint8 (N, 8) array or a sequence of 8-byte strings, where None (or any other value) marks a photo
        without a valid hash. ``ids`` defaults to the row number. An id may repeat: its rows are then one group.
        """
        if not embeddings:
            raise ValueError("embeddings is empty: at least one crop is needed")
        crops = list(embeddings)
        first = np.asarray(embeddings[crops[0]])
        if first.ndim != 2:
            raise ValueError("each embeddings array must be (N, D)")
        n = first.shape[0]
        dim = pca.dim if pca is not None and first.dtype != np.int8 else first.shape[1]
        M = np.empty((len(crops) * n, dim), np.int8)
        norms = np.empty(len(M), np.float32)
        for ci, name in enumerate(crops):
            X = np.asarray(embeddings[name])
            if X.ndim != 2 or X.shape[0] != n:
                raise ValueError(f"crop {name!r} has shape {X.shape}; expected {n} rows")
            for s in range(0, n, BLOCK):
                q = _quantize(X[s:s + BLOCK], pca)
                if q.shape[1] != dim:
                    raise ValueError(f"crop {name!r} has {q.shape[1]} dimensions; expected {dim}")
                o = ci * n + s
                M[o:o + len(q)] = q
                norms[o:o + len(q)] = np.linalg.norm(q.astype(np.float32), axis=1) + 1e-8

        hash_crops = list(phashes or {})
        packed = [_pack_hashes(phashes[h], n) for h in hash_crops]
        H = np.concatenate([p[0] for p in packed]) if packed else np.zeros((0, 8), np.uint8)
        valid = np.concatenate([p[1] for p in packed]) if packed else np.zeros(0, bool)
        ids = [str(i) for i in (range(n) if ids is None else ids)]
        if len(ids) != n:
            raise ValueError(f"expected {n} ids, got {len(ids)}")
        return cls(crops, M, norms, hash_crops, H, valid, ids, pca)

    def add(self, embeddings: Dict[str, np.ndarray], phashes: Optional[Dict[str, np.ndarray]], ids: List[str]) -> None:
        """Append photos. The crops must be those of the index. The matrices are copied, so add in batches."""
        if set(embeddings) != set(self.crops):
            raise ValueError(f"expected the crops {self.crops}, got {list(embeddings)}")
        new = DupIndex.build({c: embeddings[c] for c in self.crops}, phashes, ids, self.pca)
        if new.M.shape[1] != self.M.shape[1]:
            raise ValueError(f"expected {self.M.shape[1]} dimensions, got {new.M.shape[1]}")
        names = self.hash_crops + [h for h in new.hash_crops if h not in self.hash_crops]
        C, n, m = len(self.crops), len(self), len(new)

        def join(a, b, k):  # (k * n, ...) + (k * m, ...) -> (k * (n + m), ...), crop by crop
            tail = a.shape[1:]
            return np.concatenate([a.reshape((k, n) + tail), b.reshape((k, m) + tail)], axis=1).reshape((k * (n + m),) + tail)

        a, b = self._hashes_for(names), new._hashes_for(names)
        self.H, self.hash_valid = join(a[0], b[0], len(names)), join(a[1], b[1], len(names))
        self.M, self.norms = join(self.M, new.M, C), join(self.norms, new.norms, C)
        self.hash_crops, self.ids, self._rows = names, self.ids + new.ids, None

    def _hashes_for(self, names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Hashes laid out for ``names``; a crop this index does not have becomes flagged rows."""
        n = len(self)
        H, valid = np.zeros((len(names) * n, 8), np.uint8), np.zeros(len(names) * n, bool)
        for k, h in enumerate(names):
            if h in self.hash_crops:
                s = self.hash_crops.index(h) * n
                H[k * n:(k + 1) * n], valid[k * n:(k + 1) * n] = self.H[s:s + n], self.hash_valid[s:s + n]
        return H, valid

    # ------------------------------------------------------------------------------------------- search
    def _photo_rows(self, photo_id: Optional[str]) -> List[int]:
        if photo_id is None:
            return []
        if self._rows is None:
            self._rows = {}
            for i, x in enumerate(self.ids):
                self._rows.setdefault(x, []).append(i)
        return self._rows.get(str(photo_id), [])

    def _nearest_cosine(self, embedding: np.ndarray, excluded: Sequence[int]) -> Tuple[float, Optional[int]]:
        q = _quantize(np.asarray(embedding).reshape(1, -1), self.pca)[0].astype(np.float32)
        if q.shape[0] != self.M.shape[1]:
            raise ValueError(f"the query has {q.shape[0]} dimensions; the index has {self.M.shape[1]}")
        q /= np.linalg.norm(q) + 1e-8
        n, total = len(self), len(self.M)
        skip = np.array([c * n + r for c in range(len(self.crops)) for r in excluded], np.int64)
        buf = np.empty((min(BLOCK, total), self.M.shape[1]), np.float32)
        best, arg = -2.0, None
        for s in range(0, total, BLOCK):
            e = min(s + BLOCK, total)
            block = buf[:e - s]
            np.copyto(block, self.M[s:e])
            score = (block @ q) / self.norms[s:e]
            if len(skip):
                score[skip[(skip >= s) & (skip < e)] - s] = -2.0
            k = int(score.argmax())
            if score[k] > best:
                best, arg = float(score[k]), (s + k) % n
        return best, arg

    def _nearest_hamming(self, hashes: Sequence[bytes], excluded: Sequence[int]) -> Tuple[int, Optional[int]]:
        n, best, arg = len(self), NO_HASH, None
        if not len(self.H):
            return best, arg
        words = self.H.view(np.uint64).ravel()
        for h in hashes:
            if not isinstance(h, (bytes, bytearray)) or len(h) != 8:
                raise ValueError("a query hash must be 8 bytes")
            x = words ^ np.frombuffer(h, np.uint64)[0]
            d = _POPCOUNT16[x.view(np.uint16)].reshape(-1, 4).sum(axis=1, dtype=np.uint8)
            d[~self.hash_valid] = NO_HASH
            for r in excluded:
                d[r::n] = NO_HASH
            k = int(d.argmin())
            if d[k] < best:
                best, arg = int(d[k]), k % n
        return best, arg

    def _search(self, embedding, phashes, exclude) -> Tuple[Match, Optional[int], Optional[int]]:
        excluded = self._photo_rows(exclude)
        cosine, crow = self._nearest_cosine(embedding, excluded)
        ham, hrow = self._nearest_hamming(phashes or [], excluded)
        hamming = None if hrow is None else ham
        if crow is None:  # empty index, or every photo excluded
            return Match(False, -1.0, -1.0, None, None, "embedding"), None, None
        fused = fuse(cosine, hamming, self.weight)
        by_hash = hamming is not None and hamming <= self.phash_max_hamming
        nearest = self.ids[hrow if by_hash else crow]
        return Match(fused > self.threshold, fused, cosine, hamming, nearest, "phash" if by_hash else "embedding"), crow, hrow

    def query(self, embedding: np.ndarray, phashes: Optional[List[bytes]] = None, exclude: Optional[str] = None) -> Match:
        """Search one photo. ``embedding``: the full image, before PCA. ``phashes``: ``query_hashes(img)``.

        ``exclude`` leaves out every photo with that id, for a query that is already in the index.
        """
        return self._search(embedding, phashes, exclude)[0]

    # ------------------------------------------------------------------------------------------- operating point
    def calibrate(self, negatives: Iterable[tuple], fp_rate: float = 0.01) -> Calibration:
        """Set the threshold from photos that are known not to be in the index.

        Each negative is ``(embedding, phashes)``, or ``(embedding, phashes, exclude)`` to leave out the photos with that
        id: use it for a photo of the index whose id groups all the photos of the same subject.
        The threshold is the lowest negative score that keeps the share of negatives above it <= ``fp_rate``.
        ``phash_max_hamming`` is the largest distance (< 16) that keeps the same budget with the hash alone.
        """
        if not 0 <= fp_rate < 1:
            raise ValueError("fp_rate must be in [0, 1)")
        found = [self.query(*item) for item in negatives]
        n = len(found)
        if not n:
            raise ValueError("at least one negative is needed")
        fused = np.sort([m.fused for m in found])[::-1]
        threshold = float(fused[int(np.floor(fp_rate * n))])
        hams = np.array([m.hamming for m in found if m.hamming is not None])
        max_ham = DEFAULT_PHASH_MAX_HAMMING
        if len(hams):
            max_ham = max((t for t in range(HAM_CAP) if (hams <= t).sum() / n <= fp_rate), default=-1)
        self.calibration = Calibration(threshold, float(np.mean(fused > threshold)), n, max_ham)
        return self.calibration

    def evaluate(self, pairs: Iterable[tuple], edits: Union[Mapping[str, object], Sequence[str], None] = None,
                 embedder: Optional[Embedder] = None) -> EvalReport:
        """Recall at rank 1 at the current threshold.

        With ``embedder``: ``pairs`` are ``(image, source_id)`` and ``edits`` are names of ``dupindex.edits.EDITS`` or a
        ``{name: edit(img, rng)}`` mapping. Every edit is applied to every image and the result is the query; no edits
        means the images as they are (reported as "exact").

        Without ``embedder``: ``pairs`` are ``(embedding, phashes, source_id)``, reported as "exact", and ``edits`` is
        a ``{name: pairs}`` mapping of queries that are already embedded.

        A pair may end with one more item, the id to exclude: use it when the query photo itself is in the index.
        A query is correct if the embedding or the hash points at the source photo, or at a photo with the same hash.
        """
        scores: Dict[str, List[Tuple[bool, bool]]] = {}

        def score(name, embedding, hashes, source, exclude=None):
            match, crow, hrow = self._search(embedding, hashes, exclude)
            hit = self._is_source(crow, source) or self._is_source(hrow, source)
            scores.setdefault(name, []).append((hit, hit and match.matched))

        if embedder is not None:
            from .edits import EDIT_SEED, EDITS

            if edits is None:
                edits = {"exact": lambda img, rng: img}
            elif not isinstance(edits, Mapping):
                edits = {name: EDITS[name] for name in edits}
            rng = np.random.default_rng(EDIT_SEED)
            for img, *rest in pairs:
                for name, edit in edits.items():
                    edited = edit(img, rng)
                    score(name, embedder(edited), query_hashes(edited), *rest)
        else:
            if edits is not None and not isinstance(edits, Mapping):
                raise ValueError("edits by name need an embedder; without one, pass {name: pairs}")
            for name, group in [("exact", pairs), *(edits or {}).items()]:
                for pair in group:
                    score(name, *pair)
        return EvalReport(
            recall={k: float(np.mean([s[1] for s in v])) for k, v in scores.items()},
            top1={k: float(np.mean([s[0] for s in v])) for k, v in scores.items()},
            n={k: len(v) for k, v in scores.items()},
            threshold=self.threshold,
            fp_rate=self.calibration.fp_rate if self.calibration else None,
        )

    def _is_source(self, row: Optional[int], source: str) -> bool:
        if row is None:
            return False
        if self.ids[row] == str(source):
            return True
        # the same picture can be stored under several ids: an identical hash of the full image counts as the source
        if "full" not in self.hash_crops:
            return False
        o = self.hash_crops.index("full") * len(self)
        return any(self.hash_valid[o + row] and self.hash_valid[o + r] and np.array_equal(self.H[o + row], self.H[o + r])
                   for r in self._photo_rows(source))

    # ------------------------------------------------------------------------------------------- disk
    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write ``path/index.npz`` and ``path/meta.json``; ``path`` is a directory."""
        os.makedirs(path, exist_ok=True)
        arrays = dict(M=self.M, norms=self.norms, H=self.H, hash_valid=self.hash_valid,
                      ids=np.frombuffer(json.dumps(self.ids).encode(), np.uint8))
        if self.pca is not None:
            arrays.update(pca_components=self.pca.components, pca_mean=self.pca.mean)
        np.savez(os.path.join(path, "index.npz"), **arrays)
        meta = dict(format_version=FORMAT_VERSION, crops=self.crops, hash_crops=self.hash_crops, weight=self.weight,
                    threshold=self.threshold, phash_max_hamming=self.phash_max_hamming,
                    calibration=asdict(self.calibration) if self.calibration else None)
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> DupIndex:
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(f"index format {meta['format_version']} is not supported (expected {FORMAT_VERSION})")
        with np.load(os.path.join(path, "index.npz"), allow_pickle=False) as z:
            pca = PCA(z["pca_components"], z["pca_mean"]) if "pca_components" in z.files else None
            ids = json.loads(z["ids"].tobytes().decode())
            return cls(meta["crops"], z["M"], z["norms"], meta["hash_crops"], z["H"], z["hash_valid"], ids, pca, meta["weight"],
                       Calibration(**meta["calibration"]) if meta["calibration"] else None)
