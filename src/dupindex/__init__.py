"""Near-duplicate photo index: int8 multi-crop embeddings fused with a perceptual hash."""
from .image import CROP_BOXES, DEFAULT_CROPS, HASH_CROPS, crops, phash, query_hashes
from .index import Calibration, DupIndex, Embedder, EvalReport, Match, fuse
from .pca import PCA

__version__ = "0.1.0"
__all__ = [
    "CROP_BOXES", "DEFAULT_CROPS", "HASH_CROPS", "PCA", "Calibration", "DupIndex", "Embedder", "EvalReport", "Match",
    "crops", "fuse", "phash", "query_hashes",
]
