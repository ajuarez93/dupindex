"""Median query time over 500,000 random int8 vectors (128-d) on one CPU core, with and without hashes."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"  # before numpy

import platform
import time

import numpy as np

from dupindex import DEFAULT_CROPS, HASH_CROPS, DupIndex

ROWS, DIM, QUERIES = 500_000, 128, 100


def main():
    rng = np.random.default_rng(0)
    n = ROWS // len(DEFAULT_CROPS) + 1  # photos: 7 vectors and 3 hashes each

    def vectors(k):
        z = rng.standard_normal((k, DIM), np.float32)
        return np.round(z / np.linalg.norm(z, axis=1, keepdims=True) * 127).astype(np.int8)

    index = DupIndex.build({c: vectors(n) for c in DEFAULT_CROPS}, {h: rng.integers(0, 256, (n, 8), np.uint8) for h in HASH_CROPS})
    queries = vectors(QUERIES)
    hashes = [[rng.bytes(8), rng.bytes(8)] for _ in range(QUERIES)]

    def median_ms(with_hash):
        times = []
        for q, h in zip(queries, hashes):
            t = time.perf_counter()
            index.query(q, h if with_hash else None)
            times.append(time.perf_counter() - t)
        return 1000 * np.median(times)

    median_ms(True)  # warm up
    print(f"{platform.platform()} {platform.machine()}, Python {platform.python_version()}, numpy {np.__version__}, 1 thread")
    print(f"{len(index.M):,} vectors ({index.M.nbytes / 1e6:.1f} MB) + {len(index.H):,} hashes ({index.H.nbytes / 1e6:.1f} MB), {n:,} photos")
    print(f"median of {QUERIES} queries: vectors {median_ms(False):.1f} ms, vectors + 2 hashes {median_ms(True):.1f} ms")


if __name__ == "__main__":
    main()
