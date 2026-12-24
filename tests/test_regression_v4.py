"""Replay of the original evaluation on a fixed subset of its real vectors and hashes (tools/make_fixture.py)."""
import os

import numpy as np
import pytest

from dupindex import DEFAULT_CROPS, HASH_CROPS, DupIndex

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "v4_subset.npz")
pytestmark = pytest.mark.skipif(
    not os.path.exists(FIXTURE),
    reason="v4 fixture not distributed with the repo (dataset redistribution rights pending); see TODO.md",
)
SAVED = {"threshold": 0.987379789352417, "fp_rate": 0.009345794392523364, "exact": 0.9995, "crop60": 1.0}


@pytest.fixture(scope="module")
def replay():
    with np.load(FIXTURE) as f:
        z = {k: f[k] for k in f.files}
    vectors, hashes = {c: z[f"vec_{c}"] for c in DEFAULT_CROPS}, {h: z[f"hash_{h}"] for h in HASH_CROPS}
    # the pet is the id for the negatives (all its photos are excluded); the photo is the id for the recall
    negatives = [(v, [bytes(h), bytes(m)], str(p)) for v, h, m, p in zip(z["neg_vec"], z["neg_hash"], z["neg_hash_mirror"], z["neg_pet"])]
    calibration = DupIndex.build(vectors, hashes, z["pets"].tolist()).calibrate(negatives)
    index = DupIndex.build(vectors, hashes, z["ids"].tolist())
    index.calibration = calibration
    exact = [(v, [bytes(h)], str(s), str(j)) for v, h, s, j in zip(z["exact_vec"], z["exact_hash"], z["exact_source"], z["exact_id"])]
    row = {p: r for r, p in enumerate(z["ids"].tolist())}
    crop60 = [(z["vec_c60"][row[s]], [bytes(z["hash_c60"][row[s]])], str(s)) for s in z["crop60_source"].tolist()]
    return calibration, index.evaluate(exact, {"crop60": crop60})


def test_threshold(replay):
    calibration, _ = replay
    assert calibration.n_negatives == 1498
    assert calibration.threshold == pytest.approx(SAVED["threshold"], abs=0.01)
    assert calibration.fp_rate == pytest.approx(SAVED["fp_rate"], abs=1e-9)
    assert calibration.phash_max_hamming == 9


@pytest.mark.parametrize("name", ["exact", "crop60"])
def test_recall(replay, name):
    _, report = replay
    assert report.n[name] == {"exact": 2000, "crop60": 1500}[name]
    assert report.recall[name] == pytest.approx(SAVED[name], abs=0.01)


def test_fixture_size():
    assert os.path.getsize(FIXTURE) <= 5_000_000
