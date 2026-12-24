import json

import numpy as np
import pytest

from dupindex import DEFAULT_CROPS, HASH_CROPS, PCA, DupIndex, fuse

N, D = 400, 64


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    emb = {c: rng.standard_normal((N, D), np.float32) for c in DEFAULT_CROPS}
    hashes = {h: rng.integers(0, 256, (N, 8), np.uint8) for h in HASH_CROPS}
    return rng, emb, hashes


def negatives(rng, n):
    return [(rng.standard_normal(D), [rng.bytes(8), rng.bytes(8)]) for _ in range(n)]


def test_noisy_copy_matches_and_unrelated_does_not(data):
    rng, emb, hashes = data
    index = DupIndex.build(emb, hashes, [f"p{i}" for i in range(N)])
    index.calibrate(negatives(rng, 500))
    copy = index.query(emb["tr"][33] + 0.1 * rng.standard_normal(D))
    assert copy.matched and copy.nearest_id == "p33" and copy.source == "embedding" and copy.hamming is None
    assert not index.query(rng.standard_normal(D), [rng.bytes(8)]).matched


def test_calibration_respects_the_budget(data):
    rng, emb, hashes = data
    index = DupIndex.build(emb, hashes)
    neg = negatives(rng, 777)
    cal = index.calibrate(neg, 0.01)
    found = [index.query(*q) for q in neg]
    assert cal.fp_rate == np.mean([m.matched for m in found]) <= 0.01
    assert cal.n_negatives == 777
    assert np.mean([m.hamming <= cal.phash_max_hamming for m in found]) <= 0.01
    # tight: one step lower would break the budget
    assert np.mean([m.fused >= cal.threshold for m in found]) > 0.01
    assert index.calibrate(neg[:5], 0.0).fp_rate == 0
    with pytest.raises(ValueError):
        index.calibrate([])


def test_save_load_gives_identical_results(data, tmp_path):
    rng, emb, hashes = data
    index = DupIndex.build(emb, hashes, [f"ñ-{i}" for i in range(N)], PCA.fit(emb["full"], 16))
    index.calibrate(negatives(rng, 200))
    index.save(tmp_path / "idx")
    assert sorted(p.name for p in (tmp_path / "idx").iterdir()) == ["index.npz", "meta.json"]
    other = DupIndex.load(tmp_path / "idx")
    assert other.calibration == index.calibration
    for q in negatives(rng, 30) + [(emb["full"][3], [bytes(hashes["c80"][5])])]:
        assert index.query(*q) == other.query(*q)
    meta = json.loads((tmp_path / "idx" / "meta.json").read_text())
    (tmp_path / "idx" / "meta.json").write_text(json.dumps({**meta, "format_version": 99}))
    with pytest.raises(ValueError, match="format"):
        DupIndex.load(tmp_path / "idx")


def test_storage_contract(data):
    _, emb, hashes = data
    index = DupIndex.build(emb, hashes)
    assert index.M.dtype == np.int8 and index.M.shape == (7 * N, D) and index.norms.shape == (7 * N,)
    z = emb["c80"][9] / np.linalg.norm(emb["c80"][9])
    np.testing.assert_array_equal(index.M[N + 9], np.round(z * 127).astype(np.int8))
    assert index.H.shape == (3 * N, 8)


def test_search_equals_naive_across_blocks(data, monkeypatch):
    rng, emb, hashes = data
    index = DupIndex.build(emb, hashes)
    q = rng.standard_normal(D)
    h = [rng.bytes(8), rng.bytes(8)]
    qi = np.round(q / np.linalg.norm(q) * 127)
    M = index.M.astype(float)
    cos = M @ qi / np.linalg.norm(M, axis=1) / np.linalg.norm(qi)
    ham = min(int(np.unpackbits(index.H ^ np.frombuffer(x, np.uint8), axis=1).sum(1).min()) for x in h)
    for block in (16384, 333):
        monkeypatch.setattr("dupindex.index.BLOCK", block)
        m = index.query(q, h)
        assert m.cosine == pytest.approx(cos.max(), abs=1e-5) and m.nearest_id == str(cos.argmax() % N) and m.hamming == ham


def test_phash_wins_the_source_when_it_is_close(data):
    _, emb, hashes = data
    index = DupIndex.build(emb, hashes)
    near = bytearray(hashes["c60"][8])
    near[0] ^= 0b111
    m = index.query(emb["full"][5], [bytes(near)])
    assert (m.nearest_id, m.source, m.hamming) == ("8", "phash", 3)
    assert m.fused == pytest.approx(m.cosine + 0.25 * (1 - 3 / 16))


def test_invalid_hash_never_matches(data):
    _, emb, _ = data
    index = DupIndex.build(emb, {"full": [None] * (N - 1) + [b"\xff" * 8]})
    assert index.query(emb["full"][0], [b"\0" * 8]).hamming == 64  # the flagged rows are stored as zeros
    assert DupIndex.build(emb, {"full": [None] * N}).query(emb["full"][0], [b"\0" * 8]).hamming is None


def test_exclude(data):
    _, emb, hashes = data
    index = DupIndex.build(emb, hashes, ["a", "a"] + [str(i) for i in range(2, N)])
    q = emb["full"][1], [bytes(hashes["full"][1])]
    assert index.query(*q).nearest_id == "a"
    m = index.query(*q, exclude="a")
    assert m.nearest_id != "a" and m.cosine < 0.9 and m.hamming > 0
    one = DupIndex.build({"full": emb["full"][:1]}, None, ["x"])
    m = one.query(emb["full"][0], exclude="x")
    assert not m.matched and m.nearest_id is None


def test_add_equals_build(data):
    _, emb, hashes = data
    ids = [str(i) for i in range(N)]
    whole = DupIndex.build(emb, hashes, ids)
    index = DupIndex.build({c: v[:150] for c, v in emb.items()}, {h: v[:150] for h, v in hashes.items()}, ids[:150])
    index.query(emb["full"][0], exclude="0")  # fills the id cache, which add() must drop
    index.add({c: v[150:] for c, v in emb.items()}, {h: v[150:] for h, v in hashes.items()}, ids[150:])
    for a in ("M", "norms", "H", "hash_valid", "ids"):
        np.testing.assert_array_equal(getattr(index, a), getattr(whole, a))
    assert index.query(emb["full"][399], exclude="399").nearest_id != "399"


def test_add_with_and_without_hashes(data):
    _, emb, hashes = data
    a, b = {c: v[:10] for c, v in emb.items()}, {c: v[10:20] for c, v in emb.items()}
    hb = {"full": hashes["full"][10:20]}
    index = DupIndex.build(a, None, [str(i) for i in range(10)])
    index.add(b, hb, [str(i) for i in range(10, 20)])
    index.add({c: v[20:30] for c, v in emb.items()}, None, [str(i) for i in range(20, 30)])
    assert index.hash_valid.tolist() == [False] * 10 + [True] * 10 + [False] * 10
    assert index.query(emb["full"][0], [bytes(hashes["full"][12])]).nearest_id == "12"
    with pytest.raises(ValueError, match="crops"):
        index.add({"full": emb["full"][:1]}, None, ["z"])


def test_input_errors(data):
    _, emb, hashes = data
    with pytest.raises(ValueError):
        DupIndex.build({"full": emb["full"], "c80": emb["c80"][:-1]})
    with pytest.raises(ValueError):
        DupIndex.build(emb, {"full": hashes["full"][:-1]})
    with pytest.raises(ValueError):
        DupIndex.build(emb, ids=["a"])
    with pytest.raises(ValueError, match="NaN"):
        DupIndex.build({"full": np.full((2, 4), np.nan)})
    with pytest.raises(ValueError):
        DupIndex.build(emb).query(np.ones(D + 1))
    with pytest.raises(ValueError):
        DupIndex.build(emb, hashes).query(np.ones(D), [b"short"])


def test_pca():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5)) @ rng.standard_normal((5, 40)) + 3
    pca = PCA.fit(X, 5)
    np.testing.assert_allclose(pca.components @ pca.components.T, np.eye(5), atol=1e-4)
    np.testing.assert_allclose(pca.transform(X) @ pca.components + pca.mean, X, atol=1e-3)
    with pytest.raises(ValueError):
        PCA.fit(X, 41)


def test_fuse():
    assert fuse(0.9, 0) == pytest.approx(1.15)
    assert fuse(0.9, 8) == pytest.approx(1.025)
    assert fuse(0.9, 16) == fuse(0.9, 40) == fuse(0.9, None) == 0.9
    assert fuse(0.5, 0, weight=1) == 1.5


def test_calibrate_with_excluded_group(data):
    _, emb, hashes = data
    index = DupIndex.build(emb, hashes, [f"g{i // 2}" for i in range(N)])
    own = [(emb["full"][i], [bytes(hashes["full"][i])]) for i in range(100)]
    assert index.calibrate(own).threshold > 1.2
    assert index.calibrate([q + (f"g{i // 2}",) for i, q in enumerate(own)]).threshold < 0.9
