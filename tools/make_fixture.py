"""Rebuild tests/data/v4_subset.npz from the saved outputs of the original run (maintainers only; no photos needed).

  python tools/make_fixture.py INDEX_DIR ROWS_DIR
    INDEX_DIR: index_vectors_multicrop_int8.npz, index_phash_multicrop.csv
    ROWS_DIR:  index_adoption.csv, index_pawpularity.csv (row order of the index and pet ids)

The run saved the vectors and hashes of the photos, not those of the edited queries. What can be replayed is:
  negatives  the real vector and hash; the hash of the mirror image was not saved and is estimated (see mirrored())
  exact      the 2,000 real pairs
  crop60     the edit is the same box as the stored c60 crop, so the stored c60 vector and hash are the query
"""
import csv
import os
import sys

import numpy as np

from dupindex import DEFAULT_CROPS, HASH_CROPS, Calibration, DupIndex

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "data", "v4_subset.npz")


def mirrored(h):
    """A mirror image changes the sign of the odd horizontal frequencies; with an AC median near 0 their bits flip."""
    return h ^ np.uint8(0b01010101)


def column(path, name):
    with open(path, newline="") as f:
        return [r[name] for r in csv.DictReader(f)]


def main(index_dir, rows_dir):
    with np.load(os.path.join(index_dir, "index_vectors_multicrop_int8.npz")) as z:
        vec = {c: z[c] for c in DEFAULT_CROPS}
    n = len(vec["full"])
    bits = {h: column(os.path.join(index_dir, "index_phash_multicrop.csv"), h) for h in HASH_CROPS}
    hashes = {h: np.array([list(int(b, 2).to_bytes(8, "big")) for b in bits[h]], np.uint8) for h in HASH_CROPS}
    pets = column(os.path.join(rows_dir, "index_adoption.csv"), "PetID")
    n_ado = len(pets)
    pets = np.array(pets + [f"paw:{i}" for i in range(n - n_ado)])

    # the sampling of the original protocol: same generator, same order of draws
    groups = {}
    for i, b in enumerate(bits["full"]):
        groups.setdefault(b, []).append(i)
    exact = [(g[0], j) for _, g in sorted(groups.items()) for j in g[1:]][:2000]
    rng = np.random.default_rng(42)
    sample = rng.choice(n, 1500, replace=False)
    held = rng.choice([i for i in range(n_ado) if len(groups[bits["full"][i]]) == 1], 1500, replace=False)

    def build(rows, ids):
        return DupIndex.build({c: vec[c][rows] for c in DEFAULT_CROPS}, {h: hashes[h][rows] for h in HASH_CROPS}, ids)

    # whole index, with the pet as photo id: `exclude` then drops every photo of the pet, as the protocol does
    by_pet = build(np.arange(n), pets)
    found = [by_pet._search(vec["full"][i], [bytes(hashes["full"][i]), bytes(mirrored(hashes["full"][i]))], pets[i]) for i in held]
    # the original run dropped 2 held-out photos that are re-encoded copies (checked on the pixels); they are at distance 2
    keep = np.array([f[0].hamming > 2 for f in found])
    held, found = held[keep], [f for f, k in zip(found, keep) if k]
    order = np.argsort([-f[0].fused for f in found])
    k = int(0.01 * len(held))
    print(f"whole index: {n:,} photos, {len(held)} negatives, threshold {found[order[k]][0].fused:.6f} (saved: 0.987380)")
    by_pet.calibration = Calibration(found[order[k]][0].fused, k / len(held), len(held), 9)
    by_pet.ids, by_pet._rows = [str(i) for i in range(n)], None

    def exact_pairs(pairs):
        return [(vec["full"][j], [bytes(hashes["full"][j])], str(i), str(j)) for i, j in pairs]

    def crop60_pairs(rows):
        return [(vec["c60"][i], [bytes(hashes["c60"][i])], str(i)) for i in rows]

    print("whole index:", by_pet.evaluate(exact_pairs(exact), {"crop60": crop60_pairs(sample)}))

    # subset: the photos nearest to the 200 hardest negatives (they fix the threshold), the sources of the pairs and the
    # edited sample. Photos and pets are stored as numbers.
    near = {r for k in order[:200] for r in found[k][1:]}
    rows = np.array(sorted(near | {i for i, _ in exact} | set(sample.tolist())))
    pet_number = np.unique(pets, return_inverse=True)[1]
    pairs = np.array(exact)
    np.savez_compressed(
        OUT, ids=rows, pets=pet_number[rows],
        **{f"vec_{c}": vec[c][rows] for c in DEFAULT_CROPS}, **{f"hash_{h}": hashes[h][rows] for h in HASH_CROPS},
        neg_vec=vec["full"][held], neg_hash=hashes["full"][held], neg_hash_mirror=mirrored(hashes["full"][held]),
        neg_pet=pet_number[held], exact_source=pairs[:, 0], exact_id=pairs[:, 1], exact_vec=vec["full"][pairs[:, 1]],
        exact_hash=hashes["full"][pairs[:, 1]], crop60_source=sample)
    print(f"subset: {len(rows)} photos, {len(held)} negatives, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
