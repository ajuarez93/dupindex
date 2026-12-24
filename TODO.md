# TODO

- [ ] Regression fixture: `tests/data/v4_subset.npz` covers `exact` and `crop60` only. Save the query vectors and hashes
      of the other six edits, and the mirror hashes of the negatives, in the next run that has the photos.
- [ ] Before the repository is public: confirm that the competition rules allow redistribution of derived vectors.

- The v4 regression fixture (`tests/data/v4_subset.npz`, 2.8 MB of int8 vectors and hashes derived from the competition photos) is kept out of the public repo until the dataset's redistribution terms are confirmed. The regression test skips when the file is absent. Locally: `python tools/make_fixture.py` rebuilds it from the v4 outputs.
