import numpy as np

from gan_kltn.data import DIP_REMAP, stratified_development_split


def test_dip_mapping_matches_published_order():
    assert DIP_REMAP.tolist() == [0, 2, 3, 5, 6, 8, 10, 11, 12, 14, 1, 4, 7, 9, 13, 15, 16]


def test_development_split_counts():
    counts = [21, 753, 426, 138, 209, 376, 16, 228, 10, 469, 1390, 311, 125, 720, 287, 49]
    labels = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])
    train, validation = stratified_development_split(labels, seed=42)
    assert len(train) == 4422
    assert len(validation) == 1106
    assert np.bincount(labels[validation], minlength=16).tolist() == [
        4, 151, 85, 28, 42, 75, 3, 46, 2, 94, 278, 62, 25, 144, 57, 10
    ]

