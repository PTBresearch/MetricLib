"""Informativeness metrics for 2D mammograms: copies of the same image.

Two images are copies if their pixel values, shape and dtype are equal (SHA-256),
whatever their file names, identifiers and headers. Near copies, such as an image
re-exported with changed values, are not detected. The dataset must load all its images
the same way (same dtype), because equal values with another dtype hash differently.
"""

import hashlib
from typing import Any, List

import numpy as np
import pandas as pd

from ....metric import MetricResult, StreamMetric


def _pixel_hash(image: np.ndarray) -> str:
    """SHA-256 of the pixel values, the array shape and the dtype."""
    # tobytes() serialises in C order, so the memory layout does not matter.
    digest = hashlib.sha256(image.tobytes())
    digest.update(f"{image.dtype.str}{image.shape}".encode())
    return digest.hexdigest()


def _copy_groups(hashes: List[Any]) -> pd.Series:
    """Group id per image: images with the same pixel hash share an id. Images without
    a hash (``None``) get no group (NA) and are never counted as copies."""
    keys = pd.Series(hashes, dtype="object")
    ids = pd.Series(pd.factorize(keys)[0], dtype="Int64")
    return ids.mask(keys.isna())


class ImageCopies(StreamMetric):
    """Fraction of images that are not a copy of another image in the dataset.

    A group of ``k`` identical images counts as one original and ``k - 1`` copies; the
    value is ``1 - copies / images``, the fraction of distinct images. Copies are
    counted twice in training and evaluation, give the copied image more weight and
    make the dataset look larger than it is. Copies inside one examination and copies
    under different patients are counted alike; ``ImageCopiesAcrossSplits`` and
    ``CopiesAgreeOnLabels`` (Consistency) show whether they leak or contradict.

    metric_config: ``{"threshold": 1.0}``.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        return _pixel_hash(np.asarray(data_point[0]))

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        metric_config = metric_config or {}
        groups = _copy_groups(data).dropna()
        sizes = groups.value_counts()
        copies = int((sizes - 1).sum())
        return MetricResult(
            description=(
                f"Fraction of images that are not a copy ({copies} copies of "
                f"{int((sizes > 1).sum())} images among {len(groups)})"
            ),
            value=1.0 - copies / len(groups) if len(groups) else float("nan"),
            cluster="Informativeness",
            threshold=float(metric_config.get("threshold", 1.0)),
            threshold_type="min",
        )
