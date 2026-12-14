"""Consistency metrics for 2D mammograms: leakage between the splits and contradicting
labels of image copies.

``SplitLeakage`` reads the metadata table. ``ImageCopiesAcrossSplits`` and
``CopiesAgreeOnLabels`` hash the pixels of each image (as ``ImageCopies`` in
``informativeness.py``) and read the split and label columns from the dataset metadata
that ``Report`` passes to ``compute``; row ``i`` of the metadata belongs to image ``i``.
Missing values must be ``None`` or NaN.
"""

import numpy as np

from ....metric import MetricResult, StreamMetric, TabularMetric
from .informativeness import _copy_groups, _pixel_hash


class SplitLeakage(TabularMetric):
    """Fraction of patients (or other units) that occur in only one split.

    A patient whose images are in the training and in the test split lets a model be
    tested on a person it has already seen, so the test result is optimistic. Rows
    without a unit or without a split are left out and counted in the description:
    merging them into one "unknown" unit would report a leak that may not exist.

    metric_config: ``{"unit_column": "PatientID", "split_column": "split",
    "threshold": 1.0}``.
    """

    def compute(self, data, reference=None, metric_config=None):
        metric_config = metric_config or {}
        unit_col = metric_config.get("unit_column", "PatientID")
        split_col = metric_config.get("split_column", "split")

        known = data[unit_col].notna() & data[split_col].notna()
        splits = data[known].groupby(unit_col)[split_col].nunique()
        leaking = int((splits > 1).sum())
        return MetricResult(
            description=(
                f"Fraction of {unit_col} values in only one split ({leaking} of "
                f"{len(splits)} in several; {int((~known).sum())} rows without "
                f"{unit_col} or {split_col} ignored)"
            ),
            value=float((splits == 1).mean()) if len(splits) else float("nan"),
            cluster="Consistency",
            threshold=float(metric_config.get("threshold", 1.0)),
            threshold_type="min",
        )


class ImageCopiesAcrossSplits(StreamMetric):
    """Fraction of distinct images that occur in only one split.

    An image whose copies are in the training and in the test split is the strongest
    form of leakage: the test answer can be memorised. ``SplitLeakage`` does not show
    it when the copy is filed under another patient identifier. Images without a split
    are left out.

    metric_config: ``{"split_column": "split", "threshold": 1.0}``.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        return _pixel_hash(np.asarray(data_point[0]))

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        metric_config = metric_config or {}
        split_col = metric_config.get("split_column", "split")
        split = metadata[split_col].reset_index(drop=True)
        groups = _copy_groups(data)

        known = groups.notna() & split.notna()
        splits = split[known].groupby(groups[known]).nunique()
        leaking = splits[splits > 1]
        n_files = int(groups[known].isin(leaking.index).sum())
        return MetricResult(
            description=(
                f"Fraction of distinct images in only one split ({len(leaking)} of "
                f"{len(splits)} in several, {n_files} image files; "
                f"{int((~known).sum())} images without hash or {split_col} ignored)"
            ),
            value=float((splits == 1).mean()) if len(splits) else float("nan"),
            cluster="Consistency",
            threshold=float(metric_config.get("threshold", 1.0)),
            threshold_type="min",
        )


class CopiesAgreeOnLabels(StreamMetric):
    """Fraction of groups of identical images whose labels agree.

    Copies of one image with different labels (e.g. BI-RADS 4 and 5, benign and
    malignant) are label noise by construction: at least one label is wrong, or the
    label belongs to something other than the image (a lesion, a breast) and the dataset
    does not say so. Two missing values count as agreeing, a missing and a present value
    as differing. Without copies nothing can disagree, and the value is 1.0.

    metric_config: ``{"label_columns": [...], "threshold": 1.0}``; ``label_columns``
    is required.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        return _pixel_hash(np.asarray(data_point[0]))

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        metric_config = metric_config or {}
        columns = metric_config.get("label_columns")
        if not columns or isinstance(columns, str):
            raise ValueError("metric_config must contain a list 'label_columns'")
        labels = metadata[list(columns)].reset_index(drop=True)
        groups = _copy_groups(data)

        copied = groups.notna() & groups.duplicated(keep=False)
        value, differ, n_groups = 1.0, 0, 0
        if copied.any():
            distinct = (
                labels[copied]
                .astype("string")
                .groupby(groups[copied])
                .nunique(dropna=False)
            )
            agree = (distinct == 1).all(axis=1)
            value, differ, n_groups = (
                float(agree.mean()),
                int((~agree).sum()),
                len(agree),
            )
        return MetricResult(
            description=(
                f"Fraction of copy groups with identical {', '.join(columns)} "
                f"({differ} of {n_groups} differ)"
            ),
            value=value,
            cluster="Consistency",
            threshold=float(metric_config.get("threshold", 1.0)),
            threshold_type="min",
        )
