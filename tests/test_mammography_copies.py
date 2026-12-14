"""Tests for the copy and leakage metrics in metriclib.metrics.xray_2d.mammography."""

import numpy as np
import pandas as pd
import pytest
import torch

import metriclib.metrics.xray_2d.mammography.consistency  # noqa: F401
from metriclib.data import Dataset
from metriclib.metric import StreamMetric, TabularMetric
from metriclib.metrics.xray_2d.mammography.consistency import (
    CopiesAgreeOnLabels,
    ImageCopiesAcrossSplits,
    SplitLeakage,
)
from metriclib.metrics.xray_2d.mammography.informativeness import (
    ImageCopies,
    _pixel_hash,
)
from metriclib.report import Report


def random_image(seed):
    return np.random.default_rng(seed).integers(0, 4096, (64, 48), dtype=np.uint16)


# --- Pixel hash ---------------------------------------------------------------


def test_pixel_hash_depends_on_values_shape_and_dtype_only():
    image = random_image(0)
    assert _pixel_hash(image) == _pixel_hash(image.copy())
    assert _pixel_hash(image) == _pixel_hash(np.asfortranarray(image))
    changed = image.copy()
    changed[0, 0] += 1
    assert _pixel_hash(changed) != _pixel_hash(image)
    assert _pixel_hash(image.astype(np.int32)) != _pixel_hash(image)
    assert _pixel_hash(image.reshape(48, 64)) != _pixel_hash(image)


def test_copy_metrics_hash_tensors_like_arrays():
    image = random_image(0).astype(np.float32)
    point = (torch.from_numpy(image), None, {})
    for metric in (ImageCopies, ImageCopiesAcrossSplits, CopiesAgreeOnLabels):
        assert metric().aggregate(point) == _pixel_hash(image)


# --- ImageCopies --------------------------------------------------------------


def test_image_copies_counts_each_copy_after_the_first():
    # Groups: a x2, b x1, c x3; one image could not be hashed.
    result = ImageCopies().compute(["a", "a", "b", None, "c", "c", "c"])
    assert result.value == pytest.approx(1 - 3 / 6)
    assert "3 copies of 2 images among 6" in result.description
    assert result.cluster == "Informativeness"
    assert result.threshold == 1.0 and result.threshold_type == "min"


def test_image_copies_without_copies_and_without_images():
    assert ImageCopies().compute(["a", "b"]).value == 1.0
    assert np.isnan(ImageCopies().compute([]).value)


# --- SplitLeakage -------------------------------------------------------------


def test_split_leakage_counts_patients_and_ignores_unknown_rows():
    table = pd.DataFrame(
        {
            "PatientID": ["p1", "p1", "p2", "p2", "p3", None, None, "p4"],
            "split": ["train", "test", "train", "train", "test", "test", "train", None],
        }
    )
    result = SplitLeakage().compute(table)
    assert result.value == pytest.approx(2 / 3)  # p1 leaks; p2, p3 do not
    assert "1 of 3 in several" in result.description
    assert "3 rows without PatientID or split ignored" in result.description
    assert result.cluster == "Consistency"
    assert result.threshold == 1.0 and result.threshold_type == "min"


def test_split_leakage_custom_columns():
    table = pd.DataFrame({"patient": ["p1", "p1"], "fold": [0, 1]})
    config = {"unit_column": "patient", "split_column": "fold"}
    assert SplitLeakage().compute(table, metric_config=config).value == 0.0


# --- ImageCopiesAcrossSplits --------------------------------------------------


def test_copies_across_splits():
    hashes = ["a", "a", "b", "b", "c", None, "d"]
    metadata = pd.DataFrame(
        {"split": ["train", "test", "train", "train", "test", "test", None]}
    )
    result = ImageCopiesAcrossSplits().compute(hashes, metadata=metadata)
    # Distinct images with a split: a (train + test), b (train), c (test).
    assert result.value == pytest.approx(2 / 3)
    assert "1 of 3 in several, 2 image files" in result.description
    assert "2 images without hash or split ignored" in result.description
    assert result.cluster == "Consistency" and result.threshold == 1.0


def test_copies_across_splits_metadata_rows_follow_image_order():
    """The metadata index is not used: row i belongs to image i."""
    metadata = pd.DataFrame({"split": ["train", "test"]}, index=[10, 3])
    result = ImageCopiesAcrossSplits().compute(["a", "a"], metadata=metadata)
    assert result.value == 0.0


# --- CopiesAgreeOnLabels ------------------------------------------------------


def test_copies_agree_on_labels():
    hashes = ["a", "a", "b", "b", "c", "d", "d", "e", "e"]
    metadata = pd.DataFrame(
        {
            "birads": ["4", "5", "2", "2", "3", None, None, "2", None],
            "pathology": ["M", "M", "B", "B", "B", None, None, "B", "B"],
        }
    )
    config = {"label_columns": ["birads", "pathology"]}
    result = CopiesAgreeOnLabels().compute(
        hashes, metadata=metadata, metric_config=config
    )
    # a: BI-RADS differs; b: equal; d: both missing = equal; e: missing vs present.
    assert result.value == pytest.approx(2 / 4)
    assert "2 of 4 differ" in result.description
    assert result.cluster == "Consistency" and result.threshold == 1.0


@pytest.mark.parametrize(
    "labels, expected",
    [([None, None], 1.0), (["2", None], 0.0), (["2", "2"], 1.0), (["2", "3"], 0.0)],
)
def test_copies_agree_on_labels_missing_values(labels, expected):
    metadata = pd.DataFrame({"birads": labels})
    result = CopiesAgreeOnLabels().compute(
        ["a", "a"], metadata=metadata, metric_config={"label_columns": ["birads"]}
    )
    assert result.value == expected


def test_copies_agree_on_labels_without_copies_and_without_label_columns():
    metadata = pd.DataFrame({"birads": ["1", "2"]})
    config = {"label_columns": ["birads"]}
    result = CopiesAgreeOnLabels().compute(
        ["a", "b"], metadata=metadata, metric_config=config
    )
    assert result.value == 1.0 and "0 of 0 differ" in result.description
    for bad in (None, {}, {"label_columns": "birads"}):
        with pytest.raises(ValueError, match="label_columns"):
            CopiesAgreeOnLabels().compute(["a"], metadata=metadata, metric_config=bad)


# --- Integration with Report --------------------------------------------------


class PlantedCopies(Dataset):
    """Five images with one instance of each defect the metrics look for.

    Metadata and labels are set in __init__. Images (patient, split, BI-RADS):

    0. p1, train, 2 - image A
    1. p1, train, 2 - image B
    2. p2, test, 4 - copy of A under another patient, in the other split, with
       another BI-RADS
    3. p1, test, 1 - image C; p1 is now in both splits
    4. p1, train, 2 - copy of B with the same label
    """

    def __init__(self):
        a, b, c = random_image(1), random_image(2), random_image(3)
        self.images = [a, b, a.copy(), c, b.copy()]
        metadata = pd.DataFrame(
            {
                "PatientID": ["p1", "p1", "p2", "p1", "p1"],
                "split": ["train", "train", "test", "test", "train"],
                "birads": ["2", "2", "4", "1", "2"],
            }
        )
        super().__init__(name="planted", metadata=metadata, labels=pd.Series([0] * 5))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return (
            self.images[index],
            self.labels[index],
            self.metadata.iloc[index].to_dict(),
        )


def test_metrics_are_registered():
    for name in ("ImageCopies", "ImageCopiesAcrossSplits", "CopiesAgreeOnLabels"):
        assert name in StreamMetric.registry
    assert "SplitLeakage" in TabularMetric.registry


def test_report_finds_every_planted_defect():
    report = Report([PlantedCopies()])
    for name in ("ImageCopies", "SplitLeakage", "ImageCopiesAcrossSplits"):
        report.add_metric(name)
    report.add_metric(
        "CopiesAgreeOnLabels", metric_config={"label_columns": ["birads"]}
    )
    metrics, _, scores = report.generate()
    value = {m["metric"].__name__: m["result"].value for m in metrics}

    assert value["ImageCopies"] == pytest.approx(3 / 5)  # images 2 and 4
    assert value["SplitLeakage"] == pytest.approx(1 / 2)  # p1 of p1, p2
    assert value["ImageCopiesAcrossSplits"] == pytest.approx(2 / 3)  # A of A, B, C
    assert value["CopiesAgreeOnLabels"] == pytest.approx(1 / 2)  # A differs, B agrees

    # The cluster score is the minimum over the metrics with a threshold.
    assert scores[0]["Informativeness"] == pytest.approx(3 / 5)
    assert scores[0]["Consistency"] == pytest.approx(1 / 2)
    for cluster in ("Measurement Process", "Timeliness", "Representativeness"):
        assert scores[0][cluster] == 1.0  # no metric of these clusters
