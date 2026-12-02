"""Tests for the metrics in metriclib.metrics.mammography on synthetic data.

The synthetic mammogram is a textured half-ellipse ("breast") attached to the left image
edge, on a dark noisy background, with a bright rectangle ("label") in the top
right corner that does not touch the breast.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import ndimage as ndi

from metriclib.data import Dataset
from metriclib.metric import StreamMetric, TabularMetric
from metriclib.metrics.mammography.measurement_process import (
    BreastEntropy,
    EffectiveBitDepth,
    FourViewCompleteness,
    NoTissueClipping,
    breast_mask,
)
from metriclib.report import Report

SHAPE = (400, 300)
MAX_12_BIT = 4095


def synthetic_mammogram(seed=0):
    """Return (image, true breast mask) for a 12-bit MONOCHROME2 mammogram."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[: SHAPE[0], : SHAPE[1]]
    center, half_height, depth = SHAPE[0] / 2, SHAPE[0] * 0.4, SHAPE[1] * 0.6
    breast = ((rows - center) / half_height) ** 2 + (cols / depth) ** 2 <= 1

    image = 40 + rng.integers(0, 5, SHAPE)  # background: 40..44
    # Tissue gets brighter towards the chest wall, plus texture; stays within 500..3400.
    tissue = 800 + 2000 * (1 - cols / depth) + rng.normal(0, 100, SHAPE)
    image = np.where(breast, np.clip(tissue, 500, 3400), image)
    image[10:30, 250:290] = MAX_12_BIT  # label
    return image.astype(np.uint16), breast


def iou(a, b):
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


# --- breast_mask ------------------------------------------------------------


def test_mask_matches_breast_and_drops_label():
    image, truth = synthetic_mammogram()
    mask = breast_mask(image)
    assert iou(mask, truth) > 0.99
    assert not mask[10:30, 250:290].any()


def test_mask_monochrome1_equals_monochrome2():
    image, _ = synthetic_mammogram()
    inverted = (MAX_12_BIT - image).astype(np.uint16)
    np.testing.assert_array_equal(
        breast_mask(inverted, {"PhotometricInterpretation": "MONOCHROME1"}),
        breast_mask(image),
    )


def test_mask_ignores_padding_brighter_than_tissue():
    image, truth = synthetic_mammogram()
    padded = image.copy()
    padded[~truth & (image < 100)] = 10000  # background replaced by a padding value
    without_padding_info = breast_mask(padded)
    with_padding_info = breast_mask(padded, {"PixelPaddingValue": 10000})
    # Without the padding value the bright padding is taken as the breast.
    assert iou(without_padding_info, truth) < 0.5
    assert iou(with_padding_info, truth) > 0.95


def test_mask_when_whole_background_is_padding():
    """Vendors that store the background as PixelPaddingValue: the valid pixels are
    almost only breast, which must not be mistaken for "no background found"."""
    image, truth = synthetic_mammogram()
    image[~truth] = 0  # everything outside the breast, label included, is padding
    mask = breast_mask(image, {"PixelPaddingValue": 0})
    assert iou(mask, truth) > 0.95


def test_mask_empty_for_constant_image():
    assert not breast_mask(np.full(SHAPE, 7, np.uint16)).any()


def test_mask_empty_when_no_background_is_found():
    """Tissue up to every image edge (film scan without dark border): mask undefined."""
    rng = np.random.default_rng(2)
    image = rng.integers(1000, 3000, SHAPE).astype(np.uint16)
    assert not breast_mask(image).any()


def test_subsampled_mask_matches_full_resolution_mask():
    """max_side < image size forces the subsampled path; the outline stays exact."""
    image, truth = synthetic_mammogram()
    # Dark hole aligned with the 8-pixel grid, so it consists of whole interior cells.
    image[192:208, 40:56] = image.min()
    full = breast_mask(image)
    subsampled = breast_mask(image, max_side=50)  # step = ceil(400 / 50) = 8
    # Up to one cell is lost along the border; on this small image that is ~1 % of the
    # area.
    assert iou(subsampled, full) > 0.98
    assert subsampled[192:208, 40:56].all()
    # Only foreground pixels are kept at the border, so no background value enters the
    # mask.
    assert not (subsampled & ~full).any()


def test_mask_excludes_dim_band_next_to_constant_background():
    """Background stored as one constant value plus a dim band between it and the tissue
    (seen at a scanner's field edge): the band is background, not breast."""
    image, truth = synthetic_mammogram()
    rng = np.random.default_rng(4)
    band = ~truth & ndi.binary_dilation(truth, iterations=40)  # 40-pixel halo
    image[~truth] = 0
    image[band] = 100 + rng.integers(0, 20, np.count_nonzero(band))
    mask = breast_mask(image)
    assert not (mask & band).any()
    assert iou(mask, truth) > 0.95


def test_mask_excludes_noisy_background_when_a_block_of_it_is_constant():
    """8-bit export whose background is noise, except a blacked-out label block of value
    0. The 0 is the constant background, but the noise around the breast is background
    too: it covers the frame border, which the breast does not."""
    _, truth = synthetic_mammogram()
    rng = np.random.default_rng(6)
    cols = np.mgrid[: SHAPE[0], : SHAPE[1]][1]
    tissue = 70 + 150 * (1 - cols / (SHAPE[1] * 0.6)) + rng.normal(0, 10, SHAPE)
    noise = rng.normal(17, 6, SHAPE)
    image = np.clip(np.where(truth, tissue, noise), 1, 255)
    image[:120, 200:] = 0  # 20 % of the frame, outside the breast
    mask = breast_mask(image.astype(np.uint8))
    assert iou(mask, truth) > 0.95


def test_mask_not_lost_when_bright_strips_cover_the_border():
    """Scanned film: background 0, but film edge strips as bright as tissue cover the
    top, bottom and outer edge of the frame. The strips may join the breast (a known
    limit for film), but the border rule must not take a tissue value for background and
    lose the breast. The chest wall side is left open: a frame closed on four sides
    would enclose the background, and hole filling would turn the whole frame into
    "breast"."""
    image, truth = synthetic_mammogram()
    rng = np.random.default_rng(8)
    strips = np.zeros(SHAPE, dtype=bool)
    strips[:20], strips[-20:], strips[:, -20:] = True, True, True
    image[~truth] = 0
    image[strips & ~truth] = rng.uniform(1000, 1600, np.count_nonzero(strips & ~truth))
    mask = breast_mask(image)
    assert np.count_nonzero(mask & truth) > 0.95 * np.count_nonzero(truth)


def fatty_breast_8_bit(depth=1.0, power=2):
    """(image, truth) of an 8-bit export of a fatty breast: most tissue lies within a
    few values of the constant background 0, brightening slowly towards the chest wall.
    The breast reaches ``depth`` of the image width; a higher ``power`` keeps more of
    the tissue dark, and only the tissue near the chest wall bright."""
    rng = np.random.default_rng(5)
    rows, cols = np.mgrid[: SHAPE[0], : SHAPE[1]]
    radius = np.sqrt(
        ((rows - SHAPE[0] / 2) / (SHAPE[0] * 0.5)) ** 2
        + (cols / (SHAPE[1] * depth)) ** 2
    )
    truth = radius <= 1
    tissue = 4 + 120 * np.clip(1 - radius, 0, 1) ** power + rng.normal(0, 2, SHAPE)
    return np.where(truth, np.clip(np.round(tissue), 1, 255), 0).astype(np.uint8), truth


def test_mask_keeps_dark_fatty_tissue_of_8_bit_image():
    """Tissue starts right above the constant background; the dark tissue must neither
    be taken for a background band nor be cut out of the breast as holes."""
    image, truth = fatty_breast_8_bit()
    mask = breast_mask(image)
    assert iou(mask, truth) > 0.97
    assert not (ndi.binary_fill_holes(mask) & ~mask).any()  # no holes


def test_mask_finds_constant_background_that_is_not_the_darkest_value():
    """JPEG ringing leaves a few background pixels below the constant background value;
    the constant must still be recognised (as a spike) rather than decayed from into the
    tissue.
    """
    image, truth = fatty_breast_8_bit()
    image = np.where(truth, image + 3, 3).astype(np.uint8)
    rng = np.random.default_rng(6)
    ringing = ~truth & (rng.random(SHAPE) < 0.01)
    image[ringing] = rng.integers(0, 3, np.count_nonzero(ringing))
    assert iou(breast_mask(image), truth) > 0.97


def test_mask_keeps_dark_fatty_tissue_when_background_is_padding():
    """The same fatty breast with the whole background stored as PixelPaddingValue. Then
    the most frequent valid value is the mode of the dark tissue, a smooth peak above
    the darkest value, and must not be taken for a constant background."""
    image, truth = fatty_breast_8_bit()
    padded = np.where(truth, image, 0).astype(np.uint16)
    mask = breast_mask(padded, {"PixelPaddingValue": 0})
    assert iou(mask, truth) > 0.97


def test_mask_padding_on_frame_border_counts_as_background():
    """Very fatty breast, background stored as padding: the only valid pixels on the
    frame border are breast, mostly dark. Padding on the border must count as background
    there, or the dark breast would cover "more than half of the border" and be taken
    for a background peak (see the border rule in _tissue_threshold)."""
    image, truth = fatty_breast_8_bit(depth=0.8, power=4)
    padded = np.where(truth, image, 0).astype(np.uint16)
    mask = breast_mask(padded, {"PixelPaddingValue": 0})
    assert iou(mask, truth) > 0.97


def test_mask_from_metadata_replaces_built_in_mask():
    image, truth = synthetic_mammogram()
    own = np.zeros(SHAPE, bool)
    own[100:300, :50] = True
    np.testing.assert_array_equal(breast_mask(image, {"breast_mask": own}), own)
    # The metrics use it too: inside this region no pixel is at the extremes.
    assert NoTissueClipping().aggregate((image, None, {"breast_mask": own})) == 0.0
    with pytest.raises(ValueError, match="breast_mask"):
        breast_mask(image, {"breast_mask": own[:-1]})


def test_mask_empty_when_object_is_too_small_to_be_a_breast():
    image = np.zeros(SHAPE, np.uint16)
    image[50:60, 50:60] = 3000  # 100 pixels, 0.08 % of the frame
    assert not breast_mask(image).any()


# --- NoTissueClipping ---------------------------------------------------------


def test_clipping_zero_for_clean_image_despite_label_at_max():
    image, _ = synthetic_mammogram()
    assert NoTissueClipping().aggregate((image, None, {})) == 0.0


def test_clipping_measures_saturated_tissue():
    image, truth = synthetic_mammogram()
    tissue = image[truth]
    saturated = truth & (image >= np.quantile(tissue, 0.95))
    image[saturated] = MAX_12_BIT
    fraction = NoTissueClipping().aggregate((image, None, {}))
    mask = breast_mask(image)
    assert fraction == pytest.approx(
        np.count_nonzero(saturated & mask) / np.count_nonzero(mask)
    )
    assert 0.04 < fraction < 0.06


def test_clipping_counts_dark_clipped_tissue_enclosed_by_breast():
    image, truth = synthetic_mammogram()
    # A 20 x 20 block inside the breast at the lowest stored value: a hole of the
    # thresholded region, which the mask fills.
    image[190:210, 40:60] = image.min()
    mask = breast_mask(image)
    assert mask[190:210, 40:60].all()
    fraction = NoTissueClipping().aggregate((image, None, {}))
    assert fraction == pytest.approx(400 / np.count_nonzero(mask))


def test_clipping_fraction_equal_to_tolerance_is_not_clipped():
    assert NoTissueClipping().compute([0.001, 0.0011]).value == 0.5


def test_clipping_dataset_value_and_default_threshold():
    result = NoTissueClipping().compute([0.0, 0.0005, 0.05, np.nan])
    assert result.value == pytest.approx(2 / 3)  # NaN (failed image) is not counted
    assert result.cluster == "Measurement Process"
    assert result.threshold == 1.0 and result.threshold_type == "min"
    assert "1 of 3 clipped" in result.description
    assert "no breast mask found in 1 of 4 images" in result.description


def test_description_has_no_mask_note_when_every_image_was_measured():
    assert "no breast mask" not in NoTissueClipping().compute([0.0, 0.01]).description
    assert "no breast mask" not in BreastEntropy().compute([6.0, 7.0]).description
    assert (
        "no breast mask found in 2 of 3"
        in BreastEntropy().compute([6.0, np.nan, np.nan]).description
    )


def test_clipping_tolerance_is_configurable():
    result = NoTissueClipping().compute(
        [0.0005, 0.002], metric_config={"tolerance": 0.01}
    )
    assert result.value == 1.0


# --- EffectiveBitDepth --------------------------------------------------------


def test_effective_bits_of_12_bit_data_in_16_bit_container():
    image = np.arange(MAX_12_BIT + 1, dtype=np.uint16).reshape(64, 64)
    assert EffectiveBitDepth().aggregate((image, None, {})) == pytest.approx(12.0)


def test_effective_bits_excludes_padding():
    image = np.arange(MAX_12_BIT + 1, dtype=np.uint16).reshape(64, 64)
    image[0, :10] = 10000
    value = EffectiveBitDepth().aggregate((image, None, {"PixelPaddingValue": 10000}))
    # 10 codes (0..9) were overwritten by padding, so the valid range is 10..4095.
    assert value == pytest.approx(np.log2(MAX_12_BIT - 10 + 1))


def test_effective_bits_fraction_of_images_with_at_least_min_bits():
    metadata = pd.DataFrame({"BitsStored": [16, 16, 12, 8]})
    # 12-bit data, 10-bit synthetic 2D with a range just short of 1024 values, 8-bit
    # data, and an image without valid pixels (NaN).
    data = [12.0, np.log2(1020.0), 8.0, np.nan]
    result = EffectiveBitDepth().compute(data, metadata=metadata)
    assert result.value == pytest.approx(2 / 3)
    assert result.threshold == 1.0 and result.threshold_type == "min"
    assert "1 of 3 below" in result.description
    assert "median BitsStored 14" in result.description


def test_effective_bits_boundary_is_one_value_above_half_the_range():
    # min_bits 10 needs more than 512 distinct levels: 513 pass, 512 fail.
    data = [np.log2(513.0), np.log2(512.0)]
    assert EffectiveBitDepth().compute(data).value == 0.5
    assert EffectiveBitDepth().compute(data, metric_config={"min_bits": 9}).value == 1.0


# --- BreastEntropy ------------------------------------------------------------


def test_entropy_of_uniform_tissue_is_close_to_log2_bins():
    image, truth = synthetic_mammogram()
    rng = np.random.default_rng(1)
    image[truth] = rng.integers(1000, 3000, np.count_nonzero(truth))
    value = BreastEntropy().aggregate((image, None, {}), metric_config={"bins": 256})
    # Percentile clipping puts 0.5 % of the pixels into each end bin: slightly below 8.
    assert 7.9 < value <= 8.0


def test_entropy_of_constant_tissue_is_zero():
    image, truth = synthetic_mammogram()
    image[truth] = 2000
    assert BreastEntropy().aggregate((image, None, {})) == 0.0


def test_entropy_ignores_background_share():
    """The same tissue in a larger frame must give the same entropy."""
    image, _ = synthetic_mammogram()
    framed = np.full((SHAPE[0], SHAPE[1] * 2), 40, np.uint16)
    framed[:, : SHAPE[1]] = image
    metric = BreastEntropy()
    assert metric.aggregate((framed, None, {})) == pytest.approx(
        metric.aggregate((image, None, {}))
    )


# --- Input handling -----------------------------------------------------------


def test_torch_tensor_with_channel_axis_is_accepted():
    image, _ = synthetic_mammogram()
    as_tensor = torch.from_numpy(image.astype(np.int32)).unsqueeze(0)
    assert EffectiveBitDepth().aggregate((as_tensor, None, {})) == pytest.approx(
        EffectiveBitDepth().aggregate((image, None, {}))
    )


def test_rgb_image_is_rejected():
    with pytest.raises(ValueError, match="single-channel 2D"):
        NoTissueClipping().aggregate((np.zeros((8, 8, 3), np.uint8), None, {}))


@pytest.mark.parametrize("nan", [float("nan"), np.float32("nan"), pd.NA])
def test_nan_metadata_is_treated_as_absent(nan):
    # A metadata row converted with DataFrame.iloc[i].to_dict() holds NaN or <NA> for
    # columns that are empty for this image.
    image, _ = synthetic_mammogram()
    metadata = {
        "PixelPaddingValue": nan,
        "PhotometricInterpretation": nan,
        "breast_mask": nan,
    }
    np.testing.assert_array_equal(breast_mask(image, metadata), breast_mask(image))


# --- FourViewCompleteness -----------------------------------------------------


def four_view_table():
    return pd.DataFrame(
        {
            "StudyInstanceUID": ["e1"] * 4 + ["e2"] * 3 + [None],
            "ImageLaterality": ["L", "L", "R", " r ", "L", "L", "R", "L"],
            "ViewPosition": ["CC", "MLO", "CC", "mlo", "CC", "MLO", "CC", "CC"],
        }
    )


def test_four_view_completeness():
    result = FourViewCompleteness().compute(four_view_table())
    # e1 is complete after normalising " r " and "mlo"; e2 lacks R-MLO.
    assert result.value == 0.5
    assert "1 of 2" in result.description
    assert "1 rows without exam id" in result.description
    assert result.threshold == 1.0 and result.threshold_type == "min"


def test_four_view_without_any_exam_id_is_nan():
    table = four_view_table().assign(StudyInstanceUID=None)
    result = FourViewCompleteness().compute(table)
    assert np.isnan(result.value)
    assert "0 of 0; 8 rows without exam id" in result.description


def test_four_view_extra_views_do_not_matter_and_missing_values_do_not_match():
    table = four_view_table()
    extra = pd.DataFrame(
        {
            "StudyInstanceUID": ["e2", "e2"],
            "ImageLaterality": ["R", None],
            "ViewPosition": ["XCCL", "MLO"],
        }
    )
    result = FourViewCompleteness().compute(
        pd.concat([table, extra], ignore_index=True)
    )
    assert result.value == 0.5


def test_four_view_custom_columns_and_missing_column():
    table = four_view_table().rename(columns={"StudyInstanceUID": "exam"})
    result = FourViewCompleteness().compute(
        table, metric_config={"exam_column": "exam"}
    )
    assert result.value == 0.5
    with pytest.raises(ValueError, match="Missing metadata columns"):
        FourViewCompleteness().compute(table)


# --- Integration with Report --------------------------------------------------


class PlantedDefects(Dataset):
    """Five images with one instance of each defect the metrics look for.

    Metadata and labels are set in __init__. Images (exam, view):

    0. e1, L CC - clean
    1. e1, L MLO - clean
    2. e1, R CC - clean
    3. e1, R MLO - clipped: the brightest tissue set to the maximum
    4. e2, L CC - 8-bit data; e2 has no other views
    """

    def __init__(self):
        clean = [synthetic_mammogram(seed)[0] for seed in range(3)]
        clipped, truth = synthetic_mammogram(seed=3)
        clipped[truth & (clipped >= np.quantile(clipped[truth], 0.9))] = MAX_12_BIT
        eight_bit = synthetic_mammogram(seed=5)[0] // 16  # tissue 31..212, label 255
        self.images = clean + [clipped, eight_bit]
        metadata = pd.DataFrame(
            {
                "StudyInstanceUID": ["e1"] * 4 + ["e2"],
                "ImageLaterality": ["L", "L", "R", "R", "L"],
                "ViewPosition": ["CC", "MLO", "CC", "MLO", "CC"],
                "BitsStored": [12] * 4 + [8],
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
    for name in ("NoTissueClipping", "EffectiveBitDepth", "BreastEntropy"):
        assert name in StreamMetric.registry
    assert "FourViewCompleteness" in TabularMetric.registry


def test_report_finds_every_planted_defect():
    report = Report([PlantedDefects()])
    for name in (
        "NoTissueClipping",
        "EffectiveBitDepth",
        "BreastEntropy",
        "FourViewCompleteness",
    ):
        report.add_metric(name)
    metrics, _, scores = report.generate()
    result = {m["metric"].__name__: m["result"] for m in metrics}

    assert result["NoTissueClipping"].value == pytest.approx(4 / 5)  # image 3
    assert result["EffectiveBitDepth"].value == pytest.approx(4 / 5)  # image 4
    assert result["FourViewCompleteness"].value == pytest.approx(1 / 2)  # e1 of e1, e2
    assert 0.0 < result["BreastEntropy"].value <= 8.0
    assert result["BreastEntropy"].threshold is None  # descriptive

    # The cluster score is the minimum over the metrics with a threshold.
    assert scores[0]["Measurement Process"] == pytest.approx(1 / 2)
    for cluster in (
        "Timeliness",
        "Representativeness",
        "Informativeness",
        "Consistency",
    ):
        assert scores[0][cluster] == 1.0  # no metric of these clusters
