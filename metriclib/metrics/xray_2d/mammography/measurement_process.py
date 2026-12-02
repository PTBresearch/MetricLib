"""Measurement Process metrics for 2D mammograms.

Image metrics expect data points ``(x, y, metadata)`` where ``x`` is one 2D mammogram of
*stored* pixel values (before any display LUT) and ``metadata`` is the per-image dict.
Used metadata keys: ``PhotometricInterpretation``, ``PixelPaddingValue`` and an optional
``breast_mask``. See ``README.md`` in this folder for usage, thresholds and the design
of the breast mask.
"""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ....metric import MetricResult, StreamMetric, TabularMetric

# Must equal the cluster name used by Report, otherwise the score is not updated.
CLUSTER = "Measurement Process"


class MammographyDummyMetric(StreamMetric):
    def aggregate(self, data_point, reference=None, metric_config=None):
        return float(np.asarray(data_point[0], dtype=float).mean())

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        return MetricResult(
            description="Mammography dummy metric (mean image intensity)",
            value=float(np.mean(data)),
            cluster="Measurement Process",
            threshold=None,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _config(metric_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return ``metric_config`` as a dict; ``None`` means "use the defaults"."""
    if metric_config is None:
        return {}
    if not isinstance(metric_config, dict):
        raise TypeError(
            f"metric_config must be a dict or None, got {type(metric_config).__name__}"
        )
    return metric_config


def _threshold(
    cfg: Dict[str, Any], default: Optional[float]
) -> Tuple[Optional[float], str]:
    """``(threshold, threshold_type)`` from ``metric_config``, falling back to
    ``default``."""
    threshold = cfg.get("threshold", default)
    threshold_type = cfg.get("threshold_type", "min")
    if threshold_type not in ("min", "max"):
        raise ValueError(
            f"threshold_type must be 'min' or 'max', got {threshold_type!r}"
        )
    return (None if threshold is None else float(threshold)), threshold_type


def _image_and_metadata(data_point) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Split a data point into a 2D array (singleton axes dropped) and a metadata
    dict."""
    image = np.squeeze(np.asarray(data_point[0]))
    if image.ndim != 2:
        raise ValueError(
            f"Expected a single-channel 2D image, got an array of shape {image.shape}"
        )
    metadata = (
        data_point[2] if len(data_point) > 2 and isinstance(data_point[2], dict) else {}
    )
    return image, metadata


def _meta_value(metadata: Dict[str, Any], key: str) -> Any:
    """Scalar value of ``key``; ``None`` if absent, NaN or an empty string."""
    value = metadata.get(key)
    if isinstance(value, str):
        return value.strip() or None
    if value is None or (np.ndim(value) == 0 and pd.isna(value)):
        return None
    return value


def _valid_pixels(image: np.ndarray, metadata: Dict[str, Any]) -> np.ndarray:
    """Pixels that belong to the image: finite and not equal to the padding value."""
    valid = (
        np.isfinite(image)
        if np.issubdtype(image.dtype, np.floating)
        else np.ones(image.shape, dtype=bool)
    )
    padding = _meta_value(metadata, "PixelPaddingValue")
    if padding is not None:
        valid &= image != float(padding)
    return valid


def _finite(values) -> np.ndarray:
    """Per-image values without NaN (NaN marks an image that was not measured)."""
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v)]


def _not_measured(values) -> str:
    """Description suffix with the number of images that have no breast mask."""
    v = np.asarray(values, dtype=float)
    failed = int(np.count_nonzero(~np.isfinite(v)))
    if failed == 0:
        return ""
    return (
        f"; no breast mask found in {failed} of {v.size} images, which are not measured"
    )


# ---------------------------------------------------------------------------
# Breast mask
# ---------------------------------------------------------------------------


def _otsu(values: np.ndarray, n_bins: int = 256) -> float:
    """Otsu's threshold: the bin centre that maximises the between-class variance."""
    counts, edges = np.histogram(values, bins=n_bins)
    centres = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(counts)
    weight_high = weight_low[-1] - weight_low
    mass_low = np.cumsum(counts * centres)
    mean_low = mass_low / np.maximum(weight_low, 1)
    mean_high = (mass_low[-1] - mass_low) / np.maximum(weight_high, 1)
    return float(
        centres[np.argmax(weight_low * weight_high * (mean_low - mean_high) ** 2)]
    )


def _histogram(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Histogram with ~100 values per bin (32-512 bins); integer values get bins a
    whole number of values wide, so no bin is empty by construction."""
    n_bins = int(np.clip(values.size // 100, 32, 512))
    if np.array_equal(values, np.round(values)):
        low, high = float(values.min()), float(values.max())
        width = max(1, math.ceil((high - low + 1) / n_bins))
        return np.histogram(
            values, bins=np.arange(low - 0.5, high + 0.5 + width, width)
        )
    return np.histogram(values, bins=n_bins)


def _background_decay(values: np.ndarray, upper: float, decay: float) -> float:
    """Value at which the highest histogram peak at or below ``upper`` has fallen to
    ``decay`` of its height."""
    counts, edges = _histogram(values)
    centres = (edges[:-1] + edges[1:]) / 2
    below = np.flatnonzero(centres <= upper)
    if below.size == 0:
        return float(upper)
    i = int(below[np.argmax(counts[below])])
    level = counts[i] * decay
    while i < counts.size - 1 and counts[i] > level:
        i += 1
    return float(edges[i])


def _dense_start(
    values: np.ndarray, start: float, run: int = 5, floor_fraction: float = 0.001
) -> float:
    """Lowest value >= ``start`` from which ``run`` consecutive histogram bins hold at
    least ``floor_fraction`` of the highest bin (skips sparse noise above the
    background)."""
    counts, edges = _histogram(values)
    j = int(
        np.clip(np.searchsorted(edges, start, side="right") - 1, 0, counts.size - 1)
    )
    if counts[j:].max(initial=0) == 0:
        return float(start)
    floor = max(1.0, floor_fraction * counts[j:].max())
    length = 0
    for i in range(j, counts.size):
        length = length + 1 if counts[i] >= floor else 0
        if length >= run:
            return max(float(start), float(edges[i - run + 1]))
    return float(start)


def _tissue_threshold(
    frame: np.ndarray,
    content: np.ndarray,
    decay: float,
    background: Optional[float],
    border: np.ndarray,
) -> float:
    """Brightness above which a pixel is tissue (rules explained in ``README.md``).

    Args:
        frame: all pixels, padding set to the darkest valid value.
        content: pixels that are neither padding nor a constant background.
        decay: relative height at which a background peak counts as ended.
        background: brightness of a background stored as one value, or ``None``.
        border: pixels on the edge of the frame, padding set to ``-inf``.
    """
    split = _otsu(frame)
    if background is None:
        return _dense_start(frame, _background_decay(frame, split, decay))
    cut = background
    if content.size:
        content_cut = _background_decay(content, _otsu(content), decay)
        dim_band = content_cut < background + 0.3 * (split - background)
        on_border = (
            content_cut < split
            and np.count_nonzero((border > background) & (border <= content_cut))
            > 0.5 * border.size
        )
        if dim_band or on_border:
            cut = content_cut
    return _dense_start(content if content.size else frame, cut)


def _constant_background(values: np.ndarray) -> Optional[float]:
    """A dark value stored for the background, or ``None``.

    The most frequent value qualifies if it covers > 5 % of the pixels, lies in the
    lowest 5 % of the range and is the darkest value or a spike (> 4x each neighbouring
    value). A frequent value that is no spike is the mode of dark fatty tissue.
    """
    unique, counts = np.unique(values, return_counts=True)
    k = int(np.argmax(counts))
    mode = float(unique[k])
    lowest, highest = float(unique[0]), float(unique[-1])
    neighbours = np.delete(counts[max(k - 1, 0) : k + 2], min(k, 1))
    is_spike = counts[k] > 4 * neighbours.max(initial=0)
    is_dark = mode <= lowest + 0.05 * (highest - lowest)
    if counts[k] > 0.05 * values.size and is_dark and (k == 0 or is_spike):
        return mode
    return None


def breast_mask(
    image: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
    decay: float = 0.05,
    max_side: int = 1024,
    area_range: Tuple[float, float] = (0.02, 0.99),
) -> np.ndarray:
    """Boolean mask of the breast in a 2D mammogram of stored pixel values.

    ``metadata["breast_mask"]`` (a boolean array of the image's shape), if given, is
    returned instead of the built-in mask. Padding pixels are never in the mask.

    The built-in mask is the largest connected region above a tissue threshold read
    from the image histogram, with holes filled; it is computed on a grid subsampled to
    at most ``max_side`` pixels per side and refined at the outline at full resolution.
    Tissue is bright (dark for MONOCHROME1).

    Returns an all-False mask if the image has no contrast or the mask covers a share
    of the frame outside ``area_range``. Intended for "For Presentation" images with a
    background darker than the tissue; not for raw "For Processing" images. Film scans
    with bright border strips are a known limitation (see ``README.md``).
    """
    metadata = metadata or {}
    valid = _valid_pixels(image, metadata)
    given = metadata.get("breast_mask")
    if given is not None and np.ndim(given) > 0:
        given = np.asarray(given, dtype=bool)
        if given.shape != image.shape:
            raise ValueError(
                f"metadata['breast_mask'] has shape {given.shape}, "
                f"the image {image.shape}"
            )
        return given & valid

    empty = np.zeros(image.shape, dtype=bool)
    inverted = _meta_value(metadata, "PhotometricInterpretation") == "MONOCHROME1"
    step = max(1, math.ceil(max(image.shape) / max_side))
    small, small_valid = image[::step, ::step], valid[::step, ::step]
    if not small_valid.any():
        return empty
    # Brightness: the stored value, negated for MONOCHROME1.
    brightness = small.astype(np.float64)
    if inverted:
        brightness = -brightness
    content = brightness[small_valid]
    lowest, highest = float(content.min()), float(content.max())
    if highest <= lowest:
        return empty

    # Padding joins the histogram as the darkest valid value; as a background level it
    # lies just below it, because the darkest valid value may itself be tissue.
    frame = np.where(small_valid, brightness, lowest).ravel()
    background = None if small_valid.all() else float(np.nextafter(lowest, -np.inf))
    constant = _constant_background(content)
    if constant is not None:
        content = content[content != constant]
        background = constant
    edge = np.zeros(small.shape, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    border = np.where(small_valid, brightness, -np.inf)[edge]
    cut = _tissue_threshold(frame, content, decay, background, border)

    def is_foreground(values: np.ndarray) -> np.ndarray:
        return values < -cut if inverted else values > cut

    labels, n = ndi.label(small_valid & is_foreground(small))
    if n == 0:
        return empty
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # label 0 is the outside of all components
    small_mask = ndi.binary_fill_holes(labels == int(np.argmax(sizes)))
    # Share of the whole frame: with padding as background the breast may cover almost
    # every valid pixel.
    area = np.count_nonzero(small_mask) / small_mask.size
    if not area_range[0] <= area <= area_range[1]:
        return empty
    if step == 1:
        return small_mask & valid

    def upsample(mask: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(mask, step, axis=0), step, axis=1)[
            : image.shape[0], : image.shape[1]
        ]

    # Only rim cells are refined to their foreground pixels; interior cells stay whole
    # so that dark tissue inside the breast does not become holes.
    interior = ndi.binary_erosion(small_mask, structure=np.ones((3, 3), dtype=bool))
    return valid & upsample(small_mask) & (is_foreground(image) | upsample(interior))


# ---------------------------------------------------------------------------
# Image metrics
# ---------------------------------------------------------------------------


class NoTissueClipping(StreamMetric):
    """Fraction of images whose breast tissue is not clipped.

    Per image: the fraction of breast pixels equal to the image's lowest or highest
    valid stored value. An image is clipped if this fraction exceeds ``tolerance``.
    Burned-in labels lie outside the breast mask and are not counted.

    metric_config: ``{"tolerance": 0.001, "threshold": 1.0, "threshold_type": "min"}``.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        image, metadata = _image_and_metadata(data_point)
        tissue = image[breast_mask(image, metadata)]
        if tissue.size == 0:
            return float("nan")
        values = image[_valid_pixels(image, metadata)]
        lowest, highest = values.min(), values.max()
        return float(
            np.count_nonzero((tissue == lowest) | (tissue == highest)) / tissue.size
        )

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        cfg = _config(metric_config)
        tolerance = float(cfg.get("tolerance", 0.001))
        fractions = _finite(data)
        clipped = int(np.count_nonzero(fractions > tolerance))
        value = float(np.mean(fractions <= tolerance)) if fractions.size else np.nan
        threshold, threshold_type = _threshold(cfg, default=1.0)
        return MetricResult(
            description=(
                f"Fraction of images whose breast tissue is not clipped "
                f"({clipped} of {fractions.size} clipped, "
                f"tolerance {tolerance:g}{_not_measured(data)})"
            ),
            value=value,
            cluster=CLUSTER,
            threshold=threshold,
            threshold_type=threshold_type,
        )


class EffectiveBitDepth(StreamMetric):
    """Fraction of images whose stored values use at least ``min_bits`` bits.

    Per image: ``log2(max - min + 1)`` over the valid pixels. An image passes if
    ``ceil(log2(max - min + 1)) >= min_bits``. The description adds the mean bit depth
    and, if the metadata has a ``BitsStored`` column, its median.

    metric_config: ``{"min_bits": 10, "threshold": 1.0, "threshold_type": "min"}``.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        image, metadata = _image_and_metadata(data_point)
        values = image[_valid_pixels(image, metadata)]
        if values.size == 0:
            return float("nan")
        # In float64, so that max - min + 1 cannot overflow the integer dtype.
        span = float(values.max()) - float(values.min()) + 1.0
        return float(np.log2(span))

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        cfg = _config(metric_config)
        min_bits = int(cfg.get("min_bits", 10))
        bits = _finite(data)
        # Compared on the span, not on log2, to avoid rounding errors near integers.
        passing = np.round(np.exp2(bits)) > 2.0 ** (min_bits - 1)
        below = int(np.count_nonzero(~passing))
        value = float(np.mean(passing)) if bits.size else np.nan
        mean_bits = f"{bits.mean():.2f}" if bits.size else "n/a"
        nominal = ""
        if isinstance(metadata, pd.DataFrame) and "BitsStored" in metadata.columns:
            stored = pd.to_numeric(metadata["BitsStored"], errors="coerce").dropna()
            if len(stored):
                nominal = f"; median BitsStored {stored.median():g}"
        threshold, threshold_type = _threshold(cfg, default=1.0)
        return MetricResult(
            description=(
                f"Fraction of images using at least {min_bits} bits "
                f"({below} of {bits.size} below; mean effective bit depth "
                f"{mean_bits}{nominal})"
            ),
            value=value,
            cluster=CLUSTER,
            threshold=threshold,
            threshold_type=threshold_type,
        )


class BreastEntropy(StreamMetric):
    """Mean Shannon entropy (bits) of the intensities inside the breast.

    Per image: breast pixels are scaled from their p0.5-p99.5 range to [0, 1] (values
    outside are clipped), binned into ``bins`` equal bins, and the entropy of the
    histogram is returned. Descriptive: no threshold unless one is configured.

    metric_config: ``{"bins": 256}``, optionally ``"threshold"``/``"threshold_type"``.
    """

    def aggregate(self, data_point, reference=None, metric_config=None):
        bins = int(_config(metric_config).get("bins", 256))
        image, metadata = _image_and_metadata(data_point)
        tissue = image[breast_mask(image, metadata)].astype(np.float64)
        if tissue.size == 0:
            return float("nan")
        low, high = np.percentile(tissue, [0.5, 99.5])
        if high <= low:
            return 0.0
        scaled = np.clip((tissue - low) / (high - low), 0.0, 1.0)
        counts, _ = np.histogram(scaled, bins=bins, range=(0.0, 1.0))
        p = counts[counts > 0] / tissue.size
        return float(-(p * np.log2(p)).sum())

    def compute(self, data, metadata=None, reference=None, metric_config=None):
        cfg = _config(metric_config)
        entropies = _finite(data)
        value = float(entropies.mean()) if entropies.size else float("nan")
        threshold, threshold_type = _threshold(cfg, default=None)
        return MetricResult(
            description=(
                f"Mean entropy of the breast intensities over {entropies.size} images "
                f"(bits){_not_measured(data)}"
            ),
            value=value,
            cluster=CLUSTER,
            threshold=threshold,
            threshold_type=threshold_type,
        )


# ---------------------------------------------------------------------------
# Metadata metrics
# ---------------------------------------------------------------------------


class FourViewCompleteness(TabularMetric):
    """Fraction of examinations with the four standard views L-CC, L-MLO, R-CC, R-MLO.

    Laterality and view are compared after ``strip().upper()``; other views are
    ignored. Rows without an exam id are ignored and counted in the description.

    metric_config (defaults are DICOM keywords): ``{"exam_column":
    "StudyInstanceUID", "laterality_column": "ImageLaterality", "view_column":
    "ViewPosition", "threshold": 1.0, "threshold_type": "min"}``.
    """

    REQUIRED = frozenset({"L CC", "L MLO", "R CC", "R MLO"})

    def compute(self, data, reference=None, metric_config=None):
        cfg = _config(metric_config)
        exam_col = cfg.get("exam_column", "StudyInstanceUID")
        side_col = cfg.get("laterality_column", "ImageLaterality")
        view_col = cfg.get("view_column", "ViewPosition")
        missing = [c for c in (exam_col, side_col, view_col) if c not in data.columns]
        if missing:
            raise ValueError(f"Missing metadata columns: {missing}")

        has_exam = data[exam_col].notna()
        rows = data[has_exam]

        def normalised(column: str) -> pd.Series:
            return rows[column].astype("string").str.strip().str.upper()

        # A missing laterality or view gives <NA>, which is never a required view.
        view = normalised(side_col) + " " + normalised(view_col)
        n_required = view[view.isin(self.REQUIRED)].groupby(rows[exam_col]).nunique()
        n_exams = rows[exam_col].nunique()
        complete = int((n_required == len(self.REQUIRED)).sum())
        value = complete / n_exams if n_exams else float("nan")

        threshold, threshold_type = _threshold(cfg, default=1.0)
        return MetricResult(
            description=(
                f"Fraction of examinations with L/R x CC/MLO views "
                f"({complete} of {n_exams}; "
                f"{int((~has_exam).sum())} rows without exam id ignored)"
            ),
            value=value,
            cluster=CLUSTER,
            threshold=threshold,
            threshold_type=threshold_type,
        )
