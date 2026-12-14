# Mammography metrics

Data quality metrics for 2D mammography datasets, cluster **Measurement Process**.
All live in `measurement_process.py`.

| Metric | Type | Per image / exam | Dataset value | Default threshold |
|---|---|---|---|---|
| `NoTissueClipping` | stream | share of breast pixels at the lowest or highest stored value | fraction of images with share ≤ `tolerance` (0.001) | 1.0, `min` |
| `EffectiveBitDepth` | stream | `log2(max − min + 1)` of the stored values | fraction of images using ≥ `min_bits` (10) bits | 1.0, `min` |
| `FourViewCompleteness` | tabular | L-CC, L-MLO, R-CC, R-MLO present | fraction of complete examinations | 1.0, `min` |
| `BreastEntropy` | stream | Shannon entropy of breast intensities | mean over images | none (descriptive) |

With threshold 1.0 and type `min` the cluster score equals the reported fraction.
All metrics are "higher is better", so the threshold type is always `min`; the threshold itself can be changed with `"threshold"` in `metric_config`.
`BreastEntropy` has no natural norm, because it depends on the vendor's image processing.

## Usage

The modules in `metriclib/metrics/<modality>/<use case>/` are not imported by `metriclib` itself.
Import this module once so that its metrics are registered:

```python
import metriclib.metrics.xray_2d.mammography.measurement_process  # noqa: F401
from metriclib.report import Report

report = Report([dataset])
for name in ("NoTissueClipping", "EffectiveBitDepth", "BreastEntropy", "FourViewCompleteness"):
    report.add_metric(name)
metrics, _, scores = report.generate()
```

`dataset[i]` must return `(x, y, metadata)`. Bringing the data into this form is the job of the dataset class; the metrics do not convert it:

- `x` is one single-channel 2D mammogram of shape `(rows, columns)`: a numpy array or a CPU torch tensor. A channel axis such as `(1, rows, columns)` must be removed in the dataset, and RGB images converted to one channel.
- `x` must hold the **stored** pixel values, before Modality LUT, VOI LUT or any display transform. Clipping and bit depth are properties of the stored values, and a display transform hides them.
- `metadata` is a dict. These keys are used when present:
  - `PhotometricInterpretation` (standard DICOM attribute, tag (0028,0004)): with `"MONOCHROME1"`, low values are displayed bright.
  - `PixelPaddingValue` (standard DICOM attribute, tag (0028,0120)): pixels with this value are not part of the image. `PixelPaddingRangeLimit` is not supported.
  - `breast_mask`: a boolean array of the image's shape that replaces the built-in mask.
  - Use `None` for a missing value. NaN and `<NA>` from a pandas row also count as absent. Non-DICOM datasets (PNG, JPEG) can leave both DICOM keys out: the image is then treated as MONOCHROME2 without padding.
- `FourViewCompleteness` reads the columns `StudyInstanceUID`, `ImageLaterality` and `ViewPosition` from the dataset metadata. Other column names can be set with `exam_column`, `laterality_column` and `view_column`.

Each per-image value is a single float, so `Report` can cache it as a metadata column.
An image without a breast mask gets NaN. Metrics that need the mask report how many such images there were ("no breast mask found in k of N images").
A failure of the mask on an unfamiliar dataset therefore shows in the result instead of hiding inside a mean over the few measured images.

## Notes on the metrics

**NoTissueClipping.** Tissue piled up at an end of the stored range means that the scanner, the export or a contrast stretch saturated it, and the detail in those pixels is lost.
The default tolerance of 0.1 % of the breast allows for the few pixels that reach the extremes in an unclipped image.
Burned-in labels lie outside the breast mask, so they are not counted.
Dark-end clipping is detected only inside the breast: tissue clipped to the background value cannot be separated from the background by intensity.

**EffectiveBitDepth.** Full-field digital mammograms use 12–14 bits and synthetic 2D images 10 bits.
Data reduced to 8 bits fails, for example after an export to a display format.
The description also gives the mean bit depth and, if the metadata has a `BitsStored` column, its median. A container wider than the data, such as 12-bit data in 16 bits, then shows as well.
The test compares the value span with `2**(min_bits − 1)` instead of comparing `log2`, to avoid rounding errors near integers.
Not detected: a range stretched to the full container after a reduction, such as a scan rescaled to 16 bits. Its range is wide although few distinct values are used.

**FourViewCompleteness.** Values are compared after `strip().upper()`.
Other views (XCCL, ML, spot views) neither help nor hurt.
Rows without an exam id are ignored, and their number is reported.
Datasets that contain one breast per examination by design score low here. For tasks that need only one breast, set a lower threshold.

**BreastEntropy.** The histogram is restricted to the breast, so the background (about half of a mammogram) does not dominate.
Breast pixels are scaled from their p0.5–p99.5 range, which makes the result independent of the stored bit depth.

## Breast mask

The internal function `_breast_mask(image, metadata)` is a heuristic for "For Presentation" images whose background is darker than the tissue.
It is not meant for raw "For Processing" images.

1. **Subsampling.** The image is subsampled to at most `max_side` (1024) pixels per side.
2. **Brightness.** Brightness is the stored value, negated for MONOCHROME1. Padding pixels are background.
3. **Constant background.** A background stored as one value is detected. It must be the most frequent value, cover more than 5 % of the pixels and lie in the lowest 5 % of the range. It must also be either the darkest value or a spike, more than 4× as frequent as each neighbouring value. A frequent dark value that is no spike is the mode of dark fatty tissue, not background.
4. **Tissue threshold**, read from the histogram of the image itself rather than set as a fixed share of its range:
   - *Noisy background.* The background forms a peak below the Otsu split. The threshold is where that peak has decayed to `decay` (5 %) of its height. This follows the skin line whatever the width of the tissue distribution, so the dark fatty periphery of processed images stays in the breast.
   - *Background stored as one value.* Tissue starts right above it. Decaying from such a spike would be wrong: in fatty breasts of 8-bit exports much of the tissue is nearly as dark as the background and exceeds 5 % of the spike, so the walk would end deep inside the tissue.
   - *Dim band next to a constant background*, seen at a scanner's field edge. The remaining pixels then have a background peak of their own. Its decay point becomes the threshold if it lies in the lower 30 % of the range between the constant background and the Otsu split. Higher up, the "band" is dark tissue, which intensity cannot tell apart from a band. This bound keeps fatty tissue in the breast, at the price of keeping a band that reaches high into the tissue range.
   - *Noisy background partly overwritten by a constant*, such as a blacked-out label or a black border added on export. Position decides where intensity cannot. The breast meets the frame edge only at the chest wall, so it cannot cover more than half of the frame border. If more than half of the border lies between the constant background and the decay point of the remaining pixels, that peak is background, whatever its height. The decay point must still lie below the Otsu split. Otherwise a film scan with bright border strips would move the threshold into the tissue and leave no breast.
   - *Sparse noise above the background.* After any of these cases, isolated values just above the threshold, such as detector noise or single pixels, are skipped. The threshold moves up to the first run of 5 populated histogram bins.
5. **Region.** The largest connected region above the threshold is the breast. Burned-in labels and markers are separate regions and are dropped. Holes are filled, so dark structures enclosed by the breast stay in the mask.
6. **Area check.** If the mask covers less than 2 % or more than 99 % of the frame, an empty mask is returned. Below 2 % nothing breast-like was found; above 99 % no background was found, as in a film scan without a dark border. The image is then reported as not measured.
7. **Full resolution.** Only the rim cells of the grid, those next to the outside, are refined to their foreground pixels. Interior cells are kept whole, so dark tissue inside the breast does not become holes. The outline is accurate to one grid cell.

Known limits, which the area check does not catch:

- Film scans with border strips brighter than the film background: the strips join the breast. Strips that close a frame around the whole image enclose the background, and the mask comes out empty.
- Tissue largely clipped to values just above the background cannot be told from the background by intensity and may be left out.

A dataset that ships breast masks, or a user with a better segmentation, can pass its own mask as `metadata["breast_mask"]`.

## Tests

The existing tests in `tests/` do not collect, because they import `metric.*`. Run this file alone:

```bash
python -m pytest tests/test_mammography_metrics.py
```

The tests use synthetic mammograms with known ground truth: point tests per metric and per mask rule, plus one `Report` run on a dataset with planted defects.
